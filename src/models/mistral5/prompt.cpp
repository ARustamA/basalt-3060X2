// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <numeric>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39, kTypeMxfp8 = 46;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;
constexpr int64_t kMx8Bf16Elems = 12288LL * 3072LL;   // 72 MiB BF16 scratch for sm_86 MXFP8->BF16 cuBLAS   // beside the path's own bytes: the products' launch scratch

}  // namespace

PromptPath::PromptPath(Mistral5Model& m, Session& s) : m_(m), s_(s), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    mmq_ = std::make_unique<mmq::Context>();
    return true;
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::work_bytes(int rows) const {
    const Geometry& g = m_.geo();
    const int64_t R = rows, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, m_.context(), nullptr, &sum);
    sum += std::max(mmq::q8_bytes(R, wide), prefill::mxfp8::act_bytes(R, wide));
    sum += (uint64_t) (P + 2) * 4 + bk::moe_sort_scratch((int) P, g.n_expert) + (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4;
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 100
    sum += mmq::q8_bytes(P, LT) + mmq::q8_bytes(P, F) + (uint64_t) P * F * 4 + (uint64_t) (g.n_expert + 1) * 4;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * wide * 2 + (uint64_t) kMx8Bf16Elems * 2 + kBlasWorkspace;
#else
    sum += prefill::mxfp8::act_bytes(R, LT) + prefill::mxfp8::act_bytes(P, F) + (uint64_t) P * F * 4 + (uint64_t) (g.n_expert + 1) * 4;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
#endif
    return sum + 32 * kMiB;   // the allocations' granules
}

bool PromptPath::alloc_all(std::string& err) {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(std::max(mmq::q8_bytes(R, wide), prefill::mxfp8::act_bytes(R, wide)));
    iota_ = (int32_t*) a((size_t) P * 4);
    bounds1_ = (int32_t*) a(8);
    sort_scr_ = a(bk::moe_sort_scratch((int) P, g.n_expert));
    bounds_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    tok_ = (int32_t*) a((size_t) P * 4), dst_ = (int32_t*) a((size_t) P * 4), exp_ = (int32_t*) a((size_t) P * 4);
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 100
    xq_lat_ = a(mmq::q8_bytes(P, LT)), xq_h_ = a(mmq::q8_bytes(P, F));
    blk_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    h_ = (float*) a((size_t) P * F * 4);
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * wide * 2);
    wb_ = (uint16_t*) a((size_t) kMx8Bf16Elems * 2);
    blas_ws_ = a(kBlasWorkspace);
#else
    xq_lat_ = a(prefill::mxfp8::act_bytes(R, LT)), xq_h_ = a(prefill::mxfp8::act_bytes(P, F));
    blk_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    h_ = (float*) a((size_t) P * F * 4);
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
#endif
    if (!ok) {
        cudaGetLastError();
        free_all();
        err = "out of device memory for the prompt path's buffers";
        return false;
    }
    std::vector<int32_t> iota((size_t) P);
    std::iota(iota.begin(), iota.end(), 0);
    cudaMemcpy(iota_, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice);
    return true;
}

void PromptPath::free_all() {
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
}

bool PromptPath::begin(cudaStream_t st, int rows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and stage_bufs_ layers' staging of the experts off the card, which grows as the tier lends
    stage_bufs_ = 2;
    int most = most_off();
    // On tight VRAM cards (e.g. 12 GB), double-buffered staging (~3.3 GiB) forces tiny chunks (512 rows) so every
    // 512 rows re-streams all 46 GiB of experts over PCIe. If single-buffer staging (~1.67 GiB) fits >= 2x wider chunks
    // (e.g. 2048 rows), halving the PCIe copy count is ~2.5-3x faster than hiding compute behind double buffering.
    if (most > 0 && rows_ > kMinChunk) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const uint64_t tier_b = (uint64_t) std::max<int64_t>(0, tier->slots()) * slot;
        const uint64_t max_avail = fb + tier_b > tier->free_floor() ? (fb + tier_b) - tier->free_floor() : 0;
        const uint64_t full_off = (uint64_t) NE;   // worst-case after full tier lend
        auto widest_for = [&](int bufs) -> int {
            const uint64_t stg = (uint64_t) bufs * full_off * slot;
            // Step down by kMinChunk (512) to find the exact widest chunk that fits after full tier lend
            for (int r = rows_; r >= kMinChunk; r -= kMinChunk) {
                if (work_bytes(r) + kMargin + stg <= max_avail) return r;
            }
            return 0;
        };
        const int r2 = widest_for(2), r1 = widest_for(1);
        if (r1 >= 2 * std::max(r2, kMinChunk) || (r2 == 0 && r1 > 0)) {
            stage_bufs_ = 1;
            rows_ = fit_ = r1;
            basalt::log::info("basalt mistral5", "prompt path: single-buffer staging with %d-row chunks (double-buffered max %d rows)",
                              r1, r2);
        }
    }
    uint64_t own = work_bytes(rows_) + kMargin;
    for (int round = 0;; ++round) {
        const uint64_t need = own + (uint64_t) stage_bufs_ * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes slots from every layer, so the staging grows by stage_bufs_ slots for each one a layer gives up
        const uint64_t short_b = need - avail, ask = need + short_b / 4 + (uint64_t) stage_bufs_ * short_b / (uint64_t) NL;
        bool lent = round < 8 && tier->partial_lend() && tier->lend(ask);
        if (!lent && tier->slots() > 0) {
            // If full tier lend fits this chunk width, lend all BEFORE shrinking rows_!
            const uint64_t tier_b = (uint64_t) tier->slots() * slot;
            const uint64_t need_full = own + (uint64_t) stage_bufs_ * (uint64_t) NE * slot;
            if (avail + tier_b >= need_full || rows_ <= kMinChunk) {
                const int64_t had = tier->slots();
                tier->lend_all();
                if (tier->slots() < had) {
                    basalt::log::info("basalt mistral5", "prompt path: lent full VRAM expert tier (%lld slots) for %d-row chunks",
                                      (long long) had, rows_);
                    lent = true;
                }
            }
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ - kMinChunk);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent && stage_bufs_ > 1) {     // tight 12 GB cards: single-buffer staging halves staging VRAM (~1.7 GiB saved)
            stage_bufs_ = 1;
            basalt::log::info("basalt mistral5", "prompt path: single-buffer expert staging (%llu MiB short for double-buffered)",
                              (unsigned long long) (short_b >> 20));
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            tier->reclaim(err, true);
            tier->grow();
            m_.experts()->prompt_begin(st, err);
            err = "no room on the card for the prompt path (" + std::to_string(short_b >> 20) + " MiB short)";
            return false;
        }
        tier->settle();
        most = most_off();
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    if (!alloc_all(err)) return false;
    stage_n_ = most;
    if (most > 0) {
        const size_t bytes = (size_t) stage_bufs_ * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        if (cudaMalloc((void**) &staging_, bytes) != cudaSuccess || cudaMemset(staging_, 0, bytes) != cudaSuccess) {
            cudaGetLastError();
            staging_ = nullptr;
            free_all();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                const int sb = stage_bufs_ == 1 ? 0 : (l & 1);
                dev = staging_ + ((size_t) sb * stage_n_ + k) * slot;
                const uint8_t* from = src.peer ? src.peer : tier->host_blob(l, e);
                ram_[(size_t) l].push_back({k++, from, m_.pack().experts[(size_t) l].blob_bytes});
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    free_all();
    core::ExpertTier* tier = m_.tier();
    if (!tier->reclaim(err, true)) return false;
    tier->grow();
    return m_.experts()->prompt_begin(st, err) && cudaStreamSynchronize(st) == cudaSuccess;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = stage_bufs_ == 1 ? 0 : (l & 1);
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    for (const Staged& x : ram_[(size_t) l])
        cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot, x.host, x.bytes, cudaMemcpyDefault, copy_);
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_) return;
    for (int b = 0; b < stage_bufs_; ++b) cudaEventRecord(done_[b], st);
    for (int l = 0; l < std::min(stage_bufs_, m_.geo().n_moe); ++l) issue(l);
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 100
    if (m.K % 128 == 0 && wb_ != nullptr) {
        bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * m.K, st);
        const cublasHandle_t h = (cublasHandle_t) blas_;
        cublasSetStream(h, st);
        cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
        const float one = 1.0f, zero = 0.0f;
        const int64_t max_r = std::max<int64_t>(1, kMx8Bf16Elems / m.K);
        const size_t row_bytes = (size_t) (m.K >> 7) * 132;
        for (int64_t r0 = 0; r0 < m.rows; r0 += max_r) {
            const int64_t sr = std::min(max_r, m.rows - r0);
            mxfp8_to_bf16(m.w + (size_t) r0 * row_bytes, wb_, sr, m.K, st);
            const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) sr, rows, (int) m.K, &one,
                                                  wb_, CUDA_R_16BF, (int) m.K,
                                                  xb_, CUDA_R_16BF, (int) m.K,
                                                  &zero, y + r0, CUDA_R_32F, (int) m.rows,
                                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (e != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("mistral5 prompt mx8 cuBLAS status " + std::to_string((int) e));
        }
        return;
    }
#endif
    if (loaded_.insert({kTypeMxfp8, m.rows}).second) mmq::load(kTypeMxfp8, m.rows);
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mmq::quantize(x, nullptr, xq_, kTypeMxfp8, m.K, m.K, rows, st);
    mmq::Product p;
    p.w = m.w;
    p.type = kTypeMxfp8;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.expert_bytes = 0;
    p.n = 1;
    p.xq = xq_;
    p.bounds = bounds1_;
    p.ids = iota_;
    p.total_rows = rows;
    p.max_rows = rows;
    p.dst = y;
    p.ld_dst = m.rows;
    mmq_->run(p, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &zero, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp, P = rows * k;
    const int sb = stage_bufs_ == 1 ? 0 : (l & 1);
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 100
    if (loaded_.insert({kTypeMxfp4, F}).second) mmq::load(kTypeMxfp4, F);
    if (loaded_.insert({kTypeMxfp4, LT}).second) mmq::load(kTypeMxfp4, LT);
    bk::moe_sort(ids, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
    mmq::quantize(lat, tok_, xq_lat_, kTypeMxfp4, LT, LT, P, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[sb], 0);
    const int64_t opt = std::max<int64_t>(8, (P + NE - 1) / NE);
    mmq::Product up;
    up.w_ptrs = up_ptrs_ + (size_t) l * NE;
    up.type = kTypeMxfp4;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.xq = xq_lat_;
    up.bounds = bounds_;
    up.ids = iota_;
    up.total_rows = P;
    up.max_rows = rows;
    up.opt_rows = opt;
    up.dst = h_;
    up.ld_dst = F;
    mmq_->run(up, st);
    relu2(h_, h_, (int64_t) P * F, g.clamp, st);
    mmq::quantize(h_, nullptr, xq_h_, kTypeMxfp4, F, F, P, st);
    mmq::Product dn;
    dn.w_ptrs = dn_ptrs_ + (size_t) l * NE;
    dn.type = kTypeMxfp4;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.n = NE;
    dn.xq = xq_h_;
    dn.bounds = bounds_;
    dn.ids = dst_;
    dn.total_rows = P;
    dn.max_rows = rows;
    dn.opt_rows = opt;
    dn.dst = out;
    dn.ld_dst = LT;
    mmq_->run(dn, st);
    if (staging_) {   // the buffer is free for the next layer that maps to it
        cudaEventRecord(done_[sb], st);
        if (l + stage_bufs_ < g.n_moe) issue(l + stage_bufs_);
    }
#else
    bk::moe_sort(ids, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
    prefill::mxfp8::plan_blocks(bounds_, NE, blk_, st);
    prefill::mxfp8::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[sb], 0);
    prefill::mxfp8::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat_;
    up.act_rows = rows;
    up.bounds = bounds_;
    up.blk_off = blk_;
    up.blocks = prefill::mxfp8::max_blocks(P, NE);
    up.ids = tok_;
    up.dst = h_;
    up.ld_dst = F;
    up.w_mxfp4 = true;
    prefill::mxfp8::run(up, st);
    relu2(h_, h_, (int64_t) P * F, g.clamp, st);
    prefill::mxfp8::quantize_tokens(h_, P, F, F, xq_h_, st);
    prefill::mxfp8::Product dn = up;
    dn.blobs = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = xq_h_;
    dn.act_rows = P;
    dn.ids = nullptr;
    dn.dst_ids = dst_;
    dn.dst = out;
    dn.ld_dst = LT;
    prefill::mxfp8::run(dn, st);
    if (staging_) {   // the buffer is free for the next layer that maps to it
        cudaEventRecord(done_[sb], st);
        if (l + stage_bufs_ < g.n_moe) issue(l + stage_bufs_);
    }
#endif
}

}  // namespace basalt::models::mistral5

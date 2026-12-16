#include "common.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

const void* hc8_table_adopt(const std::string& name, const uint16_t* w, int rows, int cols, LoadPlan& reads) {
    const Hc8Copy* c = hc8_find(name, rows, cols);
    if (c == nullptr) return nullptr;
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    const void* key = basalt::kernels::hc8_register(w, rows, cols, &q, &s);
    if (key == nullptr || q == nullptr) return key;
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t nq = (uint64_t) rows * cols, ns = (uint64_t) rows * c->srow * 2;
    for (const auto& [from, to, n] : {std::make_tuple((const uint8_t*) c->q(), (void*) q, nq),
                                      std::make_tuple((const uint8_t*) c->s(), (void*) s, ns)}) {
        LoadItem it;   // from the table in RAM, in the start's pass
        it.from = from;
        it.bytes = n;
        it.dev = to;
        it.device = dev;
        reads.add(it);
    }
    return key;
}

namespace {
// a copy's bytes on a device: the codes, padded to 256 bytes, then the BF16 row scales
uint64_t fp8_codes_room(const HcFp8Copy& c) { return ((uint64_t) c.rows * c.cols + 255) & ~255ull; }
#if BASALT_CUDA_CC < 100
uint64_t fp8_room(const HcFp8Copy& c) { return (uint64_t) c.rows * c.cols + (uint64_t) c.rows * (((c.cols / 32) + 7) & ~7) * 2; }
bool fp8_dequant_to_bf16_gpu(const HcFp8Copy& c, uint8_t* dst_gpu) {
    static const float* kE4M3 = []() {
        static float t[256];
        for (int i = 0; i < 256; ++i) {
            const int sign = (i >> 7) & 1;
            const int exp = (i >> 3) & 15;
            const int man = i & 7;
            float v = 0.0f;
            if (exp == 15 && man == 7) v = 0.0f;
            else if (exp == 0) v = std::ldexp((float) man, -9);
            else v = std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
            t[i] = sign ? -v : v;
        }
        return t;
    }();
    const size_t n_codes = (size_t) c.rows * (size_t) c.cols;
    std::vector<uint8_t> codes(n_codes);
    std::vector<uint16_t> scales((size_t) c.rows);
    std::ifstream ifs(c.path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg((std::streamoff) c.codes);
    ifs.read(reinterpret_cast<char*>(codes.data()), (std::streamsize) n_codes);
    ifs.seekg((std::streamoff) c.scales);
    ifs.read(reinterpret_cast<char*>(scales.data()), (std::streamsize) ((size_t) c.rows * 2));
    if (!ifs) return false;
    std::vector<uint16_t> bf16(n_codes);
    for (uint32_t r = 0; r < c.rows; ++r) {
        const uint32_t su = (uint32_t) scales[(size_t) r] << 16;
        float sc = 0.0f;
        std::memcpy(&sc, &su, 4);
        const uint8_t* cr = codes.data() + (size_t) r * (size_t) c.cols;
        uint16_t* br = bf16.data() + (size_t) r * (size_t) c.cols;
        for (uint32_t j = 0; j < c.cols; ++j) {
            const float val = kE4M3[cr[j]] * sc;
            uint32_t bits = 0;
            std::memcpy(&bits, &val, 4);
            const uint32_t lsb = (bits >> 16) & 1u;
            br[j] = (uint16_t) ((bits + 0x7FFFu + lsb) >> 16);
        }
    }
    return cudaMemcpy(dst_gpu, bf16.data(), n_codes * 2, cudaMemcpyHostToDevice) == cudaSuccess;
}
#else
uint64_t fp8_room(const HcFp8Copy& c) { return fp8_codes_room(c) + (((uint64_t) c.rows * 2 + 255) & ~255ull); }
#endif
// the copies a card's table holds: the layers [lb, le) and every matrix outside the layers but the draft layer's
bool fp8_held(const std::string& name, int64_t lb, int64_t le) {
    if (name.rfind("mtp.", 0) == 0) return false;
    if (name.rfind("blk.", 0) != 0) return true;
    const int64_t l = std::atoll(name.c_str() + 4);
    return l >= lb && l < le;
}
// queue the copy's reads into `at` and register it with hc_fp8 (keyed by its codes)
void fp8_read_into(const HcFp8Copy& c, uint8_t* at, LoadPlan& reads) {
    int dev = 0;
    cudaGetDevice(&dev);
    LoadItem it;
    it.file = reads.file(c.path);
    it.off = c.codes;
    it.bytes = (uint64_t) c.rows * c.cols;
    it.dev = at;
    it.device = dev;
    reads.add(it);
    it.off = c.scales;
    it.bytes = (uint64_t) c.rows * 2;
    it.dev = at + fp8_codes_room(c);
    reads.add(it);
    basalt::kernels::hc_fp8_mix_register(at, at, (const uint16_t*) (at + fp8_codes_room(c)));
}
}  // namespace

uint64_t hc_fp8_bytes(int64_t lb, int64_t le) {
    uint64_t total = 0;
    for (const auto& [name, c] : hc_fp8_all())
        if (fp8_held(name, lb, le)) total += fp8_room(c);
    return total;
}

bool hc_fp8_place(WeightTable& wt, int64_t lb, int64_t le, uint8_t* at, LoadPlan& reads, std::string& err) {
#if BASALT_CUDA_CC < 100
    (void) at;
    (void) reads;
    size_t max_bf16 = 0;
    for (const auto& [name, c] : hc_fp8_all())
        if (fp8_held(name, lb, le)) max_bf16 = std::max(max_bf16, (size_t) c.rows * (size_t) c.cols * 2);
    uint8_t* stage = nullptr;
    if (max_bf16 > 0 && cudaMalloc((void**) &stage, max_bf16) != cudaSuccess) {
        cudaGetLastError();
        err = "hc_fp8: no room for temporary bf16 staging buffer";
        return false;
    }
    for (const auto& [name, c] : hc_fp8_all()) {
        if (name.rfind("mtp.", 0) == 0) continue;
        const void* key = nullptr;
        if (fp8_held(name, lb, le)) {
            if (!fp8_dequant_to_bf16_gpu(c, stage)) {
                cudaFree(stage);
                err = "hc_fp8: failed to dequantize " + name + " to bf16";
                return false;
            }
            key = basalt::kernels::hc8_adopt((const uint16_t*) stage, (int) c.rows, (int) c.cols);
            if (key == nullptr) {
                cudaFree(stage);
                err = "hc_fp8: hc8_adopt failed for " + name;
                return false;
            }
        }
        if (!wt.add_bf16(name, c.cols, c.rows, key)) {
            cudaFree(stage);
            err = "hc_fp8: " + name + " is in the dense pool too";
            return false;
        }
    }
    if (stage != nullptr) cudaFree(stage);
    basalt::log::info("basalt hc8", "8-bit hyper-connection copies from hc_fp8, %.0f MiB of VRAM",
                      (double) basalt::kernels::hc8_bytes() / 1048576.0);
    return true;
#else
    const uint64_t bytes = hc_fp8_bytes(lb, le);
    if (at == nullptr && bytes > 0 && cudaMalloc((void**) &at, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "hc_fp8: no room for " + std::to_string(bytes >> 20) + " MiB of FP8 hyper-connection matrices";
        return false;
    }
    for (const auto& [name, c] : hc_fp8_all()) {
        if (name.rfind("mtp.", 0) == 0) continue;
        uint8_t* codes = nullptr;
        if (fp8_held(name, lb, le)) {
            codes = at;
            fp8_read_into(c, codes, reads);
            at += fp8_room(c);
        }
        if (!wt.add_fp8(name, c.cols, c.rows, codes, codes ? codes + fp8_codes_room(c) : nullptr)) {
            err = "hc_fp8: " + name + " is in the dense pool too";
            return false;
        }
    }
    return true;
#endif
}

const uint8_t* hc_fp8_draft(const std::string& name, int rows, int cols, LoadPlan& reads) {
    const HcFp8Copy* c = hc_fp8_find(name, rows, cols);
    if (c == nullptr) return nullptr;
#if BASALT_CUDA_CC < 100
    (void) reads;
    uint8_t* stage = nullptr;
    if (cudaMalloc((void**) &stage, (size_t) c->rows * (size_t) c->cols * 2) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (!fp8_dequant_to_bf16_gpu(*c, stage)) {
        cudaFree(stage);
        return nullptr;
    }
    const void* key = basalt::kernels::hc8_adopt((const uint16_t*) stage, (int) c->rows, (int) c->cols);
    cudaFree(stage);
    return (const uint8_t*) key;
#else
    uint8_t* at = nullptr;
    if (cudaMalloc((void**) &at, fp8_room(*c)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    fp8_read_into(*c, at, reads);
    return at;
#endif
}

namespace {
/// The hyper-connection matrices, by name: (name, rows, cols).
struct Hc8Tensor { std::string name; int rows, cols; };
std::vector<Hc8Tensor> hc8_tensors(const ModelGeometry& g) {
    const int LR = (int) g.hc_lr, D = (int) (g.hc * g.n_embd), HCn = (int) g.hc;
    std::vector<Hc8Tensor> v;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        for (const char* p : {"hc_attn_", "hc_ffn_"}) {
            const std::string s(p);
            v.push_back({blk + s + "down.weight", LR, D});
            v.push_back({blk + s + "up.weight", D, LR});
            v.push_back({blk + s + "inject.weight", HCn, D});
        }
    }
    v.push_back({"output_hc_down.weight", LR, D});
    v.push_back({"output_hc_up.weight", D, LR});
    return v;
}
// the copies' size: the int8 codes and one fp16 scale per 32 values
uint64_t hc8_copy_bytes(const Hc8Tensor& t) { return (uint64_t) t.rows * (uint64_t) t.cols * 9 / 8; }
}  // namespace

uint64_t Verifier::hc8_plan_bytes(const std::function<bool(const std::string&)>& has, const ModelGeometry& g) {
    uint64_t total = 0;
    if (hc_fp8_loaded()) {   // the 2048-wide shape: the FP8 copies are the matrices' only form
        for (const auto& [name, c] : hc_fp8_all())
            if (name.rfind("mtp.", 0) != 0 && has(name)) total += fp8_room(c);
        return total;
    }
    if (!basalt::kernels::hc8_enabled()) return 0;
    for (const Hc8Tensor& t : hc8_tensors(g))
        if (has(t.name)) total += hc8_copy_bytes(t);
    return total;
}

bool Verifier::prepare_hc8(const WeightTable& wt, const ModelGeometry& g, LoadPlan& reads, std::string& err) {
#if BASALT_CUDA_CC < 100
    if (hc_fp8_loaded() && basalt::kernels::hc8_enabled()) {
        for (const Hc8Tensor& t : hc8_tensors(g)) {
            const WeightRef* r = wt.find(t.name);
            if (r == nullptr || r->data == nullptr) continue;
            const int8_t* q = nullptr; const uint16_t* s = nullptr;
            if (!basalt::kernels::hc8_lookup(r->data, &q, &s))
                hc8_defer_prepare((const uint16_t*) r->data, t.rows, t.cols);
        }
        return true;
    }
#endif
    if (hc_fp8_loaded() || !basalt::kernels::hc8_enabled()) return true;   // (hc_fp8_place placed the FP8 rows)
    const std::vector<Hc8Tensor> tensors = hc8_tensors(g);
    for (const Hc8Tensor& t : tensors) {
        const WeightRef* r = wt.find(t.name);
        if (r == nullptr || r->data == nullptr) continue;   // not held on this device
        if (hc8_table_adopt(t.name, (const uint16_t*) r->data, t.rows, t.cols, reads) == nullptr) {
            err = "hc8: no 8-bit copy of " + t.name;
            return false;
        }
    }
    basalt::log::info("basalt hc8", "8-bit hyper-connection copies, %.0f MiB of VRAM",
                 (double) basalt::kernels::hc8_bytes() / 1048576.0);
    return true;
}


namespace {
std::vector<std::tuple<int, const uint16_t*, int, int>> g_hc8_pending;
}

void hc8_defer_prepare(const uint16_t* w, int rows, int cols) {
    if (w == nullptr) return;
    int dev = 0;
    cudaGetDevice(&dev);
    g_hc8_pending.emplace_back(dev, w, rows, cols);
}

void hc8_finish_pending() {
    if (g_hc8_pending.empty()) return;
    int prev = 0;
    cudaGetDevice(&prev);
    for (const auto& [dev, w, rows, cols] : g_hc8_pending) {
        cudaSetDevice(dev);
        basalt::kernels::hc8_prepare(w, rows, cols);
    }
    g_hc8_pending.clear();
    cudaSetDevice(prev);
}

}  // namespace basalt::core

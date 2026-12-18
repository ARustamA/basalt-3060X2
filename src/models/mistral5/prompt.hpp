// src/models/mistral5/prompt.hpp - a Mistral 5 session's prompt path: a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp, through MMQ's Product), the BF16 ones on cuBLAS with the rows rounded to BF16,
// the routed experts' MXFP4 codes widened to E4M3 against MXFP8 rows on the same tensor cores (prefill/moe_mxfp8.hpp,
// W4A8), grouped by expert and read in place: the card's from the tier, the others copied from the RAM tier into a staging two layers ahead. The path's
// buffers and the staging are borrowed from the tier's copies while prompts are read (ExpertTier::lend) and given back
// when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::prefill::mmq {
class Context;
}

namespace basalt::models::mistral5 {

class Session;
struct Work;

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kMinChunk = 512;

    PromptPath(Mistral5Model& m, Session& s);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Nothing when already begun with buffers that wide.
    bool begin(cudaStream_t st, int rows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// The first two MoE layers' staging copies, at a chunk's start.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The routed experts of MoE layer `l`: latent rows `lat` [rows][n_latent], choices `ids` [rows][k] into `out`
    /// [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    void experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);

private:
    void issue(int l);
    bool alloc_all(std::string& err);
    void free_all();
    bool alloc_peer(int peer_dev, std::string& err);
    void free_peer();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    Session& s_;
    std::unique_ptr<Work> w_;
    std::unique_ptr<prefill::mmq::Context> mmq_;
    std::set<std::pair<int, int64_t>> loaded_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    std::vector<void*> bufs_;
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    int32_t *iota_ = nullptr, *bounds1_ = nullptr;   // 0.. rows_ * k; {0, rows}
    void* xq_ = nullptr;                             // q8_1 or MXFP8 planes of a product's input
    uint16_t* xb_ = nullptr;
    uint16_t* wb_ = nullptr;                         // a BF16 product's input rows
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    void* sort_scr_ = nullptr;
    int32_t *bounds_ = nullptr, *tok_ = nullptr, *dst_ = nullptr, *exp_ = nullptr, *blk_ = nullptr;
    void *xq_lat_ = nullptr, *xq_h_ = nullptr;
    float* h_ = nullptr;                             // [rows_ * k][n_ff_exp]
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    int stage_bufs_ = 2;
    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // Stage 2: GPU 1 (peer) parallel prefill (BASALT_CUDA_CC < 100)
    int main_dev_ = 0;
    int peer_dev_ = -1;
    bool peer_on_ = false;
    int64_t peer_cap_ = 0;
    std::unique_ptr<prefill::mmq::Context> peer_mmq_;
    std::set<std::pair<int, int64_t>> peer_loaded_;
    cudaStream_t peer_stream_ = nullptr;
    cudaEvent_t ev_peer_in_ = nullptr, ev_peer_cnt_ = nullptr, ev_peer_done_ = nullptr, ev_peer_scatter_ = nullptr;
    int32_t* peer_n_h_ = nullptr;                    // pinned [n_expert + 2]
    uint8_t* is_peer_dev_ = nullptr;                 // GPU 0 [n_moe][n_expert]
    int32_t *ids_main_ = nullptr, *ids_peer_tmp_ = nullptr;   // GPU 0 [P]
    std::vector<void*> peer_bufs_;                   // freed on peer_dev_
    float *peer_lat_ = nullptr, *peer_h_ = nullptr, *peer_out_ = nullptr;
    int32_t *peer_ids_ = nullptr, *peer_bounds_ = nullptr, *peer_sub_bounds_ = nullptr;
    int32_t *peer_tok_ = nullptr, *peer_dst_ = nullptr, *peer_exp_ = nullptr, *peer_iota_ = nullptr;
    void *peer_sort_scr_ = nullptr, *peer_xq_lat_ = nullptr, *peer_xq_h_ = nullptr;
    const void **peer_up_ptrs_ = nullptr, **peer_dn_ptrs_ = nullptr;
};

}  // namespace basalt::models::mistral5

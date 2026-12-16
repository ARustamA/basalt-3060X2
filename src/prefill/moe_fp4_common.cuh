// src/prefill/moe_fp4_common.cuh - what every part of moe_fp4.cu shares: the tile constants, the error check, the
// shared-memory address, ldmatrix, the block-scaled MMA wrapper, cp.async and the tile swizzle.
#pragma once

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::prefill::fp4 {
namespace {

constexpr int kRowsPerBlock = 128;
constexpr int kKTile = 128;                         // values per pipeline stage
#if BASALT_CUDA_CC >= 90
constexpr int kStages = 4;
#else
constexpr int kStages = 2;
#endif
constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16; // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;     // 4608
constexpr int kBRowBytes = kKTile / 64 * 36;            // 72
constexpr int kBRowStride = 80;                         // 16B-aligned row stride in smem (allows 8B alignment shift, conflict-free)
constexpr int kBStage = kRowsPerBlock * kBRowStride;    // 10240
constexpr int kBlockTiles = 2;                          // 64-token tiles per GEMM block
// TWO: a stage holds both activation terms of its 128 columns and the weights once, three stages (99 KB a block at most)
template <int TM> __host__ __device__ constexpr int stages() { return TM == 1 ? kStages : 3; }
template <int TM> __host__ __device__ constexpr int smem_bytes() { return stages<TM>() * (TM * kBlockTiles * kAStage + kBStage); }
constexpr int kThreads = 256;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4: %s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
// Fast bitwise-exact UE4M3 (7-bit unsigned, bit 7 ignored) -> FP16x2 without sm_89 FP8 convert emulation.
__device__ __forceinline__ unsigned ue4m3_to_f16x2(unsigned byte) {
    const unsigned u = byte & 0x7Fu;
    unsigned h = u >= 8u ? ((u + 64u) << 7) : ((__byte_perm(0x1e1c1800u, 0x23222120u, u) & 0xFFu) << 8);
    if (u == 0x7Fu) h = 0x7E00u;
    return h | (h << 16);
}
__device__ __forceinline__ unsigned hmul2_bits(unsigned a, unsigned b) {
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hb = *reinterpret_cast<const __half2*>(&b);
    __half2 hc = __hmul2(ha, hb);
    return *reinterpret_cast<const unsigned*>(&hc);
}
// Decode 8 packed E2M1 nibbles -> 4 scaled FP16x2 registers via PRMT register LUT (zero local/constant LUT loads).
__device__ __forceinline__ void e2m1x8_to_f16x2_scaled(unsigned w, unsigned sc_h2, unsigned (&d)[4]) {
    constexpr unsigned kLutLo = 0x3e3c3800u;   // FP16 high bytes for mags 0..3: 0x00, 0x38, 0x3c, 0x3e
    constexpr unsigned kLutHi = 0x46444240u;   // FP16 high bytes for mags 4..7: 0x40, 0x42, 0x44, 0x46
    const unsigned wh = w >> 16;
    const unsigned m_lo = __byte_perm(kLutLo, kLutHi, w & 0x7777u);
    const unsigned m_hi = __byte_perm(kLutLo, kLutHi, wh & 0x7777u);
    d[0] = hmul2_bits(__byte_perm(0u, m_lo, 0x5040u) | ((w & 0x0008u) << 12) | ((w & 0x0080u) << 24), sc_h2);
    d[1] = hmul2_bits(__byte_perm(0u, m_lo, 0x7060u) | ((w & 0x0800u) << 4)  | ((w & 0x8000u) << 16), sc_h2);
    d[2] = hmul2_bits(__byte_perm(0u, m_hi, 0x5040u) | ((wh & 0x0008u) << 12) | ((wh & 0x0080u) << 24), sc_h2);
    d[3] = hmul2_bits(__byte_perm(0u, m_hi, 0x7060u) | ((wh & 0x0800u) << 4)  | ((wh & 0x8000u) << 16), sc_h2);
}
__device__ __forceinline__ void mma_f16_f32(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
#else
    const int lane = threadIdx.x & 31, group = lane >> 2, tig = lane & 3;
    const unsigned sfa0_w = __shfl_sync(0xffffffffu, sfa, (group << 2) | 0);
    const unsigned sfa1_w = __shfl_sync(0xffffffffu, sfa, (group << 2) | 1);
    const int sh0 = 8 * (tig >> 1);
    const int sh1 = 8 * (2 + (tig >> 1));
    unsigned a0d[4], a1d[4], b0d[4];
    e2m1x8_to_f16x2_scaled(a[0], ue4m3_to_f16x2((sfa0_w >> sh0) & 0xFFu), a0d);
    e2m1x8_to_f16x2_scaled(a[1], ue4m3_to_f16x2((sfa1_w >> sh0) & 0xFFu), a1d);
    e2m1x8_to_f16x2_scaled(b0,   ue4m3_to_f16x2((sfb    >> sh0) & 0xFFu), b0d);
    mma_f16_f32(c, a0d[0], a1d[0], a0d[1], a1d[1], b0d[0], b0d[1]);
    mma_f16_f32(c, a0d[2], a1d[2], a0d[3], a1d[3], b0d[2], b0d[3]);
    unsigned a2d[4], a3d[4], b1d[4];
    e2m1x8_to_f16x2_scaled(a[2], ue4m3_to_f16x2((sfa0_w >> sh1) & 0xFFu), a2d);
    e2m1x8_to_f16x2_scaled(a[3], ue4m3_to_f16x2((sfa1_w >> sh1) & 0xFFu), a3d);
    e2m1x8_to_f16x2_scaled(b1,   ue4m3_to_f16x2((sfb    >> sh1) & 0xFFu), b1d);
    mma_f16_f32(c, a2d[0], a3d[0], a2d[1], a3d[1], b1d[0], b1d[1]);
    mma_f16_f32(c, a2d[2], a3d[2], a2d[3], a3d[3], b1d[2], b1d[3]);
#endif
}

// 4 x NR outer-product step over K=64: on sm_100+ calls native mma_fp4 directly; on sm_80..sm_89 hoists
// E2M1/UE4M3 dequantization and scale shuffles out of the 4 x NR loop (4x..6x fewer decodes, zero spills).
template <int NR>
__device__ __forceinline__ void mma_fp4_tile(float (&acc)[4][NR][4], const unsigned (&af)[4][4],
                                             const unsigned (&b0)[NR], const unsigned (&b1)[NR],
                                             const unsigned (&asc)[4], const unsigned (&sb)[NR]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int r = 0; r < NR; ++r) mma_fp4(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
#else
    const int lane = threadIdx.x & 31, group = lane >> 2, tig = lane & 3;
    const int sh0 = 8 * (tig >> 1);
    const int sh1 = 8 * (2 + (tig >> 1));
    unsigned sfa0[4], sfa1[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        sfa0[mt] = __shfl_sync(0xffffffffu, asc[mt], (group << 2) | 0);
        sfa1[mt] = __shfl_sync(0xffffffffu, asc[mt], (group << 2) | 1);
    }
    // Process B in chunks of up to 4 rows so NR=8 (gemm_kernel_256) minimizes register pressure.
    constexpr int kChunk = NR > 4 ? 4 : NR;
    // Half 0 (k = 0..31): decode each B row once per chunk, reuse across all 4 A m-tiles.
    {
#pragma unroll
        for (int r0 = 0; r0 < NR; r0 += kChunk) {
            unsigned bd[kChunk][4];
#pragma unroll
            for (int r = 0; r < kChunk; ++r)
                e2m1x8_to_f16x2_scaled(b0[r0 + r], ue4m3_to_f16x2((sb[r0 + r] >> sh0) & 0xFFu), bd[r]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                unsigned a0d[4], a1d[4];
                e2m1x8_to_f16x2_scaled(af[mt][0], ue4m3_to_f16x2((sfa0[mt] >> sh0) & 0xFFu), a0d);
                e2m1x8_to_f16x2_scaled(af[mt][1], ue4m3_to_f16x2((sfa1[mt] >> sh0) & 0xFFu), a1d);
#pragma unroll
                for (int r = 0; r < kChunk; ++r) {
                    mma_f16_f32(acc[mt][r0 + r], a0d[0], a1d[0], a0d[1], a1d[1], bd[r][0], bd[r][1]);
                    mma_f16_f32(acc[mt][r0 + r], a0d[2], a1d[2], a0d[3], a1d[3], bd[r][2], bd[r][3]);
                }
            }
        }
    }
    // Half 1 (k = 32..63): same, keeping register live ranges disjoint from Half 0.
    {
#pragma unroll
        for (int r0 = 0; r0 < NR; r0 += kChunk) {
            unsigned bd[kChunk][4];
#pragma unroll
            for (int r = 0; r < kChunk; ++r)
                e2m1x8_to_f16x2_scaled(b1[r0 + r], ue4m3_to_f16x2((sb[r0 + r] >> sh1) & 0xFFu), bd[r]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                unsigned a2d[4], a3d[4];
                e2m1x8_to_f16x2_scaled(af[mt][2], ue4m3_to_f16x2((sfa0[mt] >> sh1) & 0xFFu), a2d);
                e2m1x8_to_f16x2_scaled(af[mt][3], ue4m3_to_f16x2((sfa1[mt] >> sh1) & 0xFFu), a3d);
#pragma unroll
                for (int r = 0; r < kChunk; ++r) {
                    mma_f16_f32(acc[mt][r0 + r], a2d[0], a3d[0], a2d[1], a3d[1], bd[r][0], bd[r][1]);
                    mma_f16_f32(acc[mt][r0 + r], a2d[2], a3d[2], a2d[3], a3d[3], bd[r][2], bd[r][3]);
                }
            }
        }
    }
#endif
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// the byte of a 64-byte tile row holding logical byte lb of row rr: the four 16-byte chunks rotate with the row so
// that eight rows of an ldmatrix read different banks
__device__ __forceinline__ int swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

}  // namespace
}  // namespace basalt::prefill::fp4

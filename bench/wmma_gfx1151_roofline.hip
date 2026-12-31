// Standalone gfx1151 (Strix Halo, RDNA 3.5, wave32) WMMA Roofline Microbenchmark
// Measures raw sustained TFLOPS/TOPS across Glimmer 1.5's exact FFN shapes:
//   M in {256, 512, 1024, 2048}
//   (N, K) in {(19968, 6656), (6656, 19968)}
// for:
//   1) __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32
//   2) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32
//   3) Double-packed __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32
//      (128-bit uint4 load = K=32 nibbles = 4 full VGPRs per fragment,
//       two back-to-back iu4 WMMA ops into the same int32x8 accumulator;
//       lanes 0..15 and 16..31 hold identical srcA/srcB copies; no zero-padding).
//
// Compile on gfx1151:
//   hipcc -O3 --offload-arch=gfx1151 -std=c++17 wmma_gfx1151_roofline.hip -o wmma_gfx1151_roofline
// Audit VGPRs & scratch spills:
//   hipcc -O3 --offload-arch=gfx1151 --genco -std=c++17 wmma_gfx1151_roofline.hip -o wmma_gfx1151_roofline.hsaco
//   llvm-readelf --notes wmma_gfx1151_roofline.hsaco

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#define HIP_CHECK(call) do {                                            \
    hipError_t err = (call);                                            \
    if (err != hipSuccess) {                                            \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,    \
                hipGetErrorString(err));                                \
        exit(1);                                                        \
    }                                                                   \
} while (0)

using bf16x16_t = short    __attribute__((ext_vector_type(16)));
using floatx8_t = float    __attribute__((ext_vector_type(8)));
using int32x2_t = int      __attribute__((ext_vector_type(2)));
using int32x4_t = int      __attribute__((ext_vector_type(4)));
using int32x8_t = int      __attribute__((ext_vector_type(8)));

// Block tile: BM=128, BN=64, 4 waves (2x2 wave grid)
// Each wave computes 4x2 = 8 WMMA 16x16 tiles (64x32 output) -> 64 VGPRs for acc.
static constexpr int BM = 128;
static constexpr int BN = 64;
static constexpr int THREADS = 128; // 4 wave32s

// ============================================================================
// PART 1: Pure Register-Resident WMMA Compute Roofline Kernels
// Measures sustained hardware WMMA throughput at the exact (M, N, K) grid &
// K-loop counts without global memory bandwidth bottleneck.
// ============================================================================

__global__ __launch_bounds__(THREADS, 2)
void wmma_bf16_compute_kernel(float * __restrict__ C, int M, int N, int K,
                              const uint32_t * __restrict__ seed_buf) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1; // 0..1 (64 rows each)
    const int wn = wave & 1;  // 0..1 (32 cols each)

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    // Initialize fragments from device memory so compiler cannot constant-fold
    uint32_t s = seed_buf[lane & 15];
    bf16x16_t a[4];
    bf16x16_t b[2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t v = s ^ (i * 0x00010001u);
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            a[i][e] = (short)((v >> ((e & 1) * 16)) & 0x3f80);
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t v = s ^ (j * 0x00020002u);
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            b[j][e] = (short)((v >> ((e & 1) * 16)) & 0x3f80);
        }
    }

    floatx8_t acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Each iteration does K += 16 across 4x2 = 8 WMMA ops
    const int k_iters = K / 16;
    for (int k = 0; k < k_iters; ++k) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
            }
        }
        // Prevent LICM/folding across k without adding ALU pressure
        asm volatile("" : "+v"(a[0]), "+v"(b[0]));
    }

    // Write back one reduced value per lane (minimal epilogue, prevents DCE)
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            sum += acc[i][j][0] + acc[i][j][7];

    int out_idx = (bm + wm * 64 + (lane >> 4)) * N + (bn + wn * 32 + (lane & 15));
    if (out_idx < M * N) {
        C[out_idx] = sum;
    }
}

__global__ __launch_bounds__(THREADS, 2)
void wmma_iu8_compute_kernel(int32_t * __restrict__ C, int M, int N, int K,
                             const uint32_t * __restrict__ seed_buf) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    int32_t s = (int32_t)seed_buf[lane & 15];
    int32x4_t a[4];
    int32x4_t b[2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = {s + i, s ^ 0x01020304, s + 2 * i, s ^ 0x05060708};
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        b[j] = {s - j, s ^ 0x02030405, s - 2 * j, s ^ 0x06070809};
    }

    int32x8_t acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int k_iters = K / 16;
    for (int k = 0; k < k_iters; ++k) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[i], true, b[j], acc[i][j], false);
            }
        }
        asm volatile("" : "+v"(a[0]), "+v"(b[0]));
    }

    int32_t sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            sum += acc[i][j][0] + acc[i][j][7];

    int out_idx = (bm + wm * 64 + (lane >> 4)) * N + (bn + wn * 32 + (lane & 15));
    if (out_idx < M * N) {
        C[out_idx] = sum;
    }
}

__global__ __launch_bounds__(THREADS, 2)
void wmma_iu4_double_compute_kernel(int32_t * __restrict__ C, int M, int N, int K,
                                    const uint4 * __restrict__ seed_buf) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    // Double-packed K=32 signed 4-bit nibbles = 16 bytes = 4 full VGPRs (uint4)
    // Lanes 0..15 and 16..31 load identical copies via (lane & 15).
    uint4 s = seed_buf[lane & 15];
    uint4 a_pack[4];
    uint4 b_pack[2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a_pack[i] = make_uint4(s.x ^ (i * 0x11111111u), s.y, s.z ^ (i * 0x11111111u), s.w);
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        b_pack[j] = make_uint4(s.x ^ (j * 0x22222222u), s.y, s.z ^ (j * 0x22222222u), s.w);
    }

    int32x8_t acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Each iteration processes K=32 nibbles via two back-to-back iu4 WMMA ops
    const int k_iters = K / 32;
    for (int k = 0; k < k_iters; ++k) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int32x2_t a0 = {(int)a_pack[i].x, (int)a_pack[i].y};
            int32x2_t a1 = {(int)a_pack[i].z, (int)a_pack[i].w};
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int32x2_t b0 = {(int)b_pack[j].x, (int)b_pack[j].y};
                int32x2_t b1 = {(int)b_pack[j].z, (int)b_pack[j].w};
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b0, acc[i][j], false);
                acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b1, acc[i][j], false);
            }
        }
        asm volatile("" : "+v"(a_pack[0].x), "+v"(b_pack[0].x));
    }

    int32_t sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            sum += acc[i][j][0] + acc[i][j][7];

    int out_idx = (bm + wm * 64 + (lane >> 4)) * N + (bn + wn * 32 + (lane & 15));
    if (out_idx < M * N) {
        C[out_idx] = sum;
    }
}

// ============================================================================
// PART 2: Real Global -> LDS -> WMMA Tiled GEMM Kernels
// Measures end-to-end sustained GEMM TFLOPS/TOPS including LPDDR5X/GTT loads
// and LDS staging, plus used for numerical correctness verification.
// Layouts:
//   A: [M, K] row-major
//   B: [N, K] row-major (transposed weights, C[m, n] = sum_k A[m, k] * B[n, k])
//   C: [M, N] row-major
// ============================================================================

// --- BF16 Tiled GEMM (BK = 32 -> A_lds=8KiB, B_lds=4KiB, padded -> 13.5KiB) ---
__global__ __launch_bounds__(THREADS, 2)
void wmma_bf16_gemm_kernel(const uint16_t * __restrict__ A,
                           const uint16_t * __restrict__ B,
                           float * __restrict__ C,
                           int M, int N, int K) {
    constexpr int BK = 32;
    constexpr int PAD = 8; // 16 bytes padding -> avoids bank conflicts
    __shared__ uint16_t As[BM][BK + PAD];
    __shared__ uint16_t Bs[BN][BK + PAD];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1; // 0..1
    const int wn = wave & 1;  // 0..1
    const int l16 = lane & 15;
    const int half = lane >> 4;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    floatx8_t acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A: 128 rows x 32 bf16 = 128 x 4 uint4 = 512 uint4 -> 4 uint4/thread
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * THREADS;
            int r = idx >> 2;          // 0..127
            int c = (idx & 3) * 8;     // 0, 8, 16, 24 (each uint4 = 8 bf16)
            *reinterpret_cast<uint4 *>(&As[r][c]) =
                *reinterpret_cast<const uint4 *>(&A[(bm + r) * K + (k0 + c)]);
        }
        // Load B: 64 rows x 32 bf16 = 256 uint4 -> 2 uint4/thread
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * THREADS;
            int r = idx >> 2;          // 0..63
            int c = (idx & 3) * 8;
            *reinterpret_cast<uint4 *>(&Bs[r][c]) =
                *reinterpret_cast<const uint4 *>(&B[(bn + r) * K + (k0 + c)]);
        }
        __syncthreads();

        // 2 K-steps of 16
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            bf16x16_t a_frag[4];
            bf16x16_t b_frag[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = wm * 64 + i * 16 + l16;
                // 16 bf16 = 32 bytes = 2 x uint4
                uint4 v0 = *reinterpret_cast<const uint4 *>(&As[r][kk]);
                uint4 v1 = *reinterpret_cast<const uint4 *>(&As[r][kk + 8]);
                uint4 tmp[2] = {v0, v1};
                a_frag[i] = *reinterpret_cast<const bf16x16_t *>(tmp);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int r = wn * 32 + j * 16 + l16;
                uint4 v0 = *reinterpret_cast<const uint4 *>(&Bs[r][kk]);
                uint4 v1 = *reinterpret_cast<const uint4 *>(&Bs[r][kk + 8]);
                uint4 tmp[2] = {v0, v1};
                b_frag[j] = *reinterpret_cast<const bf16x16_t *>(tmp);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[i], b_frag[j], acc[i][j]);
        }
        __syncthreads();
    }

    // Store C: for WMMA(A, B, C), lane l holds column (l & 15), rows (e*2 + (l >> 4))
    // Note: in AMD WMMA(srcA, srcB, srcC), srcA is row-indexed by result row, srcB by result col:
    // Actually let's match AMD ISA: D[row, col] where col = l16, row = e*2 + half when
    // A holds rows (l16 = row) and B holds cols (l16 = col) -> wait: in ISA,
    // D = A * B^T where lane's D[e] is at (row = e*2 + half, col = l16) when
    // srcA = B (col) and srcB = A (row), OR (row = l16, col = e*2 + half) when srcA = A, srcB = B!
    // Passing (b_frag, a_frag) gives row = e*2 + half, col = l16 (coalesced along col!).
    // With (a_frag, b_frag), row = l16, col = e*2 + half (or transposed).
    // Let's write using the exact ISA mapping: with wmma(A, B, acc),
    // D_row = e*2 + half (indexed by srcB's l16? No: in RDNA3, D[m, n] has m = e*2 + half from srcA, n = l16 from srcB).
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int col = bn + wn * 32 + j * 16 + l16;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int row = bm + wm * 64 + i * 16 + e * 2 + half;
                C[row * N + col] = acc[i][j][e];
            }
        }
    }
}

// --- IU8 Tiled GEMM (BK = 64 -> A_lds=8KiB, B_lds=4KiB, padded -> 15KiB) ---
__global__ __launch_bounds__(THREADS, 2)
void wmma_iu8_gemm_kernel(const int8_t * __restrict__ A,
                          const int8_t * __restrict__ B,
                          int32_t * __restrict__ C,
                          int M, int N, int K) {
    constexpr int BK = 64;
    constexpr int PAD = 16; // 16 bytes padding
    __shared__ int8_t As[BM][BK + PAD];
    __shared__ int8_t Bs[BN][BK + PAD];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int l16 = lane & 15;
    const int half = lane >> 4;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    int32x8_t acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A: 128 x 64 bytes = 512 uint4 -> 4 uint4/thread
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * THREADS;
            int r = idx >> 2;
            int c = (idx & 3) * 16;
            *reinterpret_cast<uint4 *>(&As[r][c]) =
                *reinterpret_cast<const uint4 *>(&A[(bm + r) * K + (k0 + c)]);
        }
        // Load B: 64 x 64 bytes = 256 uint4 -> 2 uint4/thread
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * THREADS;
            int r = idx >> 2;
            int c = (idx & 3) * 16;
            *reinterpret_cast<uint4 *>(&Bs[r][c]) =
                *reinterpret_cast<const uint4 *>(&B[(bn + r) * K + (k0 + c)]);
        }
        __syncthreads();

        // 4 K-steps of 16
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            int32x4_t a_frag[4];
            int32x4_t b_frag[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = wm * 64 + i * 16 + l16;
                uint4 v = *reinterpret_cast<const uint4 *>(&As[r][kk]);
                a_frag[i] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int r = wn * 32 + j * 16 + l16;
                uint4 v = *reinterpret_cast<const uint4 *>(&Bs[r][kk]);
                b_frag[j] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag[i], true, b_frag[j], acc[i][j], false);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int col = bn + wn * 32 + j * 16 + l16;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int row = bm + wm * 64 + i * 16 + e * 2 + half;
                C[row * N + col] = acc[i][j][e];
            }
        }
    }
}

// --- Double-Packed IU4 Tiled GEMM (BK = 128 nibbles = 64 bytes -> 15KiB LDS) ---
// Each uint4 LDS load fetches K=32 signed 4-bit nibbles (4 full VGPRs).
// Lanes 0..15 and 16..31 load identical copies (via l16 = lane & 15).
// Two back-to-back iu4 WMMA ops execute per fragment load into the same int32x8 acc.
__global__ __launch_bounds__(THREADS, 2)
void wmma_iu4_double_gemm_kernel(const uint8_t * __restrict__ A,
                                 const uint8_t * __restrict__ B,
                                 int32_t * __restrict__ C,
                                 int M, int N, int K) {
    constexpr int BK_BYTES = 64; // 128 nibbles (K=128)
    constexpr int PAD = 16;      // 16 bytes padding -> 80 bytes/row
    __shared__ uint8_t As[BM][BK_BYTES + PAD];
    __shared__ uint8_t Bs[BN][BK_BYTES + PAD];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int l16 = lane & 15;
    const int half = lane >> 4;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int K_bytes = K >> 1;

    int32x8_t acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int kb = 0; kb < K_bytes; kb += BK_BYTES) {
        // Load A: 128 x 64 bytes = 512 uint4 -> 4 uint4/thread
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * THREADS;
            int r = idx >> 2;
            int c = (idx & 3) * 16;
            *reinterpret_cast<uint4 *>(&As[r][c]) =
                *reinterpret_cast<const uint4 *>(&A[(bm + r) * K_bytes + (kb + c)]);
        }
        // Load B: 64 x 64 bytes = 256 uint4 -> 2 uint4/thread
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * THREADS;
            int r = idx >> 2;
            int c = (idx & 3) * 16;
            *reinterpret_cast<uint4 *>(&Bs[r][c]) =
                *reinterpret_cast<const uint4 *>(&B[(bn + r) * K_bytes + (kb + c)]);
        }
        __syncthreads();

        // 4 K-steps of 16 bytes (= 32 nibbles each = double-packed)
        #pragma unroll
        for (int kk = 0; kk < BK_BYTES; kk += 16) {
            uint4 a_pack[4];
            uint4 b_pack[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = wm * 64 + i * 16 + l16;
                a_pack[i] = *reinterpret_cast<const uint4 *>(&As[r][kk]);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int r = wn * 32 + j * 16 + l16;
                b_pack[j] = *reinterpret_cast<const uint4 *>(&Bs[r][kk]);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32x2_t a0 = {(int)a_pack[i].x, (int)a_pack[i].y};
                int32x2_t a1 = {(int)a_pack[i].z, (int)a_pack[i].w};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int32x2_t b0 = {(int)b_pack[j].x, (int)b_pack[j].y};
                    int32x2_t b1 = {(int)b_pack[j].z, (int)b_pack[j].w};
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b0, acc[i][j], false);
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b1, acc[i][j], false);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int col = bn + wn * 32 + j * 16 + l16;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int row = bm + wm * 64 + i * 16 + e * 2 + half;
                C[row * N + col] = acc[i][j][e];
            }
        }
    }
}

// ============================================================================
// Correctness Self-Check
// ============================================================================
static inline uint16_t float_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_float(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static bool verify_kernels() {
    const int M = 128, N = 64, K = 256;
    bool ok = true;

    // 1) BF16 check
    {
        std::vector<uint16_t> hA(M * K), hB(N * K);
        std::vector<float> hC(M * N, 0.f);
        for (int i = 0; i < M * K; ++i) hA[i] = float_to_bf16((float)((i % 7) - 3) * 0.25f);
        for (int i = 0; i < N * K; ++i) hB[i] = float_to_bf16((float)(((i * 3) % 5) - 2) * 0.5f);

        uint16_t *dA, *dB; float *dC;
        HIP_CHECK(hipMalloc(&dA, hA.size() * 2));
        HIP_CHECK(hipMalloc(&dB, hB.size() * 2));
        HIP_CHECK(hipMalloc(&dC, hC.size() * 4));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * 2, hipMemcpyHostToDevice));

        dim3 grid(N / BN, M / BM);
        hipLaunchKernelGGL(wmma_bf16_gemm_kernel, grid, dim3(THREADS), 0, 0, dA, dB, dC, M, N, K);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hC.data(), dC, hC.size() * 4, hipMemcpyDeviceToHost));

        double max_err = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.f;
                for (int k = 0; k < K; ++k)
                    ref += bf16_to_float(hA[m * K + k]) * bf16_to_float(hB[n * K + k]);
                double err = std::fabs((double)hC[m * N + n] - (double)ref);
                if (err > max_err) max_err = err;
            }
        }
        printf("[VERIFY] bf16  GEMM 128x64x256: max_err = %.6f %s\n", max_err, max_err < 1e-3 ? "PASS" : "FAIL");
        if (max_err >= 1e-3) ok = false;
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dC));
    }

    // 2) IU8 check
    {
        std::vector<int8_t> hA(M * K), hB(N * K);
        std::vector<int32_t> hC(M * N, 0);
        for (int i = 0; i < M * K; ++i) hA[i] = (int8_t)((i * 7 + 3) % 15 - 7);
        for (int i = 0; i < N * K; ++i) hB[i] = (int8_t)((i * 11 + 5) % 15 - 7);

        int8_t *dA, *dB; int32_t *dC;
        HIP_CHECK(hipMalloc(&dA, hA.size()));
        HIP_CHECK(hipMalloc(&dB, hB.size()));
        HIP_CHECK(hipMalloc(&dC, hC.size() * 4));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));

        dim3 grid(N / BN, M / BM);
        hipLaunchKernelGGL(wmma_iu8_gemm_kernel, grid, dim3(THREADS), 0, 0, dA, dB, dC, M, N, K);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hC.data(), dC, hC.size() * 4, hipMemcpyDeviceToHost));

        int64_t max_err = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                int32_t ref = 0;
                for (int k = 0; k < K; ++k)
                    ref += (int32_t)hA[m * K + k] * (int32_t)hB[n * K + k];
                int64_t err = std::llabs((int64_t)hC[m * N + n] - (int64_t)ref);
                if (err > max_err) max_err = err;
            }
        }
        printf("[VERIFY] iu8   GEMM 128x64x256: max_err = %lld %s\n", (long long)max_err, max_err == 0 ? "PASS" : "FAIL");
        if (max_err != 0) ok = false;
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dC));
    }

    // 3) Double-packed IU4 check
    {
        std::vector<int8_t> hA_raw(M * K), hB_raw(N * K);
        std::vector<uint8_t> hA_pack(M * (K / 2)), hB_pack(N * (K / 2));
        std::vector<int32_t> hC(M * N, 0);
        for (int i = 0; i < M * K; ++i) hA_raw[i] = (int8_t)((i * 5 + 1) % 15 - 7); // [-7, +7]
        for (int i = 0; i < N * K; ++i) hB_raw[i] = (int8_t)((i * 9 + 2) % 15 - 7); // [-7, +7]
        for (int i = 0; i < M * (K / 2); ++i) {
            uint8_t lo = (uint8_t)(hA_raw[2 * i] & 0x0F);
            uint8_t hi = (uint8_t)(hA_raw[2 * i + 1] & 0x0F);
            hA_pack[i] = (uint8_t)(lo | (hi << 4));
        }
        for (int i = 0; i < N * (K / 2); ++i) {
            uint8_t lo = (uint8_t)(hB_raw[2 * i] & 0x0F);
            uint8_t hi = (uint8_t)(hB_raw[2 * i + 1] & 0x0F);
            hB_pack[i] = (uint8_t)(lo | (hi << 4));
        }

        uint8_t *dA, *dB; int32_t *dC;
        HIP_CHECK(hipMalloc(&dA, hA_pack.size()));
        HIP_CHECK(hipMalloc(&dB, hB_pack.size()));
        HIP_CHECK(hipMalloc(&dC, hC.size() * 4));
        HIP_CHECK(hipMemcpy(dA, hA_pack.data(), hA_pack.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB_pack.data(), hB_pack.size(), hipMemcpyHostToDevice));

        dim3 grid(N / BN, M / BM);
        hipLaunchKernelGGL(wmma_iu4_double_gemm_kernel, grid, dim3(THREADS), 0, 0, dA, dB, dC, M, N, K);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hC.data(), dC, hC.size() * 4, hipMemcpyDeviceToHost));

        int64_t max_err = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                int32_t ref = 0;
                for (int k = 0; k < K; ++k)
                    ref += (int32_t)hA_raw[m * K + k] * (int32_t)hB_raw[n * K + k];
                int64_t err = std::llabs((int64_t)hC[m * N + n] - (int64_t)ref);
                if (err > max_err) max_err = err;
            }
        }
        printf("[VERIFY] iu4x2 GEMM 128x64x256: max_err = %lld %s\n", (long long)max_err, max_err == 0 ? "PASS" : "FAIL");
        if (max_err != 0) ok = false;
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dC));
    }

    return ok;
}

template <typename Fn>
static double time_kernel_ms(Fn launch, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) launch();
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(start));
        launch();
        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));
        HIP_CHECK(hipEventElapsedTime(&times[i], start, stop));
    }
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    std::sort(times.begin(), times.end());
    return (double)times[iters / 2]; // median ms
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("Device: %s | arch=%s | CUs=%d | clock=%d MHz | warpSize=%d | LDS=%zu B\n\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount,
           prop.clockRate / 1000, prop.warpSize, prop.sharedMemPerBlock);

    if (!verify_kernels()) {
        fprintf(stderr, "ERROR: Numerical verification failed!\n");
        return 1;
    }
    printf("\n");

    const int maxM = 2048, maxN = 19968, maxK = 19968;
    // Allocate buffers large enough for all shapes
    uint16_t *dA_bf16 = nullptr, *dB_bf16 = nullptr;
    int8_t   *dA_i8   = nullptr, *dB_i8   = nullptr;
    uint8_t  *dA_i4   = nullptr, *dB_i4   = nullptr;
    float    *dC_f32  = nullptr;
    int32_t  *dC_i32  = nullptr;
    uint32_t *dSeed   = nullptr;
    uint4    *dSeed4  = nullptr;

    HIP_CHECK(hipMalloc(&dA_bf16, (size_t)maxM * maxK * 2));
    HIP_CHECK(hipMalloc(&dB_bf16, (size_t)maxN * maxK * 2));
    HIP_CHECK(hipMalloc(&dA_i8,   (size_t)maxM * maxK));
    HIP_CHECK(hipMalloc(&dB_i8,   (size_t)maxN * maxK));
    HIP_CHECK(hipMalloc(&dA_i4,   (size_t)maxM * (maxK / 2)));
    HIP_CHECK(hipMalloc(&dB_i4,   (size_t)maxN * (maxK / 2)));
    HIP_CHECK(hipMalloc(&dC_f32,  (size_t)maxM * maxN * 4));
    HIP_CHECK(hipMalloc(&dC_i32,  (size_t)maxM * maxN * 4));
    HIP_CHECK(hipMalloc(&dSeed,   32 * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&dSeed4,  32 * sizeof(uint4)));

    HIP_CHECK(hipMemset(dA_bf16, 0x3c, (size_t)maxM * maxK * 2));
    HIP_CHECK(hipMemset(dB_bf16, 0x3c, (size_t)maxN * maxK * 2));
    HIP_CHECK(hipMemset(dA_i8,   0x01, (size_t)maxM * maxK));
    HIP_CHECK(hipMemset(dB_i8,   0x01, (size_t)maxN * maxK));
    HIP_CHECK(hipMemset(dA_i4,   0x11, (size_t)maxM * (maxK / 2)));
    HIP_CHECK(hipMemset(dB_i4,   0x11, (size_t)maxN * (maxK / 2)));
    HIP_CHECK(hipMemset(dSeed,   0x11, 32 * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(dSeed4,  0x11, 32 * sizeof(uint4)));

    const int Ms[] = {256, 512, 1024, 2048};
    const int NKs[2][2] = {{19968, 6656}, {6656, 19968}};

    printf("=== PART 1: Pure WMMA Compute Roofline (Register-Resident, Exact FFN Grid & K) ===\n");
    printf("%-5s %-6s %-6s | %9s %9s | %9s %9s | %9s %9s | %7s\n",
           "M", "N", "K",
           "bf16(ms)", "bf16(TF)",
           "iu8(ms)", "iu8(TOPS)",
           "iu4(ms)", "iu4(TOPS)",
           "iu4/iu8");
    printf("-------------------------------------------------------------------------------------------\n");

    for (int s = 0; s < 2; ++s) {
        int N = NKs[s][0], K = NKs[s][1];
        for (int M : Ms) {
            dim3 grid(N / BN, M / BM);
            double ops = 2.0 * (double)M * (double)N * (double)K;

            double t_bf16 = time_kernel_ms([&]() {
                hipLaunchKernelGGL(wmma_bf16_compute_kernel, grid, dim3(THREADS), 0, 0, dC_f32, M, N, K, dSeed);
            });
            double t_iu8 = time_kernel_ms([&]() {
                hipLaunchKernelGGL(wmma_iu8_compute_kernel, grid, dim3(THREADS), 0, 0, dC_i32, M, N, K, dSeed);
            });
            double t_iu4 = time_kernel_ms([&]() {
                hipLaunchKernelGGL(wmma_iu4_double_compute_kernel, grid, dim3(THREADS), 0, 0, dC_i32, M, N, K, dSeed4);
            });

            double tf_bf16 = ops / (t_bf16 * 1e9);
            double tf_iu8  = ops / (t_iu8  * 1e9);
            double tf_iu4  = ops / (t_iu4  * 1e9);
            printf("%-5d %-6d %-6d | %9.3f %9.2f | %9.3f %9.2f | %9.3f %9.2f | %6.2fx\n",
                   M, N, K, t_bf16, tf_bf16, t_iu8, tf_iu8, t_iu4, tf_iu4, tf_iu4 / tf_iu8);
        }
    }

    printf("\n=== PART 2: End-to-End Global->LDS->WMMA Tiled GEMM (Glimmer 1.5 FFN Shapes) ===\n");
    printf("%-5s %-6s %-6s | %9s %9s | %9s %9s | %9s %9s | %7s\n",
           "M", "N", "K",
           "bf16(ms)", "bf16(TF)",
           "iu8(ms)", "iu8(TOPS)",
           "iu4(ms)", "iu4(TOPS)",
           "iu4/iu8");
    printf("-------------------------------------------------------------------------------------------\n");

    for (int s = 0; s < 2; ++s) {
        int N = NKs[s][0], K = NKs[s][1];
        for (int M : Ms) {
            dim3 grid(N / BN, M / BM);
            double ops = 2.0 * (double)M * (double)N * (double)K;

            double t_bf16 = time_kernel_ms([&]() {
                hipLaunchKernelGGL(wmma_bf16_gemm_kernel, grid, dim3(THREADS), 0, 0, dA_bf16, dB_bf16, dC_f32, M, N, K);
            });
            double t_iu8 = time_kernel_ms([&]() {
                hipLaunchKernelGGL(wmma_iu8_gemm_kernel, grid, dim3(THREADS), 0, 0, dA_i8, dB_i8, dC_i32, M, N, K);
            });
            double t_iu4 = time_kernel_ms([&]() {
                hipLaunchKernelGGL(wmma_iu4_double_gemm_kernel, grid, dim3(THREADS), 0, 0, dA_i4, dB_i4, dC_i32, M, N, K);
            });

            double tf_bf16 = ops / (t_bf16 * 1e9);
            double tf_iu8  = ops / (t_iu8  * 1e9);
            double tf_iu4  = ops / (t_iu4  * 1e9);
            printf("%-5d %-6d %-6d | %9.3f %9.2f | %9.3f %9.2f | %9.3f %9.2f | %6.2fx\n",
                   M, N, K, t_bf16, tf_bf16, t_iu8, tf_iu8, t_iu4, tf_iu4, tf_iu4 / tf_iu8);
        }
    }

    HIP_CHECK(hipFree(dA_bf16)); HIP_CHECK(hipFree(dB_bf16));
    HIP_CHECK(hipFree(dA_i8));   HIP_CHECK(hipFree(dB_i8));
    HIP_CHECK(hipFree(dA_i4));   HIP_CHECK(hipFree(dB_i4));
    HIP_CHECK(hipFree(dC_f32));  HIP_CHECK(hipFree(dC_i32));
    HIP_CHECK(hipFree(dSeed));   HIP_CHECK(hipFree(dSeed4));
    return 0;
}

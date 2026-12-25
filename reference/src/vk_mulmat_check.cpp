// SPDX-License-Identifier: MIT
// Single-product Vulkan correctness harness (q4_K x f32 and bf16 x f32, rows 1..17).
//
// Copyright (c) 2026 cazlo. MIT License.
//
// Adapted parts (MIT):
//   - get_scale_min_k4: ggml-org/llama.cpp commit b4db4ebf88c515e9d525c4065748741e0912e829
//     path ggml/src/ggml-quants.c:889-896 (MIT License, Copyright (c) 2023-2026 The ggml authors).
//   - Scalar quantizer follows ggml-org/llama.cpp commit b4db4ebf88c515e9d525c4065748741e0912e829
//     path ggml/src/ggml-vulkan/vulkan-shaders/quantize_q8_1.comp:58-117 (MIT License).
//
// Checks implemented:
//   - Guarded output buffers (8 KiB NaN-pattern guards before/after result; detects unwritten outputs
//     And out-of-bounds writes) + W/B input readback verification.
//   - Within-run column comparison of N=9..17 against narrow N<=8 runs on identical columns.
//   - Offset views at 4-byte and 12-byte B offsets + result offset + bf16 offset views.
//   - Tie-free synthetic activations (avoiding .5 rounding boundaries) + separate tie_boundary case.
//   - Shared-activation two-op graph test exercising Q8_1 prealloc_y reuse and invalidation.
//   - Provenance metadata (library SHA-256, GGUF fingerprints, GGML_VK_* env, device, run_id).
//   - Test-only --fault modes: corrupt, scale10, drop_row_dmin (alias drop_tj), unwritten_col, oob_write.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "provenance.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

static constexpr int QK_K = 256;
static constexpr int K_SCALE_SIZE = 12;
static constexpr size_t GUARD_FLOATS = 2048; // 8 KiB guard on each side (>= 4 KiB)
static constexpr uint32_t GUARD_NAN_BITS = 0x7FC0BEEFu;

struct block_q4_K_local {
    ggml_fp16_t d;
    ggml_fp16_t dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K_local) == 144, "unexpected block_q4_K size");

// Adapted from ggml/src/ggml-quants.c:889-896 (b4db4ebf88c515e9d525c4065748741e0912e829, MIT).
inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * sc, uint8_t * m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >>  4) | ((q[j]     >> 6) << 4);
    }
}

inline void set_scale_min_k4(uint8_t scales[K_SCALE_SIZE], const uint8_t sc[8], const uint8_t m[8]) {
    std::memset(scales, 0, K_SCALE_SIZE);
    for (int j = 0; j < 4; ++j) {
        scales[j]     = sc[j] & 63;
        scales[j + 4] = m[j]  & 63;
    }
    for (int j = 4; j < 8; ++j) {
        scales[j + 4]  = (sc[j] & 0xF) | ((m[j] & 0xF) << 4);
        scales[j - 4] |= ((sc[j] >> 4) & 0x3) << 6;
        scales[j]     |= ((m[j]  >> 4) & 0x3) << 6;
    }
}

inline uint64_t fnv1a_64(const void * data, size_t nbytes) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint32_t float_ulp_dist(float a, float b) {
    if (a == 0.0f && b == 0.0f) return 0u;
    if (std::isnan(a) || std::isnan(b) || std::isinf(a) || std::isinf(b)) return UINT32_MAX;
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    auto to_ordered = [](uint32_t u) -> uint32_t {
        return (u & 0x80000000u) ? (0x80000000u - u) : (u | 0x80000000u);
    };
    uint32_t oa = to_ordered(ua);
    uint32_t ob = to_ordered(ub);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        auto sm = [](uint64_t & x) {
            uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (int i = 0; i < 4; ++i) s[i] = sm(seed);
    }
    uint64_t next_u64() {
        auto rotl = [](uint64_t x, int k) { return (x << k) | (x >> (64 - k)); };
        uint64_t res = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    float uniform(float lo, float hi) {
        double u = (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return (float)(lo + (hi - lo) * u);
    }
    uint32_t uniform_u32(uint32_t bound) {
        return (uint32_t)(next_u64() % bound);
    }
};

struct Q8Subblock {
    int8_t u[32];
    float a;
    float t;
};

void quantize_row_vk_q8_1_scalar(const float * x, int64_t K, std::vector<Q8Subblock> & out) {
    const int64_t nsub = K / 32;
    out.resize((size_t)nsub);
    for (int64_t sb = 0; sb < nsub; ++sb) {
        const float * xp = x + sb * 32;
        float amax = 0.0f;
        for (int l = 0; l < 32; ++l) {
            float ax = std::fabs(xp[l]);
            if (ax > amax) amax = ax;
        }
        const float d = amax / 127.0f;
        const float d_inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int32_t isum = 0;
        for (int l = 0; l < 32; ++l) {
            float r = std::nearbyintf(xp[l] * d_inv);
            int32_t qi = (int32_t)r;
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            out[(size_t)sb].u[l] = (int8_t)qi;
            isum += qi;
        }
        const float fsum = (float)isum;
        out[(size_t)sb].a = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
        out[(size_t)sb].t = ggml_fp16_to_fp32(ggml_fp32_to_fp16(fsum * d));
    }
}

void compute_q4k_references(
    const block_q4_K_local * W,
    const float * B,
    int64_t M, int64_t K, int64_t N_max,
    std::vector<double> & ref_f64,
    std::vector<double> & ref_q8_f64)
{
    const int64_t nb_k = K / QK_K;
    ref_f64.assign((size_t)(M * N_max), 0.0);
    ref_q8_f64.assign((size_t)(M * N_max), 0.0);

    std::vector<std::vector<Q8Subblock>> B_q8((size_t)N_max);
    for (int64_t n = 0; n < N_max; ++n) {
        quantize_row_vk_q8_1_scalar(B + n * K, K, B_q8[(size_t)n]);
    }

    unsigned n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 4;
    if (n_threads > 16) n_threads = 16;
    if ((int64_t)n_threads > M) n_threads = (unsigned)std::max<int64_t>(1, M);

    auto worker = [&](unsigned tid) {
        int64_t m0 = (M * tid) / n_threads;
        int64_t m1 = (M * (tid + 1)) / n_threads;
        std::vector<double> acc_f64((size_t)N_max);
        std::vector<double> acc_q8((size_t)N_max);

        for (int64_t m = m0; m < m1; ++m) {
            std::fill(acc_f64.begin(), acc_f64.end(), 0.0);
            std::fill(acc_q8.begin(), acc_q8.end(), 0.0);
            const block_q4_K_local * row = W + m * nb_k;

            for (int64_t ib = 0; ib < nb_k; ++ib) {
                const block_q4_K_local & blk = row[ib];
                const double d_w    = (double)ggml_fp16_to_fp32(blk.d);
                const double dmin_w = (double)ggml_fp16_to_fp32(blk.dmin);

                uint8_t sc[8], mn[8];
                for (int j = 0; j < 8; ++j) {
                    get_scale_min_k4(j, blk.scales, &sc[j], &mn[j]);
                }

                uint8_t qv[256];
                double  wv[256];
                for (int pair = 0; pair < 4; ++pair) {
                    const uint8_t * qp = blk.qs + pair * 32;
                    const int j0 = pair * 2;
                    const int j1 = pair * 2 + 1;
                    const double ds0 = d_w * (double)sc[j0];
                    const double dm0 = dmin_w * (double)mn[j0];
                    const double ds1 = d_w * (double)sc[j1];
                    const double dm1 = dmin_w * (double)mn[j1];
                    for (int l = 0; l < 32; ++l) {
                        uint8_t q0 = qp[l] & 0x0F;
                        uint8_t q1 = qp[l] >> 4;
                        qv[j0 * 32 + l] = q0;
                        qv[j1 * 32 + l] = q1;
                        wv[j0 * 32 + l] = ds0 * (double)q0 - dm0;
                        wv[j1 * 32 + l] = ds1 * (double)q1 - dm1;
                    }
                }

                const int64_t k_base = ib * QK_K;
                const int64_t sb_base = ib * 8;
                for (int64_t n = 0; n < N_max; ++n) {
                    const float * bx = B + n * K + k_base;
                    double s_f64 = 0.0;
                    for (int l = 0; l < 256; ++l) {
                        s_f64 += wv[l] * (double)bx[l];
                    }
                    acc_f64[(size_t)n] += s_f64;

                    const Q8Subblock * sb_ptr = B_q8[(size_t)n].data() + sb_base;
                    double s_q8 = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t * qj = qv + j * 32;
                        const int8_t * uj = sb_ptr[j].u;
                        int32_t dot = 0;
                        for (int l = 0; l < 32; ++l) {
                            dot += (int32_t)qj[l] * (int32_t)uj[l];
                        }
                        s_q8 += (d_w * (double)sc[j]) * (double)sb_ptr[j].a * (double)dot
                              - (dmin_w * (double)mn[j]) * (double)sb_ptr[j].t;
                    }
                    acc_q8[(size_t)n] += s_q8;
                }
            }

            for (int64_t n = 0; n < N_max; ++n) {
                ref_f64[(size_t)(n * M + m)]    = acc_f64[(size_t)n];
                ref_q8_f64[(size_t)(n * M + m)] = acc_q8[(size_t)n];
            }
        }
    };

    std::vector<std::thread> threads;
    for (unsigned t = 1; t < n_threads; ++t) threads.emplace_back(worker, t);
    worker(0);
    for (auto & th : threads) th.join();
}

void compute_bf16_references(
    const ggml_bf16_t * W,
    const float * B,
    int64_t M, int64_t K, int64_t N_max,
    std::vector<double> & ref_f64,
    std::vector<double> & ref_bf16_f64)
{
    ref_f64.assign((size_t)(M * N_max), 0.0);
    ref_bf16_f64.assign((size_t)(M * N_max), 0.0);

    std::vector<float> B_bf16((size_t)(K * N_max));
    for (size_t i = 0; i < B_bf16.size(); ++i) {
        B_bf16[i] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(B[i]));
    }

    unsigned n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 4;
    if (n_threads > 16) n_threads = 16;
    if ((int64_t)n_threads > M) n_threads = (unsigned)std::max<int64_t>(1, M);

    auto worker = [&](unsigned tid) {
        int64_t m0 = (M * tid) / n_threads;
        int64_t m1 = (M * (tid + 1)) / n_threads;
        for (int64_t m = m0; m < m1; ++m) {
            const ggml_bf16_t * wrow = W + m * K;
            for (int64_t n = 0; n < N_max; ++n) {
                const float * brow = B + n * K;
                const float * brow_bf = B_bf16.data() + n * K;
                double s1 = 0.0, s2 = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    double wv = (double)ggml_bf16_to_fp32(wrow[k]);
                    s1 += wv * (double)brow[k];
                    s2 += wv * (double)brow_bf[k];
                }
                ref_f64[(size_t)(n * M + m)]      = s1;
                ref_bf16_f64[(size_t)(n * M + m)] = s2;
            }
        }
    };

    std::vector<std::thread> threads;
    for (unsigned t = 1; t < n_threads; ++t) threads.emplace_back(worker, t);
    worker(0);
    for (auto & th : threads) th.join();
}

void fill_q4k_weights(std::vector<block_q4_K_local> & W, int64_t M, int64_t K, const std::string & kind, uint64_t seed) {
    const int64_t nb = (K / QK_K) * M;
    W.resize((size_t)nb);
    Rng rng(seed);

    if (kind == "zeros_w") {
        std::memset(W.data(), 0, W.size() * sizeof(block_q4_K_local));
        return;
    }

    if (kind == "mixed_uniform" || kind == "exact_pow2") {
        // Exercises uniform-block fast paths and non-uniform fallbacks within every 64-row subgroup:
        //  - r%64 in {0..7}:   uniform except ONE differing scale code at sub-block j = sg_r
        //  - r%64 in {8..15}:  uniform except ONE differing minimum code at sub-block j = sg_r - 8
        //  - r%64 == 16:       period-4 scale codes [a,b,c,d,a,b,c,d], uniform minimums
        //  - r%64 == 17:       uniform scales, period-4 minimum codes [a,b,c,d,a,b,c,d]
        //  - r%64 == 18:       period-4 [a,b,c,d,a,b,c,d] for BOTH scales and minimums
        //  - r%64 in {19..21}: isolated single non-uniform block (kb=0, kb=nb_row-1, kb=nb_row/2)
        //  - r%64 in {22..31}: all blocks fully non-uniform
        //  - r%64 in {32..47}: all blocks fully uniform
        //  - r%64 in {48..63}: alternating uniform (even) / non-uniform or period-4 (odd) lanes
        // For exact_pow2: d=dmin=2^-7, sc in {1,2,4,8}, mn in {0,1,2,4}, qs in {0..3} -> exact FP32 sum.
        const bool exact = (kind == "exact_pow2");
        const int64_t nb_row = K / QK_K;
        const uint8_t p4_sc_exact[4] = {1, 2, 4, 8};
        const uint8_t p4_mn_exact[4] = {0, 1, 2, 4};

        for (int64_t r = 0; r < M; ++r) {
            const int64_t sg_r = r % 64;
            const int64_t sg_id = r / 64;
            for (int64_t kb = 0; kb < nb_row; ++kb) {
                block_q4_K_local & b = W[(size_t)(r * nb_row + kb)];
                b.d    = ggml_fp32_to_fp16(exact ? 0.0078125f : rng.uniform(0.0005f, 0.02f));
                b.dmin = ggml_fp32_to_fp16(exact ? 0.0078125f : rng.uniform(0.0005f, 0.02f));
                uint8_t s0 = exact ? p4_sc_exact[rng.uniform_u32(4)] : (uint8_t)(1 + rng.uniform_u32(63));
                uint8_t m0 = exact ? p4_mn_exact[rng.uniform_u32(4)] : (uint8_t)(1 + rng.uniform_u32(63));
                uint8_t sc[8], mn[8];
                for (int j = 0; j < 8; ++j) { sc[j] = s0; mn[j] = m0; }

                auto set_p4 = [&](uint8_t dst[8], bool is_mn) {
                    if (exact) {
                        const uint8_t * tbl = is_mn ? p4_mn_exact : p4_sc_exact;
                        int rot = (int)((kb + r) & 3);
                        for (int j = 0; j < 4; ++j) {
                            uint8_t v = tbl[(j + rot) & 3];
                            dst[j] = v;
                            dst[j + 4] = v;
                        }
                    } else {
                        uint8_t base = (uint8_t)((is_mn ? m0 : s0) & 63);
                        uint8_t vals[4] = {
                            base,
                            (uint8_t)((base + 7) & 63),
                            (uint8_t)((base + 19) & 63),
                            (uint8_t)((base + 37) & 63),
                        };
                        for (int j = 0; j < 4; ++j) { dst[j] = vals[j]; dst[j + 4] = vals[j]; }
                    }
                };
                auto set_full_nu = [&]() {
                    for (int j = 0; j < 8; ++j) {
                        if (exact) {
                            sc[j] = p4_sc_exact[(j + kb + r) & 3];
                            mn[j] = p4_mn_exact[(7 - j + kb) & 3];
                        } else {
                            sc[j] = (uint8_t)((s0 + j * 7 + (kb & 3)) & 63);
                            mn[j] = (uint8_t)((m0 + (7 - j) * 5 + (kb & 3)) & 63);
                        }
                    }
                    if (sc[0] == sc[1]) sc[1] = exact ? (sc[0] == 1 ? 2 : 1) : (uint8_t)((sc[1] + 1) & 63);
                };

                if (sg_r >= 0 && sg_r < 8) {
                    // Single differing scale code at position sg_r (test all 8 positions + high bits)
                    int64_t target_kb = (sg_r % nb_row);
                    if (kb == target_kb) {
                        if (exact) {
                            sc[sg_r] = (s0 == 8) ? 1 : (uint8_t)(s0 * 2);
                        } else {
                            sc[sg_r] = (sg_r & 1) ? (uint8_t)(s0 ^ 0x10u) : (uint8_t)((s0 + 17) & 63);
                            if (sc[sg_r] == s0) sc[sg_r] = (uint8_t)((s0 + 1) & 63);
                        }
                    }
                } else if (sg_r >= 8 && sg_r < 16) {
                    // Single differing minimum code at position sg_r - 8 (all 8 positions + high bits)
                    int pos = (int)(sg_r - 8);
                    int64_t target_kb = (pos % nb_row);
                    if (kb == target_kb) {
                        if (exact) {
                            mn[pos] = (m0 == 4) ? 0 : (uint8_t)(m0 == 0 ? 1 : m0 * 2);
                        } else {
                            mn[pos] = (pos & 1) ? (uint8_t)(m0 ^ 0x20u) : (uint8_t)((m0 + 13) & 63);
                            if (mn[pos] == m0) mn[pos] = (uint8_t)((m0 + 1) & 63);
                        }
                    }
                } else if (sg_r == 16) {
                    set_p4(sc, false);
                } else if (sg_r == 17) {
                    set_p4(mn, true);
                } else if (sg_r == 18) {
                    set_p4(sc, false);
                    set_p4(mn, true);
                } else if ((sg_r == 19 && kb == 0) ||
                           (sg_r == 20 && kb == nb_row - 1) ||
                           (sg_r == 21 && kb == nb_row / 2)) {
                    if (sg_id & 1) { set_p4(sc, false); set_p4(mn, true); }
                    else { set_full_nu(); }
                } else if (sg_r >= 22 && sg_r < 32) {
                    set_full_nu();
                } else if (sg_r >= 48 && (sg_r & 1) == 1) {
                    if ((sg_r & 2) != 0) { set_p4(sc, false); set_p4(mn, true); }
                    else { set_full_nu(); }
                }
                set_scale_min_k4(b.scales, sc, mn);
                if (exact) {
                    for (int l = 0; l < 128; ++l) {
                        uint8_t lo = (uint8_t)(rng.uniform_u32(4));
                        uint8_t hi = (uint8_t)(rng.uniform_u32(4));
                        b.qs[l] = (uint8_t)(lo | (hi << 4));
                    }
                } else {
                    for (int l = 0; l < 128; ++l) b.qs[l] = (uint8_t)(rng.next_u64() & 0xFF);
                }
            }
        }
        return;
    }

    for (int64_t i = 0; i < nb; ++i) {
        block_q4_K_local & b = W[(size_t)i];
        uint8_t sc[8], mn[8];
        if (kind == "random" || kind == "zeros_x" || kind == "offset_view" || kind == "tie_boundary" || kind == "shared_act") {
            bool uniform_blk = (i % 2 == 0);
            b.d    = ggml_fp32_to_fp16(rng.uniform(0.0005f, 0.02f));
            b.dmin = ggml_fp32_to_fp16(rng.uniform(0.0005f, 0.02f));
            if (uniform_blk) {
                uint8_t s0 = (uint8_t)(1 + rng.uniform_u32(63));
                uint8_t m0 = (uint8_t)(1 + rng.uniform_u32(63));
                for (int j = 0; j < 8; ++j) { sc[j] = s0; mn[j] = m0; }
            } else {
                for (int j = 0; j < 8; ++j) {
                    sc[j] = (uint8_t)rng.uniform_u32(64);
                    mn[j] = (uint8_t)rng.uniform_u32(64);
                }
            }
            set_scale_min_k4(b.scales, sc, mn);
            for (int l = 0; l < 128; ++l) b.qs[l] = (uint8_t)(rng.next_u64() & 0xFF);
        } else if (kind == "uneven_scales") {
            b.d    = ggml_fp32_to_fp16(rng.uniform(0.001f, 0.03f));
            b.dmin = ggml_fp32_to_fp16(rng.uniform(0.001f, 0.03f));
            for (int j = 0; j < 8; ++j) {
                sc[j] = (uint8_t)((j * 9 + (i % 7)) & 63);
                mn[j] = (uint8_t)(((7 - j) * 8 + (i % 5) + 1) & 63);
            }
            set_scale_min_k4(b.scales, sc, mn);
            for (int l = 0; l < 128; ++l) b.qs[l] = (uint8_t)(rng.next_u64() & 0xFF);
        } else if (kind == "extreme") {
            float d_val = (i % 5 == 0) ? 0.0f : (i % 3 == 0 ? 0.25f : 1e-4f);
            float m_val = (i % 7 == 0) ? 0.0f : (i % 2 == 0 ? 0.25f : 1e-4f);
            b.d    = ggml_fp32_to_fp16(d_val);
            b.dmin = ggml_fp32_to_fp16(m_val);
            for (int j = 0; j < 8; ++j) {
                sc[j] = ((i + j) % 2 == 0) ? 63 : 0;
                mn[j] = ((i + j) % 3 == 0) ? 63 : ((j % 2) ? 1 : 63);
            }
            set_scale_min_k4(b.scales, sc, mn);
            for (int l = 0; l < 128; ++l) {
                uint8_t lo = ((i + l) & 1) ? 15 : 0;
                uint8_t hi = ((i + l + 1) & 1) ? 15 : 0;
                b.qs[l] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

void fill_bf16_weights(std::vector<ggml_bf16_t> & W, int64_t M, int64_t K, const std::string & kind, uint64_t seed) {
    W.resize((size_t)(M * K));
    Rng rng(seed);
    if (kind == "zeros_w") {
        std::memset(W.data(), 0, W.size() * sizeof(ggml_bf16_t));
        return;
    }
    for (size_t i = 0; i < W.size(); ++i) {
        float v = 0.0f;
        if (kind == "extreme") {
            int r = (int)(rng.next_u64() % 4);
            v = (r == 0) ? 4.0f : (r == 1 ? -4.0f : (r == 2 ? 1e-3f : 0.0f));
        } else {
            v = rng.uniform(-0.25f, 0.25f);
        }
        W[i] = ggml_fp32_to_bf16(v);
    }
}

// Keep x * d_inv at least 5e-3 away from half-integers on non-tie cases so 1-ULP GPU
// reciprocal differences cannot spuriously flip an INT8 activation code.
void nudge_away_from_ties(float * B, int64_t K, int64_t N_max) {
    const int64_t nsub = K / 32;
    for (int64_t n = 0; n < N_max; ++n) {
        for (int64_t sb = 0; sb < nsub; ++sb) {
            float * xp = B + n * K + sb * 32;
            float amax = 0.0f;
            for (int l = 0; l < 32; ++l) {
                float ax = std::fabs(xp[l]);
                if (ax > amax) amax = ax;
            }
            if (amax == 0.0f) continue;
            float d = amax / 127.0f;
            float d_inv = 1.0f / d;
            for (int l = 0; l < 32; ++l) {
                float scaled = xp[l] * d_inv;
                float frac = std::fabs(scaled - std::floor(scaled) - 0.5f);
                if (frac < 0.01f) {
                    // Move slightly toward zero so amax never increases
                    xp[l] += (xp[l] >= 0.0f ? -0.02f * d : 0.02f * d);
                }
            }
        }
    }
}

void fill_activations(std::vector<float> & B, int64_t K, int64_t N_max, const std::string & kind, uint64_t seed) {
    B.resize((size_t)(K * N_max));
    Rng rng(seed);
    if (kind == "zeros_x") {
        std::fill(B.begin(), B.end(), 0.0f);
        return;
    }
    if (kind == "exact_pow2") {
        // Every 32-element sub-block has max |x| = 127 * 2^-3 = 15.875 => a_j = 2^-3 exact in FP16/FP32,
        // integer codes u_l in {-127, +127} at l=0 and [-4, +4] at l=1..31, |sum(u)| <= 251 => t_j exact in FP16.
        for (int64_t n = 0; n < N_max; ++n) {
            for (int64_t k = 0; k < K; ++k) {
                int code = 0;
                if ((k % 32) == 0) {
                    code = (((k / 32) + n) & 1) ? 127 : -127;
                } else {
                    code = (int)rng.uniform_u32(9) - 4;
                }
                B[(size_t)(n * K + k)] = (float)code * 0.125f;
            }
        }
        return;
    }
    for (int64_t n = 0; n < N_max; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            float v = 0.0f;
            if (kind == "extreme") {
                int64_t sb = k / 32;
                if ((sb + n) % 7 == 0) {
                    v = 0.0f;
                } else if ((sb + n) % 5 == 0) {
                    // Single large outlier per sub-block + tiny values
                    v = (k % 32 == 0) ? 100.0f : ((k & 1) ? 0.5f : -0.5f);
                } else if ((sb + n) % 11 == 0) {
                    // Very small values producing FP16 subnormal a_j
                    v = rng.uniform(-1e-4f, 1e-4f);
                } else if (k % 32 == 0) {
                    v = 12.7f;
                } else {
                    int code = (int)(rng.uniform_u32(255)) - 127;
                    v = code * 0.1f;
                }
            } else {
                float u = rng.uniform(-1.0f, 1.0f) + rng.uniform(-1.0f, 1.0f);
                float col_scale = 0.5f + 0.1f * (float)(n % 7);
                v = u * col_scale;
            }
            B[(size_t)(n * K + k)] = v;
        }
    }
    if (kind != "tie_boundary" && kind != "zeros_x") {
        nudge_away_from_ties(B.data(), K, N_max);
    }
}

struct RowResult {
    int rows = 0;
    double max_abs_err_q8  = 0.0;
    double rms_err_q8      = 0.0;
    double rel_max_err_q8  = 0.0;
    double rel_rms_err_q8  = 0.0;
    double max_abs_err_f64 = 0.0;
    double rms_err_f64     = 0.0;
    double rel_max_err_f64 = 0.0;
    double rel_rms_err_f64 = 0.0;
    double ref_rms         = 0.0;
    uint64_t nan_count     = 0;
    uint64_t inf_count     = 0;
    uint64_t unwritten_count = 0;
    uint64_t guard_corrupted_bytes = 0;
    uint64_t vs_narrow_diff_count  = 0;
    uint32_t vs_narrow_max_ulp     = 0;
    double   vs_narrow_max_abs_err = 0.0;
    bool     has_vs_narrow         = false;
    uint64_t vs_w17_diff_count     = 0;
    uint32_t vs_w17_max_ulp        = 0;
    double   vs_w17_max_abs_err    = 0.0;
    bool     has_vs_w17            = false;
    uint64_t output_hash           = 0;
};

struct CaseResult {
    std::string name;
    std::string type;
    std::string kind;
    int64_t M = 0;
    int64_t K = 0;
    size_t b_offset_bytes = 0;
    size_t c_offset_bytes = 0;
    uint64_t total_blocks = 0;
    uint64_t nonuniform_blocks = 0;
    uint64_t input_corrupted_bytes = 0;
    std::vector<RowResult> rows;
};

uint64_t count_q4k_nonuniform_blocks(const block_q4_K_local * W, size_t nblocks) {
    uint64_t nu = 0;
    for (size_t i = 0; i < nblocks; ++i) {
        uint8_t sc0 = 0, mn0 = 0;
        get_scale_min_k4(0, W[i].scales, &sc0, &mn0);
        bool uni = true;
        for (int j = 1; j < 8; ++j) {
            uint8_t sc = 0, mn = 0;
            get_scale_min_k4(j, W[i].scales, &sc, &mn);
            if (sc != sc0 || mn != mn0) { uni = false; break; }
        }
        if (!uni) nu++;
    }
    return nu;
}

// Execute a single-node MUL_MAT with 8 KiB NaN guards before and after C.
bool dispatch_guarded_mulmat(
    ggml_backend_t backend,
    ggml_backend_buffer_type_t buft,
    ggml_tensor * W_parent,
    ggml_tensor * B_parent,
    int64_t M, int64_t K, int64_t N,
    size_t w_row_bytes, size_t w_offset_bytes,
    size_t b_row_bytes, size_t b_offset_bytes,
    size_t c_extra_offset_floats,
    bool inject_unwritten_col,
    bool inject_oob_write,
    std::vector<float> & out_c,
    uint64_t & out_unwritten,
    uint64_t & out_guard_corrupted)
{
    const size_t c_floats = (size_t)(M * N);
    const size_t front_floats = GUARD_FLOATS + c_extra_offset_floats;
    const size_t total_floats = front_floats + c_floats + GUARD_FLOATS;

    ggml_backend_buffer_t c_buf = ggml_backend_buft_alloc_buffer(buft, total_floats * sizeof(float));
    if (!c_buf) {
        std::fprintf(stderr, "ERROR: failed to alloc guarded output buffer (%zu bytes)\n", total_floats * sizeof(float));
        return false;
    }

    ggml_init_params gip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(gip);

    ggml_tensor * C_full = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, (int64_t)total_floats);
    void * base = ggml_backend_buffer_get_base(c_buf);
    ggml_backend_tensor_alloc(c_buf, C_full, base);

    // Pre-fill entire output + both guards with fixed quiet-NaN pattern 0x7FC0BEEF
    std::vector<uint32_t> poison(total_floats, GUARD_NAN_BITS);
    ggml_backend_tensor_set(C_full, poison.data(), 0, total_floats * sizeof(uint32_t));

    ggml_tensor * W_t = W_parent;
    if (w_offset_bytes > 0) {
        W_t = ggml_view_2d(gctx, W_parent, K, M, w_row_bytes, w_offset_bytes);
        ggml_backend_view_init(W_t);
    }
    ggml_tensor * B_t = ggml_view_2d(gctx, B_parent, K, N, b_row_bytes, b_offset_bytes);
    ggml_backend_view_init(B_t);
    ggml_tensor * C   = ggml_mul_mat(gctx, W_t, B_t);

    // Allocate C directly inside c_buf after front guard (+ optional extra offset)
    ggml_backend_tensor_alloc(c_buf, C, (char *)base + front_floats * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, C);
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "ERROR: ggml_backend_graph_compute failed (%d)\n", (int)st);
        ggml_free(gctx);
        ggml_backend_buffer_free(c_buf);
        return false;
    }

    std::vector<uint32_t> readback(total_floats);
    ggml_backend_tensor_get(C_full, readback.data(), 0, total_floats * sizeof(uint32_t));

    // Test-only negative fault hooks
    if (inject_unwritten_col && N >= 9) {
        for (int64_t m = 0; m < M; ++m) {
            readback[front_floats + (size_t)((N - 1) * M + m)] = GUARD_NAN_BITS;
        }
    }
    if (inject_oob_write) {
        readback[front_floats + c_floats + 1] ^= 0x000000FFu;
    }

    out_guard_corrupted = 0;
    for (size_t i = 0; i < front_floats; ++i) {
        if (readback[i] != GUARD_NAN_BITS) out_guard_corrupted += 4;
    }
    for (size_t i = front_floats + c_floats; i < total_floats; ++i) {
        if (readback[i] != GUARD_NAN_BITS) out_guard_corrupted += 4;
    }

    out_unwritten = 0;
    out_c.resize(c_floats);
    for (size_t i = 0; i < c_floats; ++i) {
        if (readback[front_floats + i] == GUARD_NAN_BITS) out_unwritten++;
    }
    std::memcpy(out_c.data(), readback.data() + front_floats, c_floats * sizeof(float));

    ggml_free(gctx);
    ggml_backend_buffer_free(c_buf);
    return true;
}

bool run_vulkan_case(
    ggml_backend_t backend,
    ggml_type w_type,
    const void * W_data, size_t W_bytes,
    const float * B_data,
    int64_t M, int64_t K, int64_t N_max,
    bool offset_view,
    size_t b_offset_floats,
    size_t c_offset_floats,
    const std::string & fault_mode,
    bool is_fault_target,
    const std::vector<double> & ref_f64,
    const std::vector<double> & ref_q8_f64,
    CaseResult & out)
{
    const size_t w_row_bytes = (size_t)(K / ggml_blck_size(w_type)) * ggml_type_size(w_type);
    const size_t b_row_bytes = (size_t)K * sizeof(float);
    const int64_t w_pad_before = offset_view ? 1 : 0;
    const int64_t w_pad_after  = offset_view ? 1 : 0;
    const size_t b_pad_floats = offset_view ? b_offset_floats : 0;
    const size_t b_pad_after_floats = offset_view ? 64 : 0;
    out.b_offset_bytes = b_pad_floats * sizeof(float);
    out.c_offset_bytes = c_offset_floats * sizeof(float);

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * W_parent = ggml_new_tensor_2d(wctx, w_type, K, M + w_pad_before + w_pad_after);
    ggml_tensor * B_parent = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, (int64_t)(b_pad_floats + (size_t)(K * N_max) + b_pad_after_floats));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    if (!buf) {
        std::fprintf(stderr, "ERROR: failed to allocate W/B tensors for %s\n", out.name.c_str());
        ggml_free(wctx);
        return false;
    }

    // Prepare host copies for upload & later readback integrity check
    std::vector<uint8_t> w_host((size_t)(M + w_pad_before + w_pad_after) * w_row_bytes, 0x3C);
    std::memcpy(w_host.data() + (size_t)w_pad_before * w_row_bytes, W_data, W_bytes);
    ggml_backend_tensor_set(W_parent, w_host.data(), 0, w_host.size());

    std::vector<float> b_host(b_pad_floats + (size_t)(K * N_max) + b_pad_after_floats, 999.0f);
    std::memcpy(b_host.data() + b_pad_floats, B_data, (size_t)(K * N_max) * sizeof(float));
    ggml_backend_tensor_set(B_parent, b_host.data(), 0, b_host.size() * sizeof(float));

    const size_t w_off = (size_t)w_pad_before * w_row_bytes;
    const size_t b_off = b_pad_floats * sizeof(float);

    // Build within-run narrow (N<=8) reference columns for all 0..N_max-1 columns:
    //   cols 0..7   from N=8 run on B[:, 0:8]
    //   cols 8..15  from N=8 run on B[:, 8:16]
    //   col  16     from N=2 run on B[:, 15:17] (so Q8_1 is active even for K < 2048!)
    std::vector<float> narrow_all((size_t)(M * N_max), 0.0f);
    bool have_narrow = (N_max >= 9);
    if (have_narrow) {
        std::vector<float> tmp;
        uint64_t unw = 0, gc = 0;
        // cols 8..15 (up to min(8, N_max - 8))
        int64_t hi_cnt = std::min<int64_t>(8, N_max - 8);
        if (hi_cnt > 0) {
            if (!dispatch_guarded_mulmat(backend, buft, W_parent, B_parent, M, K, hi_cnt,
                                         w_row_bytes, w_off, b_row_bytes, b_off + 8 * b_row_bytes,
                                         c_offset_floats, false, false, tmp, unw, gc)) {
                ggml_backend_buffer_free(buf); ggml_free(wctx); return false;
            }
            std::memcpy(narrow_all.data() + 8 * M, tmp.data(), (size_t)(M * hi_cnt) * sizeof(float));
        }
        if (N_max > 16) {
            // Run N=2 on cols 15..16 and take col 1 (= global col 16)
            if (!dispatch_guarded_mulmat(backend, buft, W_parent, B_parent, M, K, 2,
                                         w_row_bytes, w_off, b_row_bytes, b_off + 15 * b_row_bytes,
                                         c_offset_floats, false, false, tmp, unw, gc)) {
                ggml_backend_buffer_free(buf); ggml_free(wctx); return false;
            }
            std::memcpy(narrow_all.data() + 16 * M, tmp.data() + M, (size_t)M * sizeof(float));
        }
    }

    if (w_type == GGML_TYPE_Q4_K) {
        out.total_blocks = (uint64_t)((K / QK_K) * M);
        out.nonuniform_blocks = count_q4k_nonuniform_blocks(
            reinterpret_cast<const block_q4_K_local *>(W_data), (size_t)out.total_blocks);
    }

    // Run 1..8, then N_max (17) so we can compare N=9..16 columns bit-for-bit against N=17
    // (0 ULP width-invariance check for shaders whose float order differs from narrow stock).
    std::vector<int64_t> n_order;
    for (int64_t n = 1; n <= std::min<int64_t>(8, N_max); ++n) n_order.push_back(n);
    if (N_max >= 9) {
        n_order.push_back(N_max);
        for (int64_t n = 9; n < N_max; ++n) n_order.push_back(n);
    }

    std::vector<float> gpu_out;
    std::vector<float> out_w17;
    for (int64_t N : n_order) {
        uint64_t unw = 0, gc = 0;
        bool inj_unw = is_fault_target && (fault_mode == "unwritten_col") && (N == 9);
        bool inj_oob = is_fault_target && (fault_mode == "oob_write") && (N == 9);
        if (!dispatch_guarded_mulmat(backend, buft, W_parent, B_parent, M, K, N,
                                     w_row_bytes, w_off, b_row_bytes, b_off,
                                     c_offset_floats, inj_unw, inj_oob, gpu_out, unw, gc)) {
            ggml_backend_buffer_free(buf); ggml_free(wctx); return false;
        }

        if (N == 8 && have_narrow) {
            std::memcpy(narrow_all.data(), gpu_out.data(), (size_t)(M * 8) * sizeof(float));
        }

        if (is_fault_target && fault_mode == "corrupt" && N == 9 && !gpu_out.empty()) {
            gpu_out[gpu_out.size() / 2] += 1.25f;
        }

        RowResult rr;
        rr.rows = (int)N;
        rr.unwritten_count = unw;
        rr.guard_corrupted_bytes = gc;
        rr.output_hash = fnv1a_64(gpu_out.data(), gpu_out.size() * sizeof(float));

        double sum_sq_q8 = 0.0, sum_sq_f64 = 0.0, sum_sq_ref = 0.0;
        const size_t total = (size_t)(M * N);
        for (size_t idx = 0; idx < total; ++idx) {
            float gv = gpu_out[idx];
            if (std::isnan(gv)) { rr.nan_count++; continue; }
            if (std::isinf(gv)) { rr.inf_count++; continue; }
            double r_f64 = ref_f64[idx];
            double r_q8  = ref_q8_f64[idx];
            double e_f64 = std::fabs((double)gv - r_f64);
            double e_q8  = std::fabs((double)gv - r_q8);
            if (e_f64 > rr.max_abs_err_f64) rr.max_abs_err_f64 = e_f64;
            if (e_q8  > rr.max_abs_err_q8)  rr.max_abs_err_q8  = e_q8;
            sum_sq_f64 += e_f64 * e_f64;
            sum_sq_q8  += e_q8  * e_q8;
            sum_sq_ref += r_f64 * r_f64;
        }
        rr.rms_err_f64 = std::sqrt(sum_sq_f64 / (double)total);
        rr.rms_err_q8  = std::sqrt(sum_sq_q8  / (double)total);
        rr.ref_rms     = std::sqrt(sum_sq_ref / (double)total);
        if (rr.ref_rms > 0.0) {
            rr.rel_max_err_q8  = rr.max_abs_err_q8  / rr.ref_rms;
            rr.rel_rms_err_q8  = rr.rms_err_q8      / rr.ref_rms;
            rr.rel_max_err_f64 = rr.max_abs_err_f64 / rr.ref_rms;
            rr.rel_rms_err_f64 = rr.rms_err_f64     / rr.ref_rms;
        }

        // Compare N=9..17 columns against narrow N<=8 columns from the same run
        if (N >= 9 && have_narrow) {
            rr.has_vs_narrow = true;
            for (size_t idx = 0; idx < total; ++idx) {
                float gv = gpu_out[idx];
                float nv = narrow_all[idx];
                uint32_t bg = 0, bn = 0;
                std::memcpy(&bg, &gv, 4);
                std::memcpy(&bn, &nv, 4);
                if (bg != bn) {
                    rr.vs_narrow_diff_count++;
                    uint32_t ulp = float_ulp_dist(gv, nv);
                    if (ulp > rr.vs_narrow_max_ulp) rr.vs_narrow_max_ulp = ulp;
                    double ae = std::fabs((double)gv - (double)nv);
                    if (ae > rr.vs_narrow_max_abs_err) rr.vs_narrow_max_abs_err = ae;
                }
            }
        }
        // Width invariance: compare N=9..16 columns against N=17 from the same run
        if (N == N_max && N_max >= 9) {
            out_w17 = gpu_out;
        } else if (N >= 9 && !out_w17.empty()) {
            rr.has_vs_w17 = true;
            for (size_t idx = 0; idx < total; ++idx) {
                float gv = gpu_out[idx];
                float wv = out_w17[idx];
                uint32_t bg = 0, bw = 0;
                std::memcpy(&bg, &gv, 4);
                std::memcpy(&bw, &wv, 4);
                if (bg != bw) {
                    rr.vs_w17_diff_count++;
                    uint32_t ulp = float_ulp_dist(gv, wv);
                    if (ulp > rr.vs_w17_max_ulp) rr.vs_w17_max_ulp = ulp;
                    double ae = std::fabs((double)gv - (double)wv);
                    if (ae > rr.vs_w17_max_abs_err) rr.vs_w17_max_abs_err = ae;
                }
            }
        }
        out.rows.push_back(rr);
    }
    std::sort(out.rows.begin(), out.rows.end(), [](const RowResult & a, const RowResult & b) {
        return a.rows < b.rows;
    });

    // Read back W_parent and B_parent once per case and verify unchanged
    std::vector<uint8_t> w_rb(w_host.size());
    std::vector<float> b_rb(b_host.size());
    ggml_backend_tensor_get(W_parent, w_rb.data(), 0, w_rb.size());
    ggml_backend_tensor_get(B_parent, b_rb.data(), 0, b_rb.size() * sizeof(float));
    uint64_t bad_in = 0;
    for (size_t i = 0; i < w_host.size(); ++i) if (w_rb[i] != w_host[i]) bad_in++;
    const uint8_t * bh1 = reinterpret_cast<const uint8_t *>(b_host.data());
    const uint8_t * bh2 = reinterpret_cast<const uint8_t *>(b_rb.data());
    for (size_t i = 0; i < b_host.size() * sizeof(float); ++i) if (bh1[i] != bh2[i]) bad_in++;
    out.input_corrupted_bytes = bad_in;

    ggml_backend_buffer_free(buf);
    ggml_free(wctx);
    return true;
}

// Shared-activation 3-op graph (W1*B1, W2*B1 reusing Q8_1(B1), W1*B2 invalidating cache)
bool run_shared_activation_case(
    ggml_backend_t backend,
    int64_t M, int64_t K, int64_t N_max,
    uint64_t seed,
    CaseResult & out)
{
    std::vector<block_q4_K_local> W1, W2;
    std::vector<float> B1, B2;
    fill_q4k_weights(W1, M, K, "shared_act", seed);
    fill_q4k_weights(W2, M, K, "shared_act", seed + 1);
    fill_activations(B1, K, N_max, "random", seed + 2);
    fill_activations(B2, K, N_max, "random", seed + 3);

    std::vector<double> r1_f64, r1_q8, r2_f64, r2_q8, r3_f64, r3_q8;
    compute_q4k_references(W1.data(), B1.data(), M, K, N_max, r1_f64, r1_q8);
    compute_q4k_references(W2.data(), B1.data(), M, K, N_max, r2_f64, r2_q8);
    compute_q4k_references(W1.data(), B2.data(), M, K, N_max, r3_f64, r3_q8);

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * tW1 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, M);
    ggml_tensor * tW2 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, M);
    ggml_tensor * tB1 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, N_max);
    ggml_tensor * tB2 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, N_max);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    if (!wbuf) { ggml_free(wctx); return false; }

    ggml_backend_tensor_set(tW1, W1.data(), 0, W1.size() * sizeof(block_q4_K_local));
    ggml_backend_tensor_set(tW2, W2.data(), 0, W2.size() * sizeof(block_q4_K_local));
    ggml_backend_tensor_set(tB1, B1.data(), 0, B1.size() * sizeof(float));
    ggml_backend_tensor_set(tB2, B2.data(), 0, B2.size() * sizeof(float));

    const size_t b_row_bytes = (size_t)K * sizeof(float);
    for (int64_t N = 1; N <= N_max; ++N) {
        const size_t c_floats = (size_t)(M * N);
        const size_t slot = GUARD_FLOATS + c_floats + GUARD_FLOATS;
        const size_t total = 3 * slot;
        ggml_backend_buffer_t cbuf = ggml_backend_buft_alloc_buffer(buft, total * sizeof(float));
        if (!cbuf) { ggml_backend_buffer_free(wbuf); ggml_free(wctx); return false; }

        ggml_init_params gip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gip);
        ggml_tensor * C_full = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, (int64_t)total);
        void * base = ggml_backend_buffer_get_base(cbuf);
        ggml_backend_tensor_alloc(cbuf, C_full, base);
        std::vector<uint32_t> poison(total, GUARD_NAN_BITS);
        ggml_backend_tensor_set(C_full, poison.data(), 0, total * sizeof(uint32_t));

        ggml_tensor * vB1 = ggml_view_2d(gctx, tB1, K, N, b_row_bytes, 0);
        ggml_backend_view_init(vB1);
        ggml_tensor * vB2 = ggml_view_2d(gctx, tB2, K, N, b_row_bytes, 0);
        ggml_backend_view_init(vB2);
        ggml_tensor * C1 = ggml_mul_mat(gctx, tW1, vB1);
        ggml_tensor * C2 = ggml_mul_mat(gctx, tW2, vB1); // reuses quantized vB1
        ggml_tensor * C3 = ggml_mul_mat(gctx, tW1, vB2); // must re-quantize vB2
        ggml_backend_tensor_alloc(cbuf, C1, (char *)base + (0 * slot + GUARD_FLOATS) * sizeof(float));
        ggml_backend_tensor_alloc(cbuf, C2, (char *)base + (1 * slot + GUARD_FLOATS) * sizeof(float));
        ggml_backend_tensor_alloc(cbuf, C3, (char *)base + (2 * slot + GUARD_FLOATS) * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, C1);
        ggml_build_forward_expand(gf, C2);
        ggml_build_forward_expand(gf, C3);
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx); ggml_backend_buffer_free(cbuf); ggml_backend_buffer_free(wbuf); ggml_free(wctx);
            return false;
        }

        std::vector<uint32_t> rb(total);
        ggml_backend_tensor_get(C_full, rb.data(), 0, total * sizeof(uint32_t));

        RowResult rr;
        rr.rows = (int)N;
        std::vector<float> all_out(3 * c_floats);
        const std::vector<double> * rf[3] = { &r1_f64, &r2_f64, &r3_f64 };
        const std::vector<double> * rq[3] = { &r1_q8,  &r2_q8,  &r3_q8  };
        double sum_sq_q8 = 0.0, sum_sq_f64 = 0.0, sum_sq_ref = 0.0;

        for (int k = 0; k < 3; ++k) {
            size_t base_f = (size_t)k * slot;
            for (size_t i = 0; i < GUARD_FLOATS; ++i) {
                if (rb[base_f + i] != GUARD_NAN_BITS) rr.guard_corrupted_bytes += 4;
                if (rb[base_f + GUARD_FLOATS + c_floats + i] != GUARD_NAN_BITS) rr.guard_corrupted_bytes += 4;
            }
            for (size_t i = 0; i < c_floats; ++i) {
                uint32_t bits = rb[base_f + GUARD_FLOATS + i];
                if (bits == GUARD_NAN_BITS) rr.unwritten_count++;
                float gv = 0.0f;
                std::memcpy(&gv, &bits, 4);
                all_out[(size_t)k * c_floats + i] = gv;
                if (std::isnan(gv)) { rr.nan_count++; continue; }
                if (std::isinf(gv)) { rr.inf_count++; continue; }
                double ef = std::fabs((double)gv - (*rf[k])[i]);
                double eq = std::fabs((double)gv - (*rq[k])[i]);
                if (ef > rr.max_abs_err_f64) rr.max_abs_err_f64 = ef;
                if (eq > rr.max_abs_err_q8)  rr.max_abs_err_q8  = eq;
                sum_sq_f64 += ef * ef;
                sum_sq_q8  += eq * eq;
                sum_sq_ref += (*rf[k])[i] * (*rf[k])[i];
            }
        }
        rr.output_hash = fnv1a_64(all_out.data(), all_out.size() * sizeof(float));
        double denom = (double)(3 * c_floats);
        rr.rms_err_f64 = std::sqrt(sum_sq_f64 / denom);
        rr.rms_err_q8  = std::sqrt(sum_sq_q8  / denom);
        rr.ref_rms     = std::sqrt(sum_sq_ref / denom);
        if (rr.ref_rms > 0.0) {
            rr.rel_max_err_q8  = rr.max_abs_err_q8  / rr.ref_rms;
            rr.rel_rms_err_q8  = rr.rms_err_q8      / rr.ref_rms;
            rr.rel_max_err_f64 = rr.max_abs_err_f64 / rr.ref_rms;
            rr.rel_rms_err_f64 = rr.rms_err_f64     / rr.ref_rms;
        }
        out.rows.push_back(rr);

        ggml_free(gctx);
        ggml_backend_buffer_free(cbuf);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return true;
}

// Shared activations across shader (M>=2048) and column-group (M<2048) paths in ONE graph:
//   C1 = W_wide1 (M_wide x K) * B1
//   C2 = W_narrow (M_narrow x K) * B1   (reuses quantized B1 on column-group path)
//   C3 = W_wide2 (M_wide x K) * B1      (reuses quantized B1 back on shader path)
//   C4 = W_wide1 (M_wide x K) * B2      (invalidates cache and re-quantizes B2)
bool run_shared_activation_cross_path_case(
    ggml_backend_t backend,
    int64_t M_wide, int64_t M_narrow, int64_t K, int64_t N_max,
    uint64_t seed,
    CaseResult & out)
{
    std::vector<block_q4_K_local> Ww1, Wn, Ww2;
    std::vector<float> B1, B2;
    fill_q4k_weights(Ww1, M_wide,   K, "mixed_uniform", seed);
    fill_q4k_weights(Wn,  M_narrow, K, "mixed_uniform", seed + 1);
    fill_q4k_weights(Ww2, M_wide,   K, "mixed_uniform", seed + 2);
    fill_activations(B1, K, N_max, "random", seed + 3);
    fill_activations(B2, K, N_max, "random", seed + 4);

    out.total_blocks = (uint64_t)(Ww1.size() + Wn.size() + Ww2.size());
    out.nonuniform_blocks =
        count_q4k_nonuniform_blocks(Ww1.data(), Ww1.size()) +
        count_q4k_nonuniform_blocks(Wn.data(),  Wn.size())  +
        count_q4k_nonuniform_blocks(Ww2.data(), Ww2.size());

    std::vector<double> r1_f64, r1_q8, r2_f64, r2_q8, r3_f64, r3_q8, r4_f64, r4_q8;
    compute_q4k_references(Ww1.data(), B1.data(), M_wide,   K, N_max, r1_f64, r1_q8);
    compute_q4k_references(Wn.data(),  B1.data(), M_narrow, K, N_max, r2_f64, r2_q8);
    compute_q4k_references(Ww2.data(), B1.data(), M_wide,   K, N_max, r3_f64, r3_q8);
    compute_q4k_references(Ww1.data(), B2.data(), M_wide,   K, N_max, r4_f64, r4_q8);

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_init_params ip = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * tWw1 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, M_wide);
    ggml_tensor * tWn  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, M_narrow);
    ggml_tensor * tWw2 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_K, K, M_wide);
    ggml_tensor * tB1  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  K, N_max);
    ggml_tensor * tB2  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  K, N_max);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    if (!wbuf) { ggml_free(wctx); return false; }

    ggml_backend_tensor_set(tWw1, Ww1.data(), 0, Ww1.size() * sizeof(block_q4_K_local));
    ggml_backend_tensor_set(tWn,  Wn.data(),  0, Wn.size()  * sizeof(block_q4_K_local));
    ggml_backend_tensor_set(tWw2, Ww2.data(), 0, Ww2.size() * sizeof(block_q4_K_local));
    ggml_backend_tensor_set(tB1,  B1.data(),  0, B1.size()  * sizeof(float));
    ggml_backend_tensor_set(tB2,  B2.data(),  0, B2.size()  * sizeof(float));

    const size_t b_row_bytes = (size_t)K * sizeof(float);
    for (int64_t N = 1; N <= N_max; ++N) {
        const size_t sz[4] = {
            (size_t)(M_wide * N), (size_t)(M_narrow * N),
            (size_t)(M_wide * N), (size_t)(M_wide * N)
        };
        size_t off[4];
        size_t total = 0;
        for (int k = 0; k < 4; ++k) {
            off[k] = total;
            total += GUARD_FLOATS + sz[k] + GUARD_FLOATS;
        }
        ggml_backend_buffer_t cbuf = ggml_backend_buft_alloc_buffer(buft, total * sizeof(float));
        if (!cbuf) { ggml_backend_buffer_free(wbuf); ggml_free(wctx); return false; }

        ggml_init_params gip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gip);
        ggml_tensor * C_full = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, (int64_t)total);
        void * base = ggml_backend_buffer_get_base(cbuf);
        ggml_backend_tensor_alloc(cbuf, C_full, base);
        std::vector<uint32_t> poison(total, GUARD_NAN_BITS);
        ggml_backend_tensor_set(C_full, poison.data(), 0, total * sizeof(uint32_t));

        ggml_tensor * vB1 = ggml_view_2d(gctx, tB1, K, N, b_row_bytes, 0);
        ggml_backend_view_init(vB1);
        ggml_tensor * vB2 = ggml_view_2d(gctx, tB2, K, N, b_row_bytes, 0);
        ggml_backend_view_init(vB2);
        ggml_tensor * C1 = ggml_mul_mat(gctx, tWw1, vB1);
        ggml_tensor * C2 = ggml_mul_mat(gctx, tWn,  vB1);
        ggml_tensor * C3 = ggml_mul_mat(gctx, tWw2, vB1);
        ggml_tensor * C4 = ggml_mul_mat(gctx, tWw1, vB2);
        ggml_backend_tensor_alloc(cbuf, C1, (char *)base + (off[0] + GUARD_FLOATS) * sizeof(float));
        ggml_backend_tensor_alloc(cbuf, C2, (char *)base + (off[1] + GUARD_FLOATS) * sizeof(float));
        ggml_backend_tensor_alloc(cbuf, C3, (char *)base + (off[2] + GUARD_FLOATS) * sizeof(float));
        ggml_backend_tensor_alloc(cbuf, C4, (char *)base + (off[3] + GUARD_FLOATS) * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, C1);
        ggml_build_forward_expand(gf, C2);
        ggml_build_forward_expand(gf, C3);
        ggml_build_forward_expand(gf, C4);
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(gctx); ggml_backend_buffer_free(cbuf); ggml_backend_buffer_free(wbuf); ggml_free(wctx);
            return false;
        }

        std::vector<uint32_t> rb(total);
        ggml_backend_tensor_get(C_full, rb.data(), 0, total * sizeof(uint32_t));

        RowResult rr;
        rr.rows = (int)N;
        const size_t total_elems = sz[0] + sz[1] + sz[2] + sz[3];
        std::vector<float> all_out;
        all_out.reserve(total_elems);
        const std::vector<double> * rf[4] = { &r1_f64, &r2_f64, &r3_f64, &r4_f64 };
        const std::vector<double> * rq[4] = { &r1_q8,  &r2_q8,  &r3_q8,  &r4_q8  };
        double sum_sq_q8 = 0.0, sum_sq_f64 = 0.0, sum_sq_ref = 0.0;

        for (int k = 0; k < 4; ++k) {
            for (size_t i = 0; i < GUARD_FLOATS; ++i) {
                if (rb[off[k] + i] != GUARD_NAN_BITS) rr.guard_corrupted_bytes += 4;
                if (rb[off[k] + GUARD_FLOATS + sz[k] + i] != GUARD_NAN_BITS) rr.guard_corrupted_bytes += 4;
            }
            for (size_t i = 0; i < sz[k]; ++i) {
                uint32_t bits = rb[off[k] + GUARD_FLOATS + i];
                if (bits == GUARD_NAN_BITS) rr.unwritten_count++;
                float gv = 0.0f;
                std::memcpy(&gv, &bits, 4);
                all_out.push_back(gv);
                if (std::isnan(gv)) { rr.nan_count++; continue; }
                if (std::isinf(gv)) { rr.inf_count++; continue; }
                double ef = std::fabs((double)gv - (*rf[k])[i]);
                double eq = std::fabs((double)gv - (*rq[k])[i]);
                if (ef > rr.max_abs_err_f64) rr.max_abs_err_f64 = ef;
                if (eq > rr.max_abs_err_q8)  rr.max_abs_err_q8  = eq;
                sum_sq_f64 += ef * ef;
                sum_sq_q8  += eq * eq;
                sum_sq_ref += (*rf[k])[i] * (*rf[k])[i];
            }
        }
        rr.output_hash = fnv1a_64(all_out.data(), all_out.size() * sizeof(float));
        double denom = (double)total_elems;
        rr.rms_err_f64 = std::sqrt(sum_sq_f64 / denom);
        rr.rms_err_q8  = std::sqrt(sum_sq_q8  / denom);
        rr.ref_rms     = std::sqrt(sum_sq_ref / denom);
        if (rr.ref_rms > 0.0) {
            rr.rel_max_err_q8  = rr.max_abs_err_q8  / rr.ref_rms;
            rr.rel_rms_err_q8  = rr.rms_err_q8      / rr.ref_rms;
            rr.rel_max_err_f64 = rr.max_abs_err_f64 / rr.ref_rms;
            rr.rel_rms_err_f64 = rr.rms_err_f64     / rr.ref_rms;
        }
        out.rows.push_back(rr);

        ggml_free(gctx);
        ggml_backend_buffer_free(cbuf);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return true;
}

bool load_gguf_tensor_raw(
    const std::string & path,
    const std::string & tensor_name,
    ggml_type expected_type,
    int64_t & out_M,
    int64_t & out_K,
    std::vector<uint8_t> & out_bytes)
{
    gguf_init_params params = { true, nullptr };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx) return false;
    int64_t tid = gguf_find_tensor(gctx, tensor_name.c_str());
    if (tid < 0 || gguf_get_tensor_type(gctx, tid) != expected_type) {
        gguf_free(gctx);
        return false;
    }
    const int64_t * ne = gguf_get_tensor_ne(gctx, tid);
    out_K = ne[0];
    out_M = ne[1];
    const size_t data_off = gguf_get_data_offset(gctx);
    const size_t t_off    = gguf_get_tensor_offset(gctx, tid);
    const size_t t_sz     = gguf_get_tensor_size(gctx, tid);
    gguf_free(gctx);

    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg((std::streamoff)(data_off + t_off), std::ios::beg);
    out_bytes.resize(t_sz);
    f.read((char *)out_bytes.data(), (std::streamsize)t_sz);
    return (bool)f;
}

bool write_json_report(
    const std::string & out_path,
    const std::vector<CaseResult> & results,
    const std::string & device_name,
    const std::string & fault_mode,
    const std::string & run_id,
    const std::string & vk_so_sha,
    const std::string & llama_so_sha,
    const std::string & model_fp,
    const std::string & model_sha,
    const std::string & draft_fp,
    const std::string & vk_env_str)
{
    std::ostringstream os;
    os << "{\n";
    os << "  \"tool\": \"vk_mulmat_check\",\n";
    os << "  \"schema_version\": 2,\n";
    os << "  \"run_id\": \"" << prov::json_escape(run_id) << "\",\n";
    os << "  \"device\": \"" << prov::json_escape(device_name) << "\",\n";
    os << "  \"provenance\": {\n";
    os << "    \"libggml_vulkan_sha256\": \"" << vk_so_sha << "\",\n";
    os << "    \"libllama_sha256\": \"" << llama_so_sha << "\",\n";
    os << "    \"model_gguf_fingerprint\": \"" << model_fp << "\",\n";
    os << "    \"model_gguf_sha256\": \"" << model_sha << "\",\n";
    os << "    \"drafter_gguf_fingerprint\": \"" << draft_fp << "\",\n";
    os << "    \"vk_env\": " << vk_env_str << "\n";
    os << "  },\n";
    os << "  \"fault_mode\": \"" << prov::json_escape(fault_mode) << "\",\n";
    os << "  \"corrupt_injected\": " << (fault_mode != "none" ? "true" : "false") << ",\n";
    os << "  \"cases\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto & c = results[i];
        os << "    {\n";
        os << "      \"name\": \"" << prov::json_escape(c.name) << "\",\n";
        os << "      \"type\": \"" << prov::json_escape(c.type) << "\",\n";
        os << "      \"kind\": \"" << prov::json_escape(c.kind) << "\",\n";
        os << "      \"M\": " << c.M << ", \"K\": " << c.K
           << ", \"b_offset_bytes\": " << c.b_offset_bytes
           << ", \"c_offset_bytes\": " << c.c_offset_bytes
           << ", \"total_blocks\": " << c.total_blocks
           << ", \"nonuniform_blocks\": " << c.nonuniform_blocks
           << ", \"input_corrupted_bytes\": " << c.input_corrupted_bytes << ",\n";
        os << "      \"rows\": [\n";
        for (size_t j = 0; j < c.rows.size(); ++j) {
            const auto & r = c.rows[j];
            char buf[1280];
            std::snprintf(buf, sizeof(buf),
                "        {\"n\": %d, \"max_abs_err_quant\": %.9g, \"rms_err_quant\": %.9g, "
                "\"rel_max_err_quant\": %.9g, \"rel_rms_err_quant\": %.9g, "
                "\"max_abs_err_f64\": %.9g, \"rms_err_f64\": %.9g, "
                "\"rel_max_err_f64\": %.9g, \"rel_rms_err_f64\": %.9g, \"ref_rms\": %.9g, "
                "\"nan_count\": %llu, \"inf_count\": %llu, \"unwritten_count\": %llu, "
                "\"guard_corrupted_bytes\": %llu, \"has_vs_narrow\": %s, "
                "\"vs_narrow_diff_count\": %llu, \"vs_narrow_max_ulp\": %u, "
                "\"vs_narrow_max_abs_err\": %.9g, \"has_vs_w17\": %s, "
                "\"vs_w17_diff_count\": %llu, \"vs_w17_max_ulp\": %u, "
                "\"vs_w17_max_abs_err\": %.9g, \"output_hash\": \"%016llx\"}%s\n",
                r.rows, r.max_abs_err_q8, r.rms_err_q8,
                r.rel_max_err_q8, r.rel_rms_err_q8,
                r.max_abs_err_f64, r.rms_err_f64,
                r.rel_max_err_f64, r.rel_rms_err_f64, r.ref_rms,
                (unsigned long long)r.nan_count, (unsigned long long)r.inf_count,
                (unsigned long long)r.unwritten_count, (unsigned long long)r.guard_corrupted_bytes,
                r.has_vs_narrow ? "true" : "false",
                (unsigned long long)r.vs_narrow_diff_count, r.vs_narrow_max_ulp,
                r.vs_narrow_max_abs_err,
                r.has_vs_w17 ? "true" : "false",
                (unsigned long long)r.vs_w17_diff_count, r.vs_w17_max_ulp,
                r.vs_w17_max_abs_err, (unsigned long long)r.output_hash,
                (j + 1 < c.rows.size() ? "," : ""));
            os << buf;
        }
        os << "      ]\n";
        os << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";

    if (out_path.empty() || out_path == "-") {
        std::cout << os.str() << std::flush;
        return (bool)std::cout;
    }
    std::ofstream f(out_path);
    if (!f) return false;
    f << os.str();
    f.flush();
    return (bool)f;
}

} // namespace

int main(int argc, char ** argv) {
    std::string backend_dir;
    std::string model_gguf;
    std::string model_sha256;
    std::string drafter_gguf;
    std::string out_json = "-";
    std::string fault_mode = "none";
    std::string run_id = "manual";
    int max_rows = 17;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--backend-dir" && i + 1 < argc) backend_dir = argv[++i];
        else if (a == "--model-gguf" && i + 1 < argc) model_gguf = argv[++i];
        else if (a == "--model-sha256" && i + 1 < argc) model_sha256 = argv[++i];
        else if (a == "--drafter-gguf" && i + 1 < argc) drafter_gguf = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--run-id" && i + 1 < argc) run_id = argv[++i];
        else if (a == "--max-rows" && i + 1 < argc) {
            char * end = nullptr;
            long v = std::strtol(argv[++i], &end, 10);
            if (!end || *end != '\0' || v < 1 || v > 32) {
                std::fprintf(stderr, "ERROR: invalid --max-rows\n");
                return 2;
            }
            max_rows = (int)v;
        }
        else if (a == "--corrupt") fault_mode = "corrupt";
        else if (a == "--fault" && i + 1 < argc) fault_mode = argv[++i];
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (fault_mode == "drop_tj") fault_mode = "drop_row_dmin";

    std::string vk_so_sha    = backend_dir.empty() ? "" : prov::sha256_file(backend_dir + "/libggml-vulkan.so");
    std::string llama_so_sha = backend_dir.empty() ? "" : prov::sha256_file(backend_dir + "/libllama.so");
    std::string model_fp     = model_gguf.empty() ? "" : prov::gguf_fingerprint_sha256(model_gguf);
    std::string draft_fp     = drafter_gguf.empty() ? "" : prov::gguf_fingerprint_sha256(drafter_gguf);
    std::string vk_env_str   = prov::vk_env_json(prov::collect_vk_env());

    if (!backend_dir.empty()) ggml_backend_load_all_from_path(backend_dir.c_str());
    else ggml_backend_load_all();

    ggml_backend_reg_t vk_reg = ggml_backend_reg_by_name("Vulkan");
    if (!vk_reg || ggml_backend_reg_dev_count(vk_reg) == 0) {
        std::fprintf(stderr, "ERROR: Vulkan backend/device not found\n");
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(vk_reg, 0);
    std::string dev_name = ggml_backend_dev_description(dev);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        std::fprintf(stderr, "ERROR: failed to init Vulkan backend\n");
        return 1;
    }

    std::fprintf(stderr, "vk_mulmat_check: device=%s max_rows=%d fault=%s run_id=%s\n",
                 dev_name.c_str(), max_rows, fault_mode.c_str(), run_id.c_str());

    struct ShapeSpec {
        const char * label;
        int64_t M;
        int64_t K;
        bool full_kinds;
    };

    const std::vector<ShapeSpec> q4k_shapes = {
        {"odd_33x256",       33,   256, true},
        {"odd_33x768",       33,   768, true},
        {"small_64x512",     64,   512, true},
        {"small_128x768",   128,   768, true},
        {"odd_129x1280",    129,  1280, true},
        {"odd_35x2304",      35,  2304, true},
        {"model_256x6656",      256,  6656, true},
        {"model_4096x6656",    4096,  6656, true},
        {"model_6656x4096",    6656,  4096, true},
        {"model_19968x6656",  19968,  6656, false},
        {"model_6656x19968",   6656, 19968, false},
        {"model_202048x6656", 202048, 6656, false},
    };

    std::vector<CaseResult> results;
    uint64_t seed_counter = 2001;

    for (const auto & sp : q4k_shapes) {
        std::vector<std::string> kinds = sp.full_kinds
            ? std::vector<std::string>{"random", "zeros_w", "zeros_x", "extreme", "uneven_scales", "offset_view"}
            : std::vector<std::string>{"random", "uneven_scales", "extreme"};
        if (std::string(sp.label) == "odd_129x1280") kinds.push_back("tie_boundary");

        for (const auto & kind : kinds) {
            bool is_off = (kind == "offset_view");
            // Alternate 4-byte (1 float) and 12-byte (3 float, non-vec4) B offsets + 12-byte C offset
            size_t b_off_f = is_off ? ((sp.M % 2 == 1) ? 1u : 3u) : 0u;
            size_t c_off_f = is_off ? 3u : 0u;

            std::vector<block_q4_K_local> W;
            std::vector<float> B;
            fill_q4k_weights(W, sp.M, sp.K, kind, seed_counter++);
            fill_activations(B, sp.K, max_rows, kind, seed_counter++);

            std::vector<double> ref_f64, ref_q8;
            compute_q4k_references(W.data(), B.data(), sp.M, sp.K, max_rows, ref_f64, ref_q8);

            CaseResult cr;
            cr.name = sp.label;
            cr.type = "q4_K";
            cr.kind = kind;
            cr.M = sp.M;
            cr.K = sp.K;

            bool fault_here = (std::string(sp.label) == "model_4096x6656" && kind == "random");
            if (!run_vulkan_case(backend, GGML_TYPE_Q4_K, W.data(), W.size() * sizeof(block_q4_K_local),
                                 B.data(), sp.M, sp.K, max_rows, is_off, b_off_f, c_off_f,
                                 fault_mode, fault_here, ref_f64, ref_q8, cr)) {
                ggml_backend_free(backend);
                return 1;
            }
            results.push_back(std::move(cr));
        }
    }

    // Shared-activation 3-op graph test
    {
        CaseResult cr;
        cr.name = "shared_act_256x6656";
        cr.type = "q4_K";
        cr.kind = "shared_act";
        cr.M = 256;
        cr.K = 6656;
        if (!run_shared_activation_case(backend, 256, 6656, max_rows, seed_counter++, cr)) {
            ggml_backend_free(backend);
            return 1;
        }
        results.push_back(std::move(cr));
    }

    if (!model_gguf.empty()) {
        const std::vector<std::string> real_tensors = {
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_down.weight",
            "blk.25.ffn_up.weight",
        };
        for (const auto & tname : real_tensors) {
            int64_t M = 0, K = 0;
            std::vector<uint8_t> raw;
            if (!load_gguf_tensor_raw(model_gguf, tname, GGML_TYPE_Q4_K, M, K, raw)) {
                std::fprintf(stderr, "ERROR: failed loading %s\n", tname.c_str());
                ggml_backend_free(backend);
                return 1;
            }
            std::vector<float> B;
            fill_activations(B, K, max_rows, "random", seed_counter++);
            std::vector<double> ref_f64, ref_q8;
            compute_q4k_references((const block_q4_K_local *)raw.data(), B.data(), M, K, max_rows, ref_f64, ref_q8);

            std::vector<uint8_t> gpu_raw = raw;
            if (tname == "blk.0.ffn_gate.weight") {
                block_q4_K_local * blks = reinterpret_cast<block_q4_K_local *>(gpu_raw.data());
                if (fault_mode == "scale10") {
                    float old_d = ggml_fp16_to_fp32(blks[0].d);
                    blks[0].d = ggml_fp32_to_fp16(old_d * 1.10f);
                    std::fprintf(stderr, "vk_mulmat_check: injected fault=scale10 on blk.0.ffn_gate.weight block 0 (d: %.6g -> %.6g)\n",
                                 old_d, ggml_fp16_to_fp32(blks[0].d));
                } else if (fault_mode == "drop_row_dmin") {
                    const int64_t nb_row = K / QK_K;
                    for (int64_t ib = 0; ib < nb_row; ++ib) blks[ib].dmin = ggml_fp32_to_fp16(0.0f);
                    std::fprintf(stderr, "vk_mulmat_check: injected fault=drop_row_dmin on blk.0.ffn_gate.weight row 0 (%lld blocks dmin=0; removes weight row 0 minimum/t_j term)\n",
                                 (long long)nb_row);
                }
            }

            CaseResult cr;
            cr.name = tname;
            cr.type = "q4_K";
            cr.kind = "real_ffn";
            cr.M = M;
            cr.K = K;
            if (!run_vulkan_case(backend, GGML_TYPE_Q4_K, gpu_raw.data(), gpu_raw.size(),
                                 B.data(), M, K, max_rows, false, 0, 0,
                                 "none", false, ref_f64, ref_q8, cr)) {
                ggml_backend_free(backend);
                return 1;
            }
            results.push_back(std::move(cr));
        }
    }

    const std::vector<ShapeSpec> bf16_shapes = {
        {"bf16_odd_33x256",       33,  256, true},
        {"drafter_1664x6656",   1664, 6656, true},
        {"drafter_256x6656",     256, 6656, true},
    };
    for (const auto & sp : bf16_shapes) {
        const std::vector<std::string> kinds = {"random", "zeros_w", "zeros_x", "extreme", "offset_view"};
        for (const auto & kind : kinds) {
            bool is_off = (kind == "offset_view");
            size_t b_off_f = is_off ? ((sp.M % 2 == 1) ? 1u : 3u) : 0u;
            size_t c_off_f = is_off ? 3u : 0u;
            std::vector<ggml_bf16_t> W;
            std::vector<float> B;
            fill_bf16_weights(W, sp.M, sp.K, kind, seed_counter++);
            fill_activations(B, sp.K, max_rows, kind, seed_counter++);
            std::vector<double> ref_f64, ref_bf16;
            compute_bf16_references(W.data(), B.data(), sp.M, sp.K, max_rows, ref_f64, ref_bf16);

            CaseResult cr;
            cr.name = sp.label;
            cr.type = "bf16";
            cr.kind = kind;
            cr.M = sp.M;
            cr.K = sp.K;
            if (!run_vulkan_case(backend, GGML_TYPE_BF16, W.data(), W.size() * sizeof(ggml_bf16_t),
                                 B.data(), sp.M, sp.K, max_rows, is_off, b_off_f, c_off_f,
                                 "none", false, ref_f64, ref_bf16, cr)) {
                ggml_backend_free(backend);
                return 1;
            }
            results.push_back(std::move(cr));
        }
    }

    if (!drafter_gguf.empty()) {
        const std::vector<std::string> drafter_tensors = {
            "blk.0.attn_conv_proj.weight",
            "selector_hidden.weight",
        };
        for (const auto & tname : drafter_tensors) {
            int64_t M = 0, K = 0;
            std::vector<uint8_t> raw;
            if (!load_gguf_tensor_raw(drafter_gguf, tname, GGML_TYPE_BF16, M, K, raw)) {
                std::fprintf(stderr, "ERROR: failed loading drafter tensor %s\n", tname.c_str());
                ggml_backend_free(backend);
                return 1;
            }
            std::vector<float> B;
            fill_activations(B, K, max_rows, "random", seed_counter++);
            std::vector<double> ref_f64, ref_bf16;
            compute_bf16_references((const ggml_bf16_t *)raw.data(), B.data(), M, K, max_rows, ref_f64, ref_bf16);

            CaseResult cr;
            cr.name = tname;
            cr.type = "bf16";
            cr.kind = "real_drafter_bf16";
            cr.M = M;
            cr.K = K;
            if (!run_vulkan_case(backend, GGML_TYPE_BF16, raw.data(), raw.size(),
                                 B.data(), M, K, max_rows, false, 0, 0,
                                 "none", false, ref_f64, ref_bf16, cr)) {
                ggml_backend_free(backend);
                return 1;
            }
            results.push_back(std::move(cr));
        }
    }

    // Appended in dedicated post-loops with a separate seed base so all original 85 v2 cases
    // keep byte-identical inputs and stock limits:
    //  1) mixed_uniform: mixed uniform/non-uniform rows per 64-row subgroup, period-4 blocks
    //     [a,b,c,d,a,b,c,d], single differing code in all 16 positions, row tails M>=2048 not div by 64,
    //     and short K at M>=2048.
    //  2) exact_pow2: exact power-of-two weights and activations (zero rounding error in any float order).
    //  3) shared_act_cross: shared activations across shader (M=4096) and column-group (M=256) paths.
    {
        const std::vector<ShapeSpec> mixed_shapes = {
            {"tail_2049x6656",   2049,  6656, false},
            {"tail_2111x6656",   2111,  6656, false},
            {"tail_4127x6656",   4127,  6656, false},
            {"short_k_2048x512", 2048,   512, false},
            {"odd_33x256",         33,   256, false},
            {"small_64x512",       64,   512, false},
            {"odd_129x1280",      129,  1280, false},
            {"odd_35x2304",        35,  2304, false},
            {"model_256x6656",    256,  6656, false},
            {"model_4096x6656",  4096,  6656, false},
            {"model_6656x4096",  6656,  4096, false},
            {"model_19968x6656", 19968, 6656, false},
            {"model_6656x19968",  6656, 19968, false},
        };
        uint64_t mixed_seed = 90001;
        for (const auto & sp : mixed_shapes) {
            std::vector<block_q4_K_local> W;
            std::vector<float> B;
            fill_q4k_weights(W, sp.M, sp.K, "mixed_uniform", mixed_seed++);
            fill_activations(B, sp.K, max_rows, "mixed_uniform", mixed_seed++);

            std::vector<double> ref_f64, ref_q8;
            compute_q4k_references(W.data(), B.data(), sp.M, sp.K, max_rows, ref_f64, ref_q8);

            CaseResult cr;
            cr.name = sp.label;
            cr.type = "q4_K";
            cr.kind = "mixed_uniform";
            cr.M = sp.M;
            cr.K = sp.K;
            if (!run_vulkan_case(backend, GGML_TYPE_Q4_K, W.data(), W.size() * sizeof(block_q4_K_local),
                                 B.data(), sp.M, sp.K, max_rows, false, 0, 0,
                                 "none", false, ref_f64, ref_q8, cr)) {
                ggml_backend_free(backend);
                return 1;
            }
            results.push_back(std::move(cr));
        }

        const std::vector<ShapeSpec> exact_shapes = {
            {"exact_pow2_2111x6656", 2111, 6656, false},
            {"exact_pow2_256x6656",   256, 6656, false},
        };
        for (const auto & sp : exact_shapes) {
            std::vector<block_q4_K_local> W;
            std::vector<float> B;
            fill_q4k_weights(W, sp.M, sp.K, "exact_pow2", mixed_seed++);
            fill_activations(B, sp.K, max_rows, "exact_pow2", mixed_seed++);

            std::vector<double> ref_f64, ref_q8;
            compute_q4k_references(W.data(), B.data(), sp.M, sp.K, max_rows, ref_f64, ref_q8);

            CaseResult cr;
            cr.name = sp.label;
            cr.type = "q4_K";
            cr.kind = "exact_pow2";
            cr.M = sp.M;
            cr.K = sp.K;
            if (!run_vulkan_case(backend, GGML_TYPE_Q4_K, W.data(), W.size() * sizeof(block_q4_K_local),
                                 B.data(), sp.M, sp.K, max_rows, false, 0, 0,
                                 "none", false, ref_f64, ref_q8, cr)) {
                ggml_backend_free(backend);
                return 1;
            }
            results.push_back(std::move(cr));
        }

        {
            CaseResult cr;
            cr.name = "shared_act_cross_4096_256x6656";
            cr.type = "q4_K";
            cr.kind = "shared_act_cross";
            cr.M = 4096;
            cr.K = 6656;
            if (!run_shared_activation_cross_path_case(backend, 4096, 256, 6656, max_rows, mixed_seed++, cr)) {
                ggml_backend_free(backend);
                return 1;
            }
            results.push_back(std::move(cr));
        }
    }

    if (!write_json_report(out_json, results, dev_name, fault_mode, run_id,
                           vk_so_sha, llama_so_sha, model_fp, model_sha256, draft_fp, vk_env_str)) {
        std::fprintf(stderr, "ERROR: failed writing JSON output to %s\n", out_json.c_str());
        ggml_backend_free(backend);
        return 1;
    }

    bool any_bad = false;
    for (const auto & c : results) {
        if (c.input_corrupted_bytes > 0) any_bad = true;
        for (const auto & r : c.rows) {
            if (r.nan_count > 0 || r.inf_count > 0 || r.unwritten_count > 0 || r.guard_corrupted_bytes > 0) {
                any_bad = true;
            }
        }
    }

    ggml_backend_free(backend);
    return any_bad ? 1 : 0;
}

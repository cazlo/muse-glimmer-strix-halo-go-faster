#define NOCPP
#include <stdint.h>
#include <aie_api/aie.hpp>

// Full-K accumulating 32-core AIE2P W4A4 G=256 kernel for XDNA2 (NPU2).
// - Tile size: 64x64 INT4 nibbles (2048 B per tile) -> 4 tiles per G=256 group.
// - Scale tiles: 16 groups * 64 bf16 scales = 1024 bf16 = 2048 B (same ObjectFifo).
// - Inner MAC: aie::mmul<8, 8, 8, int8_t, int8_t, acc32> with aie::unpack(int4)
//   into 16-bit group accumulators (max |sum_256(-8*-8)| = 16,384 <= 32,767).
// - Scale epilogue: native 16-lane bf16 -> accfloat -> fp32 accumulation into C.

alignas(64) static int16_t  g_c_blk[64 * 64];
alignas(64) static bfloat16 g_sa_buf[1024]; // 16 groups * 64 bf16 = 2048 B
alignas(64) static bfloat16 g_sw_buf[1024]; // 16 groups * 64 bf16 = 2048 B
static int32_t g_phase = 0;
static int32_t g_sub   = 0;
static int32_t g_grp   = 0;

static __attribute__((noinline)) void copy_scales_impl(const int8_t *__restrict pA_sc, const int8_t *__restrict pB_sc) {
    const bfloat16 *__restrict sa = reinterpret_cast<const bfloat16 *>(pA_sc);
    const bfloat16 *__restrict sw = reinterpret_cast<const bfloat16 *>(pB_sc);
    for (unsigned i = 0; i < 1024 / 32; ++i) {
        aie::store_v(g_sa_buf + i * 32, aie::load_v<32>(sa + i * 32));
        aie::store_v(g_sw_buf + i * 32, aie::load_v<32>(sw + i * 32));
    }
}

static __attribute__((noinline)) void zero_c_blk_impl() {
    const aie::vector<int16_t, 32> z = aie::zeros<int16_t, 32>();
    for (unsigned i = 0; i < (64 * 64) / 32; ++i) {
        aie::store_v(g_c_blk + i * 32, z);
    }
}

static __attribute__((noinline)) void mac_w4a4_64_impl(const int8_t *__restrict pA_bytes, const int8_t *__restrict pB_bytes) {
    constexpr unsigned rowA = 8, colA = 8, colB = 8, TB = 32;
    using MMUL = aie::mmul<8, 8, 8, int8_t, int8_t, acc32>;
    int16_t *__restrict pC = g_c_blk;
    for (unsigned z = 0; z < rowA; z += 2) {
        int16_t *__restrict pC1 = pC + (z * colB) * 64;
        int16_t *__restrict pC2 = pC + ((z + 1) * colB) * 64;
        for (unsigned j = 0; j < colB; j += 2) {
            const int8_t *__restrict pA1 = pA_bytes + (z * colA) * TB;
            const int8_t *__restrict pA2 = pA_bytes + ((z + 1) * colA) * TB;
            const int8_t *__restrict pB1 = pB_bytes + j * TB;
            const int8_t *__restrict pB2 = pB_bytes + (j + 1) * TB;

            MMUL C00(aie::load_v<64>(pC1));
            MMUL C01(aie::load_v<64>(pC1 + 64));
            MMUL C10(aie::load_v<64>(pC2));
            MMUL C11(aie::load_v<64>(pC2 + 64));

            #pragma clang loop unroll(full)
            for (unsigned i = 0; i < colA; ++i) {
                aie::vector<int8_t, 64> A0 = aie::unpack(aie::load_v<64>(reinterpret_cast<const int4 *>(pA1))); pA1 += TB;
                aie::vector<int8_t, 64> A1 = aie::unpack(aie::load_v<64>(reinterpret_cast<const int4 *>(pA2))); pA2 += TB;
                aie::vector<int8_t, 64> B0 = aie::unpack(aie::load_v<64>(reinterpret_cast<const int4 *>(pB1))); pB1 += TB * colB;
                aie::vector<int8_t, 64> B1 = aie::unpack(aie::load_v<64>(reinterpret_cast<const int4 *>(pB2))); pB2 += TB * colB;
                C00.mac(A0, B0); C01.mac(A0, B1); C10.mac(A1, B0); C11.mac(A1, B1);
            }
            aie::store_v(pC1, C00.template to_vector<int16_t>()); pC1 += 64;
            aie::store_v(pC1, C01.template to_vector<int16_t>()); pC1 += 64;
            aie::store_v(pC2, C10.template to_vector<int16_t>()); pC2 += 64;
            aie::store_v(pC2, C11.template to_vector<int16_t>()); pC2 += 64;
        }
    }
}

static __attribute__((noinline)) void scale_accum_f32_impl(float *__restrict pC_out, int32_t grp_in_chunk) {
    const bfloat16 *__restrict sa_base = g_sa_buf + grp_in_chunk * 64;
    const bfloat16 *__restrict sw_base = g_sw_buf + grp_in_chunk * 64;
    for (unsigned mr = 0; mr < 8; ++mr) {
        for (unsigned nr = 0; nr < 8; ++nr) {
            const int16_t *__restrict pI = g_c_blk + (mr * 8 + nr) * 64;
            float *__restrict pO = pC_out + (mr * 8 + nr) * 64;
            aie::vector<bfloat16, 8> sw8 = aie::load_v<8>(sw_base + nr * 8);
            aie::vector<bfloat16, 16> sw16 = aie::concat(sw8, sw8);
            #pragma clang loop unroll(full)
            for (unsigned rr = 0; rr < 8; rr += 2) {
                aie::vector<bfloat16, 16> vi = aie::to_float<bfloat16>(aie::load_v<16>(pI + rr * 8));
                aie::vector<bfloat16, 8> sa0 = aie::broadcast<bfloat16, 8>(sa_base[mr * 8 + rr]);
                aie::vector<bfloat16, 8> sa1 = aie::broadcast<bfloat16, 8>(sa_base[mr * 8 + rr + 1]);
                aie::vector<bfloat16, 16> sc = aie::mul(sw16, aie::concat(sa0, sa1)).template to_vector<bfloat16>();
                aie::accum<accfloat, 16> acc(aie::load_v<16>(pO + rr * 8));
                aie::store_v(pO + rr * 8, aie::mac(acc, vi, sc).template to_vector<float>());
            }
        }
    }
}

extern "C" {

void zero_f32(float *__restrict pC) {
    g_phase = 0;
    g_sub   = 0;
    g_grp   = 0;
    const aie::vector<float, 16> z = aie::zeros<float, 16>();
    for (unsigned i = 0; i < (64 * 64) / 16; ++i) {
        aie::store_v(pC + i * 16, z);
    }
}

void step_iu4_tile(const int8_t *__restrict pA, const int8_t *__restrict pB, float *__restrict pC) {
    if (g_phase == 0) {
        copy_scales_impl(pA, pB);
        g_phase = 1;
        g_sub   = 0;
        g_grp   = 0;
        return;
    }
    if (g_sub == 0) {
        zero_c_blk_impl();
    }
    mac_w4a4_64_impl(pA, pB);
    if (++g_sub == 4) {
        scale_accum_f32_impl(pC, g_grp++);
        g_sub = 0;
        if (g_grp == 16) {
            g_phase = 0;
        }
    }
}

} // extern "C"

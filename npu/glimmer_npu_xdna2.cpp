#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

namespace {

struct xdna2_op_ctx {
    xrt::hw_context ctx;
    xrt::kernel     kernel;
    xrt::bo         bo_instr;
    size_t          instr_words = 0;
    xrt::bo         bo_A;
    xrt::bo         bo_C[2]; // slot 0 = gate/down, slot 1 = up
    void *          ptr_A    = nullptr;
    void *          ptr_C[2] = { nullptr, nullptr };
    int             gid_B    = 0;
};

struct xdna2_state {
    std::unique_ptr<xrt::device> dev;
    xdna2_op_ctx gate_up; // 256 x 6656 x 19968
    xdna2_op_ctx down;    // 256 x 19968 x 6656
    bool ready = false;
};

static xdna2_state g_npu;
static std::mutex  g_npu_mtx;

static std::vector<uint32_t> load_insts(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t sz = (size_t) f.tellg();
    f.seekg(0);
    std::vector<uint32_t> v(sz / 4);
    f.read(reinterpret_cast<char *>(v.data()), sz);
    return v;
}

static bool init_op(xdna2_op_ctx & op, const std::string & dir, const std::string & name,
                    size_t szA, size_t szC, int n_c_slots) {
    try {
        auto xclbin = xrt::xclbin(dir + "/" + name + ".xclbin");
        auto uuid   = g_npu.dev->register_xclbin(xclbin);
        op.ctx      = xrt::hw_context(*g_npu.dev, uuid);
        op.kernel   = xrt::kernel(op.ctx, "MLIR_AIE");

        auto insts = load_insts(dir + "/" + name + "_insts.bin");
        if (insts.empty()) {
            fprintf(stderr, "[npu] failed to load %s/%s_insts.bin\n", dir.c_str(), name.c_str());
            return false;
        }
        op.instr_words = insts.size();
        op.bo_instr = xrt::bo(*g_npu.dev, insts.size() * 4, XCL_BO_FLAGS_CACHEABLE, op.kernel.group_id(1));
        memcpy(op.bo_instr.map(), insts.data(), insts.size() * 4);
        op.bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        op.bo_A  = xrt::bo(*g_npu.dev, szA, xrt::bo::flags::host_only, op.kernel.group_id(3));
        op.ptr_A = op.bo_A.map();
        op.gid_B = op.kernel.group_id(4);
        for (int s = 0; s < n_c_slots; ++s) {
            op.bo_C[s]  = xrt::bo(*g_npu.dev, szC, xrt::bo::flags::host_only, op.kernel.group_id(5));
            op.ptr_C[s] = op.bo_C[s].map();
        }
        return true;
    } catch (const std::exception & e) {
        fprintf(stderr, "[npu] init_op(%s) exception: %s\n", name.c_str(), e.what());
        return false;
    }
}

struct weight_bo_holder {
    xrt::bo bo;
    void *  ptr = nullptr;
};

} // namespace

extern "C" {

int glimmer_npu_init(const char * xclbin_dir) {
    std::lock_guard<std::mutex> lk(g_npu_mtx);
    if (g_npu.ready) return 0;
    if (!xclbin_dir || xclbin_dir[0] == '\0') return -1;
    try {
        g_npu.dev = std::make_unique<xrt::device>(0);
    } catch (const std::exception & e) {
        fprintf(stderr, "[npu] xrt::device(0) failed: %s\n", e.what());
        return -2;
    }
    // gate_up: K=6656 (K_grps=26, scale_tiles=2, tiles_per_nt=106), N=19968 (N_tiles=39)
    const size_t szA_gu = 4ULL * 106ULL * 2048ULL;
    const size_t szC_gu = 256ULL * 19968ULL * sizeof(float);
    // down: K=19968 (K_grps=78, scale_tiles=5, tiles_per_nt=317), N=6656 (N_tiles=13)
    const size_t szA_dn = 4ULL * 317ULL * 2048ULL;
    const size_t szC_dn = 256ULL * 6656ULL * sizeof(float);

    std::string dir(xclbin_dir);
    if (!init_op(g_npu.gate_up, dir, "gate_up_256_iu4", szA_gu, szC_gu, 2)) return -3;
    if (!init_op(g_npu.down,    dir, "down_256_iu4",    szA_dn, szC_dn, 1)) return -4;

    g_npu.ready = true;
    return 0;
}

void glimmer_npu_get_io(void ** a_gu, void ** a_dn, void ** c_gate, void ** c_up, void ** c_down) {
    if (a_gu)   *a_gu   = g_npu.gate_up.ptr_A;
    if (a_dn)   *a_dn   = g_npu.down.ptr_A;
    if (c_gate) *c_gate = g_npu.gate_up.ptr_C[0];
    if (c_up)   *c_up   = g_npu.gate_up.ptr_C[1];
    if (c_down) *c_down = g_npu.down.ptr_C[0];
}

void * glimmer_npu_alloc_weight(int is_down, size_t bytes, void ** out_ptr) {
    if (!g_npu.ready) return nullptr;
    try {
        int gid = is_down ? g_npu.down.gid_B : g_npu.gate_up.gid_B;
        auto * h = new weight_bo_holder();
        h->bo  = xrt::bo(*g_npu.dev, bytes, xrt::bo::flags::host_only, gid);
        h->ptr = h->bo.map();
        if (out_ptr) *out_ptr = h->ptr;
        return h;
    } catch (const std::exception & e) {
        fprintf(stderr, "[npu] alloc_weight(%zu) failed: %s\n", bytes, e.what());
        return nullptr;
    }
}

void glimmer_npu_sync_weight(void * handle) {
    if (!handle) return;
    auto * h = reinterpret_cast<weight_bo_holder *>(handle);
    h->bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

void glimmer_npu_free_weight(void * handle) {
    if (!handle) return;
    delete reinterpret_cast<weight_bo_holder *>(handle);
}

int glimmer_npu_run(int is_down, void * w_handle, int out_slot, int sync_a) {
    if (!g_npu.ready || !w_handle) return -1;
    xdna2_op_ctx & op = is_down ? g_npu.down : g_npu.gate_up;
    auto * wb = reinterpret_cast<weight_bo_holder *>(w_handle);
    try {
        if (sync_a) {
            op.bo_A.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        auto run = op.kernel(3, op.bo_instr, op.instr_words, op.bo_A, wb->bo, op.bo_C[out_slot]);
        run.wait();
        op.bo_C[out_slot].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "[npu] run failed: %s\n", e.what());
        return -2;
    }
}

} // extern "C"

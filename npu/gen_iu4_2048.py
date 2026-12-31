#!/usr/bin/env python3
"""IRON (mlir-aie) generator for 32-core AIE2P full-K W4A4 G=256 FFN GEMM on XDNA2 (NPU2).

Generates MLIR for M=256, given K and N (e.g. gate/up K=6656 N=19968, down K=19968 N=6656).
Each 2048-byte ObjectFifo element carries either:
  - one 16-group bf16 scale chunk (16 * 64 bf16 = 2048 B), or
  - one 64x64 INT4 nibble data tile (2048 B), 4 data tiles per G=256 group.
"""

import argparse
import numpy as np
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.placers import SequentialPlacer
from aie.iron.device import NPU2, Tile
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern


def build(K: int, N: int, obj: str) -> None:
    M, m, k, n = 256, 64, 64, 64
    n_rows, n_cols = 4, 8
    K_grps = K // 256
    N_tiles = N // (n_cols * n)
    n_scale_tiles = (K_grps + 15) // 16
    tiles_per_nt = K_grps * 4 + n_scale_tiles
    TB = 2048

    T_tile = np.ndarray[(TB,), np.dtype[np.int8]]
    C_tile = np.ndarray[(m * n,), np.dtype[np.float32]]
    C_col  = np.ndarray[(n_rows * m * n,), np.dtype[np.float32]]

    A_buf = np.ndarray[(n_rows * tiles_per_nt * TB,), np.dtype[np.int8]]
    B_buf = np.ndarray[(n_cols * N_tiles * tiles_per_nt * TB,), np.dtype[np.int8]]
    C_buf = np.ndarray[(n_cols * N_tiles * n_rows * m * n,), np.dtype[np.float32]]

    zero_f32_k = Kernel("zero_f32", obj, [C_tile])
    step_k     = Kernel("step_iu4_tile", obj, [T_tile, T_tile, C_tile])

    a_in, a_mem = [], []
    for r in range(n_rows):
        f = ObjectFifo(T_tile, name=f"inA_{r}", depth=2)
        a_in.append(f)
        a_mem.append(f.cons().forward(name=f"memA_{r}", depth=2, placement=Tile(r, 1)))

    b_in, b_mem = [], []
    for c in range(n_cols):
        f = ObjectFifo(T_tile, name=f"inB_{c}", depth=2)
        b_in.append(f)
        b_mem.append(f.cons().forward(name=f"memB_{c}", depth=2, placement=Tile(c, 1)))

    c_out = []
    c_core = [[None] * n_cols for _ in range(n_rows)]
    for c in range(n_cols):
        f = ObjectFifo(C_col, name=f"outC_{c}", depth=2)
        joins = f.prod().join(
            [r * m * n for r in range(n_rows)],
            placement=Tile(c, 1),
            depths=[1] * n_rows,
            obj_types=[C_tile] * n_rows,
            names=[f"coreC_{r}_{c}" for r in range(n_rows)],
        )
        c_out.append(f)
        for r in range(n_rows):
            c_core[r][c] = joins[r]

    def core_body(of_a, of_b, of_c, z_f32, step):
        for _ in range_(N_tiles):
            elem_c = of_c.acquire(1)
            z_f32(elem_c)
            for _ in range_(tiles_per_nt):
                ea = of_a.acquire(1)
                eb = of_b.acquire(1)
                step(ea, eb, elem_c)
                of_a.release(1)
                of_b.release(1)
            of_c.release(1)

    workers = []
    for c in range(n_cols):
        for r in range(n_rows):
            workers.append(Worker(
                core_body,
                fn_args=[a_mem[r].cons(), b_mem[c].cons(), c_core[r][c].prod(), zero_f32_k, step_k],
                placement=Tile(c, r + 2),
            ))

    rt = Runtime()
    with rt.sequence(A_buf, B_buf, C_buf) as (A, B, C):
        rt.start(*workers)
        max_nt = max(1, (4 * 1024 * 1024) // (tiles_per_nt * TB))
        c_col_elems = n_rows * m * n
        nt_off = 0
        while nt_off < N_tiles:
            nt_cnt = min(max_nt, N_tiles - nt_off)
            tg = rt.task_group()
            for r in range(n_rows):
                tap_a = TensorAccessPattern(
                    (n_rows * tiles_per_nt * TB,),
                    offset=r * tiles_per_nt * TB,
                    sizes=[nt_cnt, 1, tiles_per_nt, TB],
                    strides=[0, TB, TB, 1],
                )
                rt.fill(a_in[r].prod(), A, tap=tap_a, task_group=tg, placement=Tile(r, 0))
            for c in range(n_cols):
                tap_b = TensorAccessPattern(
                    (n_cols * N_tiles * tiles_per_nt * TB,),
                    offset=(c * N_tiles + nt_off) * tiles_per_nt * TB,
                    sizes=[1, nt_cnt, tiles_per_nt, TB],
                    strides=[0, tiles_per_nt * TB, TB, 1],
                )
                rt.fill(b_in[c].prod(), B, tap=tap_b, task_group=tg, placement=Tile(c, 0))
            for c in range(n_cols):
                tap_c = TensorAccessPattern(
                    (n_cols * N_tiles * c_col_elems,),
                    offset=(c * N_tiles + nt_off) * c_col_elems,
                    sizes=[1, nt_cnt, c_col_elems // 512, 512],
                    strides=[0, c_col_elems, 512, 1],
                )
                rt.drain(c_out[c].cons(), C, tap=tap_c, task_group=tg, wait=True, placement=Tile(c, 0))
            rt.finish_task_group(tg)
            nt_off += nt_cnt

    print(Program(NPU2(), rt).resolve_program(SequentialPlacer()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-K", type=int, required=True)
    ap.add_argument("-N", type=int, required=True)
    ap.add_argument("--obj", type=str, required=True)
    args = ap.parse_args()
    build(args.K, args.N, args.obj)

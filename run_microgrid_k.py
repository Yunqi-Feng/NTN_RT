# -*- coding: utf-8 -*-
"""微网格包络 K 因子:正式扫描点集的子集,206°,10–90°

每个点做一次 FastSolver 求解(S2,2e6 采样,max_depth 4,绕射全开,种子 42,同正式扫描),
然后:
  1. 路径级 K(LOS 点):直射径 / 其余,分别用 2x2 双极化求和(= 正式扫描的 K_path)、
     单极化 VV、圆极化共极化 RR(microgrid 文件头)的逐径功率。
  2. 时延格 K(LOS 点):首达径后 0–11.72 ns 内的径 / 其余(与正式扫描 PDP 首格同宽),同样三种极化。
  3. 包络 K(LOS 与 NLOS 点都有):microgrid.field 在 15 × 15、边长 2 m 的水平网格上合成
     窄带场,5 层高度偏移 −0.5…+0.5 m(UE 1.0–2.0 m),共 1125 点;Greenstein 矩估计。
       K_env_h   只用 1.5 m 那一层(225 点)—— 行人在水平面内移动的情形;直射径与地面反射
                 的水平波矢相同,两者相对相位在这一层上恒定,地面反射被当成"不变"分量
       K_env_3d  全部 5 层(1125 点)—— 竖直方向让两径相位变化,地面反射被当成起伏分量
     各给 VV 与 RR,带半分法方差;另存每层平均功率(看两径干涉随高度的变化)。
点集:验证点集每区前 1000 点里再取前 334 点(三区共 1002 点,嵌套子集),方位 206°。

【项目索引】
  所属    5. LSP 与 38.811 对比(K 因子,包络定义)
  输入    xml/Paris1_bdtopo_s2/(场景)、results/formal/S2_s42_az206_el*.npz(点集)
  输出    results/microgrid/mgk_el{10..90}.npz;日志 results/microgrid/run.log
  依赖    fast_solver、microgrid、analyze_formal_sweep、validation
  运行    python run_microgrid_k.py              # 全部 9 个仰角,已有文件的仰角跳过
          python run_microgrid_k.py --n 20       # 每区 20 点的冒烟测试(写 _smoke 文件)
  状态    2026-12-01 新建
"""
import os
import sys
import time
import argparse
import ctypes
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validation as V                     # noqa
import analyze_formal_sweep as AF          # noqa
import microgrid as MG                     # noqa
from fast_solver import FastSolver         # noqa

OUT = os.path.join(V.ROOT, "results", "microgrid")
ELS = [10, 20, 30, 40, 50, 60, 70, 80, 90]
DZ = (-0.5, -0.25, 0.0, 0.25, 0.5)
N_SIDE, A_GRID = 15, 2.0
TAP_NS = 1500.0 / 128
POLS = ("dual", "VV", "RR")


def keep_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def path_pol_power(A, w):
    """逐径功率:dual(四项和)、VV、RR"""
    w_rx, w_tx = w
    rr = np.einsum("i,ijp,j->p", w_rx, A, w_tx)
    return {"dual": np.sum(np.abs(A) ** 2, axis=(0, 1)), "VV": np.abs(A[0, 0]) ** 2, "RR": np.abs(rr) ** 2}


def kdb(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.clip(10 * np.log10(num / den), -60, 80)) if den > 0 else 80.0


def main(n_per):
    keep_awake()
    os.makedirs(OUT, exist_ok=True)
    lam = MG.C0 / V.FREQ
    off = MG.offsets(N_SIDE, A_GRID, DZ)
    n_l = N_SIDE * N_SIDE
    mid = DZ.index(0.0)
    S = FastSolver(V.SCENES["S2"], freq_hz=V.FREQ, proxy_km=V.PROXY, samples=V.SAMPLES,
                   edge_diffraction=True, seed=42)
    f0 = AF.load("S2", 42, AF.AZ_REF, 10)
    reg = f0["region"]
    idx = np.concatenate([np.flatnonzero(reg == r)[:n_per] for r in (0, 1, 2)])
    UE = np.c_[f0["px"][idx], f0["py"][idx]]

    # RR 的接收权重:由 90° 一个 LOS 点的直射径定(全部点都是 LOS)
    d = S.solve([UE[0, 0], UE[0, 1], 1.5], 90.0, AF.AZ_REF)
    lp = (d["inter"] == 0).all(axis=0)
    w = MG.rx_weights(d["A"][:, :, np.flatnonzero(lp)[0]])
    chk = path_pol_power(d["A"][:, :, lp], w)
    print("RR 权重:w_rx = %s;直射径 RR/dual 功率比 %.3f(应为 0.5:双极化求和是单端口的 2 倍)"
          % (np.round(w[0], 3), chk["RR"].sum() / chk["dual"].sum()), flush=True)

    tag = "_smoke" if n_per < 334 else ""
    for el in ELS:
        fn = os.path.join(OUT, "mgk_el%02d%s.npz" % (el, tag))
        if os.path.exists(fn):
            print("跳过 %d°(已有)" % el, flush=True)
            continue
        n = len(idx)
        res = {k: np.full(n, np.nan) for k in
               ["los", "n_paths", "t"]
               + ["kpath_" + p for p in POLS] + ["ktap_" + p for p in POLS]
               + ["kenvh_" + p for p in ("VV", "RR")] + ["kenv3_" + p for p in ("VV", "RR")]
               + ["vkenvh_" + p for p in ("VV", "RR")] + ["vkenv3_" + p for p in ("VV", "RR")]}
        layer = {p: np.full((n, len(DZ)), np.nan) for p in ("VV", "RR")}
        t0 = time.time()
        for j in range(n):
            ts = time.time()
            d = S.solve([UE[j, 0], UE[j, 1], 1.5], float(el), AF.AZ_REF)
            if d["A"].shape[-1] == 0:
                continue
            lp = (d["inter"] == 0).all(axis=0)
            res["los"][j] = float(lp.any())
            res["n_paths"][j] = d["A"].shape[-1]
            pp = path_pol_power(d["A"], w)
            if lp.any():
                ex = (d["tau"] - d["tau"].min()) * 1e9
                tap = ex < TAP_NS
                for p in POLS:
                    res["kpath_" + p][j] = kdb(pp[p][lp].sum(), pp[p][~lp].sum())
                    res["ktap_" + p][j] = kdb(pp[p][tap].sum(), pp[p][~tap].sum())
            F = MG.field(d["A"], d["theta_t"], d["phi_t"], off, lam)
            G = MG.pol_power(F, w)
            for p in ("VV", "RR"):
                g = G[p]
                kh, vh = MG.k_with_var(g[mid * n_l:(mid + 1) * n_l])
                k3, v3 = MG.k_with_var(g)
                res["kenvh_" + p][j], res["vkenvh_" + p][j] = kh, vh
                res["kenv3_" + p][j], res["vkenv3_" + p][j] = k3, v3
                layer[p][j] = 10 * np.log10(g.reshape(len(DZ), n_l).mean(1))
            res["t"][j] = time.time() - ts
            if (j + 1) % 100 == 0 or j + 1 == n:
                el_t = time.time() - t0
                print("  %2d°  %4d/%d  %.1f min(剩约 %.1f min)  %.2f s/点"
                      % (el, j + 1, n, el_t / 60, el_t / (j + 1) * (n - j - 1) / 60, el_t / (j + 1)), flush=True)
        np.savez(fn, idx=idx, px=UE[:, 0], py=UE[:, 1], region=reg[idx], elev=el, azim=AF.AZ_REF,
                 dz=np.array(DZ), n_side=N_SIDE, a_grid=A_GRID, tap_ns=TAP_NS, w_rx=w[0], w_tx=w[1],
                 layer_VV=layer["VV"], layer_RR=layer["RR"], **res)
        print("已存 %s(%.1f min)" % (fn, (time.time() - t0) / 60), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=334)
    a = ap.parse_args()
    main(a.n)

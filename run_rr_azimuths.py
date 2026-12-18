# -*- coding: utf-8 -*-
"""路径级 K 的极化版本(双极化、VV、RHCP),8 个方位,R1+R2 的 LOS 点,S2,2e6 射线

目的:fig29 的 RHCP 曲线原来只有 206°(run_microgrid_exact.py 的中心阵元,2e5 射线);
这里补到正式扫描的 8 个方位、同样的 2e6 射线,与双极化曲线同点集、同射线数。
测时(scene_audit/probe_rr_timing.py):每点约 0.3 s;2e5 射线的个别点与 2e6 差 7–16 dB,所以用 2e6。

每个 (方位, 仰角):正式扫描 S2 种子 42 判为 LOS 的 R1+R2 点(analyze_formal_sweep.los_of),
单阵元 VH 两端,只读 a 与 tau(不读 interactions,见 run_microgrid_exact 的显存问题)。
直射径识别:时延 = 代理距离 / c(±10 ps)且双极化功率 = 自由空间值(±0.5 dB)。
  K_path_p = 直射径功率 / 其余径功率,p = dual(2x2 四项和)、VV、RR(两端 RHCP 共极化)
  K_tap_p  = 首达后 0–11.72 ns 内 / 其余
RR 权重由 90° 一个点的直射径定(microgrid.rx_weights),所有方位、仰角共用。
90° 只有 206°(同正式扫描)。

【项目索引】
  所属    5. LSP 与 38.811 对比(K 因子)
  输入    xml/Paris1_bdtopo_s2/(场景)、results/formal/S2_s42_az*_el*.npz(点集与 LOS 判定)
  输出    results/rr_az/rr_az{az}_el{el}.npz;日志 results/rr_az/run.log
  依赖    fast_solver、microgrid、analyze_formal_sweep、validation
  运行    python run_rr_azimuths.py            # 全部,已有文件跳过
          python run_rr_azimuths.py --n 5      # 冒烟:每格 5 点,写 _smoke 文件
  状态    2026-12-01 新建
"""
import os
import sys
import time
import ctypes
import argparse
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validation as V                     # noqa
import analyze_formal_sweep as AF          # noqa
import microgrid as MG                     # noqa
from fast_solver import FastSolver         # noqa
import drjit as dr                         # noqa

OUT = os.path.join(V.ROOT, "results", "rr_az")
ELS = [10, 20, 30, 40, 50, 60, 70, 80, 90]
TAP_NS = 1500.0 / 128
POLS = ("dual", "VV", "RR")


def keep_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


class Solver:
    def __init__(self):
        self.S = FastSolver(V.SCENES["S2"], freq_hz=V.FREQ, proxy_km=V.PROXY, samples=V.SAMPLES,
                            edge_diffraction=True, seed=42, clean_every=0)
        self.lam = MG.C0 / V.FREQ
        self.g0 = 2 * (self.lam / (4 * np.pi * self.S.proxy_m)) ** 2
        self.n = 0

    def solve(self, ue, el, az):
        S = self.S
        S.scene.transmitters["tx"].position = [float(v) for v in ue]
        S.scene.receivers["rx"].position = S._sat(ue, el, az)
        p = S.solver(S.scene, **dict(S.cfg, seed=42))
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        del p
        self.n += 1
        dr.flush_malloc_cache()
        if self.n % 200 == 0:
            dr.flush_kernel_cache()
        A = a[0, :, 0, :, :, 0]                                  # [rx_pol, tx_pol, path]
        tau = np.asarray(tau)
        t = tau.reshape(-1, tau.shape[-1])[0]
        assert t.shape[0] == A.shape[-1], (tau.shape, A.shape)
        v = np.sum(np.abs(A) ** 2, axis=(0, 1)) > 0
        A, t = A[:, :, v], t[v]
        Pd = np.sum(np.abs(A) ** 2, axis=(0, 1))
        los = (np.abs(t - S.proxy_m / MG.C0) < 1e-11) & (np.abs(10 * np.log10(Pd / self.g0)) < 0.5)
        return A, t, los


def kdb(num, den):
    if den <= 0:
        return 80.0
    return float(np.clip(10 * np.log10(max(num, 1e-300) / den), -60, 80))


def one(X, ue, el, az, w):
    A, t, los = X.solve(ue, el, az)
    r = {"n_paths": float(A.shape[-1]), "n_los": float(los.sum())}
    if los.sum() != 1:
        return r
    pp = {"dual": np.sum(np.abs(A) ** 2, axis=(0, 1)), "VV": np.abs(A[0, 0]) ** 2,
          "RR": np.abs(np.einsum("i,ijp,j->p", w[0], A, w[1])) ** 2}
    tap = (t - t.min()) * 1e9 < TAP_NS
    for p, v in pp.items():
        r["kpath_" + p] = kdb(v[los].sum(), v[~los].sum())
        r["ktap_" + p] = kdb(v[tap].sum(), v[~tap].sum())
    return r


def main(n_cap):
    keep_awake()
    os.makedirs(OUT, exist_ok=True)
    X = Solver()
    f0 = AF.load("S2", 42, AF.AZ_REF, 10)
    A, t, los = X.solve([f0["px"][0], f0["py"][0], 1.5], 90.0, AF.AZ_REF)
    assert los.sum() == 1, "90° 直射径识别失败:%d" % los.sum()
    L = A[:, :, np.flatnonzero(los)[0]]
    w = MG.rx_weights(L)
    rr = abs(np.einsum("i,ij,j->", w[0], L, w[1])) ** 2 / np.sum(np.abs(L) ** 2)
    print("RR 权重 w_rx = %s;直射径 RR / dual = %.3f(应为 0.5)" % (np.round(w[0], 3), rr), flush=True)
    assert abs(rr - 0.5) < 0.01

    tag = "_smoke" if n_cap else ""
    jobs = []
    for el in ELS:
        for az in ([AF.AZ_REF] if el == 90 else AF.AZIMS):
            f = AF.load("S2", 42, az, el)
            ids = np.flatnonzero(AF.los_of(f) & np.isin(f["region"], (0, 1)))
            if n_cap:
                ids = ids[:n_cap]
            jobs.append((az, el, f, ids))
    total = sum(len(j[3]) for j in jobs)
    print("共 %d 格、%d 次求解" % (len(jobs), total), flush=True)
    done = 0
    t_all = time.time()
    for az, el, f, ids in jobs:
        fn = os.path.join(OUT, "rr_az%03d_el%02d%s.npz" % (az % 360, el, tag))
        if os.path.exists(fn):
            done += len(ids)
            print("跳过 %s" % os.path.basename(fn), flush=True)
            continue
        rows, ts = [], []
        t0 = time.time()
        for i in ids:
            s = time.time()
            rows.append(one(X, [f["px"][i], f["py"][i], 1.5], float(el), float(az), w))
            ts.append(time.time() - s)
            done += 1
        keys = ["n_paths", "n_los"] + ["kpath_" + p for p in POLS] + ["ktap_" + p for p in POLS]
        out = {k: np.array([r.get(k, np.nan) for r in rows], float) for k in keys}
        np.savez(fn, idx=ids, px=f["px"][ids], py=f["py"][ids], region=f["region"][ids], elev=el,
                 azim=az, seed=42, samples=X.S.cfg["samples_per_src"], tap_ns=TAP_NS,
                 w_rx=w[0], w_tx=w[1], t=np.array(ts), **out)
        el_t = time.time() - t_all
        bad = int(np.sum(out["n_los"] != 1))
        print("已存 %s  %d 点  %.2f s/点  直射径未识别 %d  全部 %d/%d,已用 %.2f h,剩约 %.2f h"
              % (os.path.basename(fn), len(ids), np.mean(ts) if ts else 0, bad, done, total,
                 el_t / 3600, el_t / max(done, 1) * (total - done) / 3600), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    main(ap.parse_args().n)

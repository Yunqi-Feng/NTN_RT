# -*- coding: utf-8 -*-
"""精细子块 0.5 m:补齐双尺度 ACF 的短 lag 端

为什么需要:已证实 LSP 场是双尺度的 —— 短程约 1-1.5 m、长程约 8-10 m
(25°)。但正式扫描是 2 m 网格,分辨不了 1.3 m 的成分;axis_a 有 0.5 m
但支撑只有 22-44 m,而 22-44 m 的去趋势窗口恰好把长程成分减掉
(diag_detrend_window.py 实测:20 m 窗口给 1.34 m,全区域给 8.52 m)。

★ 关键设计:精细点**不单独去趋势**。距离分箱估计器不要求规则网格,
  所以把精细点与同仰角的粗网格点**合成一个数据集**,在整个 400x400 m
  区域上统一做一次平面去趋势,再用 0.5 m 到 120 m 的混合分箱。
  精细点只负责提供短 lag 点对,长程支撑仍由粗网格提供。
  若反过来在 40 m 的子块上单独去趋势,正好会减掉要测的长程成分。

布点:区域 0 内 3 个 20x20 m 子块(分散放,避免只落在一条街上),
0.5 m 网格,预计约 850 室外点/块。
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import time
import argparse
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_solver import FastSolver                      # noqa
from run_elev_sweep import read_ply, SCENE, MESH, OUT, AZ, FREQ, PROXY  # noqa

STEP = 0.5
HALF = 10.0
# 3 个子块中心,都在区域 0(中心 (-380,-600),400x400 m)内,互相远离
PATCHES = [(-460.0, -680.0), (-380.0, -600.0), (-300.0, -520.0)]


def build():
    RV, RF = read_ply(os.path.join(MESH, "map_10_osm_buildings-roof.ply"))
    TRI = RV[np.array([f[:3] for f in RF if len(f) >= 3])][:, :, :2]
    TT = cKDTree(TRI.mean(1))
    WV, _ = read_ply(os.path.join(MESH, "map_10_osm_buildings-wall.ply"))
    WT = cKDTree(WV[WV[:, 2] < 1.0][:, :2])

    def indoors(p):
        idx = TT.query_ball_point(p, r=60.0)
        if not idx:
            return False
        t = TRI[idx]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        v0, v1, v2 = c - a, b - a, p - a
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        ok = np.abs(den) > 1e-12
        u = np.zeros(len(t)); v = np.zeros(len(t))
        u[ok] = (d11[ok] * d20[ok] - d01[ok] * d21[ok]) / den[ok]
        v[ok] = (d00[ok] * d21[ok] - d01[ok] * d20[ok]) / den[ok]
        return bool(np.any(ok & (u >= -1e-9) & (v >= -1e-9)
                           & (u + v <= 1 + 1e-9)))

    P, G = [], []
    for gi, (cx, cy) in enumerate(PATCHES):
        g = np.arange(-HALF, HALF + 1e-9, STEP)
        X, Y = np.meshgrid(g, g)
        Q = np.column_stack([X.ravel() + cx, Y.ravel() + cy])
        n0 = len(Q)
        Q = Q[WT.query(Q)[0] >= 2.0]
        Q = Q[[not indoors(p) for p in Q]]
        P.append(Q); G.append(np.full(len(Q), gi))
        print("  子块 %d (%.0f, %.0f): %d -> %d 室外点"
              % (gi, cx, cy, n0, len(Q)), flush=True)
    return np.vstack(P), np.concatenate(G)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--elevs", type=float, nargs="*", default=[20.0, 60.0])
    ap.add_argument("--samples", type=float, default=2e6)
    a = ap.parse_args()
    print("精细子块布点(0.5 m)…", flush=True)
    PTS, PG = build()
    # 自检:短 lag 点对数够不够
    D = np.linalg.norm(PTS[:, None, :] - PTS[None, :, :], axis=2)
    for lo, hi in ((0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)):
        print("  lag %.1f-%.1f m 点对数 %d"
              % (lo, hi, int(((D >= lo) & (D < hi)).sum() // 2)))
    print("合计 %d 点 x %d 仰角 = %d 次求解"
          % (len(PTS), len(a.elevs), len(PTS) * len(a.elevs)), flush=True)
    os.makedirs(OUT, exist_ok=True)
    S = FastSolver(SCENE, freq_hz=FREQ, proxy_km=PROXY,
                   samples=int(a.samples), edge_diffraction=True)
    for el in a.elevs:
        fn = os.path.join(OUT, "fine_el%02.0f.npz" % el)
        if os.path.exists(fn):
            print("  %s 已存在,跳过" % os.path.basename(fn)); continue
        rows, pdps, apss = [], [], []
        t0 = time.perf_counter()
        for i, (x, y) in enumerate(PTS):
            d = S.solve([x, y, 1.5], el, AZ)
            g, pd, ap = S.lsp(d)
            rows.append(g); pdps.append(pd); apss.append(ap)
            if (i + 1) % 250 == 0:
                e = time.perf_counter() - t0
                print("    el %.0f  %5d/%d  %.1f min(剩约 %.1f min)"
                      % (el, i + 1, len(PTS), e / 60,
                         e / (i + 1) * (len(PTS) - i - 1) / 60), flush=True)
        ks = sorted({k for r in rows for k in r})
        out = {k: np.array([float(r.get(k, 0.0)) for r in rows]) for k in ks}
        np.savez_compressed(fn, px=PTS[:, 0], py=PTS[:, 1], patch=PG,
                            elev=el, azim=AZ, step=STEP,
                            samples=int(a.samples), edge=1,
                            pdp=np.stack(pdps), aps=np.stack(apss), **out)
        print("  已保存 %s (%d 点, %.1f min)"
              % (os.path.basename(fn), len(PTS),
                 (time.perf_counter() - t0) / 60), flush=True)
    print("完成")

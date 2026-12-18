# -*- coding: utf-8 -*-
"""0.05 m 间距短轨迹:把 K 的 d_corr 从上界变成确数

现状:K(VV)的 d_corr 在所有孔径下都 < 0.5 m —— ACF 在第一个 lag
(0.5 m)已跌到 0.095-0.394,全部低于 1/e,穿越点落在采样步长之内。
限制来自 **UE 采样间距**,不是孔径(孔径从 0.286 扫到 2.0 m,
即 7 倍范围,d_corr 只从 0.35 动到 0.41 m)。

★ 必须用 Snapshotter 而非 fast_solver:K 需要微网格,而微网格的
  相位符号(exp(+j) vs exp(-j))和端口序(极化主序)是在 Snapshotter
  里逐项对拍验证过的(最大偏差 0.022 dB),不该重写。
  Snapshotter 本身没有 drjit 内核缓存清理,所以从驱动侧按周期注入。

★ 孔径重叠的自带校验:0.05 m 间距下,15x15 孔径(2.0 m)重叠 97.5%,
  3x3 孔径(0.286 m)重叠 82%。若两者给出同样的 d_corr,
  则重叠不是驱动因素 —— 用 diag_k_aperture.py 在本数据上复查。
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import gc
import time
import argparse
import numpy as np
import drjit as dr
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snapshot_pipeline import Snapshotter                # noqa
from run_elev_sweep import read_ply, SCENE, MESH, OUT, AZ   # noqa

D_D, NPT = 0.05, 200          # 0.05 m x 200 = 10 m 轨迹
# 起点与方向(区域 0 内,与精细子块同一片环境)。方向取街道走向附近。
TRACKS = [((-460.0, -680.0), (-0.46, 0.89)),
          ((-380.0, -600.0), (-0.95, 0.30)),
          ((-300.0, -520.0), (-0.46, 0.89)),
          ((-420.0, -560.0), (-0.95, 0.30))]
CLEAN_EVERY = 100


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

    P, T, L = [], [], []
    for ti, ((x0, y0), (dx, dy)) in enumerate(TRACKS):
        n = np.hypot(dx, dy)
        s = np.arange(NPT) * D_D
        Q = np.c_[x0 + s * dx / n, y0 + s * dy / n]
        keep = (WT.query(Q)[0] >= 2.0)
        keep &= np.array([not indoors(p) for p in Q])
        if keep.sum() < 60:
            print("  轨迹 %d 室外点仅 %d,丢弃" % (ti, keep.sum()))
            continue
        P.append(Q[keep]); T.append(np.full(keep.sum(), ti))
        L.append(s[keep])
        print("  轨迹 %d 起点 (%.0f, %.0f): %d/%d 室外,连续长度 %.2f m"
              % (ti, x0, y0, keep.sum(), NPT, s[keep].max() - s[keep].min()))
    return np.vstack(P), np.concatenate(T), np.concatenate(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--elevs", type=float, nargs="*", default=[25.0, 60.0])
    a = ap.parse_args()
    print("0.05 m 轨迹布点…", flush=True)
    PTS, TID, LAG = build()
    print("合计 %d 点 x %d 仰角 = %d 次求解"
          % (len(PTS), len(a.elevs), len(PTS) * len(a.elevs)), flush=True)
    os.makedirs(OUT, exist_ok=True)
    S = Snapshotter(SCENE, samples=2_000_000)
    S.cfg["edge_diffraction"] = True        # ★ 两个开关都要开
    for el in a.elevs:
        fn = os.path.join(OUT, "finek_el%02.0f.npz" % el)
        if os.path.exists(fn):
            print("  %s 已存在,跳过" % os.path.basename(fn)); continue
        rows, t0 = [], time.perf_counter()
        for i, (x, y) in enumerate(PTS):
            ue = [float(x), float(y), 1.5]
            d = S.solve(ue, el, AZ)
            rows.append(S.aggregate(d, el, AZ, ue))
            if (i + 1) % CLEAN_EVERY == 0:      # Snapshotter 自己不清理
                gc.collect(); dr.flush_malloc_cache(); dr.flush_kernel_cache()
            if (i + 1) % 100 == 0:
                e = time.perf_counter() - t0
                print("    el %.0f  %4d/%d  %.1f min(剩约 %.1f min)"
                      % (el, i + 1, len(PTS), e / 60,
                         e / (i + 1) * (len(PTS) - i - 1) / 60), flush=True)
        ka = [k for k, v in rows[0].items() if isinstance(v, np.ndarray)]
        ks = sorted({k for r in rows for k, v in r.items()
                     if isinstance(v, (np.floating, np.integer, int, float))})
        out = {k: np.stack([r[k] for r in rows]) for k in ka}
        out.update({k: np.array([float(r.get(k, 0.0)) for r in rows])
                    for k in ks})
        np.savez_compressed(fn, px=PTS[:, 0], py=PTS[:, 1], track_id=TID,
                            lag_m=LAG, step=D_D, elev=el, azim=AZ, **out)
        print("  已保存 %s (%d 点, %.1f min)"
              % (os.path.basename(fn), len(PTS),
                 (time.perf_counter() - t0) / 60), flush=True)
    print("完成")

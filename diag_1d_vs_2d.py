# -*- coding: utf-8 -*-
"""对拍:同一批数据上,1D 估计器 vs 2D 估计器

矛盾:25° 下 1D 给 CL 的 d_corr = 1.33 m,按 1D 的偏差曲线反推真值约 2.0 m;
而二维扫描在同一仰角给 8.5 m。偏差曲线在真值 10 m 才饱和到 2.60 m,
1.33 远低于饱和值,所以反推唯一 —— 两者差 4 倍,必须定位。

三种可能:
  (1) 某一个估计器有错
  (2) 两套数据采的不是同一批位置(1D 是 17 条特定轨迹,2D 是面区域)
  (3) LSP 场各向异性 —— 沿街相关长、穿街相关短,1D 走特定方向

本脚本把**两个估计器都作用在 axis_a 的同一批 969 点上**,直接排 (1)。
若 2D 估计器在轨迹数据上也给约 1.3 m,则估计器没错,差异来自 (2)/(3)。
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A = r"E:\SionnaProjects\results\axis_a"
D_D, NL, MINP = 0.5, 60, 40
STEP2, MAXLAG2, MINP2 = 2.0, 60.0, 300
B2 = np.arange(0.0, MAXLAG2 + STEP2, STEP2)
C2 = 0.5 * (B2[:-1] + B2[1:])
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True)]


def dcorr_1d(x, tid, lag, order=1):
    num = np.zeros(NL); cnt = np.zeros(NL); pool = []
    for t in np.unique(tid):
        s = (tid == t) & np.isfinite(x)
        if s.sum() < 15:
            continue
        k = np.round(lag[s] / D_D).astype(int)
        v = np.full(k.max() + 1, np.nan)
        v[k] = x[s] - np.polyval(np.polyfit(k * D_D, x[s], order), k * D_D)
        pool.append(v[np.isfinite(v)])
        for j in range(min(NL, len(v))):
            a, b = v[:len(v) - j], v[j:]
            g = np.isfinite(a) & np.isfinite(b)
            num[j] += np.nansum(a[g] * b[g]); cnt[j] += g.sum()
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MINP] = np.nan
    th = 1 / np.e
    for i in range(1, NL):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return (i - 1 + (acf[i - 1] - th) / (acf[i - 1] - acf[i])) * D_D
    return np.nan


def dcorr_2d(P, x, per_track=None, step=STEP2, bins=None, ctr=None):
    """2D 估计器。per_track 给 track_id 时按轨迹去趋势,否则全集平面去趋势"""
    bins = B2 if bins is None else bins
    ctr = C2 if ctr is None else ctr
    nb = len(ctr)
    v = np.empty(len(x))
    if per_track is None:
        M = np.c_[np.ones(len(P)), P[:, 0], P[:, 1]]
        v = x - M @ np.linalg.lstsq(M, x, rcond=None)[0]
    else:
        for t in np.unique(per_track):
            s = per_track == t
            M = np.c_[np.ones(s.sum()), P[s, 0], P[s, 1]]
            v[s] = x[s] - M @ np.linalg.lstsq(M, x[s], rcond=None)[0]
    var = v.var()
    num = np.zeros(nb); cnt = np.zeros(nb)
    for i in range(0, len(v), 1200):
        sl = slice(i, i + 1200)
        d = np.linalg.norm(P[sl, None, :] - P[None, :, :], axis=2)
        pr = v[sl, None] * v[None, :]
        idx = np.digitize(d.ravel(), bins) - 1
        ok = (idx >= 0) & (idx < nb) & (d.ravel() > 1e-9)
        np.add.at(num, idx[ok], pr.ravel()[ok]); np.add.at(cnt, idx[ok], 1.0)
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MINP2] = np.nan
    th = 1 / np.e
    pc, pa = 0.0, 1.0
    for c, a in zip(ctr, acf):
        if not np.isfinite(a):
            continue
        if a < th <= pa:
            return float(pc + (pa - th) / (pa - a) * (c - pc)), acf, cnt
        pc, pa = c, a
    return np.nan, acf, cnt


for el, st in ((25.0, "NLOS"), (60.0, "LOS")):
    fn = os.path.join(A, "axis_a_dd05_el%02.0f.npz" % el)
    if not os.path.exists(fn):
        continue
    f = np.load(fn, allow_pickle=True)
    P = np.c_[np.asarray(f["px"], float), np.asarray(f["py"], float)]
    tid = np.asarray(f["track_id"]); lag = np.asarray(f["lag_m"], float)
    los = np.asarray(f["mech_los"]) > 1e-9
    sel = los if st == "LOS" else ~los
    # 轨迹几何
    cen = np.array([P[tid == t].mean(0) for t in np.unique(tid)])
    dmin = [np.sort(np.linalg.norm(cen - c, axis=1))[1] for c in cen]
    print("\n" + "=" * 100)
    print("仰角 %.0f°  %s  %d/%d 点,17 条轨迹中心最近间距中位 %.0f m"
          % (el, st, sel.sum(), len(P), np.median(dmin)))
    print("=" * 100)
    print("%-7s %12s %14s %14s %12s"
          % ("LSP", "1D 逐轨迹", "2D 逐轨迹去趋势", "2D 全集平面去趋势",
             "细 bin 2D"))
    fb = np.arange(0.0, 20.0 + 0.5, 0.5)
    fc = 0.5 * (fb[:-1] + fb[1:])
    for key, lab, lg in LSPS:
        x = np.asarray(f[key], float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        s = sel & np.isfinite(x)
        d1 = dcorr_1d(x[s], tid[s], lag[s])
        d2t = dcorr_2d(P[s], x[s], per_track=tid[s])[0]
        d2a = dcorr_2d(P[s], x[s])[0]
        d2f = dcorr_2d(P[s], x[s], per_track=tid[s], bins=fb, ctr=fc)[0]
        print("%-7s %12.2f %14.2f %14.2f %12.2f"
              % (lab, d1, d2t, d2a, d2f))
    _, acf, cnt = dcorr_2d(P[sel], np.asarray(f["cl_db"], float)[sel],
                           per_track=tid[sel], bins=fb, ctr=fc)
    print("\n  CL 的细 bin(0.5 m)2D ACF,逐轨迹去趋势:")
    print("  lag m " + "".join("%7.1f" % c for c in fc[:12]))
    print("  ACF   " + "".join("%7.3f" % a if np.isfinite(a) else "      —"
                               for a in acf[:12]))
    print("  点对  " + "".join("%7.0f" % c for c in cnt[:12]))

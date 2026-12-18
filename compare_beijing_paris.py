# -*- coding: utf-8 -*-
"""北京 vs 巴黎的 d_corr 差 10-50 倍 —— 是物理差异还是分辨率差异?

两套数据的关键差别:
    北京 full : 2D 网格,步长 **5 m**,200x200 m,郊区密度 12.3%
    北京 fine : 2D 网格,步长 **1 m**,60x60 m
    巴黎 轴 A : 1D 轨迹,步长 **0.5 m**,60 m,奥斯曼连续街墙
步长决定分辨下限:d_corr < 步长就测不出来,只会贴在底板上。
北京 full 图里 ZSA 恒为 4.7 m、DS 高仰角掉到 5 m —— 都是 5 m 底板。

本脚本把**同一套估计流程**用在北京的 fine 数据上(步长 1 m,
与巴黎的 0.5 m 可比),再和巴黎对照。
"""
import os
import sys
import glob
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
BJ = r"E:\SionnaProjects\results\Beijing_NTN\lsp"
PA = r"E:\SionnaProjects\results\axis_a"


def dcorr_2d(pos, val, step, max_lag=30.0, order=1, min_pairs=200):
    """2D 散点的距离分箱 ACF -> 1/e 相关距离"""
    v = val.astype(float)
    g = np.isfinite(v)
    pos, v = pos[g], v[g]
    if len(v) < 100:
        return np.nan
    # 去趋势:对 x, y 做 1 阶面拟合
    A = np.c_[np.ones(len(v)), pos[:, 0], pos[:, 1]]
    v = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    var = v.var()
    if var <= 0:
        return np.nan
    bins = np.arange(0, max_lag + step, step)
    num = np.zeros(len(bins) - 1)
    cnt = np.zeros(len(bins) - 1)
    B = 2000
    for i in range(0, len(v), B):
        d = np.linalg.norm(pos[i:i + B, None, :] - pos[None, :, :], axis=2)
        p = v[i:i + B, None] * v[None, :]
        idx = np.digitize(d.ravel(), bins) - 1
        ok = (idx >= 0) & (idx < len(num))
        np.add.at(num, idx[ok], p.ravel()[ok])
        np.add.at(cnt, idx[ok], 1)
    acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < min_pairs] = np.nan
    ctr = 0.5 * (bins[:-1] + bins[1:])
    th = 1 / np.e
    prev = 1.0
    for c, a in zip(ctr, acf):
        if np.isfinite(a) and a < th <= prev:
            return float(c)
        if np.isfinite(a):
            prev = a
    return np.nan


KEYS = [("pg_db", "SF(pg)", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("K1_db", "K", False)]

print("=" * 96)
print("北京(郊区,建成密度 12.3%)—— 同一仰角、两种网格步长")
print("=" * 96)
print("%-10s %8s %14s %14s %12s"
      % ("LSP", "仰角", "full 步长5m", "fine 步长1m", "比值"))
for el in (30.0, 60.0):
    ff = os.path.join(BJ, "full", "lsp_el%.1f.npz" % el)
    fn = os.path.join(BJ, "fine", "lsp_el%.1f.npz" % el)
    if not (os.path.exists(ff) and os.path.exists(fn)):
        continue
    for key, lab, lg in KEYS:
        row = []
        for f, st in ((ff, 5.0), (fn, 1.0)):
            d = np.load(f, allow_pickle=True)
            x = np.asarray(d[key], float)
            if lg:
                x = np.log10(np.maximum(x, 1e-3))
            row.append(dcorr_2d(np.asarray(d["ue_positions"])[:, :2], x, st,
                                max_lag=60.0 if st == 5.0 else 20.0))
        r = row[0] / row[1] if np.isfinite(row[0] * row[1]) and row[1] > 0 \
            else np.nan
        print("%-10s %8.0f %14.1f %14.1f %12.1f" % (lab, el, *row, r))

print("\n  注:full 的底板是 5 m,fine 的是 1 m。贴底板的值无意义。")

print("\n" + "=" * 96)
print("北京 fine(1 m) vs 巴黎 轴A(0.5 m)—— 可比分辨率下的对照")
print("=" * 96)
print("%-10s %28s %28s" % ("LSP", "北京郊区 30/60°", "巴黎密集城区 25/60°"))
pa = {}
for el in (25.0, 60.0):
    f = os.path.join(PA, "axis_a_dd05_el%02.0f.npz" % el)
    d = np.load(f, allow_pickle=True)
    los = np.asarray(d["mech_los"]) > 1e-9
    pa[el] = (d, ~los)

PMAP = {"SF(pg)": "cl_db", "lgDS": "ds_ns", "lgASA": "asa_deg",
        "lgZSA": "zsa_deg"}
for key, lab, lg in KEYS:
    bj = []
    for el in (30.0, 60.0):
        f = os.path.join(BJ, "fine", "lsp_el%.1f.npz" % el)
        if not os.path.exists(f):
            bj.append(np.nan); continue
        d = np.load(f, allow_pickle=True)
        x = np.asarray(d[key], float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        bj.append(dcorr_2d(np.asarray(d["ue_positions"])[:, :2], x, 1.0,
                           max_lag=20.0))
    pk = PMAP.get(lab)
    pr = []
    if pk:
        for el in (25.0, 60.0):
            d, m = pa[el]
            x = np.asarray(d[pk], float)
            if lg:
                x = np.log10(np.maximum(x, 1e-3))
            # 用 1D 轨迹的 ACF(与 analyze_dcorr 一致)
            tr, nl, D = [], 100, 0.5
            num = np.zeros(nl); cnt = np.zeros(nl); pool = []
            for t in np.unique(d["track_id"][m]):
                s = m & (d["track_id"] == t)
                if s.sum() < 15:
                    continue
                k = np.round(d["lag_m"][s] / D).astype(int)
                vv = np.full(k.max() + 1, np.nan)
                vv[k] = x[s] - np.polyval(np.polyfit(k * D, x[s], 1), k * D)
                pool.append(vv[np.isfinite(vv)])
                for j in range(min(nl, len(vv))):
                    a, b = vv[:len(vv) - j], vv[j:]
                    gg = np.isfinite(a) & np.isfinite(b)
                    num[j] += np.nansum(a[gg] * b[gg]); cnt[j] += gg.sum()
            var = np.var(np.concatenate(pool)) if pool else 0
            acf = (num / np.maximum(cnt, 1)) / var if var > 0 else num * np.nan
            acf[cnt < 60] = np.nan
            th = 1 / np.e
            got = np.nan
            for i in range(1, nl):
                if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
                    got = (i - 1 + (acf[i - 1] - th)
                           / (acf[i - 1] - acf[i])) * D
                    break
            pr.append(got)
    else:
        pr = [np.nan, np.nan]
    print("%-10s %13.1f %13.1f %15.1f %13.1f"
          % (lab, bj[0], bj[1], pr[0], pr[1]))
print("\n  左两列=北京 30°/60°,右两列=巴黎 25°/60°。均为 NLOS,1 阶去趋势。")

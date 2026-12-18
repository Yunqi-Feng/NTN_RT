# -*- coding: utf-8 -*-
"""Test D:路径功率门限敏感性 —— d_corr 会不会被弱径门限带着走

文档 §2.4:去掉一条弱的晚到径能显著改变 DS,而总功率几乎不变;
去掉一条角度异常的径同样能显著改变角度扩展。

本脚本**不重跑 RT**:用已存的分 bin PDP(128 bin,0-1500 ns)和
角度功率谱(36 方位 × 18 天顶)在不同动态范围门限下重算 DS/ASA/ZSA,
再走同一条 ACF -> 1/e 流程。

⚠️ 这是 **bin 级**门限,不是逐路径门限(原始路径表没存)。
   11.7 ns 的 bin 里有很多条路径,所以它是逐路径门限的近似。
   自检:门限设为无穷大时重算的 DS 应与存盘的 ds_ns 接近(只差分 bin 误差)。
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A = r"E:\SionnaProjects\results\axis_a"
D_D, NL, MINP = 0.5, 60, 40
PDP_MAX_NS, PDP_BINS = 1500.0, 128
DRS = [15.0, 20.0, 30.0, 40.0, 1000.0]      # 相对最强 bin 的动态范围


def ds_from_pdp(pdp, dr):
    """由分 bin PDP 重算 RMS 时延扩展 [ns]"""
    c = (np.arange(PDP_BINS) + 0.5) * (PDP_MAX_NS / PDP_BINS)
    out = np.empty(len(pdp))
    for i, p in enumerate(pdp):
        q = p.copy()
        if q.max() <= 0:
            out[i] = np.nan
            continue
        q[q < q.max() * 10 ** (-dr / 10)] = 0.0
        s = q.sum()
        if s <= 0:
            out[i] = np.nan
            continue
        w = q / s
        m = np.sum(w * c)
        out[i] = np.sqrt(np.sum(w * (c - m) ** 2))
    return out


def ang_from_aps(aps, dr, axis):
    """由 36x18 角度功率谱重算圆矩角度扩展 [deg]
    axis=0 -> 方位(ASA),axis=1 -> 天顶(由仰角换算)"""
    az = np.radians(np.linspace(-175, 175, 36))
    elv = np.linspace(-85, 85, 18)
    th = np.radians(90.0 - elv)
    out = np.empty(len(aps))
    for i, a in enumerate(aps):
        q = a.copy()
        if q.max() <= 0:
            out[i] = np.nan
            continue
        q[q < q.max() * 10 ** (-dr / 10)] = 0.0
        s = q.sum()
        if s <= 0:
            out[i] = np.nan
            continue
        if axis == 0:
            w = q.sum(axis=1) / s
            r = np.abs(np.sum(w * np.exp(1j * az)))
        else:
            w = q.sum(axis=0) / s
            r = np.abs(np.sum(w * np.exp(1j * th)))
        out[i] = np.degrees(np.sqrt(-2.0 * np.log(max(r, 1e-12))))
    return out


def dcorr(x, tid, lag, los, state, order=1):
    m0 = (los if state == "LOS" else ~los) & np.isfinite(x)
    num = np.zeros(NL); cnt = np.zeros(NL); pool = []
    for t in np.unique(tid[m0]):
        s = m0 & (tid == t)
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
    if not pool:
        return np.nan
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MINP] = np.nan
    th = 1 / np.e
    for i in range(1, NL):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return (i - 1 + (acf[i - 1] - th) / (acf[i - 1] - acf[i])) * D_D
    return np.nan


for el, st in ((25.0, "NLOS"), (60.0, "LOS")):
    f = np.load(os.path.join(A, "axis_a_dd05_el%02.0f.npz" % el),
                allow_pickle=True)
    tid, lag = f["track_id"], f["lag_m"]
    los = np.asarray(f["mech_los"]) > 1e-9
    pdp, aps = f["pdp"], f["aps"]
    print("\n" + "=" * 96)
    print("仰角 %.0f°  %s  —— 门限敏感性(bin 级动态范围)" % (el, st))
    print("=" * 96)
    print("%-10s %10s %12s %12s %12s %12s"
          % ("门限 dB", "量", "均值", "相对无门限", "d_corr m", "相对无门限"))
    base = {}
    for dr in DRS:
        vals = dict(lgDS=np.log10(np.maximum(ds_from_pdp(pdp, dr), 1e-3)),
                    lgASA=np.log10(np.maximum(ang_from_aps(aps, dr, 0), 1e-3)),
                    lgZSA=np.log10(np.maximum(ang_from_aps(aps, dr, 1), 1e-3)))
        for nm, v in vals.items():
            dc = dcorr(v, tid, lag, los, st)
            mu = np.nanmean(v[(los if st == "LOS" else ~los)])
            if dr == DRS[-1]:
                base[nm] = (mu, dc)
            b = base.get(nm, (np.nan, np.nan))
            print("%-10s %10s %12.3f %12s %12.2f %12s"
                  % ("无门限" if dr > 900 else "%.0f" % dr, nm, mu,
                     "—" if dr > 900 else "%+.3f" % (mu - b[0]),
                     dc, "—" if dr > 900 else "%+.2f" % (dc - b[1])))
        print("  " + "-" * 92)
    # 自检:无门限重算 vs 存盘
    rec = ds_from_pdp(pdp, 1000.0)
    sv = np.asarray(f["ds_ns"], float)
    g = np.isfinite(rec) & np.isfinite(sv)
    print("  自检 无门限重算 DS vs 存盘 ds_ns:"
          "均值 %.1f vs %.1f ns,相关 %.4f"
          % (rec[g].mean(), sv[g].mean(), np.corrcoef(rec[g], sv[g])[0, 1]))

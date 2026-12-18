# -*- coding: utf-8 -*-
"""K 因子的相关距离 —— 填 38.811 的 NLOS K = N/A(破口 #2)

为什么只能用 1D 轨迹数据:K 的 d_corr 实测只有 0.4-1.2 m,
二维扫描的 2 m 网格在原理上分辨不了。而 axis_a 的 0.5 m 轨迹
(969 点 / 17 条 / 每条 22-44 m)带有 225 点微网格,可以算 K。

1D 估计器的偏差已在真实 axis_a 坐标上标定(validate_estimator_short.py):
    真值 0.5 m -> 0.91x    0.75 -> 0.89x    1.0 -> 0.85x
    真值 1.5 m -> 0.71x    2.0 -> 0.66x    10 -> 0.26x
K 的 d_corr 落在 0.5-1.0 m 区间,回收 0.85-0.91x,**可直接报**,
不需要偏差校正。这与 CL/DS 完全不同 —— 它们的 d_corr 在 8-28 m,
1D 估计器在那里只回收 0.26x,所以才必须重做二维。

★ K 必须用**单一极化(VV)**。把 2x2 的四个功率分量加起来会把 K 抬高
  约 13 dB —— 因为交叉极化分量几乎全是漫散射,计入后相当于人为加大
  了"随机"部分。实测踩过。
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A = r"E:\SionnaProjects\results\axis_a"
D_D, NL, MINP = 0.5, 60, 40


def k_greenstein(z):
    """Greenstein 矩估计:由复包络样本估 Rice K
    m1 = E|r|^2, m2 = E|r|^4,  K = sqrt(2m1^2-m2) / (m1 - sqrt(2m1^2-m2))"""
    p = np.abs(z) ** 2
    m1 = p.mean(axis=-1)
    m2 = (p ** 2).mean(axis=-1)
    disc = np.maximum(2 * m1 ** 2 - m2, 0.0)
    s = np.sqrt(disc)
    den = m1 - s
    return np.where(den > 1e-30, s / np.maximum(den, 1e-30), np.inf)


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
    if not pool:
        return np.nan, None
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MINP] = np.nan
    th = 1 / np.e
    for i in range(1, NL):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return (i - 1 + (acf[i - 1] - th) / (acf[i - 1] - acf[i])) * D_D, acf
    return np.nan, acf


for el, st in ((25.0, "NLOS"), (60.0, "LOS")):
    fn = os.path.join(A, "axis_a_dd05_el%02.0f.npz" % el)
    if not os.path.exists(fn):
        continue
    f = np.load(fn, allow_pickle=True)
    G = f["grid_2x2"]                      # [N, 225, 2, 2] complex64
    tid = np.asarray(f["track_id"]); lag = np.asarray(f["lag_m"], float)
    los = np.asarray(f["mech_los"]) > 1e-9
    sel = los if st == "LOS" else ~los
    print("\n" + "=" * 92)
    print("仰角 %.0f°  %s  %d/%d 点,微网格 %d 点 / 2.0 m 孔径"
          % (el, st, sel.sum(), len(G), G.shape[1]))
    print("=" * 92)
    # VV / HH / 四分量求和 三种算法对比,证明必须用单极化
    variants = [("VV (正确)", G[:, :, 0, 0]),
                ("HH", G[:, :, 1, 1]),
                ("四分量功率求和 (错误)", None)]
    print("%-22s %10s %10s %12s %12s"
          % ("K 的算法", "K 中位 dB", "K 均值 dB", "d_corr m", "回收校正后"))
    for nm, z in variants:
        if z is None:
            p = np.sum(np.abs(G) ** 2, axis=(2, 3))      # [N, 225]
            m1 = p.mean(-1); m2 = (p ** 2).mean(-1)
            disc = np.maximum(2 * m1 ** 2 - m2, 0.0)
            s = np.sqrt(disc)
            K = np.where(m1 - s > 1e-30, s / np.maximum(m1 - s, 1e-30), np.inf)
        else:
            K = k_greenstein(z)
        kdb = 10 * np.log10(np.maximum(K, 1e-6))
        kdb[~np.isfinite(kdb)] = np.nan
        x = kdb.copy()
        ss = sel & np.isfinite(x)
        dc, acf = dcorr_1d(x[ss], tid[ss], lag[ss])
        # 回收校正:0.5-1.0 m 区间回收 0.85-0.91,取 0.88
        corr = dc / 0.88 if np.isfinite(dc) else np.nan
        print("%-22s %10.2f %10.2f %12.2f %12.2f"
              % (nm, np.nanmedian(x[ss]), np.nanmean(x[ss]), dc, corr))
    # ACF 曲线(VV)
    K = k_greenstein(G[:, :, 0, 0])
    x = 10 * np.log10(np.maximum(K, 1e-6))
    x[~np.isfinite(x)] = np.nan
    ss = sel & np.isfinite(x)
    dc, acf = dcorr_1d(x[ss], tid[ss], lag[ss])
    print("\n  K(VV)的 ACF:")
    print("  %-8s" % "lag m" + "".join("%8.1f" % (j * D_D) for j in range(9)))
    print("  %-8s" % "ACF" + "".join(
        "%8.3f" % acf[j] if np.isfinite(acf[j]) else "%8s" % "—"
        for j in range(9)))
    print("  有效 K 点数 %d / %d(其余为 K -> inf,即纯 LOS 无散射)"
          % (ss.sum(), sel.sum()))
print("""
38.811 对照:LOS 下 K 的相关距离 = 12 m(dense urban),
**NLOS 下为 N/A** —— 因为 38.811 的 K 只在 LOS 给出。
而街面 UE 的常态恰恰是 NLOS,这正是本课题要填的破口 #2。""")

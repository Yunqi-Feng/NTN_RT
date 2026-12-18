# -*- coding: utf-8 -*-
"""K 的 d_corr 是不是被微网格孔径决定的 —— 子孔径扫描,零算力

矛盾:K 的 d_corr < 0.5 m(=3.3λ),而微网格孔径是 2.0 m(=13.3λ)。
每个 K 样本是对 2 m 孔径的平均,平滑尺度比待测变化尺度大 4 倍以上。

存盘的 grid_2x2 是 15x15 点覆盖 2.0 m(间距 0.143 m ≈ λ),
取**中心子阵**即可得到不同孔径下的 K,无需重跑 RT:
    3x3  -> 0.286 m = 1.9λ   (约 4 个独立衰落,K 估计很噪)
    5x5  -> 0.571 m = 3.8λ   (约 8 个)
    9x9  -> 1.143 m = 7.6λ   (约 15 个)
   15x15 -> 2.000 m = 13.3λ  (约 27 个)

判读:
  * 若 d_corr 随孔径单调增大 -> 它主要由孔径平滑决定,不是场的性质,
    现有数据无法给出 K 的真实相关距离
  * 若 d_corr 与孔径无关 -> 0.4-0.5 m 是场的真实性质(但仍低于
    0.5 m 采样分辨率,只能作为上界)
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A = r"E:\SionnaProjects\results\axis_a"
D_D, NL, MINP = 0.5, 60, 40
LAM = 299792458.0 / 2e9
NS = 15
APER = 2.0


def sub(G, n):
    """从 15x15 微网格取中心 n x n 子阵。G: [N, 225, ...]"""
    g = G.reshape(G.shape[0], NS, NS, *G.shape[2:])
    o = (NS - n) // 2
    return g[:, o:o + n, o:o + n].reshape(G.shape[0], n * n, *G.shape[2:])


def k_db(z):
    p = np.abs(z) ** 2
    m1 = p.mean(-1); m2 = (p ** 2).mean(-1)
    s = np.sqrt(np.maximum(2 * m1 ** 2 - m2, 0.0))
    K = np.where(m1 - s > 1e-30, s / np.maximum(m1 - s, 1e-30), np.nan)
    x = 10 * np.log10(np.maximum(K, 1e-6))
    x[~np.isfinite(x)] = np.nan
    return x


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
    G = f["grid_2x2"]
    tid = np.asarray(f["track_id"]); lag = np.asarray(f["lag_m"], float)
    los = np.asarray(f["mech_los"]) > 1e-9
    sel = los if st == "LOS" else ~los
    print("\n" + "=" * 100)
    print("仰角 %.0f°  %s  —— K(VV)的 d_corr vs 微网格孔径" % (el, st))
    print("=" * 100)
    print("%8s %9s %9s %10s %10s %11s %11s %10s"
          % ("子阵", "孔径 m", "孔径/λ", "独立衰落", "K中位dB", "K标准差dB",
             "d_corr m", "ACF(0.5m)"))
    for n in (3, 5, 9, 15):
        a = APER * (n - 1) / (NS - 1)
        z = sub(G, n)[:, :, 0, 0]
        x = k_db(z)
        s = sel & np.isfinite(x)
        dc, acf = dcorr_1d(x[s], tid[s], lag[s])
        print("%8s %9.3f %9.1f %10.0f %10.2f %11.2f %11s %10s"
              % ("%dx%d" % (n, n), a, a / LAM, max(a / (LAM / 2), 1),
                 np.nanmedian(x[s]), np.nanstd(x[s]),
                 "%.2f" % dc if np.isfinite(dc) else "<0.5",
                 "%.3f" % acf[1] if acf is not None
                 and np.isfinite(acf[1]) else "—"))
print("""
注:"独立衰落"按孔径 / (λ/2) 估算。K 的矩估计需要孔径内有足够多的
独立衰落才稳定,而孔径同时又把 K 场平滑掉 —— 两个要求方向相反。""")

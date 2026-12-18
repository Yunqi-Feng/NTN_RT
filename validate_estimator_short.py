# -*- coding: utf-8 -*-
"""1D 轨迹估计器在**短**相关距离上到底有没有偏差

为什么要问:K 因子(以及 SF 的精细结构)的 d_corr 只有 0.4-1.2 m,
只能用现有 0.5 m 轨迹数据(969 点 / 17 条轨迹 / 跨度 60 m),
因为二维扫描的 2 m 网格根本分辨不了。
但同一套 1D 估计器在真值 10 m 处只回收 0.25x —— 所以必须先证明
它在 0.3-3 m 这个区间是无偏的,否则 K 的数字和 CL 一样不能用。

合成场建在**真实的** axis_a 坐标上,走与 fit_dcorr/diag_acf_bins 完全
相同的流程:逐轨迹一阶去趋势 -> 按 lag 索引 ACF -> 1/e 线性插值穿越。
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A = r"E:\SionnaProjects\results\axis_a"
D_D, NL, MINP = 0.5, 60, 40
TRUE = [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
N_REAL = 30
RNG = np.random.default_rng(41)

f = np.load(os.path.join(A, "axis_a_dd05_el25.npz"), allow_pickle=True)
PX = np.asarray(f["px"], float); PY = np.asarray(f["py"], float)
TID = np.asarray(f["track_id"]); LAG = np.asarray(f["lag_m"], float)
P = np.c_[PX, PY]
D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
print("axis_a 几何:%d 点,%d 条轨迹,每条跨度 %.0f m,步长 %.1f m"
      % (len(P), len(np.unique(TID)), LAG.max(), D_D))


def dcorr_1d(x, order=1):
    """与 fit_dcorr.py / diag_acf_bins.py 完全相同的流程"""
    num = np.zeros(NL); cnt = np.zeros(NL); pool = []
    for t in np.unique(TID):
        s = TID == t
        if s.sum() < 15:
            continue
        k = np.round(LAG[s] / D_D).astype(int)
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


print("\n%10s %12s %10s %10s   %s"
      % ("真值 m", "估计均值 m", "回收比", "标准差", "判定"))
for dc in TRUE:
    C = np.exp(-D / dc) + 1e-8 * np.eye(len(P))
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        print("%10.2f  cholesky 失败" % dc); continue
    est = np.array([dcorr_1d(L @ RNG.standard_normal(len(P)))
                    for _ in range(N_REAL)])
    m = np.nanmean(est)
    r = m / dc
    tag = "✅ 可用" if 0.85 <= r <= 1.2 else (
        "⚠️ 偏低" if r < 0.85 else "⚠️ 偏高")
    print("%10.2f %12.2f %10.2f %10.2f   %s"
          % (dc, m, r, np.nanstd(est), tag))
print("""
判读:K 因子的 d_corr 实测在 0.4-1.2 m。若该区间回收比在 0.85-1.2,
则 1D 轨迹数据可以直接用来报 K 的相关距离,不需要偏差校正;
10 m 一行是对照 —— 那里的 0.25x 正是二维重做的起因。""")

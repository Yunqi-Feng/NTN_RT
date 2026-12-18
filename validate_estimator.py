# -*- coding: utf-8 -*-
"""估计器验证:在**已知 d_corr** 的合成场上跑完全相同的流程

来自 Unrealistically_Small_LSP_Correlation_Distances_Sionna_RT.md 的 §2.1 /
Test E —— 它列为第一优先,而我之前完全跳过了。

做法(严格照它说的):
  1. 在**轴 A 的真实坐标**上(包含所有缺口)生成指数协方差的高斯场,
     d_corr 取已知值 1.5 / 3 / 7 / 10 m
  2. 用**完全相同**的 ACF 估计 + 去趋势 + 1/e 读数 + 指数拟合函数处理
  3. 多次独立实现,给偏差与散布

判据:
  * 输入 10 m 若回来 ~1.5 m -> 估计器有 bug 或有严重有限样本偏差
  * 输入 10 m 回来接近 10 m -> 估计器没问题,1.1 m 是数据本身的性质

额外:把**逐轨迹 1 阶去趋势**这一步单独关掉对比,量化它吃掉多少相关长度。


【项目索引】
  所属    6. 相关距离(估计器验证,一维轨迹版)
  论文    不出图;说明早期一维轨迹估计器偏短,促成改用二维距离分箱
  输入    results/axis_a/axis_a_dd05_el60.npz(只用轨迹坐标)
  输出    只打印
  依赖    无项目内依赖(合成场自己生成)
  运行    python validate_estimator.py
  状态    已完成;结论:逐轨迹去趋势是偏差主因 -> validate_geometry_2d.py
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A_DIR = r"E:\SionnaProjects\results\axis_a"
D_D, NL, MIN_PAIRS = 0.5, 100, 40
TRUE = [1.5, 3.0, 7.0, 10.0]
N_REAL = 60
RNG = np.random.default_rng(3)

f = np.load(os.path.join(A_DIR, "axis_a_dd05_el60.npz"), allow_pickle=True)
PX, PY = np.asarray(f["px"], float), np.asarray(f["py"], float)
TID = np.asarray(f["track_id"])
LAG = np.asarray(f["lag_m"], float)
print("轴 A 真实坐标:%d 点,%d 条轨迹,Δd = %.1f m,"
      "每条轨迹保留 %.0f%% 的点"
      % (len(PX), len(np.unique(TID)), D_D,
         100 * len(PX) / (len(np.unique(TID)) * 121)))

P2 = np.column_stack([PX, PY])
DMAT = np.linalg.norm(P2[:, None, :] - P2[None, :, :], axis=2)


def synth(dc, n):
    """在真实坐标上生成 n 个指数协方差高斯场实现"""
    C = np.exp(-DMAT / dc) + 1e-8 * np.eye(len(P2))
    L = np.linalg.cholesky(C)
    return (L @ RNG.standard_normal((len(P2), n))).T


def estimate(x, detrend_order=1):
    """与 analyze_dcorr / fit_dcorr 完全相同的流程"""
    num = np.zeros(NL); cnt = np.zeros(NL); pool = []
    for t in np.unique(TID):
        s = TID == t
        if s.sum() < 15:
            continue
        k = np.round(LAG[s] / D_D).astype(int)
        v = np.full(k.max() + 1, np.nan)
        xs = x[s]
        if detrend_order is None:
            v[k] = xs - xs.mean()
        else:
            v[k] = xs - np.polyval(np.polyfit(k * D_D, xs, detrend_order),
                                   k * D_D)
        pool.append(v[np.isfinite(v)])
        for j in range(min(NL, len(v))):
            a, b = v[:len(v) - j], v[j:]
            g = np.isfinite(a) & np.isfinite(b)
            num[j] += np.nansum(a[g] * b[g]); cnt[j] += g.sum()
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MIN_PAIRS] = np.nan
    lag = np.arange(NL) * D_D
    th = 1 / np.e
    out = np.nan
    for i in range(1, NL):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            out = lag[i - 1] + (acf[i - 1] - th) / (acf[i - 1] - acf[i]) * D_D
            break
    return out


print("\n" + "=" * 86)
print("合成场验证:输入已知 d_corr,看估计器还回来多少(%d 次实现)" % N_REAL)
print("=" * 86)
print("%10s %22s %22s %14s"
      % ("真值 m", "1 阶去趋势(我们用的)", "仅减均值(0 阶)", "1阶/真值"))
for dc in TRUE:
    X = synth(dc, N_REAL)
    e1 = np.array([estimate(x, 1) for x in X])
    e0 = np.array([estimate(x, None) for x in X])
    print("%10.1f %10.2f ± %-9.2f %10.2f ± %-9.2f %14.2f"
          % (dc, np.nanmean(e1), np.nanstd(e1),
             np.nanmean(e0), np.nanstd(e0), np.nanmean(e1) / dc))

print("""
判读:
  比值接近 1  -> 估计器无偏,实测的 ~1.1 m 是数据本身的性质
  比值远小于 1 -> 流程(主要是逐轨迹去趋势 + 轨迹太短)系统性压低 d_corr,
                 实测值必须按此偏差校正后才能用
""")

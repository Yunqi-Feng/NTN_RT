# -*- coding: utf-8 -*-
"""对照:单尺度合成场在同一采样设计下,嵌套变差函数会不会也判"双成分"?

背景:窗口扫描那条多尺度证据已被对照实验推翻 —— 纯单尺度 8.5 m 场
在同一批坐标上复现了实测的 L^0.5 窗口依赖(斜率 0.51 vs 0.55)。
于是双尺度只剩变差函数的 AIC 一条证据。

但那条证据用的数据集采样密度极不均匀:3 个 20x20 m 的 0.5 m 密集块
+ 400x400 m 的 2 m 稀疏网格。单尺度场在这种设计上,**两种密度在不同
lag 段有不同的有效偏差**,很可能也被双成分模型拟合得更好。

本脚本在**合并后的真实坐标**上造已知单尺度场,跑与 analyze_twoscale.py
**完全相同**的嵌套变差函数流程,看 AIC 判什么。

  * 单尺度场也判双成分 -> 该证据是采样设计的产物,双尺度结论撤掉
  * 单尺度场判单成分   -> 判据有鉴别力,实测的"双成分"是真的


【项目索引】
  所属    6. 相关距离(对照实验:双尺度判据有没有鉴别力)
  论文    不出图;结论:单尺度合成场也被判为"双成分",双尺度结论撤回,
          场按单尺度处理(见 report_dcorr_final.py 文件头)
  输入    results/elev_sweep/fine_el*.npz 与 dcorr_el*.npz(只用坐标与实测参数)
  输出    只打印
  依赖    analyze_twoscale(变差函数与拟合)
  运行    python diag_twoscale_control.py
  状态    已完成
"""
import os
import sys
import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import analyze_twoscale as T                                  # noqa

SW = r"E:\SionnaProjects\results\elev_sweep"
TRUE = [2.0, 8.5, 20.0]
N_REAL = 8
RNG = np.random.default_rng(13)


def fit_pair(P, v):
    """与 analyze_twoscale 完全相同:全集一次平面去趋势 -> 变差函数 -> 两种拟合"""
    M = np.c_[np.ones(len(P)), P[:, 0], P[:, 1]]
    v = v - M @ np.linalg.lstsq(M, v, rcond=None)[0]
    g, cnt = T.variogram(P, v)
    m = np.isfinite(g) & (cnt >= T.MINP) & (T.CTR <= T.FIT_MAX)
    if m.sum() < 8:
        return None
    w = 1.0 / np.sqrt(cnt[m])
    n = int(m.sum())
    s0 = float(np.nanmax(g[m]))
    try:
        p1, _ = curve_fit(T.g1, T.CTR[m], g[m], p0=[s0, 5.0], sigma=w,
                          bounds=([1e-6, 0.1], [10 * s0 + 1, 400]))
        r1 = float(np.sqrt(np.mean((g[m] - T.g1(T.CTR[m], *p1)) ** 2)))
        p2, _ = curve_fit(T.g2, T.CTR[m], g[m],
                          p0=[0.3 * s0, 1.2, 0.7 * s0, 12.0], sigma=w,
                          bounds=([0, 0.1, 0, 2.0],
                                  [10 * s0 + 1, 3.0, 10 * s0 + 1, 400]))
        r2 = float(np.sqrt(np.mean((g[m] - T.g2(T.CTR[m], *p2)) ** 2)))
    except Exception:
        return None
    a1 = n * np.log(max(r1, 1e-12) ** 2) + 4
    a2 = n * np.log(max(r2, 1e-12) ** 2) + 8
    share = 100 * p2[0] / (p2[0] + p2[2]) if p2[0] + p2[2] > 0 else np.nan
    return dict(d1s=p1[1], r1=r1, d1=p2[1], d2=p2[3], r2=r2, share=share,
                verdict=("双成分" if a2 < a1 - 2 else
                         ("单成分" if a1 < a2 - 2 else "相当")))


el = 20.0
F = np.load(os.path.join(SW, "fine_el%02.0f.npz" % el))
C = np.load(os.path.join(SW, "dcorr_el%02.0f.npz" % el))
r0 = np.asarray(C["region"], int) == 0
lf = np.asarray(F["mech_los"]) > 1e-9
lc = np.asarray(C["mech_los"])[r0] > 1e-9
P = np.vstack([np.c_[F["px"][~lf], F["py"][~lf]],
               np.c_[C["px"][r0][~lc], C["py"][r0][~lc]]])
n_fine = int((~lf).sum())
print("仰角 %.0f° NLOS 合并点集:精细 %d(0.5 m,3 个 20x20 m 子块)"
      " + 粗网格 %d(2 m,400x400 m)= %d"
      % (el, n_fine, len(P) - n_fine, len(P)))

# ---- 实测 ----
xf = np.asarray(F["cl_db"], float)[~lf]
xc = np.asarray(C["cl_db"], float)[r0][~lc]
o = fit_pair(P, np.concatenate([xf, xc]))
print("\n%-20s %14s %28s %10s %10s"
      % ("场", "单成分 d(残差)", "双成分 d1 + d2(残差)", "AIC", "短程占比"))
print("%-20s %14s %28s %10s %9.0f%%"
      % ("实测 CL", "%.1f (%.3f)" % (o["d1s"], o["r1"]),
         "%.2f + %.1f (%.3f)" % (o["d1"], o["d2"], o["r2"]),
         o["verdict"], o["share"]))

# ---- 单尺度合成对照 ----
D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
for dc in TRUE:
    Cv = np.exp(-D / dc) + 1e-7 * np.eye(len(P))
    try:
        L = np.linalg.cholesky(Cv)
    except np.linalg.LinAlgError:
        print("%-20s cholesky 失败" % ("合成 单尺度 %.1f m" % dc))
        continue
    acc, vd = [], []
    for _ in range(N_REAL):
        r = fit_pair(P, L @ RNG.standard_normal(len(P)))
        if r is None:
            continue
        acc.append([r["d1s"], r["r1"], r["d1"], r["d2"], r["r2"], r["share"]])
        vd.append(r["verdict"])
    if not acc:
        continue
    a = np.array(acc)
    m = np.nanmean(a, axis=0)
    n2 = sum(1 for v in vd if v == "双成分")
    print("%-20s %14s %28s %10s %9.0f%%"
          % ("合成 单尺度 %.1f m" % dc, "%.1f (%.3f)" % (m[0], m[1]),
             "%.2f + %.1f (%.3f)" % (m[2], m[3], m[4]),
             "双成分 %d/%d" % (n2, len(vd)), m[5]))
print("""
判读:
  * 若单尺度合成场也大比例判"双成分",则 AIC 在这种不均匀采样设计下
    没有鉴别力,实测的"双成分"是设计产物 -> 双尺度结论撤掉
  * 若单尺度合成场稳定判"单成分",则判据有鉴别力,实测结论保留
""")

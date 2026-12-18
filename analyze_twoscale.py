# -*- coding: utf-8 -*-
"""双尺度判定:嵌套变差函数(nested variogram)

要回答:LSP 场的空间结构是单尺度还是双尺度?
  * 单尺度 -> "相关距离"是良定义的数,38.811 的表格形状(每个 LSP 一列
    相关距离)够用,我们的贡献是修正数值与仰角依赖
  * 双尺度 -> 不存在单一相关长度,测到的值取决于测量支撑尺度,
    标准的表格形状**放不下**两个标度

★ 为什么不能用相关系数 ACF:
  ACF(h) = Cov(h)/Var 假定整个点集同一个方差。但精细子块是三个
  20x20 m 的小区域,局部方差必然小于 400x400 m 全域方差,于是短 lag
  的协方差来自低方差子块却被全域方差除 —— ACF 在短 lag 被系统性压低。
  实测证据:合并后 1.38 m 处 ACF 只有 0.437,而纯粗网格在 3 m 处是
  0.678 —— 短 lag 低于长 lag,物理上不可能。

★ 改用变差函数 gamma(h) = 0.5 * E[(v(x) - v(x+h))^2]:
  它不需要全域方差,对不规则采样稳健。嵌套模型
      gamma(h) = s1 (1 - exp(-h/d1)) + s2 (1 - exp(-h/d2))
  让短 lag 约束 (s1, d1)、长 lag 约束 (s2, d2),两段各带自己的方差尺度。
  对照单成分 gamma(h) = s (1 - exp(-h/d)),用 AIC 判优。

★ 去趋势仍在合并后统一做一次平面拟合 —— 绝不在 40 m 的子块上单独做,
  那正好会减掉要测的长程成分(diag_detrend_window.py:20 m 窗口给
  1.34 m、全区域给 8.52 m,单调不收敛)。


【项目索引】
  所属    6. 相关距离(诊断:单尺度还是双尺度)
  论文    不引用。本脚本判出的"双成分"已被 diag_twoscale_control.py 的对照实验否定:
          单尺度 8.5 m 合成场在同一采样设计下复现了同样的两个"标度"
  输入    results/elev_sweep/dcorr_el*.npz 与 fine_el*.npz(run_fine_patch.py 的 0.5 m 子块)
  输出    只打印
  依赖    无项目内依赖
  运行    python analyze_twoscale.py
  状态    结论已撤回;函数被 diag_twoscale_control.py 复用
"""
import os
import sys
import numpy as np
from scipy.optimize import curve_fit

sys.stdout.reconfigure(encoding="utf-8")
SW = r"E:\SionnaProjects\results\elev_sweep"
MINP = 200
FIT_MAX = 60.0
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True)]
# 对数间隔的 bin:精细网格只产生 0.5 的倍数及其对角线,
# 等间隔细 bin 会有一半按构造为空(0.25 m bin 时实测如此)。
BINS = np.unique(np.concatenate([
    np.array([0.0]), np.geomspace(0.4, 4.0, 10),
    np.geomspace(4.5, 20.0, 9), np.geomspace(22.0, 140.0, 10)]))
CTR = 0.5 * (BINS[:-1] + BINS[1:])
NB = len(CTR)


def g1(h, s, d):
    """单指数变差函数模型 gamma(h) = s (1 - exp(-h / d))"""
    return s * (1.0 - np.exp(-h / d))


def g2(h, s1, d1, s2, d2):
    """嵌套(双指数)变差函数模型:两个尺度 d1、d2 的单指数之和"""
    return s1 * (1.0 - np.exp(-h / d1)) + s2 * (1.0 - np.exp(-h / d2))


def variogram(P, v, chunk=900):
    """gamma(h) = 0.5 * mean[(v_i - v_j)^2],按距离分箱"""
    num = np.zeros(NB)
    cnt = np.zeros(NB)
    for i in range(0, len(v), chunk):
        sl = slice(i, i + chunk)
        d = np.linalg.norm(P[sl, None, :] - P[None, :, :], axis=2)
        q = (v[sl, None] - v[None, :]) ** 2
        idx = np.digitize(d.ravel(), BINS) - 1
        ok = (idx >= 0) & (idx < NB) & (d.ravel() > 1e-9)
        np.add.at(num, idx[ok], q.ravel()[ok])
        np.add.at(cnt, idx[ok], 1.0)
    with np.errstate(invalid="ignore"):
        g = 0.5 * num / np.maximum(cnt, 1)
    g[cnt < MINP] = np.nan
    return g, cnt


def one_e_from_g(g, cnt):
    """由变差函数反推 1/e 相关距离:rho(h) = 1 - gamma(h)/sill,
    sill 取最长可用 lag 段的中位数"""
    m = np.isfinite(g) & (cnt >= MINP)
    if m.sum() < 5:
        return np.nan, np.nan
    tail = np.flatnonzero(m)[-4:]
    sill = float(np.median(g[tail]))
    if sill <= 0:
        return np.nan, np.nan
    rho = 1.0 - g / sill
    th = 1 / np.e
    pc, pa = 0.0, 1.0
    for c, r in zip(CTR, rho):
        if not np.isfinite(r):
            continue
        if r < th <= pa:
            return float(pc + (pa - th) / (pa - r) * (c - pc)), sill
        pc, pa = c, r
    return np.nan, sill


els = sorted(float(f[7:9]) for f in os.listdir(SW)
             if f.startswith("fine_el") and f.endswith(".npz"))
if not els:
    print("还没有 fine_el*.npz,先跑 run_fine_patch.py")
    sys.exit(0)

for el in els:
    ff = os.path.join(SW, "fine_el%02.0f.npz" % el)
    cf = os.path.join(SW, "dcorr_el%02.0f.npz" % el)
    if not os.path.exists(cf):
        print("仰角 %.0f° 缺粗网格数据,跳过" % el)
        continue
    F = np.load(ff)
    C = np.load(cf)
    r0 = np.asarray(C["region"], int) == 0      # 精细子块在区域 0 内
    los_f = np.asarray(F["mech_los"]) > 1e-9
    los_c = np.asarray(C["mech_los"])[r0] > 1e-9
    print("\n" + "=" * 110)
    print("仰角 %.0f°  精细 %d 点(0.5 m, 3 个 20x20 m 子块)"
          " + 粗网格区域0 %d 点(2 m, 400x400 m)"
          % (el, len(F["px"]), int(r0.sum())))
    print("=" * 110)
    print("%-7s %7s %9s %22s %32s %8s"
          % ("LSP", "点数", "1/e 反推", "单成分 sill/d (残差)",
             "双成分 s1/d1 + s2/d2 (残差)", "AIC 优"))
    store = {}
    for key, lab, lg in LSPS:
        xf = np.asarray(F[key], float)
        xc = np.asarray(C[key], float)[r0]
        if lg:
            xf = np.log10(np.maximum(xf, 1e-3))
            xc = np.log10(np.maximum(xc, 1e-3))
        sf = (~los_f) & np.isfinite(xf)
        sc = (~los_c) & np.isfinite(xc)
        P = np.vstack([np.c_[F["px"][sf], F["py"][sf]],
                       np.c_[C["px"][r0][sc], C["py"][r0][sc]]])
        x = np.concatenate([xf[sf], xc[sc]])
        M = np.c_[np.ones(len(P)), P[:, 0], P[:, 1]]
        v = x - M @ np.linalg.lstsq(M, x, rcond=None)[0]
        g, cnt = variogram(P, v)
        store[lab] = (g, cnt)
        m = np.isfinite(g) & (cnt >= MINP) & (CTR <= FIT_MAX)
        if m.sum() < 8:
            print("%-7s  有效 bin 仅 %d,跳过" % (lab, m.sum()))
            continue
        w = 1.0 / np.sqrt(cnt[m])
        n = int(m.sum())
        s0 = float(np.nanmax(g[m]))
        try:
            p1, _ = curve_fit(g1, CTR[m], g[m], p0=[s0, 5.0], sigma=w,
                              bounds=([1e-6, 0.1], [10 * s0 + 1, 400]))
            r1 = float(np.sqrt(np.mean((g[m] - g1(CTR[m], *p1)) ** 2)))
        except Exception:
            p1, r1 = [np.nan] * 2, np.nan
        try:
            p2, _ = curve_fit(g2, CTR[m], g[m],
                              p0=[0.3 * s0, 1.2, 0.7 * s0, 12.0], sigma=w,
                              bounds=([0, 0.1, 0, 2.0],
                                      [10 * s0 + 1, 3.0,
                                       10 * s0 + 1, 400]))
            r2 = float(np.sqrt(np.mean((g[m] - g2(CTR[m], *p2)) ** 2)))
        except Exception:
            p2, r2 = [np.nan] * 4, np.nan
        a1 = n * np.log(max(r1, 1e-12) ** 2) + 4
        a2 = n * np.log(max(r2, 1e-12) ** 2) + 8
        dc, sill = one_e_from_g(g, cnt)
        print("%-7s %7d %9.2f %22s %32s %8s"
              % (lab, len(P), dc,
                 "%.3f/%.1f (%.4f)" % (p1[0], p1[1], r1),
                 "%.3f/%.2f + %.3f/%.1f (%.4f)"
                 % (p2[0], p2[1], p2[2], p2[3], r2),
                 "双成分" if a2 < a1 - 2 else
                 ("单成分" if a1 < a2 - 2 else "相当")))
    # 打印 CL 的变差函数(只列有数据的 bin)
    g, cnt = store.get("CL", (None, None))
    if g is not None:
        ok = np.flatnonzero(np.isfinite(g) & (cnt >= MINP))
        sel = ok[np.unique(np.linspace(0, len(ok) - 1, 13).astype(int))]
        print("\n  CL 的变差函数(NLOS,只列有效 bin):")
        print("  %-9s" % "lag m" + "".join("%8.2f" % CTR[j] for j in sel))
        print("  %-9s" % "gamma" + "".join("%8.3f" % g[j] for j in sel))
        print("  %-9s" % "点对/千" + "".join("%8.0f" % (cnt[j] / 1e3)
                                             for j in sel))
print("""
判读:AIC 判"双成分"且 d1 与 d2 相差 3 倍以上,才算支持双尺度。
若双成分拟合出的 d1 ≈ d2,说明模型退化成单成分,不构成证据。""")

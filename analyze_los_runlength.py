# -*- coding: utf-8 -*-
"""LOS 状态的保持距离 vs Al-Hourani 的 kappa(theta) = kappa_0 * tan(theta)

方案 §1bis.2 把这条称为"最硬的一条论据":dense urban kappa_0 = 28 m,
于是 kappa(20°) = 10 m、kappa(45°) = 28 m、kappa(70°) = 77 m,
跨度 7.5 倍,**随仰角增大**。而 38.811 的 LSP 相关距离在 9 个仰角上恒定。

★ 方法纠正:此前我对二值 LOS 指示场做了一阶**平面去趋势**再算 ACF,
  这对二值场不恰当(平面拟合会吃掉状态图样本身)。
  kappa 的正确对标量是指示场的归一化自相关
      rho(d) = [E(b_i b_j) - p^2] / [p (1-p)]
  两态马氏过程下 rho(d) = exp(-d/kappa),其 1/e 穿越即 kappa。

两条独立测法(应当一致):
  (a) 指示场 ACF 的 1/e 穿越 —— 用抽稀的 1500/区域 点集(距离分箱,
      不要求规则网格),覆盖 8 个仰角
  (b) **沿行 run length** —— 需要连续采样,只有 axis_a2d 的 el25 是
      未抽稀的全网格(200x200 m @2 m, 8032 点),作为 (a) 的交叉校验


【项目索引】
  所属    4. LOS 概率(LOS 状态的空间保持距离 κ)
  论文    fig11_kappa 的仰角维;否证 Al-Hourani 的 κ(θ) = κ0 tan θ
  输入    results/elev_sweep/*_el*.npz(8 个仰角);results/axis_a2d/axis_a2d_el25.npz(全网格)
  输出    只打印
  依赖    无项目内依赖
  运行    python analyze_los_runlength.py
  状态    已完成;方位维见 analyze_kappa_azimuth.py
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
SW = r"E:\SionnaProjects\results\elev_sweep"
A2 = r"E:\SionnaProjects\results\axis_a2d"
KAPPA0 = 28.0            # Al-Hourani dense urban
STEP, MAX_LAG, MINP = 2.0, 160.0, 300
BINS = np.arange(0.0, MAX_LAG + STEP, STEP)
CTR = 0.5 * (BINS[:-1] + BINS[1:])
NB = len(CTR)


def indicator_acf(P, b, chunk=1200):
    """rho(d) = [E(b_i b_j) - p^2] / [p(1-p)],按距离分箱。不做去趋势。"""
    p = float(b.mean())
    if p <= 0 or p >= 1:
        return None, None, p
    num = np.zeros(NB)
    cnt = np.zeros(NB)
    for i in range(0, len(b), chunk):
        sl = slice(i, i + chunk)
        d = np.linalg.norm(P[sl, None, :] - P[None, :, :], axis=2)
        pr = b[sl, None] * b[None, :]
        idx = np.digitize(d.ravel(), BINS) - 1
        ok = (idx >= 0) & (idx < NB) & (d.ravel() > 1e-9)
        np.add.at(num, idx[ok], pr.ravel()[ok])
        np.add.at(cnt, idx[ok], 1.0)
    with np.errstate(invalid="ignore"):
        rho = (num / np.maximum(cnt, 1) - p * p) / (p * (1 - p))
    rho[cnt < MINP] = np.nan
    return rho, cnt, p


def cross_1e(rho):
    """相关函数首次降到 1/e 处的距离 [m](相邻 bin 间线性插值);不穿越返回 NaN"""
    th = 1 / np.e
    pc, pa = 0.0, 1.0
    for c, r in zip(CTR, rho):
        if not np.isfinite(r):
            continue
        if r < th <= pa:
            return float(pc + (pa - th) / (pa - r) * (c - pc))
        pc, pa = c, r
    return np.nan


def run_lengths(px, py, b, step=2.0):
    """沿行(y 相同)量 LOS 状态的连续长度。需要未抽稀的规则网格。
    只统计**两端都在行内闭合**的 run(未被行首/行尾截断),
    否则长 run 被系统性截短 —— 这与簇寿命那边是同一个删失问题。"""
    runs_los, runs_nlos, cens = [], [], 0
    for yv in np.unique(py):
        s = np.flatnonzero(py == yv)
        if len(s) < 5:
            continue
        o = np.argsort(px[s])
        s = s[o]
        k = np.round((px[s] - px[s].min()) / step).astype(int)
        v = np.full(k.max() + 1, -1, int)
        v[k] = b[s].astype(int)
        # 切成连续段(v == -1 处断开,那是室内/被剔除的格点)
        i = 0
        while i < len(v):
            if v[i] < 0:
                i += 1
                continue
            j = i
            while j + 1 < len(v) and v[j + 1] == v[i]:
                j += 1
            L = (j - i + 1) * step
            head = (i == 0) or (v[i - 1] < 0)
            tail = (j == len(v) - 1) or (v[j + 1] < 0)
            if head or tail:
                cens += 1
            else:
                (runs_los if v[i] == 1 else runs_nlos).append(L)
            i = j + 1
    return np.array(runs_los), np.array(runs_nlos), cens


print("=" * 100)
print("(a) LOS 指示场 ACF 的 1/e 穿越  vs  Al-Hourani kappa(theta)")
print("=" * 100)
print("%-7s %9s %12s %14s %12s %10s"
      % ("仰角", "P(LOS)", "kappa 预测", "实测 1/e", "实测/预测", "有效bin"))
for fn in sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el")):
    f = np.load(os.path.join(SW, fn))
    el = float(f["elev"])
    P = np.c_[f["px"], f["py"]]
    b = (np.asarray(f["mech_los"]) > 1e-9).astype(float)
    rho, cnt, p = indicator_acf(P, b)
    if rho is None:
        print("%-7.0f %9.3f  状态全同" % (el, p))
        continue
    k_pred = KAPPA0 * np.tan(np.radians(el))
    k_meas = cross_1e(rho)
    nv = int((np.isfinite(rho) & (cnt >= MINP)).sum())
    print("%-7.0f %9.3f %12.1f %14s %12s %10d"
          % (el, p, k_pred,
             "%.1f" % k_meas if np.isfinite(k_meas) else "—",
             "%.2fx" % (k_meas / k_pred) if np.isfinite(k_meas) else "—", nv))

print("\n" + "=" * 100)
print("(b) 沿行 run length 交叉校验(axis_a2d el25,未抽稀全网格)")
print("=" * 100)
fn = os.path.join(A2, "axis_a2d_el25.npz")
if os.path.exists(fn):
    f = np.load(fn)
    px = np.asarray(f["px"], float)
    py = np.asarray(f["py"], float)
    b = (np.asarray(f["mech_los"]) > 1e-9)
    rl, rn, cens = run_lengths(px, py, b)
    k_pred = KAPPA0 * np.tan(np.radians(25.0))
    print("点数 %d(全网格),P(LOS) = %.3f,被行边界截断的 run %d 个"
          % (len(b), b.mean(), cens))
    for nm, r in (("LOS run", rl), ("NLOS run", rn)):
        if len(r) == 0:
            print("  %-10s 无闭合 run" % nm)
            continue
        print("  %-10s 条数 %4d  均值 %6.2f m  中位 %5.2f  90分位 %6.2f  最大 %6.1f"
              % (nm, len(r), r.mean(), np.median(r),
                 np.percentile(r, 90), r.max()))
    # 与 ACF 法对照
    P = np.c_[px, py]
    rho, cnt, p = indicator_acf(P, b.astype(float))
    print("  同一数据的指示场 ACF 1/e = %.1f m" % cross_1e(rho))
    print("  kappa(25°) 预测 = %.1f m" % k_pred)
    print("""
  注:马氏假设下 LOS 的平均 run length = kappa / (1-p) 的量级关系
     并不严格等于 1/e 穿越,两者差一个与 p 有关的因子;
     这里并列报出,用于判断量级是否自洽。""")
else:
    print("缺 axis_a2d_el25.npz")

# -*- coding: utf-8 -*-
"""κ(θ) = κ₀·tan θ 的否证:做成方位无关 —— 零额外 RT

背景:单方位(−154°,对角)实测 LOS 指示场的 1/e 相关距离在 10–50°
基本恒定(37.8–42.1 m),而 Al-Hourani 的 κ 在同区间增长 6.8 倍。
但 LOS 状态的方位极差达 22 个百分点,所以单方位结论不牢。

轴 C 有 9 个方位 × 4 个仰角(10/30/50/70°)的 mech_los,够做方位无关版。

判据:κ 预测在 10°→70° 增长 15.7 倍(4.9 → 76.9 m,κ₀ = 28 m)。
  * 九个方位都"先平后降"  -> tan θ 形式被九个独立方位否掉
  * 沿街方位随仰角增长    -> κ 只在特定街道走向下成立

★ 方法与 analyze_los_runlength.py 一致:指示场归一化自相关
    ρ(d) = [E(b_i b_j) − p²] / [p(1−p)]
  不做去趋势(平面拟合会吃掉二值状态图样本身),1/e 穿越即 κ。
★ 带可信性闸门:有效 bin 不足时返回 NaN,不给跨大间隔插值的数。


【项目索引】
  所属    4. LOS 概率(κ 的方位依赖)
  论文    fig11_kappa(gen_matlab.g_kappa 用的 c_kap_* 由 make_figures.py 计算)
  输入    results/axis_c/c_az*_el*.npz;results/elev_sweep/dcorr_el*.npz(-154°)
  输出    只打印
  依赖    无项目内依赖
  运行    python analyze_kappa_azimuth.py
  状态    已完成
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
AC = r"E:\SionnaProjects\results\axis_c"
SW = r"E:\SionnaProjects\results\elev_sweep"
KAPPA0 = 28.0
STEP, MAX_LAG, MINP = 2.0, 160.0, 300
BINS = np.arange(0.0, MAX_LAG + STEP, STEP)
CTR = 0.5 * (BINS[:-1] + BINS[1:])
NB = len(CTR)
ELEVS = [10.0, 30.0, 50.0, 70.0]
AZS = [21.0, 66.0, 111.0, 156.0, 201.0, 246.0, 291.0, 336.0, -154.0]
STREET = (66.0, 156.0)


def kind(az):
    """方位相对主导街道走向的性质:与 66° 或 156° 相差 < 25° 为沿街,否则为对角"""
    d = min(min(abs((az - s) % 180.0), 180.0 - abs((az - s) % 180.0))
            for s in STREET)
    return ("沿街" if d < 25 else "对角"), d


MIN_MINORITY = 100       # 少数态至少这么多点


def indicator_acf(P, b, chunk=1200):
    """★ 除点对数闸门外,还要查**少数态的样本数**。
    实测 az=21°/el=10° 时 P(LOS)=0.01(2000 点里仅约 20 个 LOS),
    归一化因子 p(1-p)=0.0099 把噪声放大到给出 3.0 m 的假值,
    而它通过了点对数闸门 —— 点对多但全来自同一小撮点。"""
    p = float(b.mean())
    n_min = min(int(b.sum()), int(len(b) - b.sum()))
    if p <= 1e-6 or p >= 1 - 1e-6 or n_min < MIN_MINORITY:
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


def cross_1e(rho, cnt):
    """带闸门的 1/e 穿越:10 m 内至少 3 个有效 bin、相邻有效 bin 间隔 <= 6 m,否则 NaN"""
    ok = np.isfinite(rho) & (cnt >= MINP)
    idx = np.flatnonzero(ok)
    # 闸门:10 m 内 >= 3 个有效 bin,相邻间隔 <= 6 m
    if len(idx) == 0 or (CTR[idx] <= 10.0).sum() < 3 \
            or np.max(np.diff(np.r_[0.0, CTR[idx]])) > 6.0:
        return np.nan
    th = 1 / np.e
    pc, pa = 0.0, 1.0
    for c, r in zip(CTR, rho):
        if not np.isfinite(r):
            continue
        if r < th <= pa:
            return float(pc + (pa - th) / (pa - r) * (c - pc))
        pc, pa = c, r
    return np.nan


def load(az, el):
    """读某 (方位, 仰角) 的点集与 LSP:-154° 取自仰角扫描,其余取自轴 C"""
    if az > -100:
        fn = os.path.join(AC, "c_az%03.0f_el%02.0f.npz" % (az % 360, el))
        return np.load(fn) if os.path.exists(fn) else None
    f = np.load(os.path.join(SW, "dcorr_el%02.0f.npz" % el))
    r = np.load(os.path.join(AC, "c_az021_el%02.0f.npz" % el))
    key = {(round(x, 3), round(y, 3)): i
           for i, (x, y) in enumerate(zip(f["px"], f["py"]))}
    idx = np.array([key[(round(x, 3), round(y, 3))]
                    for x, y in zip(r["px"], r["py"])])
    return {"px": f["px"][idx], "py": f["py"][idx],
            "mech_los": np.asarray(f["mech_los"])[idx]}


print("LOS 指示场相关距离 [m]  vs  κ(θ) = %.0f·tan θ" % KAPPA0)
print("(轴 C 的 9 个方位 × 4 个仰角,2000 点/组,主导街道走向 66°/156°)")
print("\n%-9s %-5s" % ("方位", "性质")
      + "".join("%17s" % ("%.0f°" % e) for e in ELEVS) + "%12s" % "10→70 倍数")
rows = {}
for az in AZS:
    k, _ = kind(az)
    line = "%-9.0f %-5s" % (az, k)
    v = {}
    for el in ELEVS:
        d = load(az, el)
        if d is None:
            line += "%17s" % "—"
            continue
        b = (np.asarray(d["mech_los"]) > 1e-9).astype(float)
        rho, cnt, p = indicator_acf(np.c_[d["px"], d["py"]], b)
        if rho is None:
            line += "%17s" % ("少数态不足(P=%.3f)" % p)
            continue
        kk = cross_1e(rho, cnt)
        v[el] = kk
        line += "%17s" % ("%.1f (P=%.2f)" % (kk, p) if np.isfinite(kk)
                          else "闸门未过")
    rows[az] = v
    r = (v.get(70.0, np.nan) / v.get(10.0, np.nan)
         if np.isfinite(v.get(10.0, np.nan)) else np.nan)
    print(line + "%12s" % ("%.2fx" % r if np.isfinite(r) else "—"))

print("\n%-15s" % "κ(θ) 预测"
      + "".join("%17.1f" % (KAPPA0 * np.tan(np.radians(e))) for e in ELEVS)
      + "%12.2fx" % (np.tan(np.radians(70.0)) / np.tan(np.radians(10.0))))
for nm, sel in (("沿街均值", [a for a in AZS if kind(a)[0] == "沿街"]),
                ("对角均值", [a for a in AZS if kind(a)[0] == "对角"]),
                ("全部均值", AZS)):
    line = "%-15s" % nm
    for el in ELEVS:
        v = [rows[a][el] for a in sel
             if el in rows[a] and np.isfinite(rows[a][el])]
        line += "%17s" % ("%.1f" % np.mean(v) if v else "—")
    print(line)
line = "%-15s" % "实测/预测"
for el in ELEVS:
    v = [rows[a][el] for a in AZS
         if el in rows[a] and np.isfinite(rows[a][el])]
    line += "%17s" % ("%.2fx" % (np.mean(v)
                                 / (KAPPA0 * np.tan(np.radians(el))))
                      if v else "—")
print(line)
print("""
判读:若"10→70 倍数"在九个方位上都 << 15.7,则 tan θ 形式被否;
     沿街与对角分组若方向一致,则结论与街道走向无关。""")

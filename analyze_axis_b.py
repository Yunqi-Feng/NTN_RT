# -*- coding: utf-8 -*-
"""轴 B 完整分析:10 个 UE 位置

按方案 §7 的流程:
  1. 按 LOS/NLOS 条件化 —— 不做的话测到的是状态过程而非 LSP 残差
  2. 去趋势(仰角依赖的均值),并做 0/1/2 阶敏感性检验
  3. DS/ASA/ZSA 转 log10(与 38.811 的 lgDS/lgASA 参数化一致)
  4. 估计仰角域 ACF
  5. 拟合指数、读 1/e  —— 同时检验指数模型本身成不成立
另加:glint 事件统计(发生率、驻留长度、跳变幅度)

⚠️ 噪声去偏(方案步骤 6)需要微网格的 K 估计方差,本脚本暂未做,
   所以给出的 Δθ_corr 是**下界**。
"""
import os
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
OUT = r"E:\SionnaProjects\results\axis_b"
C0, PROXY_M = 299792458.0, 20e3
SAT_AZ = -154.0
GRID = np.arange(10.0, 80.0 + 1e-9, 0.25)
TOL = dict(cl=3.0, lgds=0.3, asa=10.0)

LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]

# 街道走向
street = {}
for line in open(r"E:\SionnaProjects\ue_positions.txt", encoding="utf-8"):
    if line.startswith("#") or not line.strip():
        continue
    x, y, s = line.split()
    street[(int(float(x)), int(float(y)))] = float(s)

# ---------------- 载入并重采样到公共网格 ----------------
S = []
# 室内位置(屋顶水平投影之下),必须剔除 —— 本研究是室外街道峡谷
INDOOR = {(480, -620), (270, 800), (-260, 800)}

for fn in sorted(glob.glob(os.path.join(OUT, "axis_b_ue_*.npz"))):
    d = np.load(fn, allow_pickle=True)
    o = np.argsort(d["elev"])
    el = d["elev"][o]
    i = np.array([int(np.argmin(np.abs(el - x))) for x in GRID])
    r = {k: d[k][o][i] for k, _, _ in LSPS}
    # ★ LOS 判据必须用 mech_los(所有跳 interaction 均为 0)。
    # 曾用"最小时延 == 代理距离/c"—— **错的**:穿墙/穿屋顶折射径走几何
    # 直线,时延与 LOS 完全相同。实测 (480,-620) 60° 处 99.68% 的功率
    # 来自一条穿屋顶的折射径,被时延判据误判为 LOS。
    if "mech_los" not in d.files:
        print("  跳过 %s:无 mech_los(流水线打补丁前跑的)"
              % os.path.basename(fn))
        continue
    r["los"] = np.asarray(d["mech_los"])[o][i] > 1e-9
    r["w99"] = d["fd_w99_hz"][o][i]
    r["ue"] = tuple(int(v) for v in np.round(d["ue"][:2]))
    if r["ue"] in INDOOR:
        print("  剔除室内位置 %s" % str(r["ue"]))
        continue
    S.append(r)
print("载入 %d 个位置,公共网格 %d 点(%.0f-%.0f°,步长 0.25°)"
      % (len(S), len(GRID), GRID[0], GRID[-1]))

# ---------------- 1) glint 事件统计 ----------------
print("\n" + "=" * 96)
print("1) 突变事件统计")
print("=" * 96)
print("%-16s %7s %7s %8s %9s %10s %10s %11s"
      % ("UE", "街道°", "街-星°", "事件数", "/10°", "LOS起始°",
         "LOS占比%", "最大|ΔCL|"))
ev_all, rate, rel_all = [], [], []
for s in S:
    F = np.stack([s["cl_db"], np.log10(np.maximum(s["ds_ns"], 1e-3)),
                  s["asa_deg"]], 1)
    dF = np.diff(F, axis=0)
    hit = np.maximum.reduce([np.abs(dF[:, 0]) / TOL["cl"],
                             np.abs(dF[:, 1]) / TOL["lgds"],
                             np.abs(dF[:, 2]) / TOL["asa"]]) > 1.0
    pos = 0.5 * (GRID[:-1] + GRID[1:])[hit]
    sd = street.get(s["ue"], np.nan)
    rel = abs(((sd - SAT_AZ + 90) % 180) - 90)
    los_on = GRID[s["los"]].min() if s["los"].any() else np.nan
    print("%-16s %7.0f %7.0f %8d %9.2f %10.2f %10.1f %11.1f"
          % (str(s["ue"]), sd, rel, hit.sum(),
             10 * hit.sum() / (GRID[-1] - GRID[0]), los_on,
             100 * s["los"].mean(), np.abs(dF[:, 0]).max()))
    s["ev"] = pos
    ev_all.append(pos)
    rate.append(10 * hit.sum() / (GRID[-1] - GRID[0]))
    rel_all.append(rel)

rate, rel_all = np.array(rate), np.array(rel_all)
cc = np.corrcoef(rel_all, rate)[0, 1]
print("\n事件率 %.2f ± %.2f 次/10°(范围 %.2f-%.2f)"
      % (rate.mean(), rate.std(), rate.min(), rate.max()))
print("事件率 vs 街-星夹角 的相关系数 r = %+.3f  -> %s"
      % (cc, "有弱相关" if abs(cc) > 0.5 else "**无显著相关**"))

allev = np.concatenate(ev_all)
print("\n事件在仰角上的分布(全部 %d 个事件):" % len(allev))
for lo in range(10, 80, 10):
    n = ((allev >= lo) & (allev < lo + 10)).sum()
    print("  %2d-%2d°: %3d  %s" % (lo, lo + 10, n, "#" * n))
print("  -> 低仰角段(10-40°)占 %.0f%%"
      % (100 * (allev < 40).sum() / len(allev)))

# 驻留长度 = 相邻事件间隔
dwell = np.concatenate([np.diff(p) for p in ev_all if len(p) > 1])
print("\n状态驻留长度(相邻事件间隔): 中位 %.2f°, 均值 %.2f°, "
      "范围 %.2f-%.2f°" % (np.median(dwell), dwell.mean(),
                           dwell.min(), dwell.max()))

# ---------------- 2) LSP 分组统计 ----------------
print("\n" + "=" * 96)
print("2) LSP 按 LOS/NLOS 分组(10 个位置汇总)")
print("=" * 96)
print("%-10s %22s %22s %12s" % ("", "NLOS", "LOS", "差值"))
for k, lab, lg in LSPS:
    a = np.concatenate([s[k][~s["los"]] for s in S])
    b = np.concatenate([s[k][s["los"]] for s in S])
    if lg:
        a, b = np.log10(np.maximum(a, 1e-3)), np.log10(np.maximum(b, 1e-3))
    print("%-10s %10.2f ± %-9.2f %10.2f ± %-9.2f %12.2f"
          % (lab, a.mean(), a.std(), b.mean(), b.std(), b.mean() - a.mean()))
print("(DS/ASA/ZSA 为 log10 值,与 38.811 的 lgDS/lgASA 参数化一致)")

# ---------------- 3) 条件化 ACF ----------------
print("\n" + "=" * 96)
print("3) 仰角域 ACF 与 Δθ_corr(按状态条件化 + 去趋势)")
print("=" * 96)


def acf_for(key, lg, state, order):
    """返回 lag 数组与 ACF。只用**两端同状态**的样本对。"""
    res = []
    for s in S:
        m = s["los"] if state == "LOS" else ~s["los"]
        if m.sum() < 40:
            continue
        x = s[key].astype(float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        v = np.full(len(GRID), np.nan)
        # 去趋势:在该位置该状态的样本上拟合 order 阶多项式
        p = np.polyfit(GRID[m], x[m], order)
        v[m] = x[m] - np.polyval(p, GRID[m])
        res.append(v)
    if not res:
        return None, None
    R = np.array(res)
    nl = 240                                   # 最大 lag 60°
    num = np.zeros(nl)
    cnt = np.zeros(nl)
    var = np.nanvar(R)
    for k in range(nl):
        a, b = R[:, :len(GRID) - k], R[:, k:]
        g = np.isfinite(a) & np.isfinite(b)
        if g.sum() > 30:
            num[k] = np.nansum(a[g] * b[g])
            cnt[k] = g.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < 30] = np.nan
    return np.arange(nl) * 0.25, acf


def d_corr(lag, acf):
    """ACF 首次降到 1/e 的 lag(线性插值)"""
    th = 1.0 / np.e
    for i in range(1, len(acf)):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return lag[i - 1] + (acf[i - 1] - th) / (acf[i - 1] - acf[i]) * 0.25
    return np.nan


print("%-8s %8s %12s %12s %12s %10s"
      % ("LSP", "状态", "0阶去趋势", "1阶", "2阶", "敏感性"))
curves = {}
for k, lab, lg in LSPS:
    for st in ("NLOS", "LOS"):
        ds = []
        for o in (0, 1, 2):
            lag, acf = acf_for(k, lg, st, o)
            if acf is None:
                ds.append(np.nan)
                continue
            ds.append(d_corr(lag, acf))
            if o == 1:
                curves[(lab, st)] = (lag, acf)
        sp = np.nanmax(ds) - np.nanmin(ds)
        print("%-8s %8s %12.2f %12.2f %12.2f %10s"
              % (lab, st, ds[0], ds[1], ds[2],
                 "稳健" if sp < 0.5 * np.nanmean(ds) else "⚠ 敏感"))
print("\n单位:度。'敏感'表示去趋势阶数改变会让 Δθ_corr 变动超过 50%,")
print("说明轨迹相对真实相关长度太短,该值应作为**下界**看待。")

# ---------------- 4) 指数模型是否成立 ----------------
fig, axes = plt.subplots(2, 5, figsize=(17, 6.5), sharex=True, sharey=True)
for j, (k, lab, lg) in enumerate(LSPS):
    for i, st in enumerate(("NLOS", "LOS")):
        ax = axes[i, j]
        if (lab, st) not in curves:
            ax.set_visible(False)
            continue
        lag, acf = curves[(lab, st)]
        ax.semilogy(lag, np.maximum(acf, 1e-3), lw=1.2)
        dc = d_corr(lag, acf)
        if np.isfinite(dc):
            ax.semilogy(lag, np.exp(-lag / dc), "--", lw=1.0, color="C3",
                        label="exp(-x/%.1f)" % dc)
            ax.axhline(1 / np.e, color="0.7", lw=0.8)
            ax.legend(fontsize=7)
        ax.set_ylim(1e-2, 1.4)
        ax.set_xlim(0, 30)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_title(lab)
        if j == 0:
            ax.set_ylabel(st + "\nACF")
        if i == 1:
            ax.set_xlabel("Elevation lag (deg)")
fig.suptitle("Axis B: elevation-domain ACF (10 UE positions, detrended "
             "order 1, conditioned on LOS/NLOS).  "
             "Straight line on semilog = exponential model holds")
fig.tight_layout()
p = os.path.join(OUT, "axis_b_acf.png")
fig.savefig(p, dpi=130)
print("\nsaved", p)

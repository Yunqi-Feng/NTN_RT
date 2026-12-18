# -*- coding: utf-8 -*-
"""轴 B 的两个关键结论

假说 1:仰角域的去相关由**突变事件过程**主导,而非平滑随机场。
        若如此,对平均驻留长度 L 的随机电报过程,ACF = exp(-2Δ/L),
        即 Δθ_corr ≈ L/2。逐位置检验这个关系。

结论 2(课题的核心论断):把 Δθ_corr 换算成时间,与行人走过 d_corr
        所需时间比较。若前者远短,就**定量证明 NTN 的空间一致性必须
        由仰角驱动而非位移驱动** —— 直接挑战 38.811 沿用地面模型。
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
GRID = np.arange(10.0, 80.0 + 1e-9, 0.25)
TOL = dict(cl=3.0, lgds=0.3, asa=10.0)
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]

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
    r["ue"] = tuple(int(v) for v in np.round(d["ue"][:2]))
    if r["ue"] in INDOOR:
        print("  剔除室内位置 %s" % str(r["ue"]))
        continue
    S.append(r)


def dcorr_pos(s, key, lg, order=1, state=None):
    """单个位置的 Δθ_corr

    state=None 为全程(含 LOS/NLOS 台阶,会虚高,仅用于假说 1 的对照);
    state="LOS"/"NLOS" 为**条件化**版本 —— 方案 §7 步骤 1 要求的做法,
    只用两端同状态的样本对。
    """
    x = s[key].astype(float)
    if lg:
        x = np.log10(np.maximum(x, 1e-3))
    if state is None:
        m = np.ones(len(GRID), bool)
    else:
        m = s["los"] if state == "LOS" else ~s["los"]
    if m.sum() < 40:
        return np.nan
    p = np.polyfit(GRID[m], x[m], order)
    v = np.full(len(GRID), np.nan)
    v[m] = x[m] - np.polyval(p, GRID[m])
    var = np.nanvar(v)
    if not np.isfinite(var) or var <= 0:
        return np.nan
    nl = 160
    acf = np.full(nl, np.nan)
    for k in range(nl):
        a, b = v[:len(v) - k], v[k:]
        g = np.isfinite(a) & np.isfinite(b)
        if g.sum() > 20:
            acf[k] = np.mean(a[g] * b[g]) / var
    th = 1 / np.e
    for k in range(1, nl):
        if np.isfinite(acf[k]) and acf[k] < th <= acf[k - 1]:
            return (k - 1 + (acf[k - 1] - th) / (acf[k - 1] - acf[k])) * 0.25
    return np.nan


print("=" * 92)
print("假说 1:Δθ_corr ≈ 平均事件间隔 / 2 ?")
print("=" * 92)
print("%-16s %10s %10s %10s %10s %10s"
      % ("UE", "事件数", "平均间隔°", "间隔/2", "Δθcorr(CL)", "Δθcorr(lgDS)"))
L, Dc, Dd = [], [], []
for s in S:
    F = np.stack([s["cl_db"], np.log10(np.maximum(s["ds_ns"], 1e-3)),
                  s["asa_deg"]], 1)
    dF = np.diff(F, axis=0)
    hit = np.maximum.reduce([np.abs(dF[:, 0]) / TOL["cl"],
                             np.abs(dF[:, 1]) / TOL["lgds"],
                             np.abs(dF[:, 2]) / TOL["asa"]]) > 1.0
    pos = 0.5 * (GRID[:-1] + GRID[1:])[hit]
    gap = np.mean(np.diff(pos)) if len(pos) > 1 else np.nan
    a = dcorr_pos(s, "cl_db", False)
    b = dcorr_pos(s, "ds_ns", True)
    print("%-16s %10d %10.2f %10.2f %10.2f %10.2f"
          % (str(s["ue"]), hit.sum(), gap, gap / 2, a, b))
    L.append(gap); Dc.append(a); Dd.append(b)

L, Dc, Dd = np.array(L), np.array(Dc), np.array(Dd)
m = np.isfinite(L) & np.isfinite(Dc)
print("\nΔθ_corr(CL) vs 平均间隔/2 : r = %+.3f,  比值 %.2f ± %.2f"
      % (np.corrcoef(L[m] / 2, Dc[m])[0, 1],
         np.mean(Dc[m] / (L[m] / 2)), np.std(Dc[m] / (L[m] / 2))))
m2 = np.isfinite(L) & np.isfinite(Dd)
print("Δθ_corr(lgDS) vs 平均间隔/2: r = %+.3f,  比值 %.2f ± %.2f"
      % (np.corrcoef(L[m2] / 2, Dd[m2])[0, 1],
         np.mean(Dd[m2] / (L[m2] / 2)), np.std(Dd[m2] / (L[m2] / 2))))

# ---------------- 结论 2 ----------------
print("\n" + "=" * 92)
print("结论 2:仰角驱动 vs 位移驱动,哪个让信道先去相关?")
print("=" * 92)

# dθ/dt 来自轨道引擎(近天顶过境,10→80°)
DTH = {10: 0.119, 20: 0.152, 30: 0.234, 40: 0.333, 50: 0.438,
       60: 0.536, 70: 0.616, 80: 0.669}
# 38.811 的水平相关距离(dense urban)
D38 = {"DS": (30, 40), "ASA": (15, 50), "SF": (37, 50), "ZSA": (15, 50)}
V_UE = 1.0            # 行人 m/s

print("★ 必须用**条件化**的 Δθ_corr。未条件化的版本含 LOS/NLOS 台阶,")
print("  测到的是状态过程而非 LSP 残差(方案 §7 步骤 1)。")
print("\n%-8s %14s %14s %14s %14s"
      % ("LSP", "NLOS 1阶", "NLOS 0阶", "LOS 1阶", "LOS 0阶"))
dth_all = {}
for lab, key, lg in (("CL", "cl_db", False), ("lgDS", "ds_ns", True),
                     ("lgASA", "asa_deg", True), ("lgZSA", "zsa_deg", True),
                     ("XPR", "xpr_db", False)):
    cells = []
    for st in ("NLOS", "LOS"):
        for o in (1, 0):
            v = np.array([dcorr_pos(s, key, lg, o, st) for s in S])
            cells.append(np.nanmedian(v))
    # 取两状态 1 阶的中位数作代表(保守下界)
    dth_all[lab] = (np.nanmedian([cells[0], cells[2]]),
                    min(cells[0], cells[2]), max(cells[1], cells[3]))
    print("%-8s %14.2f %14.2f %14.2f %14.2f"
          % (lab, cells[0], cells[1], cells[2], cells[3]))
print("\n代表值取两状态 1 阶的中位数(保守下界);0 阶给出上界。")

print("\n换算成时间 T_corr = Δθ_corr / (dθ/dt):")
print("%8s %10s %14s %14s %16s"
      % ("仰角", "dθ/dt °/s", "T_corr(CL) s", "T_corr(lgDS) s",
         "行人 t_UE s (DS)"))
for el in (10, 20, 30, 40, 50, 60, 70, 80):
    w = DTH[el]
    tc = dth_all["CL"][0] / w
    td = dth_all["lgDS"][0] / w
    tu = D38["DS"][1] / V_UE          # NLOS 的 40 m
    print("%8d %10.3f %14.1f %14.1f %16.1f" % (el, w, tc, td, tu))

tc_rng = [dth_all["CL"][0] / DTH[e] for e in DTH]
print("\n  T_corr(CL) 全程 %.1f - %.1f s" % (min(tc_rng), max(tc_rng)))
print("  行人走过 38.811 的 d_corr:  DS 40 m -> 40 s,  SF 50 m -> 50 s")
print("  -> 卫星运动让信道去相关的速度比行人快 %.1f - %.1f 倍"
      % (40 / max(tc_rng), 50 / min(tc_rng)))
print("""
注意:
  * Δθ_corr 用 1 阶去趋势,是**下界**(0 阶给出的值大 1.5-2 倍)
  * 未做噪声去偏(需微网格 K 的估计方差),会进一步低估
  * 行人侧用的是 38.811 的标称值,不是本研究实测 —— 轴 A 跑完才能自洽对比
""")

# ---------------- 图 ----------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
ax[0].scatter(L / 2, Dc, s=36, label="CL")
ax[0].scatter(L / 2, Dd, s=36, marker="s", label="lgDS")
lim = [0, max(np.nanmax(L / 2), np.nanmax(Dc)) * 1.1]
ax[0].plot(lim, lim, "k--", lw=0.9, label="y = x")
ax[0].set_xlabel("Half mean event spacing (deg)")
ax[0].set_ylabel(r"$\Delta\theta_{corr}$ (deg)")
ax[0].set_title("Decorrelation is set by the event process")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

els = np.array(sorted(DTH))
w = np.array([DTH[e] for e in els])
for lab in ("CL", "lgDS", "lgASA"):
    ax[1].plot(els, dth_all[lab][0] / w, "-o", ms=3, label="T_corr " + lab)
ax[1].axhline(40, color="C3", ls="--", label="pedestrian, DS 40 m @1 m/s")
ax[1].axhline(50, color="C4", ls=":", label="pedestrian, SF 50 m @1 m/s")
ax[1].set_yscale("log")
ax[1].set_xlabel("Elevation angle (deg)")
ax[1].set_ylabel("Decorrelation time (s)")
ax[1].set_title("Satellite motion vs UE motion")
ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
fig.tight_layout()
p = os.path.join(OUT, "axis_b_conclusion.png")
fig.savefig(p, dpi=130)
print("saved", p)

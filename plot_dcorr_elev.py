# -*- coding: utf-8 -*-
"""仰角扫描出图:d_corr / LSP 均值 / 机制占比 / 材质占比 vs 仰角

四块面板对应课题的四层论证:
  (a) d_corr vs 仰角   —— 直接打 38.811 "相关距离与仰角无关"
  (b) LSP 均值 vs 仰角 —— 证明多径几何本身是对的(与 38.811 趋势一致)
  (c) 机制占比 vs 仰角 —— **为什么**相关距离随仰角变:主导机制在换
  (d) 材质占比 vs 仰角 —— 散射体类别在换(立面 -> 屋顶/地面)

图里一律用英文标注(论文图的惯例,也避开 Windows 下中文字体缺失)。
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
SW = r"E:\SionnaProjects\results\elev_sweep"
from analyze_elev_sweep import one, LSPS, REF_811     # noqa  复用同一估计器

STATE = "NLOS"
COL = dict(CL="#c0392b", lgDS="#2980b9", lgASA="#27ae60",
           lgZSA="#8e44ad", XPR="#d35400")

files = sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el"))
if not files:
    print("还没有数据"); sys.exit(0)

rows = []
for fn in files:
    f = np.load(os.path.join(SW, fn))
    el = float(f["elev"])
    P = np.c_[f["px"], f["py"]]
    reg = np.asarray(f["region"], int)
    los = np.asarray(f["mech_los"]) > 1e-9
    sel = ~los if STATE == "NLOS" else los
    # ★ 样本太少不画:80° 的 NLOS 只有 318 点(LOS 占比 89.4%),
    #   ACF 会很噪,画出来会被误读成趋势反转。
    if sel.sum() < 400:
        print("  %s %s 仅 %d 点,跳过" % (fn, STATE, sel.sum()), flush=True)
        continue
    r = dict(el=el, los_frac=float(los.mean()), n=int(sel.sum()))
    for key, lab, lg in LSPS:
        x = np.asarray(f[key], float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        s = sel & np.isfinite(x)
        dc, lo, hi, fdc, fa, _ = one(P[s], reg[s], x[s])
        r["dc_" + lab] = dc; r["lo_" + lab] = lo; r["hi_" + lab] = hi
        r["mu_" + lab] = float(np.nanmean(x[s]))
    for k in f.files:
        if k.startswith("mech_") or k.startswith("mat_"):
            r[k] = float(np.mean(np.asarray(f[k])[sel]))
    rows.append(r)
    print("  %s 完成" % fn, flush=True)

els = np.array([r["el"] for r in rows])
o = np.argsort(els); els = els[o]; rows = [rows[i] for i in o]
fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.5))

# (a) d_corr vs elevation
a = ax[0, 0]
for key, lab, lg in LSPS:
    y = np.array([r["dc_" + lab] for r in rows])
    lo = np.array([r["lo_" + lab] for r in rows])
    hi = np.array([r["hi_" + lab] for r in rows])
    a.plot(els, y, "o-", color=COL[lab], label=lab, lw=1.8, ms=5)
    a.fill_between(els, lo, hi, color=COL[lab], alpha=0.13, lw=0)
    ref = REF_811[lab][1]
    if ref:
        a.axhline(ref, color=COL[lab], ls=":", lw=1.1, alpha=0.75)
a.set_xlabel("Elevation [deg]"); a.set_ylabel(r"$d_{corr}$ [m]")
a.set_title("(a) Decorrelation distance vs elevation (%s)\n"
            "dotted = TR 38.811 (constant over 10-90 deg)" % STATE,
            fontsize=10)
a.set_yscale("log"); a.grid(alpha=.3); a.legend(fontsize=8, ncol=2)

# (b) LSP means
b = ax[0, 1]
for key, lab, lg in LSPS:
    y = np.array([r["mu_" + lab] for r in rows])
    b.plot(els, y, "s-", color=COL[lab], label=lab, lw=1.8, ms=5)
b.set_xlabel("Elevation [deg]")
b.set_ylabel("LSP mean  (log10 for DS/ASA/ZSA, dB for CL/XPR)")
b.set_title("(b) LSP means vs elevation", fontsize=10)
b.grid(alpha=.3); b.legend(fontsize=8, ncol=2)

# (c) mechanism shares
c = ax[1, 0]
for nm, cc in (("specular", "#c0392b"), ("diffuse", "#2980b9"),
               ("diffraction", "#27ae60"), ("refraction", "#8e44ad"),
               ("los", "#7f8c8d")):
    k = "mech_" + nm
    if k in rows[0]:
        c.plot(els, [100 * r[k] for r in rows], "o-", color=cc, label=nm,
               lw=1.8, ms=5)
c.plot(els, [100 * r["los_frac"] for r in rows], "k--", lw=1.2,
       label="LOS point fraction (all states)")
c.set_xlabel("Elevation [deg]"); c.set_ylabel("Power share [%]")
c.set_title("(c) Propagation mechanism shares — why $d_{corr}$ moves",
            fontsize=10)
c.grid(alpha=.3); c.legend(fontsize=8)

# (d) material shares
d = ax[1, 1]
mk = sorted(k for k in rows[0] if k.startswith("mat_"))
for k in mk:
    y = np.array([100 * r[k] for r in rows])
    if y.max() < 0.5:
        continue
    d.plot(els, y, "o-", label=k[4:], lw=1.8, ms=5)
d.set_xlabel("Elevation [deg]"); d.set_ylabel("Power share [%]")
d.set_title("(d) Scatterer material shares", fontsize=10)
d.grid(alpha=.3); d.legend(fontsize=8)

fig.suptitle("Paris dense urban, 2 GHz, azimuth -154 deg, %d pts x 2 regions "
             "(400x400 m), samples=2e6, edge diffraction on" % rows[0]["n"],
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(SW, "dcorr_vs_elevation.png")
fig.savefig(out, dpi=150)
print("\n已保存 %s" % out)

print("\n%-6s %8s %8s" % ("仰角", "LOS点%", "NLOS点")
      + "".join("%10s" % l for _, l, _ in LSPS))
for r in rows:
    print("%-6.0f %8.1f %8d" % (r["el"], 100 * r["los_frac"], r["n"])
          + "".join("%10.1f" % r["dc_" + l] for _, l, _ in LSPS))

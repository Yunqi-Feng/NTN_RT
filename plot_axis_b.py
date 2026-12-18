# -*- coding: utf-8 -*-
"""轴 B 结果绘图:LSP 随仰角,标出 LOS/NLOS 与 glint 事件"""
import os
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
OUT = r"E:\SionnaProjects\results\axis_b"
fn = (sys.argv[1] if len(sys.argv) > 1
      else sorted(glob.glob(os.path.join(OUT, "*.npz")))[0])
d = np.load(fn, allow_pickle=True)

el = d["elev"]
o = np.argsort(el)
el = el[o]
g = {k: d[k][o] for k in ("cl_db", "ds_ns", "asa_deg", "zsa_deg",
                          "xpr_db", "fd_spread_hz", "fd_w99_hz",
                          "fd_los_hz", "excess_loss_db")}
# LOS 判据:存在纯直射径 <=> 最小时延恰等于代理距离 / c
# (新版流水线会直接存 mech_los;旧文件用这个严格等价的几何判据)
C0 = 299792458.0
if "mech_los" in d.files:
    is_los = d["mech_los"][o] > 1e-9
else:
    tau0 = d["tau_min_s"][o]
    is_los = (tau0 - 20e3 / C0) < 1e-10

# 事件 = 相邻快照间 CL 或 log10(DS) 或 ASA 的显著跳变
jump = (np.abs(np.diff(g["cl_db"])) > 3.0) | \
       (np.abs(np.diff(np.log10(np.maximum(g["ds_ns"], 1e-3)))) > 0.3) | \
       (np.abs(np.diff(g["asa_deg"])) > 10.0)
ev = 0.5 * (el[:-1] + el[1:])[jump]

PANELS = [("cl_db", "Clutter loss (dB)", False),
          ("ds_ns", "RMS delay spread (ns)", True),
          ("asa_deg", "ASA (deg)", False),
          ("zsa_deg", "ZSA (deg)", False),
          ("xpr_db", "XPR (dB)", False),
          ("fd_w99_hz", "Doppler spread, 99% width (Hz)", True)]

fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
for ax, (k, lab, logy) in zip(axes.ravel(), PANELS):
    ax.plot(el, g[k], "-", lw=1.2, color="C0", zorder=3)
    ax.scatter(el[is_los], g[k][is_los], s=9, color="C3", zorder=4,
               label="LOS present")
    for e in ev:
        ax.axvline(e, color="0.75", lw=0.7, zorder=1)
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(lab)
    ax.grid(alpha=0.3)
axes[0, 0].legend(loc="upper right", fontsize=8)
for ax in axes[-1]:
    ax.set_xlabel("Elevation angle (deg)")
fig.suptitle("Axis B: LSPs vs elevation, Paris (UE %s)   "
             "grey lines = abrupt events, %d snapshots"
             % (np.round(d["ue"][:2]).astype(int).tolist(), len(el)))
fig.tight_layout()
p1 = os.path.join(OUT, "axis_b_lsp.png")
fig.savefig(p1, dpi=130)
print("saved", p1)

# ---- Doppler 三种定义的对照 ----
fig2, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(el, d["fd_spread_hz"][o], label="power-weighted RMS", lw=1.3)
ax.plot(el, d["fd_w99_hz"][o], label="99% power spectral width", lw=1.3)
ax.plot(el, d["fd_ptp_hz"][o], label="full peak-to-peak", lw=1.0, alpha=.7)
ax.axhspan(1, 3, color="C2", alpha=0.15,
           label="Ning (ICCC 2024) reported 1-3 Hz")
ax.set_yscale("log")
ax.set_xlabel("Elevation angle (deg)")
ax.set_ylabel("Doppler spread (Hz)")
ax.set_title("Doppler spread from satellite motion "
             "(proxy-distance scaling applied)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig2.tight_layout()
p2 = os.path.join(OUT, "axis_b_doppler.png")
fig2.savefig(p2, dpi=130)
print("saved", p2)

# ---- 两个状态的统计 ----
print("\n%-22s %12s %12s" % ("", "NLOS", "LOS"))
for k, lab in (("cl_db", "CL (dB)"), ("ds_ns", "DS (ns)"),
               ("asa_deg", "ASA (deg)"), ("zsa_deg", "ZSA (deg)"),
               ("xpr_db", "XPR (dB)")):
    a, b = g[k][~is_los], g[k][is_los]
    print("%-22s %6.1f +- %4.1f %6.1f +- %4.1f"
          % (lab, a.mean(), a.std(), b.mean(), b.std()))
print("\n快照数: NLOS %d, LOS %d;LOS 起始仰角 %.3f°"
      % ((~is_los).sum(), is_los.sum(), el[is_los].min()))
print("检出突变事件 %d 处: %s" % (len(ev),
                                 ", ".join("%.2f" % x for x in ev)))

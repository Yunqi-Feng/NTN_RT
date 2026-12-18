# -*- coding: utf-8 -*-
"""三个 UE 位置的轴 B 结果对照

注意:UE1 是用旧判据(只看 CL)跑的,细化点比后两个少。
为公平对比,**事件检测统一在均匀网格子集(281 点)上重做**,
细化点只用来给出事件边界的宽度。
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
C0 = 299792458.0
PROXY_M = 20e3
TOL = dict(cl=3.0, lgds=0.3, asa=10.0)

# UE -> 街道走向(由墙脚点 PCA 估),卫星方位固定 -154°
STREET = {(-380, -600): 117.0, (480, -620): 0.0, (600, 260): 39.0}
SAT_AZ = -154.0

files = sorted(glob.glob(os.path.join(OUT, "axis_b_ue_*.npz")))
sets = []
for fn in files:
    d = np.load(fn, allow_pickle=True)
    el = d["elev"]
    o = np.argsort(el)
    el = el[o]
    g = {k: d[k][o] for k in ("cl_db", "ds_ns", "asa_deg", "zsa_deg",
                              "xpr_db", "fd_w99_hz", "fd_spread_hz",
                              "tau_min_s", "n_full")}
    # 重采样到公共 0.25° 网格。
    # 不能按"仰角是否为 0.25 的整数倍"筛 —— 存的 elev 是**实际达到**的
    # 仰角(由时间插值得到),不是网格标称值。三个文件的细化点数不同
    # (旧判据 25 个 vs 新判据 95/50 个),直接在全集上检测会让细化多的
    # 位置被重复计数,必须先拉到同一张网格。
    grid = np.arange(10.0, 80.0 + 1e-9, 0.25)
    idx = np.array([int(np.argmin(np.abs(el - x))) for x in grid])
    uni = np.zeros(len(el), bool)
    uni[np.unique(idx)] = True
    is_los = (g["tau_min_s"] - PROXY_M / C0) < 1e-10
    sets.append(dict(fn=fn, ue=tuple(int(x) for x in np.round(d["ue"][:2])),
                     el=el, uni=uni, los=is_los, grid=grid, gidx=idx, **g))


def events(s):
    """在公共网格上检测突变,返回 (位置, ΔCL, ΔlgDS, ΔASA)"""
    i = s["gidx"]
    e = s["el"][i]
    F = np.stack([s["cl_db"][i],
                  np.log10(np.maximum(s["ds_ns"][i], 1e-3)),
                  s["asa_deg"][i]], axis=1)
    out = []
    for i in range(len(e) - 1):
        d = F[i + 1] - F[i]
        if max(abs(d[0]) / TOL["cl"], abs(d[1]) / TOL["lgds"],
               abs(d[2]) / TOL["asa"]) > 1.0:
            out.append((0.5 * (e[i] + e[i + 1]), *d))
    return out


print("=" * 100)
print("三个 UE 位置对照(事件检测统一在 281 点均匀网格上重做)")
print("=" * 100)
print("%-16s %7s %9s %7s %9s %9s %11s %9s"
      % ("UE(场景)", "街道°", "街-星夹角", "快照", "事件数", "LOS起始°",
         "LOS占比%", "路径数中位"))
for s in sets:
    st = STREET.get(s["ue"], np.nan)
    rel = abs(((st - SAT_AZ + 90) % 180) - 90)      # 街道与卫星方位的夹角
    ev = events(s)
    los_on = s["el"][s["los"]].min() if s["los"].any() else np.nan
    print("%-16s %7.0f %9.0f %7d %9d %9.2f %11.1f %9d"
          % (str(s["ue"]), st, rel, s["uni"].sum(), len(ev), los_on,
             100 * s["los"][s["uni"]].mean(),
             int(np.median(s["n_full"]))))

print("\n" + "=" * 100)
print("LSP 按 LOS/NLOS 分组(均匀子集,均值 ± 标准差)")
print("=" * 100)
for k, lab, f in (("cl_db", "CL (dB)", "%6.1f"), ("ds_ns", "DS (ns)", "%6.1f"),
                  ("asa_deg", "ASA (deg)", "%6.1f"),
                  ("zsa_deg", "ZSA (deg)", "%6.1f"),
                  ("xpr_db", "XPR (dB)", "%6.1f"),
                  ("fd_w99_hz", "Doppler w99 (Hz)", "%6.2f")):
    print("%-18s" % lab, end="")
    for s in sets:
        u = s["uni"]
        a, b = s[k][u & ~s["los"]], s[k][u & s["los"]]
        print(("  %s±%s / %s±%s" % (f, f, f, f))
              % (a.mean() if len(a) else np.nan, a.std() if len(a) else 0,
                 b.mean() if len(b) else np.nan, b.std() if len(b) else 0),
              end="")
    print()
print("(每格: NLOS 均值±标准差 / LOS 均值±标准差)")

print("\n" + "=" * 100)
print("事件位置")
print("=" * 100)
for s in sets:
    ev = events(s)
    print("UE %-14s %2d 处: %s" % (str(s["ue"]), len(ev),
                                   ", ".join("%.2f" % e[0] for e in ev)))
    big = [e for e in ev if abs(e[1]) > 10]
    if big:
        print("    其中 |ΔCL| > 10 dB 的 %d 处: %s" %
              (len(big), ", ".join("%.2f(%+.0fdB)" % (e[0], e[1])
                                   for e in big)))

# ---------------- 图 ----------------
fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
cols = ["C0", "C1", "C2"]
P = [("cl_db", "Clutter loss (dB)", False),
     ("ds_ns", "RMS delay spread (ns)", True),
     ("asa_deg", "ASA (deg)", False),
     ("zsa_deg", "ZSA (deg)", False),
     ("xpr_db", "XPR (dB)", False),
     ("fd_w99_hz", "Doppler spread, 99% width (Hz)", True)]
for ax, (k, lab, logy) in zip(axes.ravel(), P):
    for s, c in zip(sets, cols):
        u = s["uni"]
        ax.plot(s["el"][u], s[k][u], "-", lw=1.0, color=c, alpha=0.85,
                label="UE %s (street %.0f°)" % (s["ue"],
                                                STREET.get(s["ue"], np.nan)))
        m = u & s["los"]
        ax.scatter(s["el"][m], s[k][m], s=5, color=c, zorder=4)
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(lab)
    ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=7, loc="upper right")
for ax in axes[-1]:
    ax.set_xlabel("Elevation angle (deg)")
fig.suptitle("Axis B across three UE positions, Paris  "
             "(dots = LOS present; satellite azimuth fixed at -154 deg)")
fig.tight_layout()
p = os.path.join(OUT, "axis_b_compare.png")
fig.savefig(p, dpi=130)
print("\nsaved", p)

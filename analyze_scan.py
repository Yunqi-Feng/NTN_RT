# -*- coding: utf-8 -*-
"""仰角扫描结果分析:P_LoS(θ) 与三段功率比 —— 文档列为第一批优先级的输出"""
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCAN_DIR = r"E:\SionnaProjects\results\Beijing_NTN\scan"
rows = []
for fn in sorted(glob.glob(os.path.join(SCAN_DIR, "snap_*.npz"))):
    d = np.load(fn, allow_pickle=True)
    n_ue = len(d["ue_positions"])
    # 逐 UE 判断是否存在 LOS(用逐 UE 的 LOS 功率)
    p_los_ue = d["agg_p_los_per_ue"]
    rows.append(dict(
        el=float(d["elevation_deg"]), S=float(d["scattering_coefficient"]),
        n_ue=n_ue, p_los_ue=p_los_ue,
        P_LoS=float(np.mean(p_los_ue > 0)),
        p_los=float(d["agg_p_los"]), p_spec=float(d["agg_p_specular"]),
        p_diff=float(d["agg_p_diffuse"]), p_dfr=float(d["agg_p_diffraction"]),
        p_tot=float(d["agg_p_total"]),
    ))
rows.sort(key=lambda r: (r["S"], r["el"]))
el = np.array([r["el"] for r in rows])
db = lambda p: 10 * np.log10(np.asarray(p) + 1e-30)

print("=" * 72)
print(f"{'仰角':>6}{'P_LoS':>9}{'LOS占比':>10}{'镜面占比':>10}"
      f"{'漫散占比':>10}{'绕射占比':>10}")
print("-" * 72)
for r in rows:
    t = r["p_tot"]
    print(f"{r['el']:>6.0f}{r['P_LoS']:>9.2f}"
          f"{100*r['p_los']/t:>9.1f}%{100*r['p_spec']/t:>9.1f}%"
          f"{100*r['p_diff']/t:>9.1f}%{100*r['p_dfr']/t:>9.1f}%")
print("=" * 72)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# (左) P_LoS(θ)
ax1.plot(el, [r["P_LoS"] for r in rows], "o-", lw=2, color="C0")
ax1.set_xlabel("Elevation $\\theta$ (deg)"); ax1.set_ylabel("$P_{LoS}$")
ax1.set_title("LOS probability $P_{LoS}(\\theta)$ — Beijing scene")
ax1.set_ylim(0, 1.05); ax1.grid(alpha=0.3)

# (右) 三段功率比
tot = np.array([r["p_tot"] for r in rows])
for key, lab, c in [("p_los", "LOS (direct)", "C0"),
                    ("p_spec", "Coherent specular", "C1"),
                    ("p_diff", "Incoherent diffuse", "C2"),
                    ("p_dfr", "Diffraction", "C3")]:
    ax2.plot(el, 100 * np.array([r[key] for r in rows]) / tot,
             "o-", lw=2, color=c, label=lab)
ax2.set_xlabel("Elevation $\\theta$ (deg)")
ax2.set_ylabel("Share of total received power (%)")
ax2.set_title("Three-way power split vs elevation (key GBSCM input)")
ax2.grid(alpha=0.3); ax2.legend()

plt.tight_layout()
out = os.path.join(SCAN_DIR, "..", "scan_summary.png")
plt.savefig(out, dpi=130)
print("已保存:", os.path.abspath(out))

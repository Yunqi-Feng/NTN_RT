# -*- coding: utf-8 -*-
"""
两城对比总览图(2026-12-10):读 results/two_city/figdata.npz(two_city_figdata.py 生成),
画 6 个面板(横轴仰角):P_LOS、NLOS CL 均值、NLOS CL σ、NLOS lgDS、NLOS CL d_corr(95% CI)、LOS K_dual。
每组一种颜色 + 一种标记(颜色按 dataviz 默认分类色板前 5 位、固定顺序;标记保证不靠颜色区分);
3GPP TR 38.811 稠密城区为黑色虚线。

  输出  results/two_city/two_city_overview.png(审阅用 PNG;论文版另用 MATLAB)
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"E:\SionnaProjects"
D = os.path.join(ROOT, "results", "two_city")
o = np.load(os.path.join(D, "figdata.npz"))
el = o["el9"]

SER = [("paris|R1+R2|S2", "Paris R1+R2 (LCZ 2)", "#257de0", "o"),
       ("paris|R3|S2", "Paris R3 (~LCZ 5)", "#f47230", "s"),
       ("manhattan|LCZ1|MH", "Manhattan LCZ 1", "#00b894", "^"),
       ("manhattan|LCZ2a|MH", "Manhattan LCZ 2a", "#f2a600", "D"),
       ("manhattan|LCZ2b|MH", "Manhattan LCZ 2b", "#ee7fac", "v")]
REF = dict(color="#222222", ls="--", lw=1.5, label="TR 38.811 dense urban")

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888888", "xtick.color": "#555555", "ytick.color": "#555555"})
fig, ax = plt.subplots(2, 3, figsize=(11, 6.6))
ax = ax.ravel()


def lines(a, key, sl=slice(None), ci=None):
    for tag, lab, c, m in SER:
        k = key % tag
        if k not in o.files:
            continue
        v = o[k]
        if v.ndim == 2:                                  # d_corr: (el, 3) = 值, CI 下, CI 上
            y, lo, hi = v[sl, 0], v[sl, 1], v[sl, 2]
            a.fill_between(el[sl], lo, hi, color=c, alpha=0.12, lw=0)
        else:
            y = v[sl]
        a.plot(el[sl], y, color=c, marker=m, ms=5, lw=2, label=lab, mec="white", mew=0.8)


lines(ax[0], "plos|%s")
ax[0].plot(el, o["ref_plos_dense"], **REF)
ax[0].set(title="(a) LOS probability", ylabel="P_LOS [%]", ylim=(0, 102))

lines(ax[1], "mu_CL|NLOS|%s", slice(0, 8))
ax[1].plot(el[:8], o["ref_cl_nlos"][:8], **REF)
ax[1].set(title="(b) NLOS clutter loss, mean", ylabel="CL [dB] (single-pol.)")

lines(ax[2], "sd_CL|NLOS|%s", slice(0, 8))
ax[2].plot(el[:8], o["ref_sf_nlos"][:8], **REF)
ax[2].set(title="(c) NLOS CL spread vs 38.811 SF sigma", ylabel="sigma [dB]", ylim=(0, 17))

lines(ax[3], "mu_lgDS|NLOS|%s", slice(0, 8))
ax[3].plot(el[:8], o["ref_lgDS_mu_NLOS"][:8], **REF)
ax[3].set(title="(d) NLOS delay spread, mean", ylabel="lgDS [log10 s]")

lines(ax[4], "dc_CL|NLOS|%s", slice(0, 8))
ax[4].axhline(o["ref_dc_sf"][1], **REF)
ax[4].set(title="(e) NLOS SF correlation distance (95% CI)", ylabel="d_corr [m] (effective 1/e)", ylim=(0, 62))

lines(ax[5], "kmean_k_dual|%s", slice(0, 8))
ax[5].plot(el[:8], o["ref_K"][:8], **REF)
ax[5].set(title="(f) LOS Ricean K, dual-pol. power sum", ylabel="K [dB] (mean)")

for a in ax:
    a.set_xlabel("Elevation [deg]")
    a.set_xticks(range(10, 91, 10))
    a.set_xlim(5, 93)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=6, frameon=False, fontsize=8.5)
fig.text(0.5, 0.005, "Ray tracing, 2 GHz, no trees, 8 satellite azimuths pooled (90 deg: one azimuth). "
         "Paris K in (f) covers R1+R2 only. Manhattan LCZ 2a facades are 82% assumed concrete.",
         ha="center", fontsize=7.5, color="#555555")
fig.tight_layout(rect=(0, 0.09, 1, 1))
p = os.path.join(D, "two_city_overview.png")
fig.savefig(p, dpi=170)
print(p)

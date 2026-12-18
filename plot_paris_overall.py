# -*- coding: utf-8 -*-
"""
巴黎场景总体大尺度参数 vs 3GPP TR 38.811 dense urban(S 波段)(2026-12-11,汇报用)。

数据   巴黎正式扫描,三个区 R1、R2、R3 合并,S3M2(S2 场景 + LiDAR 树冠 M2 后处理衰减,与论文图同一版本);
       每个仰角 8 个方位(种子 42)合并,90° 只有 206°。定义与 analyze_formal_sweep / two_city_figdata 相同:
       LOS = mech_los > 1e-9;CL 加 10·lg2(单极化等效);SF σ = 该状态下 CL 的标准差;lgDS = log10(DS/1 s),
       lgASA、lgZSA = log10(角度/1°)。
图     1 P_LOS(仿真 vs 38.811);2 CL 均值;3 SF σ;4 lgDS 均值;5 lgASA 均值;6 lgZSA 均值(各 4 根线)
样式   颜色区分 LOS / NLOS(仿真与 3GPP 同色);线型区分来源(仿真实线 + 圆点,3GPP 虚线 + 方块)
用法   python -I plot_paris_overall.py [paris|manhattan](默认 paris;两城须分进程跑,A.configure 不能切回)
       曼哈顿:LCZ1 + LCZ2a + LCZ2b 合并,MH(无树、关透射)
       python -I plot_paris_overall.py manhattan az16:2026-12-18 方位加密,16 个方位,仰角取所有 16 方位齐全的(10–40° 每 5°,
       50–80° 每 10°,90°)→ results/manhattan_overall_az16/;38.811 只在 10° 整数倍画
       python -I plot_paris_overall.py paris R12:巴黎只用 R1+R2(去掉 R3)→ results/paris_overall_R12/
输出   results/paris_overall/ 或 results/manhattan_overall/fig1_plos … fig6_lgzsa(.png 300 dpi 与 .pdf)、values.txt
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8")
import analyze_formal_sweep as A   # noqa: E402
import two_city_figdata as T       # noqa: E402
import ref_38811 as R              # noqa: E402

CITY = sys.argv[1] if len(sys.argv) > 1 else "paris"
R12 = "R12" in sys.argv[2:]                                  # 巴黎只取 R1+R2(去掉 R3)
AZ16 = "az16" in sys.argv[2:]                                # 16 个方位
OUT = os.path.join(ROOT, "results", "%s_overall%s%s" % (CITY, "_R12" if R12 else "", "_az16" if AZ16 else ""))
VAR, REGS = {"paris": "S3M2", "manhattan": "MH"}[CITY], ((0, 1) if R12 else (0, 1, 2))
NAME = {"paris": "Paris", "manhattan": "New York"}[CITY]
EL = np.array(T.EL9, float)
ELR = np.array(T.EL9, float)                       # 38.811 表值所在仰角
C = {"LOS": "#0072B2", "NLOS": "#D55E00"}          # Okabe-Ito,validate_palette 全部通过
SIM = dict(ls="-", marker="o", ms=5, lw=1.8)
REF = dict(ls="--", marker="s", ms=4.5, lw=1.5, mfc="white")


def rf(arr, e, fmt):
    """38.811 表值:只有 10° 整数倍有"""
    i = np.flatnonzero(ELR == e)
    return fmt % np.asarray(arr, float)[i[0]] if len(i) else "%7s" % "—"


def main():
    os.makedirs(OUT, exist_ok=True)
    global EL
    A.configure(CITY)
    if AZ16:
        A.AZ_SET = "16"
        EL = np.array(A.elevs_full(VAR), float)
    out = {}
    T.group_stats(CITY, "all", REGS, VAR, out, els=[int(e) for e in EL])
    tag = "%s|all|%s" % (CITY, VAR)
    g = lambda s, lab, st: np.array(out["%s_%s|%s|%s" % (s, lab, st, tag)], float)
    plos = np.array(out["plos|" + tag])
    sim = {"CL": {st: g("mu", "CL", st) for st in ("LOS", "NLOS")},
           "SF": {st: g("sd", "CL", st) for st in ("LOS", "NLOS")},
           "lgDS": {st: g("mu", "lgDS", st) for st in ("LOS", "NLOS")},
           "lgASA": {st: g("mu", "lgASA", st) for st in ("LOS", "NLOS")},
           "lgZSA": {st: g("mu", "lgZSA", st) for st in ("LOS", "NLOS")}}
    n = {st: g("n", "CL", st) for st in ("LOS", "NLOS")}
    ref = {"CL": R.CL_DB, "SF": R.SF_SD,
           "lgDS": {"LOS": R.LOS["lgDS_mu"], "NLOS": R.NLOS["lgDS_mu"]},
           "lgASA": {"LOS": R.LOS["lgASA_mu"], "NLOS": R.NLOS["lgASA_mu"]},
           "lgZSA": {"LOS": R.LOS["lgZSA_mu"], "NLOS": R.NLOS["lgZSA_mu"]}}

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    def finish(ax, ylabel, fn, below=False):
        ax.set_xlabel("Elevation angle (°)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(ELR)
        ax.set_xlim(5, 95)
        ax.grid(True, color="0.88", lw=0.6)
        if below:                                     # 4 根线:图例放到图下方两列,不压数据
            ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        else:
            ax.legend(frameon=False, fontsize=9.5)
        fig = ax.figure
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, fn + "." + ext), dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.plot(EL, plos, color=C["LOS"], label="Simulation (%s)" % NAME, **SIM)
    ax.plot(ELR, R.LOS_PROB["dense_urban"], color=C["LOS"], label="3GPP TR 38.811 dense urban", **REF)
    ax.set_ylim(0, 105)
    finish(ax, "LOS probability (%)", "fig1_plos")

    specs = [("CL", "Clutter loss (dB)", "fig2_cl"), ("SF", "Shadow fading std (dB)", "fig3_sf"),
             ("lgDS", "Mean lgDS (lgDS = log$_{10}$(DS/1 s))", "fig4_lgds"),
             ("lgASA", "Mean lgASA (lgASA = log$_{10}$(ASA/1°))", "fig5_lgasa"),
             ("lgZSA", "Mean lgZSA (lgZSA = log$_{10}$(ZSA/1°))", "fig6_lgzsa")]
    for key, ylab, fn in specs:
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        for st in ("LOS", "NLOS"):
            ax.plot(EL, sim[key][st], color=C[st], label="Simulation, %s" % st, **SIM)
        for st in ("LOS", "NLOS"):
            ax.plot(ELR, ref[key][st], color=C[st], label="3GPP 38.811, %s" % st, **REF)
        finish(ax, ylab, fn, below=True)

    L = ["%s(区 %s 合并,%s,%s 方位,种子 42)vs 38.811 dense urban S 波段;38.811 行只在 10° 整数倍"
         % (CITY, REGS, VAR, "16" if AZ16 else "8"),
         "仰角              " + " ".join("%7d" % e for e in EL),
         "P_LOS 仿真 [%]    " + " ".join("%7.1f" % v for v in plos),
         "P_LOS 38.811 [%]  " + " ".join(rf(R.LOS_PROB["dense_urban"], e, "%7.1f") for e in EL)]
    for st in ("LOS", "NLOS"):
        L.append("n 点数 %-4s       " % st + " ".join("%7d" % v for v in n[st]))
    for key, _, _ in specs:
        for st in ("LOS", "NLOS"):
            L.append("%-5s %-4s 仿真    " % (key, st) + " ".join("%7.2f" % v for v in sim[key][st]))
            L.append("%-5s %-4s 38.811  " % (key, st) + " ".join(rf(ref[key][st], e, "%7.2f") for e in EL))
    open(os.path.join(OUT, "values.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

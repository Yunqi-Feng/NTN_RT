# -*- coding: utf-8 -*-
"""
相关距离 vs 仰角,仿真与 3GPP TR 38.811 dense urban 对比,按城市分开(2026-12-11,汇报用)。

巴黎   R1+R2(去掉 R3,同 plot_paris_overall.py paris R12);SF 的 d_corr 用 S3M2 的 CL(含树冠),DS/ASA/ZSA 用 S2
       (树冠后处理不改变它们);数值与论文图 make_paper_lsp_figs.dc_series 完全相同(有效 1/e 距离,16 块 bootstrap CI)。
纽约   LCZ1 + LCZ2a + LCZ2b 三区合并,MH;dcorr_improve.py manhattan --group=all --no-gp 的结果(同一估计器、16 块 CI)。
空心点 不可靠:CI 上限 > 3 倍估计值,或固定块金 0/0.2/0.4 时有效距离变化超过估计值一半(同论文图规则);不画 CI 带。
门限   该状态点数(8 方位合计)< 1000 的仰角不画(同论文图)。
样式   颜色区分 LOS / NLOS(仿真与 3GPP 同色),线型区分来源(仿真实线 + 圆点,3GPP 虚线 + 方块);仿真 CI 为浅色带。
用法   python -I plot_dcorr_city.py {paris|manhattan} [az16]
       az16(2026-12-18,只纽约):16 个方位,manhattan_all_az16.npy,仰角 10–40° 每 5°、50–90° 每 10°
       → results/manhattan_overall_az16/;点数门限仍为 1000(16 方位合计)
输出   results/{paris_overall_R12|manhattan_overall}/fig7_dcorr_sf … fig10_dcorr_zsa(.png/.pdf)、dcorr_values.txt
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
import make_paper_lsp_figs as P    # noqa: E402
import ref_38811 as R              # noqa: E402

CITY = sys.argv[1] if len(sys.argv) > 1 else "paris"
AZ16 = "az16" in sys.argv[2:]
OUT = os.path.join(ROOT, "results", "paris_overall_R12" if CITY == "paris" else
                   ("manhattan_overall_az16" if AZ16 else "manhattan_overall"))
EL = np.array(P.el, float)
ELR = np.array(P.el, float)
C = {"LOS": "#0072B2", "NLOS": "#D55E00"}
LABS = [("CL", "SF", "fig7_dcorr_sf"), ("lgDS", "DS", "fig8_dcorr_ds"), ("lgASA", "ASA", "fig9_dcorr_asa"),
        ("lgZSA", "ZSA", "fig10_dcorr_zsa")]


def series_paris(lab, st):
    v, _ = P.dc_series(lab, st, "paris|R1+R2|S3M2")
    return v


def nyc_loader():
    import analyze_formal_sweep as A
    import two_city_figdata as T
    global EL
    A.configure("manhattan")
    if AZ16:
        A.AZ_SET = "16"
        EL = np.array(A.elevs_full("MH"), float)
    out = {}
    T.group_stats("manhattan", "all", (0, 1, 2), "MH", out, els=[int(e) for e in EL])
    rows = {(r["el"], r["st"], r["lab"]): r for r in
            np.load(os.path.join(ROOT, "results", "dcorr_improve", "manhattan_all%s.npy" % ("_az16" if AZ16 else "")), allow_pickle=True)}

    def f(lab, st):
        n = np.array(out["n_%s|%s|manhattan|all|MH" % (lab, st)], float)
        v = np.full((len(EL), 4), np.nan); v[:, 3] = 0
        for i, e in enumerate(EL):
            r = rows.get((int(e), st, lab))
            if r is None or n[i] < P.N_MIN_DC or not (r["eff"] > 0):
                continue
            fx = [r["fix%.1f" % q] for q in (0.0, 0.2, 0.4)]
            v[i] = [r["eff"], r["ci16"][0], r["ci16"][1], float((max(fx) - min(fx)) > 0.5 * r["eff"])]
        return v
    return f


def main():
    os.makedirs(OUT, exist_ok=True)
    get = series_paris if CITY == "paris" else nyc_loader()
    name = {"paris": "Paris R1+R2", "manhattan": "New York"}[CITY]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    L = ["%s 相关距离 [m](有效 1/e;括号 16 块 95%% CI;* 不可靠)vs 38.811 dense urban" % name,
         "仰角            " + " ".join("%14d" % e for e in EL)]
    for lab, nm, fn in LABS:
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        top = 0
        for st in ("LOS", "NLOS"):
            v = get(lab, st)
            bad = P.unreliable(v)
            good = np.isfinite(v[:, 0]) & ~bad
            ax.plot(EL, v[:, 0], color=C[st], ls="-", lw=1.8)
            ax.plot([], [], color=C[st], ls="-", lw=1.8, marker="o", ms=5, label="Simulation, %s" % st)
            ax.plot(EL[good], v[good, 0], ls="none", marker="o", ms=5, color=C[st])
            ax.plot(EL[bad], v[bad, 0], ls="none", marker="o", ms=5, mfc="white", mec=C[st], mew=1.4)
            band = good & np.isfinite(v[:, 1]) & np.isfinite(v[:, 2])
            if band.any():
                lo, hi = np.where(band, v[:, 1], np.nan), np.where(band, v[:, 2], np.nan)
                ax.fill_between(EL, lo, hi, color=C[st], alpha=0.13, lw=0)
                top = max(top, np.nanmax(hi))
            top = max(top, np.nanmax(v[:, 0]) if np.isfinite(v[:, 0]).any() else 0)
            L.append("%-4s %-5s 仿真   " % (st, nm) + " ".join(
                ("%5.1f%s(%3.0f-%3.0f)" % (v[i, 0], "*" if bad[i] else " ", v[i, 1], v[i, 2]))
                if np.isfinite(v[i, 0]) else "%14s" % "n/a" for i in range(len(EL))))
        for st in ("LOS", "NLOS"):
            r = R.DCORR[st][nm]
            ax.plot(ELR, np.full(len(ELR), r), color=C[st], ls="--", lw=1.5, marker="s", ms=4.5, mfc="white",
                    label="3GPP 38.811, %s" % st)
            top = max(top, r)
            L.append("%-4s %-5s 38.811 %d(各仰角恒定)" % (st, nm, r))
        ax.set_ylim(0, 1.08 * top)
        ax.set_xlabel("Elevation angle (°)")
        ax.set_ylabel("%s correlation distance (m)" % nm)
        ax.set_xticks(ELR); ax.set_xlim(5, 95)
        ax.grid(True, color="0.88", lw=0.6)
        ax.plot([], [], ls="none", marker="o", mfc="white", mec="0.35", ms=5, label="Unreliable estimate")
        ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, fn + "." + ext), dpi=300)
        plt.close(fig)
    open(os.path.join(OUT, "dcorr_values.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""地面 S 敏感性 + 移动终端 Doppler 的汇总(ground_s_sens.py 的结果)

1. 地面 S:每区、每仰角,S = 0 / 0.3 / 0.5 同点配对(以 S = 0.3 为参照)
   K:三档都判为 LOS 的点上,kpath_dual、kpath_RR 的均值及相对 S = 0.3 的变化
   ΔP、ΔDS:全部点,均值与 |ΔP| 均值
   对照:同一批点上显式车辆(traffic/pilot,高密度档 3 个时刻合并)的 |ΔP| 均值、ΔDS 均值,10/30/50°
2. 移动终端 Doppler(50 km/h 沿最近车道,S = 0.3):fd_rms 中位 / 均值 / p90,
   全部点与离车道 < 15 m 的点分开报;LOS / NLOS 分开报。
   对照:Cenni et al. 表 VI(3.5 GHz,密集城区 20/50/80°:56.4 / 20.4 / 7.6 Hz;城区 20°:44.3 Hz),
   按频率线性缩放到 2 GHz(×2/3.5),只是量级参照。

【项目索引】
  所属    5. LSP 与 38.811 对比 / 场景逐步改进 S4
  输入    results/ground_s/gs_S{S}_R{区}_el{仰角}.npz、traffic/pilot/pilot_*.npz
  输出    results/ground_s/ground_s_summary.txt
  运行    python analyze_ground_s.py
  状态    2026-12-02 新建
"""
import os
import sys
import glob
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "results", "ground_s")
PIL = os.path.join(ROOT, "traffic", "pilot")
S_LIST = [0, 30, 50]
ELS = [10, 30, 50, 70, 90]
CENNI = {20: 56.4, 50: 20.4, 80: 7.6}


def ld(s, r, el):
    fn = os.path.join(D, "gs_S%02d_R%d_el%02d.npz" % (s, r, el))
    return dict(np.load(fn)) if os.path.exists(fn) else None


def main():
    lines = []

    def pr(s=""):
        print(s, flush=True); lines.append(s)

    pr("1. 地面 S(asphalt/ground/vegetation_ground)= 0 / 0.3 / 0.5,同点配对,参照 S = 0.3")
    pr("   K 列:三档都是 LOS 的点;Δ = 该档 − S0.3。车辆列:traffic/pilot 高密度档 − 无车(同一批点)")
    for r in (0, 1, 2, "all"):
        rs = (1, 2, 3) if r == "all" else (r + 1,)
        for el in ELS:
            G = {s: [ld(s, q, el) for q in rs] for s in S_LIST}
            if any(g is None for s in S_LIST for g in G[s]):
                continue
            cat = {s: {k: np.concatenate([g[k] for g in G[s]]) for k in ("P_tot", "ds_ns", "n_los", "kpath_dual", "kpath_RR")}
                   for s in S_LIST}
            los = np.all([cat[s]["n_los"] == 1 for s in S_LIST], axis=0)
            ref = cat[30]
            row = "R%s %2d° LOS %4d | K_dual %s | K_RR %s" % (
                r + 1 if r != "all" else "全", el, los.sum(),
                " ".join("%.2f" % np.mean(cat[s]["kpath_dual"][los]) for s in S_LIST),
                " ".join("%.2f" % np.mean(cat[s]["kpath_RR"][los]) for s in S_LIST))
            for s in (0, 50):
                dP = cat[s]["P_tot"] - ref["P_tot"]
                dD = cat[s]["ds_ns"] - ref["ds_ns"]
                row += " | S%02d: ΔK_RR %+.2f |ΔP| %.2f ΔDS %+.1f" % (
                    s, np.mean(cat[s]["kpath_RR"][los] - ref["kpath_RR"][los]), np.mean(np.abs(dP)), np.mean(dD))
            if el in (10, 30, 50):
                vp, vd = [], []
                for q in rs:
                    b = np.load(os.path.join(PIL, "pilot_R%d_base_el%02d.npz" % (q, el)))
                    for fn in sorted(glob.glob(os.path.join(PIL, "pilot_R%d_high_t*_el%02d.npz" % (q, el)))):
                        d = np.load(fn)
                        ok = ~d["covered"]
                        vp.append(np.abs(d["P_tot"][ok] - b["P_tot"][ok])); vd.append(d["ds_ns"][ok] - b["ds_ns"][ok])
                row += " | 车辆(高密度): |ΔP| %.2f ΔDS %+.1f" % (np.mean(np.concatenate(vp)), np.mean(np.concatenate(vd)))
            pr(row)
    pr()
    pr("2. 移动终端(50 km/h 沿最近车道)Doppler RMS 展宽 [Hz],2 GHz,S = 0.3")
    pr("   Cenni 表 VI 密集城区缩放到 2 GHz:20° %.1f,50° %.1f,80° %.1f Hz;城区 20° %.1f Hz(只作量级参照)"
       % (CENNI[20] * 2 / 3.5, CENNI[50] * 2 / 3.5, CENNI[80] * 2 / 3.5, 44.3 * 2 / 3.5))
    for el in ELS:
        G = [ld(30, q, el) for q in (1, 2, 3)]
        if any(g is None for g in G):
            continue
        for q, g in list(zip(("R1", "R2", "R3"), G)) + [("全", None)]:
            if g is None:
                g = {k: np.concatenate([x[k] for x in G]) for k in ("fd_rms", "lane_dist", "n_los")}
            f, near, lo = g["fd_rms"], g["lane_dist"] < 15.0, g["n_los"] == 1
            pr("%s %2d° 全部 中位 %.1f 均值 %.1f p90 %.1f | 离车道<15 m (%d 点) 中位 %.1f 均值 %.1f | LOS 均值 %.1f NLOS 均值 %.1f"
               % (q, el, np.median(f), f.mean(), np.percentile(f, 90), near.sum(), np.median(f[near]), f[near].mean(),
                  f[lo].mean() if lo.any() else np.nan, f[~lo].mean() if (~lo).any() else np.nan))
    open(os.path.join(D, "ground_s_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

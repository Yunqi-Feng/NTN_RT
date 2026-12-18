# -*- coding: utf-8 -*-
"""LSP 互相关矩阵 vs 38.811 —— 零额外算力,数据已在存盘里

38.811 的互相关矩阵(dense urban LOS)给出 LSP 两两之间的相关系数,
是 GBSCM 生成相关 LSP 的必需输入。标准的矩阵**没有 XPR 行**
(破口 #4),而我们有。

★ 必须条件化到 NLOS:未条件化时 LOS/NLOS 的状态图样会主导相关
  (实测状态场自身 d_corr 29-36 m,远长于多数 LSP)。
★ 必须先做全区域平面去趋势:否则两个 LSP 共有的空间趋势会被
  当成互相关。


【项目索引】
  所属    5. LSP 与 38.811 对比(LSP 互相关矩阵)
  论文    互相关对比(38.811 Table 6.7.2-1a/2a 的互相关行)
  输入    results/elev_sweep/dcorr_el*.npz
  输出    只打印
  依赖    无项目内依赖
  运行    python analyze_crosscorr.py
  注意    CL 与 SF 符号相反(损耗 vs 增益约定),与 38.811 比较时要先换算
  状态    已完成
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
SW = r"E:\SionnaProjects\results\elev_sweep"
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]
# 38.811 dense urban S 波段互相关(LOS / NLOS),取自标准表。
# ★ 符号约定:标准用 **SF(shadow fading,增益约定,正值 = 损耗更小)**,
#   我们的 CL 是**损耗**(dB,越大越差),二者相差一个负号 —— SF ≈ -CL。
#   所以凡涉及 SF 的条目,换算到 CL 约定时**取反**。
#   标准 SF-DS = -0.7  ->  CL-DS = +0.7
#   标准 SF-ASA = -0.3 ->  CL-ASA = +0.3
REF = {("lgDS", "lgASA"): (0.4, 0.4), ("lgDS", "lgZSA"): (0.0, -0.3),
       ("lgASA", "lgZSA"): (0.0, 0.0), ("CL", "lgDS"): (0.4, 0.7),
       ("CL", "lgASA"): (0.5, 0.3), ("CL", "lgZSA"): (0.0, 0.0)}


def detrend(P, v, reg):
    """按区域分别做一阶平面去趋势 v - (a + b x + c y),去掉两区之间和区内的大尺度梯度"""
    out = np.empty(len(v))
    for r in np.unique(reg):
        s = reg == r
        M = np.c_[np.ones(s.sum()), P[s, 0], P[s, 1]]
        out[s] = v[s] - M @ np.linalg.lstsq(M, v[s], rcond=None)[0]
    return out


files = sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el"))
labs = [l for _, l, _ in LSPS]
print("LSP 互相关矩阵(NLOS,全区域平面去趋势后的残差之间)")
for fn in files:
    f = np.load(os.path.join(SW, fn))
    el = float(f["elev"])
    P = np.c_[f["px"], f["py"]]
    reg = np.asarray(f["region"], int)
    sel = ~(np.asarray(f["mech_los"]) > 1e-9)
    V = {}
    for key, lab, lg in LSPS:
        x = np.asarray(f[key], float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        V[lab] = detrend(P[sel], x[sel], reg[sel])
    print("\n仰角 %.0f°  (%d 点)" % (el, sel.sum()))
    print("%-8s" % "" + "".join("%9s" % l for l in labs))
    M = np.zeros((len(labs), len(labs)))
    for i, a in enumerate(labs):
        line = "%-8s" % a
        for j, b in enumerate(labs):
            c = np.corrcoef(V[a], V[b])[0, 1]
            M[i, j] = c
            line += "%9.2f" % c
        print(line)
    print("  %-14s %10s %10s %10s" % ("对照 38.811 NLOS", "RT", "标准",
                                         "差"))
    for (a, b), (rl, rn) in REF.items():
        i, j = labs.index(a), labs.index(b)
        print("  %-14s %10.2f %10.1f %10.2f"
              % ("%s-%s" % (a, b), M[i, j], rn, M[i, j] - rn))
    print("  注:CL 行已按 SF = -CL 换算,故标准值与原表反号。")

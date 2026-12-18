# -*- coding: utf-8 -*-
"""仰角扫描 vs TR 38.811 dense urban S 波段 —— 逐仰角、逐量、带出处

参考值全部来自 ref_38811.py(直抄 38811.pdf,带页码)。
对比的四类:
  1. LSP 的 mu 与 sigma(lgDS / lgASA / lgZSA / SF / CL / XPR)
  2. LOS 概率
  3. 相关距离(来自 analyze_elev_sweep)
  4. 互相关矩阵(SF 已按 SF = -CL 换算成 CL 约定)

⚠️ 本仿真未施加路径提取门限,而标准的实测值通常带 25-30 dB 动态范围。
   实测门限敏感性:LSP 均值在不同门限下可变 15-33 倍(diag_threshold.py),
   所以 mu 的绝对差有一部分来自这个口径差异,不全是物理差异。


【项目索引】
  所属    5. LSP 与 38.811 对比(逐仰角、逐量、带出处)
  论文    LSP 对比一节;相关距离与 38.811 的对比
  输入    results/elev_sweep/dcorr_el*.npz;results/elev_sweep/dcorr_summary.npz
          (analyze_elev_sweep.py 生成的 d_corr 汇总)
  输出    只打印
  依赖    ref_38811(全部参考值,带页码)
  运行    python compare_vs_38811.py
  状态    已完成。CL 绝对值与 38.811 差 13-17 dB 的原因排查见 diag_cl_population.py、
          diag_cl_threshold.py、recheck_edge_cl.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import ref_38811 as R                                    # noqa

SW = r"E:\SionnaProjects\results\elev_sweep"
ITEMS = [("lgDS", "lgDS_mu", "lgDS_sd"), ("lgASA", "lgASA_mu", "lgASA_sd"),
         ("lgZSA", "lgZSA_mu", "lgZSA_sd"), ("CL", "CL_mu", "SF_sd"),
         ("XPR", "XPR_mu", "XPR_sd")]

files = sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el"))
els, D = [], {}
for fn in files:
    f = np.load(os.path.join(SW, fn))
    el = float(f["elev"]); els.append(el)
    los = np.asarray(f["mech_los"]) > 1e-9
    cl = np.asarray(f["cl_db"], float)
    D[el] = dict(
        los=los, CL=cl,
        lgDS=np.log10(np.maximum(np.asarray(f["ds_ns"], float), 1e-3)) - 9.0,
        lgASA=np.log10(np.maximum(np.asarray(f["asa_deg"], float), 1e-3)),
        lgZSA=np.log10(np.maximum(np.asarray(f["zsa_deg"], float), 1e-3)),
        XPR=np.asarray(f["xpr_db"], float))

# ---------------- 1) LOS 概率 ----------------
print("=" * 92)
print("1) LOS 概率  (38.811 Table 6.6.1-1, p.48)")
print("=" * 92)
print("%-10s %10s %12s %10s" % ("仰角", "RT", "38.811", "比值"))
for el in els:
    p = 100 * float(D[el]["los"].mean())
    r = float(R.LOS_PROB["dense_urban"][int(np.argmin(np.abs(R.ELEV - el)))])
    print("%-10.0f %9.1f%% %11.1f%% %10.2fx" % (el, p, r, r / max(p, 1e-9)))

# ---------------- 2) LSP mu / sigma ----------------
for st in ("NLOS", "LOS"):
    print("\n" + "=" * 92)
    print("2) LSP vs 38.811  %s  (Table 6.7.2-%s, p.%s)"
          % (st, "2a" if st == "NLOS" else "1a", "64-65" if st == "NLOS"
             else "62"))
    print("=" * 92)
    print("%-8s %-6s" % ("量", "")
          + "".join("%9.0f°" % e for e in els) + "   说明")
    for lab, kmu, ksd in ITEMS:
        for which, kk in (("mu", kmu), ("sigma", ksd)):
            rt, rf = [], []
            for el in els:
                d = D[el]
                m = (d["los"] == (st == "LOS")) & np.isfinite(d[lab])
                if m.sum() < 20:
                    rt.append(np.nan); rf.append(np.nan); continue
                v = d[lab][m]
                rt.append(v.mean() if which == "mu" else v.std())
                ref = R.at(st, kk, el)
                rf.append(np.nan if ref is None else ref)
            print("%-8s %-6s" % (lab, "RT " + which)
                  + "".join("%10.2f" % x if np.isfinite(x) else "%10s" % "—"
                            for x in rt))
            print("%-8s %-6s" % ("", "标准")
                  + "".join("%10.2f" % x if np.isfinite(x) else "%10s" % "—"
                            for x in rf))
            print("%-8s %-6s" % ("", "差")
                  + "".join("%10.2f" % (a - b)
                            if np.isfinite(a) and np.isfinite(b)
                            else "%10s" % "—" for a, b in zip(rt, rf)))
        print("  " + "-" * 88)
    print("  注:CL 的 sigma 对应标准的 SF sigma(SF 是 CL 的残差,"
          "同一量);LOS 下标准规定 CL = 0。")

# ---------------- 3) 相关距离 ----------------
sm = os.path.join(SW, "dcorr_summary.npz")
if os.path.exists(sm):
    S = np.load(sm)
    print("\n" + "=" * 92)
    print("3) 相关距离 vs 38.811 (两表末尾, p.63/65)")
    print("=" * 92)
    MAP = dict(CL="SF", lgDS="DS", lgASA="ASA", lgZSA="ZSA")
    print("%-8s %-6s %9s" % ("LSP", "状态", "标准")
          + "".join("%9.0f°" % e for e in els))
    for k in sorted(S.files):
        lab, st = k.split("|")
        if st == "ALL" or lab not in MAP:
            continue
        ref = R.DCORR[st].get(MAP[lab])
        a = S[k]
        m = {float(r[0]): float(r[1]) for r in a}
        print("%-8s %-6s %9s" % (lab, st, "N/A" if ref is None else "%d" % ref)
              + "".join("%10.1f" % m[e] if e in m else "%10s" % "—"
                        for e in els))

# ---------------- 4) 互相关 ----------------
print("\n" + "=" * 92)
print("4) 互相关 vs 38.811  NLOS(SF 已按 SF = -CL 换算)")
print("=" * 92)
PAIRS = [("lgDS", "lgASA", "ASA", "DS"), ("lgDS", "lgZSA", "ZSA", "DS"),
         ("lgASA", "lgZSA", "ZSA", "ASA"), ("CL", "lgDS", "DS", "SF"),
         ("CL", "lgASA", "ASA", "SF"), ("CL", "lgZSA", "ZSA", "SF")]


def detr(P, v, reg):
    """按区域分别做一阶平面去趋势 v - (a + b x + c y),去掉两区之间和区内的大尺度梯度"""
    o = np.empty(len(v))
    for r in np.unique(reg):
        s = reg == r
        M = np.c_[np.ones(s.sum()), P[s, 0], P[s, 1]]
        o[s] = v[s] - M @ np.linalg.lstsq(M, v[s], rcond=None)[0]
    return o


V = {}
for fn, el in zip(files, els):
    f = np.load(os.path.join(SW, fn))
    P = np.c_[f["px"], f["py"]]; reg = np.asarray(f["region"], int)
    s = ~(np.asarray(f["mech_los"]) > 1e-9)
    V[el] = {lab: detr(P[s], D[el][lab][s], reg[s])
             for lab in ("CL", "lgDS", "lgASA", "lgZSA")}
print("%-16s %9s" % ("对", "标准") + "".join("%9.0f°" % e for e in els))
for a, b, ra, rb in PAIRS:
    ref = R.cross("NLOS", ra, rb, as_cl=True)
    print("%-16s %9s" % ("%s-%s" % (a, b), "N/A" if ref is None
                         else "%+.1f" % ref)
          + "".join("%10.2f" % np.corrcoef(V[e][a], V[e][b])[0, 1]
                    for e in els))

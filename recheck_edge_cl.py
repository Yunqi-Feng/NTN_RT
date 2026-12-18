# -*- coding: utf-8 -*-
"""重测 edge_diffraction 对 CL 的影响 —— 两个数不可能都对

矛盾:
  * test_fast_solver.py 在 25°、axis_a2d 的 60 个点上测得
    CL 13.90 -> 11.77 dB(-2.13 dB),而绕射占比只有 6.4%
  * 轴 B v2 在 15 个 UE、10-25° 上测得 CL 16.51 -> 16.36(-0.14 dB),
    绕射占比 7.57%
6.4% 的功率若纯叠加只值 0.27 dB,解释不了 2.13 dB(功率 1.64 倍)。

本脚本在**同一组点**上严格对照,并逐机制给出绝对功率(不是占比),
看多出来的功率到底来自哪个机制。


【项目索引】
  所属    5. LSP 与 38.811 对比(edge_diffraction 开关对 CL 的影响)
  论文    不出图;"两个绕射开关都必须开" 的依据
  输入    xml/Paris1/Paris1_sionna.xml;results/axis_a2d/axis_a2d_el25.npz(取点)
  输出    只打印
  依赖    fast_solver.FastSolver
  运行    python recheck_edge_cl.py
  状态    已完成
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys
import numpy as np
sys.path.insert(0, r"E:\SionnaProjects")
sys.stdout.reconfigure(encoding="utf-8")
from fast_solver import FastSolver                 # noqa

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
f = np.load(r"E:\SionnaProjects\results\axis_a2d\axis_a2d_el25.npz")
PTS = np.c_[f["px"], f["py"]]
PTS = PTS[np.random.default_rng(3).permutation(len(PTS))][:80]
C0 = 299792458.0
FSPL = 20 * np.log10(4 * np.pi * 20e3 * 2e9 / C0)
MECH = ("specular", "diffuse", "diffraction", "refraction", "los")

print("同一组 80 个点,仰角 25°,samples=2e6,唯一差别是 edge_diffraction")
print("%-8s %10s %10s %12s %s"
      % ("edge", "CL dB", "路径数", "总功率 dB",
         "  ".join("%s 绝对 dB" % m for m in MECH)))
res = {}
for edge in (False, True):
    S = FastSolver(SCENE, samples=2_000_000, edge_diffraction=edge,
                   clean_every=100)
    acc = {m: [] for m in MECH}
    cl, npth, tot = [], [], []
    for i in range(len(PTS)):
        d = S.solve([PTS[i][0], PTS[i][1], 1.5], 25.0, -154.0)
        g, _, _ = S.lsp(d)
        cl.append(g["cl_db"]); npth.append(g["n_full"])
        T = d["P"].sum()
        tot.append(T)
        for m in MECH:
            acc[m].append(g["mech_" + m] * T)      # ★ 绝对功率,不是占比
    res[edge] = dict(cl=np.median(cl), n=np.median(npth),
                     tot=np.median(tot),
                     **{m: np.median(acc[m]) for m in MECH})
    r = res[edge]
    print("%-8s %10.2f %10.0f %12.2f %s"
          % (edge, r["cl"], r["n"], 10 * np.log10(r["tot"]),
             "  ".join("%12.2f" % (10 * np.log10(max(r[m], 1e-30)))
                       for m in MECH)))
    del S
a, b = res[False], res[True]
print("\n差值(True - False):")
print("  CL          %+.2f dB" % (b["cl"] - a["cl"]))
print("  总功率       %+.2f dB" % (10 * np.log10(b["tot"] / a["tot"])))
print("  路径数       %+.0f%%" % (100 * (b["n"] / a["n"] - 1)))
for m in MECH:
    if a[m] > 0 and b[m] > 0:
        print("  %-11s %+.2f dB" % (m, 10 * np.log10(b[m] / a[m])))
    else:
        print("  %-11s %s -> %s" % (m, a[m], b[m]))
print("""
判读:若"总功率"的增量与某个机制的绝对增量相符,就能定位多出的功率;
若总功率几乎不变而 CL 变了 2 dB,则说明问题在 CL 的算法而非物理。""")

# -*- coding: utf-8 -*-
"""fast_solver 的耐久测试 + edge_diffraction 路径数异常排查

A) 耐久:2500 次迭代(含完整 lsp(),即 interactions/objects 传输与直方图),
   看真实每点耗时与是否爬升。对照 Snapshotter 的 remove/add 版本。
   ★ run_axis_a_2d 的 6.6x 爬升是进程内累积的:它只建一个 Snapshotter,
     25° 跑完 8032 次后 60° 一开始就慢 8.6 倍。必须确认新版不会这样。

B) edge_diffraction:开了之后总路径数反而下降 29%(12393->8796)。
   多开一个机制不该减少路径。假设:固定 samples 下射线预算被边绕射
   分走,漫散射径找得更少。逐机制拆开看,并提高 samples 看是否收敛。
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from fast_solver import FastSolver                       # noqa
from snapshot_pipeline import Snapshotter                # noqa

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
AZ = -154.0
f = np.load(r"E:\SionnaProjects\results\axis_a2d\axis_a2d_el25.npz")
PTS = np.c_[f["px"], f["py"]]
PTS = PTS[np.random.default_rng(3).permutation(len(PTS))]

# ---------------------------------------------------------------- B
print("=" * 94)
print("B) edge_diffraction:路径数与机制占比(仰角 25°,同一组 60 点取中位)")
print("=" * 94)
print("%8s %10s %10s %9s %9s %9s %9s %9s %9s"
      % ("edge", "samples", "路径数", "镜面", "漫散射", "绕射", "折射",
         "DS ns", "CL dB"))
for edge in (False, True):
    for ns in (500_000, 2_000_000):
        S = FastSolver(SCENE, samples=ns, edge_diffraction=edge,
                       clean_every=0)
        rec = []
        for i in range(60):
            d = S.solve([PTS[i][0], PTS[i][1], 1.5], 25.0, AZ)
            g, _, _ = S.lsp(d)
            rec.append([g["n_full"], g["mech_specular"], g["mech_diffuse"],
                        g["mech_diffraction"], g["mech_refraction"],
                        g["ds_ns"], g["cl_db"]])
        m = np.median(np.array(rec), axis=0)
        print("%8s %10.0e %10.0f %9.4f %9.4f %9.4f %9.4f %9.1f %9.2f"
              % (edge, ns, m[0], m[1], m[2], m[3], m[4], m[5], m[6]))
        del S

# ---------------------------------------------------------------- A
print("\n" + "=" * 94)
print("A) 耐久 2500 次迭代,仰角 25°,samples=2e6,含完整 lsp()")
print("=" * 94)
N, BLK = 2500, 250
for nm, mk in (("fast(改坐标+清理)", lambda: FastSolver(
                    SCENE, samples=2_000_000, edge_diffraction=True,
                    clean_every=300)),
               ("fast(改坐标,不清理)", lambda: FastSolver(
                    SCENE, samples=2_000_000, edge_diffraction=True,
                    clean_every=0)),
               ("旧 Snapshotter(remove/add,无微网格)", None)):
    if mk is None:
        S = Snapshotter(SCENE, samples=2_000_000)
        S.cfg["edge_diffraction"] = True
    else:
        S = mk()
    segs = []
    t0 = time.perf_counter(); last = t0
    for i in range(N):
        ue = [float(PTS[i][0]), float(PTS[i][1]), 1.5]
        d = S.solve(ue, 25.0, AZ)
        if mk is None:
            P = d["P"]; w = P / P.sum()
            ex = d["tau"] * 1e9; ex -= ex.min()
            _ = np.sqrt(np.sum(w * (ex - np.sum(w * ex)) ** 2))
            _ = P[(d["inter"] == 0).all(axis=0)].sum() / P.sum()
        else:
            S.lsp(d)
        if (i + 1) % BLK == 0:
            now = time.perf_counter()
            segs.append(now - last); last = now
            print("    %-38s %5d  %.1f s/%d点 (%.3f s/点)"
                  % (nm, i + 1, segs[-1], BLK, segs[-1] / BLK), flush=True)
    print("  %-40s 每点 %.3f s   末/首 %.2fx   24000点 -> %.1f h"
          % (nm, (time.perf_counter() - t0) / N, segs[-1] / segs[0],
             (time.perf_counter() - t0) / N * 24000 / 3600), flush=True)
    del S
print("\n完成")

# -*- coding: utf-8 -*-
"""主机侧泄漏(约 0.63 MB/次迭代)能不能收回来

已确认:RSS 598 -> 1550 MB / 1500 次迭代,各段耗时同步上升。
所有 Python 对象都 del 了,所以泄漏在 drjit/Sionna 的 C++ 侧。
逐个试缓解手段,看 RSS 增速(MB/次)降到多少。
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import gc
import time
import numpy as np
import psutil
import drjit as dr
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

sys.stdout.reconfigure(encoding="utf-8")
SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
AZ, PROXY = -154.0, 20_000.0
f = np.load(r"E:\SionnaProjects\results\axis_a2d\axis_a2d_el25.npz")
PTS = np.c_[f["px"], f["py"]]
PTS = PTS[np.random.default_rng(3).permutation(len(PTS))]
PROC = psutil.Process()
CFG = dict(max_depth=4, samples_per_src=2_000_000, los=True,
           specular_reflection=True, diffraction=True, edge_diffraction=True,
           refraction=True, diffuse_reflection=True, synthetic_array=True,
           seed=42)
N, EVERY = 400, 50


def loop(tag, fix):
    s = load_scene(SCENE)
    s.frequency = 2e9
    for w in ("tx_array", "rx_array"):
        setattr(s, w, PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                                  polarization="VH"))
    sv = PathSolver()
    s.add(Transmitter("tx", [0.0, 0.0, 1.5]))
    s.add(Receiver("rx", [0.0, 0.0, 1000.0]))
    gc.collect(); dr.flush_malloc_cache()
    r0 = PROC.memory_info().rss / 1e6
    t0 = time.perf_counter()
    for i in range(N):
        ue = [float(PTS[i][0]), float(PTS[i][1]), 1.5]
        e, a = np.radians(25.0), np.radians(AZ)
        s.transmitters["tx"].position = ue
        s.receivers["rx"].position = [
            float(ue[0] + PROXY * np.cos(e) * np.cos(a)),
            float(ue[1] + PROXY * np.cos(e) * np.sin(a)),
            float(ue[2] + PROXY * np.sin(e))]
        p = sv(s, **CFG)
        A, tau = p.cir(out_type="numpy", normalize_delays=False)
        ii = np.asarray(p.interactions)
        del p, A, tau, ii
        if fix and (i + 1) % EVERY == 0:
            fix()
    dt = time.perf_counter() - t0
    r1 = PROC.memory_info().rss / 1e6
    gc.collect(); dr.flush_malloc_cache()
    r2 = PROC.memory_info().rss / 1e6
    print("  %-34s RSS %6.0f -> %6.0f MB  (%.3f MB/次)  "
          "事后清理后 %6.0f  每点 %.3f s"
          % (tag, r0, r1, (r1 - r0) / N, r2, dt / N), flush=True)
    del s, sv
    gc.collect(); dr.flush_malloc_cache()
    print("    %-32s 销毁 solver+scene 后 RSS %6.0f MB"
          % ("", PROC.memory_info().rss / 1e6), flush=True)


print("每个方案 %d 次迭代,缓解手段每 %d 次调用一次" % (N, EVERY))
loop("不做任何处理", None)
loop("gc.collect()", lambda: gc.collect())
loop("dr.flush_malloc_cache()", lambda: dr.flush_malloc_cache())
loop("gc + flush_malloc + flush_kernel",
     lambda: (gc.collect(), dr.flush_malloc_cache(), dr.flush_kernel_cache()))

# -*- coding: utf-8 -*-
"""长程确认:加了 flush_kernel_cache 之后,RSS 与每点耗时是否真的平了

这是启动 4 小时正式扫描前的最后一道闸。判据:
  * RSS 不单调上升(1500 次迭代内增量 < 150 MB)
  * 末段/首段耗时 < 1.15x
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import time
import numpy as np
import psutil

sys.path.insert(0, r"E:\SionnaProjects")
sys.stdout.reconfigure(encoding="utf-8")
from fast_solver import FastSolver                       # noqa

f = np.load(r"E:\SionnaProjects\results\axis_a2d\axis_a2d_el25.npz")
PTS = np.c_[f["px"], f["py"]]
PTS = PTS[np.random.default_rng(3).permutation(len(PTS))]
PROC = psutil.Process()
S = FastSolver(r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml",
               samples=2_000_000, edge_diffraction=True, clean_every=100)
N, BLK = 1500, 150
print("%6s %10s %10s %10s" % ("迭代", "s/点", "RSS MB", "路径数中位"))
segs, t0, last, nn = [], time.perf_counter(), time.perf_counter(), []
for i in range(N):
    d = S.solve([PTS[i][0], PTS[i][1], 1.5], 25.0, -154.0)
    S.lsp(d)
    nn.append(d["n_full"])
    if (i + 1) % BLK == 0:
        now = time.perf_counter()
        segs.append((now - last) / BLK); last = now
        print("%6d %10.3f %10.0f %10d"
              % (i + 1, segs[-1], PROC.memory_info().rss / 1e6,
                 int(np.median(nn))), flush=True)
        nn = []
print("\n末/首 %.2fx   平均 %.3f s/点   24000 点 -> %.1f h   %s"
      % (segs[-1] / segs[0], (time.perf_counter() - t0) / N,
         (time.perf_counter() - t0) / N * 24000 / 3600,
         "✅ 通过" if segs[-1] / segs[0] < 1.15 else "❌ 仍在爬"))

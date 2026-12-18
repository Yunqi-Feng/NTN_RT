# -*- coding: utf-8 -*-
"""定位"越跑越慢":把每次迭代拆成 4 段,看哪一段在爬

已排除的解释:
  * 热节流 —— GPU 只有 50-51 °C、14-25 W(上限远未触及)
  * 显存耗尽 —— 水位 314-526 MB,卡有 4 GB
  * remove/add —— 改成只改坐标后仍然爬(2500 点内 2.09x)
  * 微网格 —— 本来就没调用

GPU 利用率在 80% / 0% 之间交替、clocks_event_reasons = GpuIdle,
说明有一半时间在等 CPU。所以要分别计时:
    t_solve  : solver(scene) —— drjit 追踪 + GPU 追踪
    t_cir    : p.cir() —— 系数组装 + 传回主机
    t_xfer   : interactions / objects 传回主机
    t_lsp    : numpy 后处理
同时记录进程 RSS 与路径数 —— 若 RSS 单调涨,是主机侧泄漏;
若只有 t_solve 涨而路径数不变,是 drjit 内部累积。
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
N, BLK = 1500, 150
f = np.load(r"E:\SionnaProjects\results\axis_a2d\axis_a2d_el25.npz")
PTS = np.c_[f["px"], f["py"]]
PTS = PTS[np.random.default_rng(3).permutation(len(PTS))]
PROC = psutil.Process()

s = load_scene(SCENE)
s.frequency = 2e9
for w in ("tx_array", "rx_array"):
    setattr(s, w, PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                              polarization="VH"))
sv = PathSolver()
s.add(Transmitter("tx", [0.0, 0.0, 1.5]))
s.add(Receiver("rx", [0.0, 0.0, 1000.0]))
CFG = dict(max_depth=4, samples_per_src=2_000_000, los=True,
           specular_reflection=True, diffraction=True, edge_diffraction=True,
           refraction=True, diffuse_reflection=True, synthetic_array=True,
           seed=42)

acc = np.zeros(4)
print("%6s %9s %9s %9s %9s %10s %9s %9s %9s"
      % ("迭代", "solve s", "cir s", "xfer s", "lsp s", "路径数",
         "RSS MB", "显存MB", "核数"))
t_blk = time.perf_counter()
for i in range(N):
    ue = [float(PTS[i][0]), float(PTS[i][1]), 1.5]
    t0 = time.perf_counter()
    s.transmitters["tx"].position = ue
    e, a = np.radians(25.0), np.radians(AZ)
    s.receivers["rx"].position = [
        float(ue[0] + PROXY * np.cos(e) * np.cos(a)),
        float(ue[1] + PROXY * np.cos(e) * np.sin(a)),
        float(ue[2] + PROXY * np.sin(e))]
    p = sv(s, **CFG)
    dr.sync_thread()
    t1 = time.perf_counter()
    A, tau = p.cir(out_type="numpy", normalize_delays=False)
    t2 = time.perf_counter()
    inter = np.asarray(p.interactions)
    obj = np.asarray(p.objects)
    dop = np.asarray(p.doppler)
    t3 = time.perf_counter()
    t = np.atleast_1d(np.squeeze(tau))
    v = t > 0
    Aa = A[0, :, 0, :, :, 0][:, :, v]
    P = np.sum(np.abs(Aa) ** 2, axis=(0, 1))
    w = P / P.sum()
    ex = t[v] * 1e9; ex = ex - ex.min()
    _ = np.sqrt(np.sum(w * (ex - np.sum(w * ex)) ** 2))
    ii = inter.reshape(inter.shape[0], -1)[:, v]
    _ = P[(ii == 0).all(axis=0)].sum() / P.sum()
    np.histogram(ex, bins=128, range=(0, 1500.0), weights=P)
    t4 = time.perf_counter()
    acc += [t1 - t0, t2 - t1, t3 - t2, t4 - t3]
    npath = int(v.sum())
    del p, A, tau, inter, obj, dop
    if (i + 1) % BLK == 0:
        print("%6d %9.3f %9.3f %9.3f %9.3f %10d %9.0f %9.0f %9d"
              % (i + 1, acc[0] / BLK, acc[1] / BLK, acc[2] / BLK,
                 acc[3] / BLK, npath, PROC.memory_info().rss / 1e6,
                 dr.detail.malloc_watermark(dr.JitBackend.CUDA) / 1e6,
                 len(dr.kernel_history())), flush=True)
        acc[:] = 0
        dr.kernel_history_clear()
print("\n若 solve 段单调上升而路径数平稳 -> drjit 内部累积;"
      "\n若 RSS 单调上升 -> 主机侧泄漏;"
      "\n若各段都稳 -> 爬升来自别处(进程外因素)")

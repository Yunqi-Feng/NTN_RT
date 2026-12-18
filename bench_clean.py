# -*- coding: utf-8 -*-
"""GPU 独占下的干净计时 + 显存水位监控

根因:本机 GPU 只有 4 GB。samples=2e6 在高仰角产生 27 万条路径,
drjit 分配缓存很快填满 4 GB 后反复刷缓存 —— "越跑越慢"的真身。
所以要测的是:每次求解的**显存水位**,以及它随迭代是否爬升。

【项目索引】
  所属    2. 求解器与参数标定(GPU 独占下的计时与显存)
  论文    不引用
  输入    xml/Paris1/Paris1_sionna.xml;results/axis_a2d/axis_a2d_el25.npz(取 UE 位置)
  输出    只打印
  依赖    sionna.rt、drjit
  运行    python bench_clean.py      运行时不要有其他 GPU 任务
  结论    耗时与 samples 几乎无关(固定开销约 0.25 s 主导)-> 正式扫描用 2e6
  状态    已完成
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import gc
import time
import numpy as np
import drjit as dr
from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                       PathSolver)

sys.stdout.reconfigure(encoding="utf-8")
SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
PROXY = 20_000.0
f = np.load(r"E:\SionnaProjects\results\axis_a2d\axis_a2d_el25.npz")
PTS = np.c_[f["px"], f["py"]]
RNG = np.random.default_rng(5)
PTS = PTS[RNG.permutation(len(PTS))]


def sat(ue, el, az):
    """代理卫星相对 UE 的位置(仰角 el、方位 az,距离 PROXY)"""
    e, a = np.radians(el), np.radians(az)
    return [float(ue[0] + PROXY * np.cos(e) * np.cos(a)),
            float(ue[1] + PROXY * np.cos(e) * np.sin(a)),
            float(ue[2] + PROXY * np.sin(e))]


def mkscene():
    """加载场景并装单天线 V/H 极化阵列"""
    s = load_scene(SCENE)
    s.frequency = 2e9
    for w in ("tx_array", "rx_array"):
        setattr(s, w, PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                                  polarization="VH"))
    return s


def cfg(ns, edge=False):
    """求解器参数字典(max_depth = 4,全部机制;edge 控制 edge_diffraction)"""
    return dict(max_depth=4, samples_per_src=ns, los=True,
                specular_reflection=True, diffraction=True,
                edge_diffraction=edge, refraction=True,
                diffuse_reflection=True, synthetic_array=True, seed=42)


def mb():
    """当前 CUDA 显存分配的峰值水位 [MB]"""
    return dr.detail.malloc_watermark(dr.JitBackend.CUDA) / 1e6


# ------------------------------------------------------------------ 1
print("=" * 86)
print("1) 干净计时:求解耗时 / 路径数 / 显存水位 vs samples(仰角 25° 与 70°)")
print("=" * 86)
print("%6s %10s %9s %10s %10s %12s"
      % ("仰角", "samples", "求解 s", "路径数", "水位 MB", "8032点 min"))
s = mkscene(); sv = PathSolver()
s.add(Transmitter("tx", [float(PTS[0][0]), float(PTS[0][1]), 1.5]))
s.add(Receiver("rx", sat([PTS[0][0], PTS[0][1], 1.5], 25.0, -154.0)))
for el in (25.0, 70.0):
    for ns in (250_000, 500_000, 1_000_000, 2_000_000):
        C = cfg(ns)
        dr.detail.malloc_clear_statistics()
        ts, nps = [], []
        for i in range(10):
            ue = [float(PTS[i][0]), float(PTS[i][1]), 1.5]
            s.transmitters["tx"].position = ue
            s.receivers["rx"].position = sat(ue, el, -154.0)
            t = time.perf_counter()
            p = sv(s, **C)
            a, tau = p.cir(out_type="numpy", normalize_delays=False)
            ts.append(time.perf_counter() - t)
            nps.append(int((np.atleast_1d(np.squeeze(tau)) > 0).sum()))
            del p, a, tau
        md = float(np.median(ts[3:]))
        print("%6.0f %10d %9.3f %10d %10.0f %12.0f"
              % (el, ns, md, int(np.median(nps)), mb(), md * 8032 / 60))
del s, sv
gc.collect(); dr.flush_malloc_cache()

# ------------------------------------------------------------------ 2
print("\n" + "=" * 86)
print("2) 长循环是否爬升(1200 点, 仰角 25°):裸跑 vs 周期性清理")
print("=" * 86)
N, BLK = 1200, 200
for ns, clean in ((2_000_000, False), (500_000, False), (500_000, True)):
    s = mkscene(); sv = PathSolver(); C = cfg(ns)
    s.add(Transmitter("tx", [float(PTS[0][0]), float(PTS[0][1]), 1.5]))
    s.add(Receiver("rx", sat([PTS[0][0], PTS[0][1], 1.5], 25.0, -154.0)))
    segs, wms = [], []
    t0 = time.perf_counter(); last = t0
    for i in range(N):
        ue = [float(PTS[i][0]), float(PTS[i][1]), 1.5]
        s.transmitters["tx"].position = ue
        s.receivers["rx"].position = sat(ue, 25.0, -154.0)
        p = sv(s, **C)
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        del p, a, tau
        if clean and (i + 1) % 300 == 0:
            gc.collect(); dr.flush_malloc_cache()
        if (i + 1) % BLK == 0:
            now = time.perf_counter()
            segs.append(now - last); last = now
            wms.append(mb())
    print("  samples=%-9d 清理=%-5s  每%d点 %s s" % (ns, clean, BLK,
          " ".join("%.0f" % x for x in segs)))
    print("    %-28s 末/首 %.2fx   水位 MB %s"
          % ("", segs[-1] / segs[0], " ".join("%.0f" % x for x in wms)))
    del s, sv
    gc.collect(); dr.flush_malloc_cache()

# ------------------------------------------------------------------ 3
print("\n" + "=" * 86)
print("3) edge_diffraction 的代价(仰角 25° / 70°, samples=5e5)")
print("=" * 86)
s = mkscene(); sv = PathSolver()
s.add(Transmitter("tx", [float(PTS[0][0]), float(PTS[0][1]), 1.5]))
s.add(Receiver("rx", sat([PTS[0][0], PTS[0][1], 1.5], 25.0, -154.0)))
print("  %6s %8s %9s %10s %10s" % ("仰角", "edge", "求解 s", "路径数", "水位 MB"))
for el in (25.0, 70.0):
    for edge in (False, True):
        C = cfg(500_000, edge=edge)
        dr.detail.malloc_clear_statistics()
        ts, nps = [], []
        for i in range(8):
            ue = [float(PTS[i][0]), float(PTS[i][1]), 1.5]
            s.transmitters["tx"].position = ue
            s.receivers["rx"].position = sat(ue, el, -154.0)
            t = time.perf_counter()
            p = sv(s, **C)
            a, tau = p.cir(out_type="numpy", normalize_delays=False)
            ts.append(time.perf_counter() - t)
            nps.append(int((np.atleast_1d(np.squeeze(tau)) > 0).sum()))
            del p, a, tau
        print("  %6.0f %8s %9.3f %10d %10.0f"
              % (el, edge, np.median(ts[2:]), int(np.median(nps)), mb()))
del s, sv
print("\n完成")

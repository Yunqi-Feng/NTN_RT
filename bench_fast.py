# -*- coding: utf-8 -*-
"""定位慢在哪:固定开销 vs 真实追踪,以及泄漏是不是 remove/add 造成的

背景:max_depth=4 + samples_per_src=2e6 只有约 8e6 次射线求交,
纯追踪应在毫秒级,但实测 0.2-0.4 s/点,且循环内会慢 6.6 倍。
所以要分清三件事:
  1) 泄漏:remove/add 重建场景,还是 drjit 缓存增长?
  2) 固定开销:多少时间与 samples 无关?
  3) 批量化:一次调用放 N 个 Tx,能不能近线性摊销?

注意:本次测量时 60° 正式扫描仍在占用 GPU,绝对值偏慢,
但同一次运行内的**相对**趋势仍可用于定型。

【项目索引】
  所属    2. 求解器与参数标定(性能排查)
  论文    不引用
  输入    xml/Paris1/Paris1_sionna.xml;results/axis_a2d/axis_a2d_el25.npz(取 UE 位置)
  输出    只打印
  依赖    sionna.rt、drjit
  运行    python bench_fast.py
  结论    改坐标代替 remove/add、周期性刷 drjit 缓存 -> 写进了 fast_solver.FastSolver
  状态    已完成
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import time
import numpy as np
from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                       PathSolver)

sys.stdout.reconfigure(encoding="utf-8")
SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
C0 = 299792458.0
EL, AZ, PROXY = 25.0, -154.0, 20_000.0

f = np.load(r"E:\SionnaProjects\results\axis_a2d\axis_a2d_el25.npz")
PX, PY = f["px"], f["py"]
sel = np.linspace(0, len(PX) - 1, 400).astype(int)
PTS = np.c_[PX[sel], PY[sel]]
print("测试点 %d 个(从 25° 的室外点里均匀抽样)" % len(PTS))


def sat(ue):
    """固定仰角 EL、方位 AZ 下,代理卫星相对 UE 的位置"""
    el, az = np.radians(EL), np.radians(AZ)
    return [float(ue[0] + PROXY * np.cos(el) * np.cos(az)),
            float(ue[1] + PROXY * np.cos(el) * np.sin(az)),
            float(ue[2] + PROXY * np.sin(el))]


def mkscene():
    """加载场景并装单天线 V/H 极化阵列"""
    s = load_scene(SCENE)
    s.frequency = 2e9
    s.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
    s.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
    return s


def cfg(samples, edge=False):
    """求解器参数字典(max_depth = 4,全部机制;edge 控制 edge_diffraction)"""
    return dict(max_depth=4, samples_per_src=samples, los=True,
                specular_reflection=True, diffraction=True,
                edge_diffraction=edge, refraction=True,
                diffuse_reflection=True, synthetic_array=True, seed=42)


# ---------------------------------------------------------------- 1
print("\n" + "=" * 80)
print("1) 泄漏来源:remove/add 重建 vs 只改坐标")
print("=" * 80)
N = 150
for mode in ("remove_add", "move_position"):
    s = mkscene(); sv = PathSolver(); C = cfg(2_000_000)
    s.add(Transmitter("tx", [float(PTS[0][0]), float(PTS[0][1]), 1.5]))
    s.add(Receiver("rx", sat([PTS[0][0], PTS[0][1], 1.5])))
    marks = []
    t0 = time.perf_counter()
    for i in range(N):
        ue = [float(PTS[i][0]), float(PTS[i][1]), 1.5]
        if mode == "remove_add":
            for nm in list(s.transmitters):
                s.remove(nm)
            for nm in list(s.receivers):
                s.remove(nm)
            s.add(Transmitter("tx", ue))
            s.add(Receiver("rx", sat(ue)))
        else:
            s.transmitters["tx"].position = ue
            s.receivers["rx"].position = sat(ue)
        p = sv(s, **C)
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        del p, a, tau
        if (i + 1) % 50 == 0:
            marks.append(time.perf_counter() - t0)
    seg = [marks[0]] + [marks[j] - marks[j - 1] for j in range(1, len(marks))]
    print("  %-14s 每 50 点耗时 %s s   -> 末段/首段 %.2fx"
          % (mode, " ".join("%.1f" % x for x in seg), seg[-1] / seg[0]))
    del s, sv

# ---------------------------------------------------------------- 2
print("\n" + "=" * 80)
print("2) 固定开销:耗时随 samples_per_src 怎么变(单点,取中位数)")
print("=" * 80)
s = mkscene(); sv = PathSolver()
s.add(Transmitter("tx", [float(PTS[0][0]), float(PTS[0][1]), 1.5]))
s.add(Receiver("rx", sat([PTS[0][0], PTS[0][1], 1.5])))
print("  %12s %10s %10s %10s" % ("samples", "求解 s", "路径数", "每点外推 min"))
for ns in (125_000, 500_000, 2_000_000, 8_000_000):
    C = cfg(ns)
    ts, nps = [], []
    for i in range(12):
        ue = [float(PTS[i][0]), float(PTS[i][1]), 1.5]
        s.transmitters["tx"].position = ue
        s.receivers["rx"].position = sat(ue)
        t = time.perf_counter()
        p = sv(s, **C)
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        ts.append(time.perf_counter() - t)
        nps.append(int((np.atleast_1d(np.squeeze(tau)) > 0).sum()))
        del p, a, tau
    md = float(np.median(ts[2:]))
    print("  %12d %10.3f %10d %10.0f"
          % (ns, md, int(np.median(nps)), md * 8032 / 60))
del s, sv

# ---------------------------------------------------------------- 3
print("\n" + "=" * 80)
print("3) 批量化:一次调用 N 个 Tx(共用一个 Rx 代理卫星)")
print("=" * 80)
print("  ⚠️ 多 Tx 时卫星方向对每个 UE 略有不同(代理距离 20 km,"
      "区域 200 m -> 角差 < 0.6°)。此处只测速度,正式用需按区域中心定 Rx。")
print("  %6s %10s %10s %12s %12s %10s"
      % ("N_tx", "总 s", "每点 s", "相对单点", "8032点 min", "路径峰值"))
base = None
for ntx in (1, 4, 16, 48):
    s = mkscene(); sv = PathSolver(); C = cfg(500_000)
    ok, tm, npk = True, np.nan, 0
    try:
        ue0 = [float(PTS[0][0]), float(PTS[0][1]), 1.5]
        s.add(Receiver("rx", sat(ue0)))
        for j in range(ntx):
            s.add(Transmitter("tx%d" % j,
                              [float(PTS[j][0]), float(PTS[j][1]), 1.5]))
        for rep in range(3):          # 预热 + 计时
            if rep == 1:
                t = time.perf_counter()
            p = sv(s, **C)
            a, tau = p.cir(out_type="numpy", normalize_delays=False)
            npk = max(npk, int(np.prod(np.atleast_1d(np.squeeze(tau)).shape)))
            del p, a, tau
        tm = (time.perf_counter() - t) / 2.0
    except Exception as e:
        ok = False
        print("  %6d  失败 %s: %s" % (ntx, type(e).__name__, str(e)[:60]))
    if ok:
        per = tm / ntx
        if base is None:
            base = per
        print("  %6d %10.3f %10.4f %12.2fx %12.0f %10d"
              % (ntx, tm, per, base / per, per * 8032 / 60, npk))
    del s, sv

# ---------------------------------------------------------------- 4
print("\n" + "=" * 80)
print("4) edge_diffraction 的代价(单点中位数,samples=5e5)")
print("=" * 80)
s = mkscene(); sv = PathSolver()
s.add(Transmitter("tx", [float(PTS[0][0]), float(PTS[0][1]), 1.5]))
s.add(Receiver("rx", sat([PTS[0][0], PTS[0][1], 1.5])))
for edge in (False, True):
    C = cfg(500_000, edge=edge)
    ts = []
    for i in range(10):
        ue = [float(PTS[i][0]), float(PTS[i][1]), 1.5]
        s.transmitters["tx"].position = ue
        s.receivers["rx"].position = sat(ue)
        t = time.perf_counter()
        p = sv(s, **C)
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        ts.append(time.perf_counter() - t)
        del p, a, tau
    print("  edge_diffraction=%-5s  求解中位数 %.3f s" % (edge,
                                                          np.median(ts[2:])))
print("\n完成")

# -*- coding: utf-8 -*-
"""求解器稳态计时 + 微网格开销

bench_solver.py 的 20° 那组把 drjit 的 JIT 编译算进了时间(每个
(depth, samples) 组合首次使用都要编译一次内核),导致出现 ~2 s 的假平台。
本脚本每个配置连跑 3 次,丢掉第 1 次,报告后两次的均值。

同时加测正式战役的真实配置:Rx 端 15x15 微网格(synthetic_array=True)。
微网格 225 点只增加场计算,不增加路径搜索,但要确认显存和耗时。

【项目索引】
  所属    2. 求解器与参数标定(稳态计时)
  论文    不引用
  输入    xml/Paris1/Paris1_sionna.xml
  输出    只打印
  依赖    sionna.rt
  运行    python bench_solver2.py
  注意    这里的微网格挂在 Rx 端,是早期写法;后来确认微网格必须挂在 tx_array
          (UE 一侧),见 snapshot_pipeline.validate_grid
  状态    已完成
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"
os.environ["PYTHONIOENCODING"] = "utf-8"

import sys
import time
import numpy as np
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

sys.stdout.reconfigure(encoding="utf-8")

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
UE_POS = [-380.0, -600.0, 1.5]
AZIM_DEG, PROXY_KM, FREQ = 13.4, 20.0, 2e9

CANDIDATES = [(4, 2_000_000), (4, 4_000_000), (6, 2_000_000), (6, 8_000_000)]
ELEVS = [20.0, 65.0]
N_REP = 3                      # 丢第 1 次

N_SIDE = 15                    # 微网格 15x15
GRID_A = 2.0                   # 边长 2 m
C = 299792458.0


def build_scene(grid):
    """加载场景;grid=True 时给接收端装 15 x 15 微网格阵列(synthetic_array)"""
    sc = load_scene(SCENE)
    sc.frequency = FREQ
    sc.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                              polarization="VH")
    if grid:
        lam = C / FREQ
        sp = (GRID_A / (N_SIDE - 1)) / lam        # 间距,以波长为单位
        sc.rx_array = PlanarArray(num_rows=N_SIDE, num_cols=N_SIDE,
                                  vertical_spacing=sp, horizontal_spacing=sp,
                                  pattern="iso", polarization="VH")
    else:
        sc.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                                  polarization="VH")
    sc.add(Transmitter("tx", UE_POS, power_dbm=20))
    sc.add(Receiver("rx", [0.0, 0.0, 1e4]))
    return sc


def put_sat(sc, el_deg):
    """把代理卫星放到仰角 el_deg、方位 AZIM_DEG、距离 PROXY_KM 处"""
    el, az = np.radians(el_deg), np.radians(AZIM_DEG)
    d = PROXY_KM * 1e3
    sc.remove("rx")
    sc.add(Receiver("rx", [float(UE_POS[0] + d * np.cos(el) * np.cos(az)),
                           float(UE_POS[1] + d * np.cos(el) * np.sin(az)),
                           float(UE_POS[2] + d * np.sin(el))]))


def timed(sc, solver, depth, ns):
    """同一配置连跑 3 次,丢掉含 JIT 编译的第 1 次,返回后两次的平均耗时等"""
    cfg = dict(max_depth=depth, samples_per_src=ns, los=True,
               specular_reflection=True, diffraction=True, refraction=True,
               diffuse_reflection=True, synthetic_array=True, seed=42)
    ts, npaths, shape = [], 0, None
    for i in range(N_REP):
        t0 = time.perf_counter()
        paths = solver(sc, **cfg)
        a, tau = paths.cir(out_type="numpy", normalize_delays=False)
        ts.append(time.perf_counter() - t0)
        npaths = int((np.atleast_1d(np.squeeze(tau)) > 0).sum())
        shape = a.shape
    return float(np.mean(ts[1:])), ts[0], npaths, shape


for grid in (False, True):
    tag = "15x15 微网格(225 点)" if grid else "单接收点"
    print("\n" + "=" * 84)
    print("配置: %s" % tag)
    print("=" * 84)
    try:
        sc = build_scene(grid)
    except Exception as e:
        print("  建场景失败: %s" % e)
        continue
    solver = PathSolver()
    print("%6s %10s %7s %10s %10s %10s %s"
          % ("仰角", "samples", "depth", "稳态s", "首次s", "路径数", "a.shape"))
    for el in ELEVS:
        put_sat(sc, el)
        for depth, ns in CANDIDATES:
            try:
                t, t1, npa, shape = timed(sc, solver, depth, ns)
                print("%6.0f %10.0e %7d %10.3f %10.3f %10d %s"
                      % (el, ns, depth, t, t1, npa, shape))
            except Exception as e:
                print("%6.0f %10.0e %7d   失败: %s"
                      % (el, ns, depth, str(e)[:60]))
    del sc, solver

print("\n注:首次 s 与稳态 s 的差值即 drjit 的 JIT 编译开销,只在每个张量"
      "尺寸第一次出现时付出,正式扫描中可忽略。")

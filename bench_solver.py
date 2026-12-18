# -*- coding: utf-8 -*-
"""求解器配置基准测试:max_depth x samples_per_src

目的:正式扫描约 4000 次求解,(max_depth=6, 8e6) 下单次 35-40 s -> 43 小时。
      找到在精度可接受范围内最快的配置。

判据:DS / ASA / CL 相对参考配置 (6, 8e6) 的偏差,应小于该量在空间上的起伏
      (经验值:DS 几 ns、ASA 几度、CL 约 1 dB)。路径数不是判据 ——
      弱路径多少不影响功率加权的矩。

在两个仰角上测:20°(深度 NLOS,路径最多,最苛刻) 和 65°(轴 B 的上端)。

【项目索引】
  所属    2. 求解器与参数标定(定 max_depth 与 samples_per_src)
  论文    不出图;"max_depth = 4" 等求解器设置的依据
  输入    xml/Paris1/Paris1_sionna.xml
  输出    只打印
  依赖    sionna.rt(不依赖项目内模块)
  运行    python bench_solver.py
  注意    本脚本的计时含 drjit 首次 JIT 编译,绝对耗时偏高;稳态计时见 bench_solver2.py
  状态    已完成;最终配置 max_depth = 4、samples = 2e6(定档理由见 run_elev_sweep.py 文件头)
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
AZIM_DEG = 13.4
PROXY_KM = 20.0
FREQ = 2e9

ELEVS = [20.0, 65.0]
DEPTHS = [3, 4, 6]
SAMPLES = [1_000_000, 2_000_000, 4_000_000, 8_000_000]
REF = (6, 8_000_000)

C = 299792458.0
FSPL = 20 * np.log10(4 * np.pi * PROXY_KM * 1e3 * FREQ / C)


def cspread(ang_deg, w):
    """圆角度扩展 sqrt(-2 ln|Σ w e^{jφ}|) [度];w 为功率权重,不受 ±180° 跨越影响"""
    r = np.abs(np.sum(w * np.exp(1j * np.radians(ang_deg))))
    return float(np.degrees(np.sqrt(-2.0 * np.log(max(r, 1e-12)))))


scene = load_scene(SCENE)
scene.frequency = FREQ
scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.add(Transmitter("tx", UE_POS, power_dbm=20))
scene.add(Receiver("rx", [0.0, 0.0, 1e4]))

solver = PathSolver()


def put_sat(el_deg):
    """把代理卫星(接收机)放到仰角 el_deg、方位 AZIM_DEG、距离 PROXY_KM 处"""
    el, az = np.radians(el_deg), np.radians(AZIM_DEG)
    d = PROXY_KM * 1e3
    scene.remove("rx")
    scene.add(Receiver("rx", [float(UE_POS[0] + d * np.cos(el) * np.cos(az)),
                              float(UE_POS[1] + d * np.cos(el) * np.sin(az)),
                              float(UE_POS[2] + d * np.sin(el))]))


def measure(depth, nsamp):
    """用 (max_depth, samples) 求解一次,返回耗时、路径数与 DS / ASA / CL"""
    cfg = dict(max_depth=depth, samples_per_src=nsamp, los=True,
               specular_reflection=True, diffraction=True, refraction=True,
               diffuse_reflection=True, seed=42)
    t0 = time.perf_counter()
    paths = solver(scene, **cfg)
    a, tau = paths.cir(out_type="numpy", normalize_delays=False)
    dt = time.perf_counter() - t0

    t = np.atleast_1d(np.squeeze(tau))
    v = t > 0
    pa = a.ndim - 2
    P = np.sum(np.abs(a) ** 2,
               axis=tuple(i for i in range(a.ndim) if i != pa))[v]
    w = P / P.sum()
    tn = t[v] * 1e9
    ex = tn - tn.min()
    ds = float(np.sqrt(np.sum(w * (ex - np.sum(w * ex)) ** 2)))
    phi = np.degrees(np.atleast_1d(np.squeeze(paths.phi_t)))[v]
    cl = -10 * np.log10(P.sum()) - FSPL
    return dt, int(v.sum()), cl, ds, cspread(phi, w)


print("预热(JIT 编译,不计时)…")
put_sat(20.0)
measure(3, 1_000_000)

all_rows = {}
for el in ELEVS:
    put_sat(el)
    print("\n" + "=" * 86)
    print("仰角 %.0f°" % el)
    print("=" * 86)
    print("%7s %10s %9s %9s %9s %9s %9s"
          % ("depth", "samples", "时间s", "路径数", "CL dB", "DS ns", "ASA °"))
    rows = {}
    for depth in DEPTHS:
        for ns in SAMPLES:
            r = measure(depth, ns)
            rows[(depth, ns)] = r
            print("%7d %10.0e %9.2f %9d %9.2f %9.1f %9.2f"
                  % (depth, ns, r[0], r[1], r[2], r[3], r[4]))
    all_rows[el] = rows

    ref = rows[REF]
    print("\n相对参考 (depth=%d, %.0e) 的偏差   [判据: |ΔCL|<1 dB, "
          "|ΔDS|<5 ns, |ΔASA|<3°]" % REF)
    print("%7s %10s %9s %9s %9s %9s %8s"
          % ("depth", "samples", "ΔCL dB", "ΔDS ns", "ΔASA °", "加速比", "是否合格"))
    for depth in DEPTHS:
        for ns in SAMPLES:
            r = rows[(depth, ns)]
            dcl, dds, dasa = r[2] - ref[2], r[3] - ref[3], r[4] - ref[4]
            ok = abs(dcl) < 1.0 and abs(dds) < 5.0 and abs(dasa) < 3.0
            print("%7d %10.0e %9.2f %9.1f %9.2f %8.1fx %8s"
                  % (depth, ns, dcl, dds, dasa, ref[0] / r[0],
                     "合格" if ok else "—"))

# ---- 综合:两个仰角都合格的配置里选最快的 ----
print("\n" + "=" * 86)
print("综合建议(两个仰角都要合格)")
print("=" * 86)
best = None
for depth in DEPTHS:
    for ns in SAMPLES:
        ok_all, tmax = True, 0.0
        for el in ELEVS:
            ref = all_rows[el][REF]
            r = all_rows[el][(depth, ns)]
            if not (abs(r[2] - ref[2]) < 1.0 and abs(r[3] - ref[3]) < 5.0
                    and abs(r[4] - ref[4]) < 3.0):
                ok_all = False
            tmax = max(tmax, r[0])
        if ok_all and (best is None or tmax < best[2]):
            best = (depth, ns, tmax)
        print("  depth=%d samples=%.0e : %s  最慢 %.2f s"
              % (depth, ns, "合格" if ok_all else "不合格", tmax))

if best:
    tref = max(all_rows[el][REF][0] for el in ELEVS)
    print("\n★ 建议配置: max_depth=%d, samples_per_src=%d" % (best[0], best[1]))
    print("   单次最慢 %.2f s(参考配置 %.2f s,加速 %.1fx)"
          % (best[2], tref, tref / best[2]))
    for n_solve in (1400, 3920):
        print("   %d 次求解 -> %.1f h  (参考配置 %.1f h)"
              % (n_solve, n_solve * best[2] / 3600, n_solve * tref / 3600))
else:
    print("\n没有配置同时满足两个仰角的判据,需放宽判据或保持参考配置。")

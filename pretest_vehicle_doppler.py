# -*- coding: utf-8 -*-
"""车辆造成的 Doppler spread:功率加权定量评估

上一轮确认:
  * paths.objects 可取到逐交互点的物体 -> 能算路面散射占比
  * Sionna 2.1 的 SceneObject.velocity + Paths.doppler 原生支持运动散射体
    (我们的 Tx/Rx 都静止,所以 paths.doppler 纯粹是物体运动贡献的)

本脚本把结论做成功率加权的定量结果,并处理两件事:

1. **功率加权**。按路径数统计无意义 —— 弱路径再多也不影响谱。
2. **车辆覆盖率 f**。把整条马路赋速度等于假设路面 100% 被车占据,是上界。
   真实密集城区的瞬时车辆面积占比约 5%-20%。由于路面是一整块网格、
   无法逐块赋速度,这里用解析缩放:
       射线打到路面时命中车辆的概率 ≈ f
       -> 被多普勒频移的功率 ≈ f x P_road
       -> spread ≈ sqrt( f x P_road x <f_D^2> / P_total )
   该缩放对单次路面交互严格,多次交互下略低估。

与卫星几何贡献的对照:后者实测 1.12-1.58 Hz(方案 §5.2)。
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"
os.environ["PYTHONIOENCODING"] = "utf-8"

import sys
import numpy as np
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

sys.stdout.reconfigure(encoding="utf-8")

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
UE_POS = [-380.0, -600.0, 1.5]
AZIM_DEG, PROXY_KM, FREQ = 13.4, 20.0, 2e9
ELEVS = [20.0, 40.0, 65.0]
V_CAR = 15.0                      # m/s ~ 54 km/h
COVERAGE = [0.05, 0.10, 0.20]     # 车辆面积占路面的比例
SOLVER = dict(max_depth=4, samples_per_src=2_000_000, los=True,
              specular_reflection=True, diffraction=True, refraction=True,
              diffuse_reflection=True, synthetic_array=True, seed=42)

LAM = 299792458.0 / FREQ
SAT_SPREAD_HZ = 1.35              # 方案 §5.2 实测 1.12-1.58 Hz 的中值

scene = load_scene(SCENE)
scene.frequency = FREQ
scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.add(Transmitter("tx", UE_POS, power_dbm=20))
scene.add(Receiver("rx", [0.0, 0.0, 1e4]))
solver = PathSolver()

id2mat = {int(ob.object_id): ob.radio_material.name
          for ob in scene.objects.values()}
ROAD_IDS = [oid for oid, mt in id2mat.items() if mt == "asphalt"]


def put_sat(el_deg):
    el, az = np.radians(el_deg), np.radians(AZIM_DEG)
    d = PROXY_KM * 1e3
    scene.remove("rx")
    scene.add(Receiver("rx", [float(UE_POS[0] + d * np.cos(el) * np.cos(az)),
                              float(UE_POS[1] + d * np.cos(el) * np.sin(az)),
                              float(UE_POS[2] + d * np.sin(el))]))


def set_road_velocity(vx):
    for ob in scene.objects.values():
        ob.velocity = ([float(vx), 0.0, 0.0]
                       if ob.radio_material.name == "asphalt"
                       else [0.0, 0.0, 0.0])


print("=" * 94)
print("车辆 Doppler(功率加权)  v_car = %.0f m/s,  2v/λ = %.0f Hz"
      % (V_CAR, 2 * V_CAR / LAM))
print("=" * 94)

for el in ELEVS:
    put_sat(el)
    set_road_velocity(V_CAR)
    paths = solver(scene, **SOLVER)
    a, tau = paths.cir(out_type="numpy", normalize_delays=False)
    t = np.atleast_1d(np.squeeze(tau))
    v = t > 0
    pa = a.ndim - 2
    P = np.sum(np.abs(a) ** 2,
               axis=tuple(i for i in range(a.ndim) if i != pa))[v]
    w = P / P.sum()
    fd = np.asarray(paths.doppler).reshape(-1)[v]

    moved = fd != 0.0
    p_road = P[moved].sum() / P.sum()                   # 被路面运动影响的功率占比
    # 该子集内部的功率加权均值与二阶矩
    if moved.any():
        wr = P[moved] / P[moved].sum()
        mean_r = float(np.sum(wr * fd[moved]))
        ms_r = float(np.sum(wr * fd[moved] ** 2))       # <f_D^2>
    else:
        mean_r = ms_r = 0.0

    # 全集(含静止径,f_D = 0)的功率加权 spread —— 路面 100% 运动的上界
    mean_all = float(np.sum(w * fd))
    spread_full = float(np.sqrt(np.sum(w * (fd - mean_all) ** 2)))

    print("\n仰角 %.0f°   有效路径 %d" % (el, int(v.sum())))
    print("  被路面运动影响的功率占比 P_road = %.2f%%" % (100 * p_road))
    print("  该子集内 f_D: 功率加权均值 %.1f Hz, RMS %.1f Hz, 范围 %.1f ~ %.1f Hz"
          % (mean_r, np.sqrt(ms_r), fd[moved].min() if moved.any() else 0,
             fd[moved].max() if moved.any() else 0))
    print("  路面 100%% 运动(上界)的总 spread = %.2f Hz" % spread_full)
    print("  %12s %14s %16s" % ("车辆覆盖率 f", "spread (Hz)", "vs 卫星 1.35 Hz"))
    for f in COVERAGE:
        sp = float(np.sqrt(f * p_road * ms_r))
        print("  %12.0f%% %14.2f %15.1fx"
              % (100 * f, sp, sp / SAT_SPREAD_HZ))

set_road_velocity(0.0)

print("\n" + "=" * 94)
print("对照:静止散射体 + 卫星运动的 spread = 1.12-1.58 Hz(方案 §5.2,")
print("      由卫星端 AoD 展宽经 R_proxy/R_slant 缩放得到)")
print("=" * 94)
print("""
说明与局限:
  * paths.doppler 只含**物体/收发端**运动的贡献。本场景 Tx/Rx 都静止,
    所以它纯粹是车辆项;卫星项必须另算后与之相加(两者独立,方差可加)。
  * 路面是贴地平面多边形,不是车辆箱体。把路面散射点当作车辆是等效处理
    (Cenni 用调散射系数 S 间接代表车辆密度,属同类做法),
    应在文中声明为等效模型而非几何建模。
  * 覆盖率缩放 sqrt(f) 对单次路面交互严格;多次交互下略低估。
""")

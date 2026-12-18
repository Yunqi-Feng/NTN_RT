# -*- coding: utf-8 -*-
"""
射线可视化:只看地面端

NTN 场景里卫星在 20 km 外(代理距离),若按整体包围盒取景,建筑会缩成一个点。
本脚本把相机框在 UE 周围几百米内,射线自然从画面边缘射出,得到"地面端"的视图。

射线颜色由 Sionna 按交互类型自动着色:
    LOS 直射 / 镜面反射 / 漫散射 / 折射 / 绕射

可视化专用的求解配置(与统计仿真不同):
  * 默认**关闭漫散射** —— 开着会有十万条极弱路径,画面糊成一团
  * max_depth 调小
  * 可按功率只保留最强的若干条(需要时打开 TOP_N)

用法:
    python visualize_rays.py                 # 默认配置
    python visualize_rays.py 30 45           # 指定仰角 30°、方位角 45°
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")

import sys
import numpy as np
from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                       PathSolver, Camera)

# ============================================================
# 配置
# ============================================================
SCENE_PATH = r"E:\SionnaProjects\xml\NYC\NYC_sionna.xml"
OUT_DIR = r"E:\SionnaProjects\results\NYC_NTN\rays"

FREQ_HZ = 2e9
ELEV_DEG = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
AZIM_DEG = float(sys.argv[2]) if len(sys.argv) > 2 else 45.0
PROXY_DIST_KM = 20.0

# UE 位置:None = 自动从候选点里挑多径最丰富的;也可直接写死 [x, y, 1.5]
UE_POS = None
UE_CANDIDATES = [[x, y, 1.5] for x in (-150.0, -60.0, 0.0, 60.0, 150.0)
                 for y in (-150.0, -60.0, 0.0, 60.0, 150.0)]

SCAT_COEFF = 0.3

# 可视化专用求解配置
VIS_SOLVER = dict(max_depth=6, samples_per_src=2_000_000, los=True,
                  specular_reflection=True,
                  diffuse_reflection=False,   # ★ 开着会糊成一团
                  diffraction=True, refraction=False,
                  synthetic_array=True, seed=42)

# 取景范围(以 UE 为中心的半边长,m)
SPAN_TOP = 300.0        # 俯视图
SPAN_OBLIQUE = 250.0    # 斜视图
SPAN_CLOSE = 80.0       # 近景

RESOLUTION = [1100, 800]
NUM_SAMPLES = 256       # 渲染采样,越大越干净越慢

os.makedirs(OUT_DIR, exist_ok=True)


def sat_from_ue(ue, el_deg, az_deg, dist_m):
    el, az = np.radians(el_deg), np.radians(az_deg)
    return [float(ue[0] + dist_m * np.cos(el) * np.cos(az)),
            float(ue[1] + dist_m * np.cos(el) * np.sin(az)),
            float(ue[2] + dist_m * np.sin(el))]


# ============================================================
# 建场景、求解
# ============================================================
scene = load_scene(SCENE_PATH)
scene.frequency = FREQ_HZ
for o in scene.objects.values():
    o.radio_material.scattering_coefficient = SCAT_COEFF

scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")

print("=" * 70)
print(f"射线可视化  {FREQ_HZ/1e9:.1f} GHz  仰角 {ELEV_DEG:.0f}°  方位 {AZIM_DEG:.0f}°")
print("=" * 70)

solver = PathSolver()


def solve_at(ue):
    """在给定 UE 位置求解,返回 paths"""
    for n in list(scene.transmitters.keys()):
        scene.remove(n)
    for n in list(scene.receivers.keys()):
        scene.remove(n)
    scene.add(Transmitter("ue", [float(x) for x in ue], display_radius=8.0))
    scene.add(Receiver("sat", sat_from_ue(ue, ELEV_DEG, AZIM_DEG,
                                          PROXY_DIST_KM * 1e3),
                       display_radius=8.0))
    return solver(scene, **VIS_SOLVER)


# ---- 自动挑选多径最丰富的 UE(画面才好看)----
if UE_POS is None:
    print("自动挑选 UE 位置(取多径最丰富者)…")
    best, best_n = None, -1
    for c in UE_CANDIDATES:
        p = solve_at(c)
        _, tt = p.cir(out_type="numpy", normalize_delays=False)
        n = int((np.asarray(tt).reshape(-1) > 0).sum())
        if n > best_n:
            best, best_n = c, n
    UE_POS = best
    print(f"  选中 {UE_POS},{best_n} 条路径")

paths = solve_at(UE_POS)
print(f"UE {UE_POS}   代理卫星距离 {PROXY_DIST_KM:.0f} km")
a, tau = paths.cir(out_type="numpy", normalize_delays=False)
t = np.asarray(tau).reshape(-1)
v = t > 0
it = np.asarray(paths.interactions)
it = it.reshape(it.shape[0], -1)
pw = np.sum(np.abs(a[0, :, 0, :, :, 0]) ** 2, axis=(0, 1))

NAME = {0: "LOS 直射", 1: "镜面反射", 2: "漫散射", 4: "折射穿墙", 8: "绕射"}
print(f"有效路径 {int(v.sum())} 条,按机制统计:")
for b, nm in NAME.items():
    m = ((it == 0).all(axis=0) if b == 0 else (it == b).any(axis=0)) & v
    if m.sum():
        print(f"  {nm:<10} {int(m.sum()):>5} 条   最强 "
              f"{10*np.log10(pw[m].max()):.1f} dB")

# ============================================================
# 三个视角
# ============================================================
cx, cy, cz = UE_POS


def render(name, cam_pos, look_at, span_note):
    fn = os.path.join(OUT_DIR, f"rays_el{ELEV_DEG:.0f}_{name}.png")
    scene.render_to_file(camera=Camera(position=[float(x) for x in cam_pos],
                                       look_at=[float(x) for x in look_at]),
                         filename=fn, paths=paths,
                         resolution=RESOLUTION, num_samples=NUM_SAMPLES,
                         show_devices=True)
    print(f"  已保存 {name:<9} ({span_note}): {fn}")


print("\n渲染中…")
# 1) 俯视:看多径在街区中的水平分布
render("top", [cx, cy, cz + SPAN_TOP * 1.6], [cx, cy, cz],
       f"覆盖约 ±{SPAN_TOP:.0f} m")

# 2) 斜视:同时看到高度与水平分布
#    相机抬到 ~55° 仰角,避免被 UE 前方的建筑遮挡(楼高中位数 16.5 m)
az = np.radians(AZIM_DEG + 180.0)
render("oblique",
       [cx + SPAN_OBLIQUE * np.cos(az), cy + SPAN_OBLIQUE * np.sin(az),
        cz + SPAN_OBLIQUE * 1.4],
       [cx, cy, cz], f"约 ±{SPAN_OBLIQUE:.0f} m")

# 3) 近景:看射线如何离开街道峡谷;同样取陡角度,保证 UE 不被挡
render("close",
       [cx + SPAN_CLOSE * np.cos(az), cy + SPAN_CLOSE * np.sin(az),
        cz + SPAN_CLOSE * 1.6],
       [cx, cy, cz], f"约 ±{SPAN_CLOSE:.0f} m")

print("\n说明:射线从画面边缘射出的方向即卫星方向(20 km 外,不入画)。")
print("      射线颜色由 Sionna 按交互类型自动区分。")

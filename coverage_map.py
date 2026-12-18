# -*- coding: utf-8 -*-
"""
覆盖热力图 (Radio Map / Coverage Map)
在整个场景上铺一张测量网格,算出每个格点的接收信号强度,得到覆盖热力图。
与 rt_simulation.py 的区别:那个算"一对收发之间的路径",这个算"整片区域的覆盖"。

输出:
  coverage_overlay.png  热力图叠加在 3D 场景上(直观)
  coverage_2d.png       俯视二维热力图(便于读数)
  coverage.npz          原始增益矩阵,供后续分析
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"          # 规避本机 OptiX 缓存崩溃

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from sionna.rt import load_scene, PlanarArray, Transmitter, Camera, RadioMapSolver

SCENE_PATH = r"E:\SionnaProjects\xml\London_sionna.xml"
OUT_DIR    = r"E:\SionnaProjects\results\London"
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1) 场景与发射机
# ============================================================
scene = load_scene(SCENE_PATH)
scene.frequency = 5.89e9

# 覆盖图用单天线即可(多天线需额外指定预编码向量,这里从简)
scene.tx_array = PlanarArray(num_rows=1, num_cols=1,
                             pattern="tr38901", polarization="V")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                             pattern="iso", polarization="V")

# 基站:70m 高(坐标 = [x, y, 高度z])
tx = Transmitter(name="tx", position=[49.0, -27.0, 70.0], power_dbm=44)
scene.add(tx)

# ============================================================
# 2) 计算覆盖图
# ============================================================
# center/size 定义测量平面:铺在 z=1.5m(街道行人高度)
# cell_size 是网格分辨率,越小越精细也越慢/越吃显存
rm_solver = RadioMapSolver()
rm = rm_solver(
    scene,
    center=[49.0, -27.0, 1.5],     # 测量面中心(高度 1.5m)
    orientation=[0.0, 0.0, 0.0],   # 水平放置(法线朝上);三者须同时指定
    size=[440.0, 660.0],           # 覆盖范围 (x, y) 米 —— 约等于整个场景
    cell_size=[1.0, 1.0],          # 每格 5x5 米
    samples_per_tx=2_000_000,      # 每个发射机的探测光线数
    max_depth=5,                   # 最大交互次数
    los=True,
    specular_reflection=True,
    diffraction=True,              # 城区绕射很重要
    refraction=False,
)

# path_gain 形状 [num_tx, num_cells_y, num_cells_x]
gain = np.array(rm.path_gain)[0]
gain_db = 10 * np.log10(np.maximum(gain, 1e-30))
covered = gain_db > -300                       # 有信号的格子

print("=" * 50)
print(f"网格尺寸      : {gain_db.shape[1]} x {gain_db.shape[0]} 格 (5m/格)")
print(f"路径增益范围  : {gain_db[covered].min():.1f} ~ {gain_db[covered].max():.1f} dB")
print(f"中位数增益    : {np.median(gain_db[covered]):.1f} dB")
# 以 -110 dB 作为可用覆盖门限举例
th = -110
print(f"覆盖率(>{th}dB): {100*np.mean(gain_db[covered] > th):.1f} %")
print("=" * 50)

# ============================================================
# 3) 输出:热力图叠加到 3D 场景
# ============================================================
cam = Camera(position=[49.0, -27.0, 700.0], look_at=[49.0, -27.0, 0.0])
scene.render_to_file(camera=cam,
                     filename=os.path.join(OUT_DIR, "coverage_overlay.png"),
                     radio_map=rm,
                     rm_metric="path_gain",
                     rm_vmin=-160, rm_vmax=-60,      # 色标范围(dB)
                     resolution=[900, 700])
print("已保存:", os.path.join(OUT_DIR, "coverage_overlay.png"))

# ============================================================
# 4) 输出:二维俯视热力图
# ============================================================
cx, cy = 49.0, -27.0
extent = [cx - 220, cx + 220, cy - 330, cy + 330]     # 与 size 对应
plot_db = np.where(covered, gain_db, np.nan)          # 无信号处留白

fig, ax = plt.subplots(figsize=(9, 10))
im = ax.imshow(plot_db, origin="lower", extent=extent,
               cmap="turbo", vmin=-160, vmax=-60)
ax.plot(49.0, -27.0, "k*", markersize=18, label="Base station Tx (70 m)")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title(f"Coverage map — path gain @ {5.89:.2f} GHz, "
             f"Rx height 1.5 m")
ax.legend()
plt.colorbar(im, ax=ax, label="Path gain (dB)", shrink=0.8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "coverage_2d.png"), dpi=130)
print("已保存:", os.path.join(OUT_DIR, "coverage_2d.png"))

# ============================================================
# 5) 导出原始数据
# ============================================================
np.savez(os.path.join(OUT_DIR, "coverage.npz"),
         path_gain_db=gain_db, cell_size=5.0,
         center=np.array([cx, cy, 1.5]), size=np.array([440.0, 660.0]),
         tx_pos=np.array(tx.position), frequency=5.89e9)
print("已保存:", os.path.join(OUT_DIR, "coverage.npz"))

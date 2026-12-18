# -*- coding: utf-8 -*-
"""开工前任务:路面散射占总功率的比例 + Sionna 运动物体 API 探测

**为什么要先测这个**(方案 §5.4):
车辆造成的 Doppler spread 上界 2v/λ = 200 Hz,比卫星几何给的 1-3 Hz 大两个
数量级,是 Doppler 线里价值最高的部分。但前提是**射线真的打在路面上**。
20° 快照里漫散射占 99.9% 功率,可其中多少来自路面、多少来自立面,未知。
若路面占比 < 1%,车辆项就不重要,这条线应降级。

顺带探测 Sionna 2.1 的 SceneObject.velocity / Paths.doppler ——
若原生支持运动散射体,车辆建模就不用手写 (k_out - k_in)·v。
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
SOLVER = dict(max_depth=4, samples_per_src=2_000_000, los=True,
              specular_reflection=True, diffraction=True, refraction=True,
              diffuse_reflection=True, synthetic_array=True, seed=42)

NO_HIT = np.uint32(4294967295)
MECH = {0: "无", 1: "镜面", 2: "漫散", 4: "折射", 8: "绕射"}

scene = load_scene(SCENE)
scene.frequency = FREQ
scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.add(Transmitter("tx", UE_POS, power_dbm=20))
scene.add(Receiver("rx", [0.0, 0.0, 1e4]))
solver = PathSolver()

# object_id -> 材质名
id2mat, id2name = {}, {}
for nm, ob in scene.objects.items():
    id2mat[int(ob.object_id)] = ob.radio_material.name
    id2name[int(ob.object_id)] = nm
print("场景物体 object_id -> 材质:")
for oid in sorted(id2mat):
    print("   %5d  %-28s %s" % (oid, id2name[oid], id2mat[oid]))

# 哪些材质算"路面"(车辆可能在上面)
ROAD_MATS = {"asphalt"}


def put_sat(el_deg):
    el, az = np.radians(el_deg), np.radians(AZIM_DEG)
    d = PROXY_KM * 1e3
    scene.remove("rx")
    scene.add(Receiver("rx", [float(UE_POS[0] + d * np.cos(el) * np.cos(az)),
                              float(UE_POS[1] + d * np.cos(el) * np.sin(az)),
                              float(UE_POS[2] + d * np.sin(el))]))


print("\n" + "=" * 90)
print("路面散射功率占比")
print("=" * 90)
print("%6s %9s %11s %11s %11s %11s %11s"
      % ("仰角", "路径数", "立面%", "屋顶%", "路面%", "地面%", "植被/水%"))

for el in ELEVS:
    put_sat(el)
    paths = solver(scene, **SOLVER)
    a, tau = paths.cir(out_type="numpy", normalize_delays=False)
    t = np.atleast_1d(np.squeeze(tau))
    v = t > 0
    pa = a.ndim - 2
    P = np.sum(np.abs(a) ** 2,
               axis=tuple(i for i in range(a.ndim) if i != pa))[v]

    obj = np.asarray(paths.objects)            # [depth, rx, tx, path]
    obj = obj.reshape(obj.shape[0], -1)[:, v]
    inter = np.asarray(paths.interactions)
    inter = inter.reshape(inter.shape[0], -1)[:, v]

    # 每条路径:是否"**曾经**打在某类材质上"
    def frac_touch(mats):
        hit = np.zeros(obj.shape[1], bool)
        for oid, mt in id2mat.items():
            if mt in mats:
                hit |= (obj == np.uint32(oid)).any(axis=0)
        return 100.0 * P[hit].sum() / P.sum()

    print("%6.0f %9d %11.2f %11.2f %11.2f %11.2f %11.2f"
          % (el, int(v.sum()), frac_touch({"facade"}), frac_touch({"roof"}),
             frac_touch(ROAD_MATS), frac_touch({"ground"}),
             frac_touch({"vegetation_ground", "water"})))

    # 更严格的量:**漫散射**交互中,落在路面上的那些交互所在路径的功率占比
    diffuse_on_road = np.zeros(obj.shape[1], bool)
    diffuse_on_fac = np.zeros(obj.shape[1], bool)
    for oid, mt in id2mat.items():
        m = (obj == np.uint32(oid)) & (inter == 2)      # 2 = 漫散射
        if mt in ROAD_MATS:
            diffuse_on_road |= m.any(axis=0)
        elif mt in ("facade", "roof"):
            diffuse_on_fac |= m.any(axis=0)
    print("       其中:漫散射发生在路面的路径占总功率 %.2f%%;"
          "发生在立面/屋顶的占 %.2f%%"
          % (100 * P[diffuse_on_road].sum() / P.sum(),
             100 * P[diffuse_on_fac].sum() / P.sum()))

    # 按"最后一跳"分类(最后一跳离 UE 最近,车辆影响最直接)
    last = np.full(obj.shape[1], NO_HIT, dtype=np.uint32)
    for d_i in range(obj.shape[0]):
        m = obj[d_i] != NO_HIT
        last[m] = obj[d_i][m]
    tot = {}
    for oid in np.unique(last):
        if oid == NO_HIT:
            tot.setdefault("LOS/无交互", 0.0)
            tot["LOS/无交互"] += 100 * P[last == oid].sum() / P.sum()
        else:
            mt = id2mat.get(int(oid), "?")
            tot[mt] = tot.get(mt, 0.0) + 100 * P[last == oid].sum() / P.sum()
    print("       按最后一跳材质分: " +
          ", ".join("%s %.2f%%" % (k, x) for k, x in
                    sorted(tot.items(), key=lambda kv: -kv[1])))

# ============================================================
# Sionna 原生运动物体 API 探测
# ============================================================
print("\n" + "=" * 90)
print("Sionna 2.1 运动物体 / Doppler API")
print("=" * 90)
ob0 = next(iter(scene.objects.values()))
print("SceneObject.velocity 默认值: %s" % np.asarray(ob0.velocity))
try:
    for nm, ob in scene.objects.items():
        if ob.radio_material.name in ROAD_MATS:
            ob.velocity = [15.0, 0.0, 0.0]          # 15 m/s 沿 +x
    print("给路面物体赋速度 [15, 0, 0] m/s  -> 成功")
    put_sat(20.0)
    paths = solver(scene, **SOLVER)
    dop = np.asarray(paths.doppler)
    print("paths.doppler  shape=%s dtype=%s" % (dop.shape, dop.dtype))
    f = dop.reshape(-1)
    f = f[np.isfinite(f)]
    print("  非零项 %d / %d" % (int((f != 0).sum()), f.size))
    if (f != 0).any():
        nz = f[f != 0]
        print("  非零 Doppler: 中位 %.2f Hz, 范围 %.2f ~ %.2f Hz, RMS %.2f Hz"
              % (np.median(nz), nz.min(), nz.max(), np.sqrt((nz ** 2).mean())))
        print("  参照:2v/λ = %.1f Hz(回向散射上界)" % (2 * 15 / (3e8 / FREQ)))
    else:
        print("  全为 0 —— 需确认 velocity 是否被求解器使用")
except Exception as e:
    print("失败: %s: %s" % (type(e).__name__, e))
finally:
    for nm, ob in scene.objects.items():
        ob.velocity = [0.0, 0.0, 0.0]

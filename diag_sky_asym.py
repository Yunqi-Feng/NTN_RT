# -*- coding: utf-8 -*-
"""180° 方位不对称的来源:场景边界假象,还是真实建筑形态?

实测(同一批 2000 点,仰角 10°):az=21°(东北)LOS 0.70%,
az=206°(西南)LOS 6.80% —— 差 10 倍,而机制占比完全相同。
两个方位在街道相对角上只差 5°,所以不是街道几何。

纯几何检验:对每个 UE,沿给定方位 ±5° 的扇区扫描 150 m 内的屋顶,
算出**最大遮挡仰角** max atan((z_roof - 1.5) / r)。
若两个方向的遮挡仰角分布接近而 RT 的 LOS 差 10 倍,则问题在 RT;
若遮挡仰角本身就差,则是场景形态/边界。

同时report扇区内"有无建筑"的比例 —— 若某方向大量 UE 的扇区里
根本没有建筑(扇区伸出场景外),就是边界假象。
"""
import os
import sys
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from run_elev_sweep import read_ply, MESH          # noqa

RV, RF = read_ply(os.path.join(MESH, "map_10_osm_buildings-roof.ply"))
TRI = RV[np.array([f[:3] for f in RF if len(f) >= 3])]
CEN = TRI.mean(1)                      # 屋顶三角重心 [n,3]
Z = CEN[:, 2]
T = cKDTree(CEN[:, :2])
print("屋顶三角 %d 个,高度中位 %.1f m,90 分位 %.1f m"
      % (len(CEN), np.median(Z), np.percentile(Z, 90)))

d = np.load(r"E:\SionnaProjects\results\axis_c\c_az021_el10.npz")
P = np.c_[d["px"], d["py"]]
print("UE %d 个(轴 C 点集)" % len(P))

R_MAX, HALF_DEG, UE_Z = 150.0, 5.0, 1.5
AZS = [21.0, 66.0, 111.0, 156.0, 201.0, 246.0, 291.0, 336.0]
print("\n%-8s %12s %12s %12s %12s %12s"
      % ("方位", "遮挡仰角中位", "90 分位", "扇区无建筑%",
         "遮挡<10°比例", "扇区三角中位"))
for az in AZS:
    a0 = np.radians(az)
    blk, empty, ntri = [], 0, []
    for p in P:
        idx = T.query_ball_point(p, r=R_MAX)
        if not idx:
            empty += 1
            blk.append(0.0)
            ntri.append(0)
            continue
        idx = np.asarray(idx)
        v = CEN[idx, :2] - p
        r = np.linalg.norm(v, axis=1)
        ok = r > 1.0
        if not ok.any():
            empty += 1
            blk.append(0.0)
            ntri.append(0)
            continue
        ang = np.arctan2(v[ok, 1], v[ok, 0])
        dd = np.abs((ang - a0 + np.pi) % (2 * np.pi) - np.pi)
        m = dd <= np.radians(HALF_DEG)
        if not m.any():
            empty += 1
            blk.append(0.0)
            ntri.append(0)
            continue
        rr = r[ok][m]
        zz = Z[idx[ok]][m]
        blk.append(float(np.degrees(np.arctan(
            np.max((zz - UE_Z) / np.maximum(rr, 1e-6))))))
        ntri.append(int(m.sum()))
    blk = np.array(blk)
    ntri = np.array(ntri)
    print("%-8.0f %12.2f %12.2f %11.1f%% %11.1f%% %12.0f"
          % (az, np.median(blk), np.percentile(blk, 90),
             100 * empty / len(P), 100 * (blk < 10.0).mean(),
             np.median(ntri)))
print("""
判读:
  * "遮挡<10°比例"应与 RT 在 10° 的 LOS 占比大致相符(同一几何判据)
  * "扇区无建筑%"若在某方向明显偏高,说明扇区伸出场景外 -> 边界假象
  * 若两个相差 180° 的方位遮挡仰角接近,则不对称来自 RT 而非几何""")

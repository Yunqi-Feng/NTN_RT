# -*- coding: utf-8 -*-
"""场景的主导街道走向 —— 为轴 C 的方位角选取提供依据

街道峡谷在 180° 旋转下对称,所以方位的独立取值范围是 180°,不是 360°。
用建筑墙面的水平走向直方图定位主导方向:奥斯曼式巴黎是规则路网,
应出现明显的几个峰。

轴 C 的方位要**故意**包含"沿街"(卫星方位对准街道走向 -> LOS 最多)
与"穿街"(垂直于街道 -> LOS 最少)两种极端,否则测不出方位依赖的幅度。

方法:每个墙面三角取最长的水平边作为墙的走向,按边长加权做 0-180° 直方图,
平滑 ±4° 后找局部极大值。

【项目索引】
  所属    1. 场景构建(为轴 C 选方位角)
  论文    不出图;支撑轴 C 方位取值的依据
  输入    xml/Paris1/meshes/map_10_osm_buildings-wall.ply(经 run_elev_sweep.MESH)
  输出    只打印
  依赖    run_elev_sweep.read_ply / MESH
  运行    python diag_street_orient.py
  状态    已完成
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from run_elev_sweep import read_ply, MESH          # noqa

V, F = read_ply(os.path.join(MESH, "map_10_osm_buildings-wall.ply"))
T = np.array([f[:3] for f in F if len(f) >= 3])
tri = V[T]
print("墙面三角 %d 个" % len(tri))

# 取每个三角的水平走向:用最长的水平边
best = None
ang, wgt = [], []
for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    e = tri[:, b, :2] - tri[:, a, :2]
    L = np.linalg.norm(e, axis=1)
    if best is None:
        best = [e, L]
    else:
        m = L > best[1]
        best[0][m] = e[m]
        best[1][m] = L[m]
e, L = best
ok = L > 1.0                      # 丢掉退化的小边
th = np.degrees(np.arctan2(e[ok, 1], e[ok, 0])) % 180.0   # 180° 对称
w = L[ok]
h, edges = np.histogram(th, bins=180, range=(0, 180), weights=w)
ctr = 0.5 * (edges[:-1] + edges[1:])
h = h / h.sum() * 100

print("\n墙面走向直方图(按边长加权,0-180°,每格 1°)—— 前 10 个峰")
pk = np.argsort(-h)[:10]
for i in sorted(pk, key=lambda j: -h[j]):
    print("  %5.0f°  %6.2f%%" % (ctr[i], h[i]))

# 平滑后找主导方向。两端各补 4 格做循环填充(0° 与 180° 是同一方向),
# 9 格滑动平均后长度回到 180;局部极大 = 在 ±8° 窗口内最大
k = np.ones(9) / 9.0
hs = np.convolve(np.r_[h[-4:], h, h[:4]], k, mode="valid")
loc = [i for i in range(180)
       if hs[i] == max(hs[(i + d) % 180] for d in range(-8, 9))]
print("\n平滑(±4°)后的主导走向:")
for i in sorted(loc, key=lambda j: -hs[j])[:6]:
    print("  %5.0f°  权重 %.2f%%" % (ctr[i], hs[i]))

print("""
注:这里的角度是**场景坐标系**下相对 +x 轴的走向(0-180°,180° 对称)。
run_elev_sweep 用的方位角 AZ = -154°,等效于 26°(mod 180)。""")
cur = (-154.0) % 180.0
print("当前方位 -154° -> %.0f°(mod 180)" % cur)
print("与各主导走向的夹角:")
for i in sorted(loc, key=lambda j: -hs[j])[:6]:
    d = abs(ctr[i] - cur)
    d = min(d, 180 - d)
    print("  主导 %5.0f°:夹角 %4.0f°  %s"
          % (ctr[i], d, "≈沿街" if d < 25 else
             ("≈穿街" if d > 65 else "斜交")))

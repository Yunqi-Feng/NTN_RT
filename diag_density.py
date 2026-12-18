# -*- coding: utf-8 -*-
"""候选区域的建筑密度:避免把低仰角的大区域放在塞纳河或公园上

疑点:800x800 m 以 (0,0) 为中心时母网格 83% 是室外点,而区域 0(400x400,
中心 (-380,-600))只有 51%。奥斯曼式巴黎不可能 83% 空地。
按格点统计屋顶覆盖率与到最近墙面的距离分布,判断各候选区域的形态。

【项目索引】
  所属    1. 场景构建(为仰角扫描 / 轴 A 选测量区)
  论文    不出图;支撑"测量区是建成区而非河道公园"的说明
  输入    xml/Paris1/meshes/map_10_osm_buildings-roof.ply / -wall.ply
  输出    只打印
  依赖    无项目内依赖(自带 PLY 读取)
  运行    python diag_density.py
  结论    最终选定的两个测量区就是表中的"区域0"(-380, -600)与"区域1"(600, 260)
  状态    已完成。注意它只比较了建筑密度,没考虑树木与街道宽度;
          树密区的问题见 vegetation/foliage_preassess.py
"""
import os
import sys
import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")
MESH = r"E:\SionnaProjects\xml\Paris1\meshes"


def read_ply(path):
    """读二进制小端 PLY,返回 (顶点 [N, 3], 面列表)

    面块格式:每个面 1 字节顶点数 c + c 个 int32 索引。假设顶点属性全是 float32。
    """
    raw = open(path, "rb").read()
    k = raw.find(b"end_header\n")
    h = raw[:k].decode("ascii", "ignore").splitlines()
    nv = int([l for l in h if l.startswith("element vertex")][0].split()[-1])
    nf = [l for l in h if l.startswith("element face")]
    nf = int(nf[0].split()[-1]) if nf else 0
    npr = len([l for l in h if l.startswith("property float")])
    off = k + 11
    V = np.frombuffer(raw[off:off + nv * npr * 4],
                      dtype="<f4").reshape(nv, npr)[:, :3].astype(float)
    buf = raw[off + nv * npr * 4:]
    F, p = [], 0
    for _ in range(nf):
        c = buf[p]; p += 1
        F.append(np.frombuffer(buf[p:p + 4 * c], dtype="<i4")); p += 4 * c
    return V, F


RV, RF = read_ply(os.path.join(MESH, "map_10_osm_buildings-roof.ply"))
TRI = RV[np.array([f[:3] for f in RF if len(f) >= 3])]
TRI2 = TRI[:, :, :2]
TT = cKDTree(TRI2.mean(1))
WV, _ = read_ply(os.path.join(MESH, "map_10_osm_buildings-wall.ply"))
WT = cKDTree(WV[WV[:, 2] < 1.0][:, :2])
print("屋顶三角 %d 个,墙面基底点 %d 个" % (len(TRI), WT.n))
print("建筑高度(屋顶三角 z 的中位数) %.1f m,90 分位 %.1f m"
      % (np.median(TRI[:, :, 2]), np.percentile(TRI[:, :, 2], 90)))


def indoors(p):
    """点 p(xy)是否落在任一屋顶三角形的投影内(重心坐标法,同 pick_ue_positions.py)"""
    idx = TT.query_ball_point(p, r=60.0)
    if not idx:
        return False
    t = TRI2[idx]
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    v0, v1, v2 = c - a, b - a, p - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    ok = np.abs(den) > 1e-12
    u = np.zeros(len(t)); v = np.zeros(len(t))
    u[ok] = (d11[ok] * d20[ok] - d01[ok] * d21[ok]) / den[ok]
    v[ok] = (d00[ok] * d21[ok] - d01[ok] * d20[ok]) / den[ok]
    return bool(np.any(ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)))


CANDS = [((-380.0, -600.0), 200.0, "区域0(正在用)"),
         ((600.0, 260.0), 200.0, "区域1(正在用)"),
         ((0.0, 0.0), 400.0, "场景中心 800x800"),
         ((0.0, 0.0), 200.0, "场景中心 400x400"),
         ((-300.0, -300.0), 300.0, "西南 600x600"),
         ((300.0, 300.0), 300.0, "东北 600x600"),
         ((-400.0, 0.0), 300.0, "正西 600x600"),
         ((0.0, -400.0), 300.0, "正南 600x600")]
print("\n%-22s %10s %9s %9s %10s %10s"
      % ("候选区域", "格点数", "屋顶内", "室外率", "到墙中位", "到墙90%"))
for (cx, cy), half, nm in CANDS:
    g = np.arange(-half, half + 1e-9, 8.0)      # 8 m 粗格,统计够用
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel() + cx, Y.ravel() + cy])
    P = P[(np.abs(P[:, 0]) <= 950) & (np.abs(P[:, 1]) <= 950)]
    ind = np.array([indoors(p) for p in P])
    dw = WT.query(P)[0]                   # 到最近墙脚的距离
    out = (~ind) & (dw >= 2.0)            # 室外点:不在楼内且离墙 >= 2 m(与 UE 取点规则一致)
    print("%-22s %10d %8.0f%% %8.0f%% %10.1f %10.1f"
          % (nm, len(P), 100 * ind.mean(), 100 * out.mean(),
             np.median(dw[out]), np.percentile(dw[out], 90)))
print("""
判读:奥斯曼式街区的室外率应在 45-60%,到最近墙面的中位距离 5-10 m。
室外率 > 75% 或到墙中位 > 20 m 说明是河道/公园/未导入建筑的空地,
不能代表 dense urban。""")

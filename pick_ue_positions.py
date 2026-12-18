# -*- coding: utf-8 -*-
"""为轴 B 选定 10 个街道峡谷 UE 位置(可复现)

判据:
  1. 距最近建筑 6-12 m  -> 在街道里,不在建筑内,也不在广场中央
  2. 100 m 内墙脚点 > 1000 -> 是峡谷,不是开阔地
  3. 相互间隔 >= MIN_SEP  -> 环境独立
  4. 只用地图中心区(|x|,|y| <= 800 m) -> 避免边缘效应
  5. 街道走向尽量铺开 -> 后面做各向异性有对照

街道走向用 UE 周围 40 m 内墙脚点的 PCA 第一主成分估。
前三个位置已跑完,固定不动,新位置接在后面。

输出 ue_positions.txt,run_axis_b_all.py 读它。

【项目索引】
  所属    1. 场景构建(为轴 B 选 UE 位置)
  论文    UE 位置描述(街道峡谷中、离最近楼 6-12 m)
  输入    xml/Paris1/meshes/map_10_osm_buildings-wall.ply(墙脚点)
          xml/Paris1/meshes/map_10_osm_buildings-roof.ply(室内判定)
  输出    E:/SionnaProjects/ue_positions.txt(每行 x y 街道走向)
  依赖    无项目内依赖(自带 PLY 读取)
  运行    python pick_ue_positions.py
  上下游  下游 run_axis_b_all.py(轴 B v1)读 ue_positions.txt。
          轴 B v2(run_axis_b_v2.ue_list)不读这个文件,而是沿用 v1 结果文件
          results/axis_b/axis_b_ue_*.npz 里的 UE 位置(15 个,全部室外)
  注意    本脚本写的是 N_TOTAL = 10;最终的 15 个 UE 是多轮选点的结果,
          重跑本脚本不会精确复现那 15 个位置
  状态    已完成
"""
import sys
import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")
WALL = r"E:\SionnaProjects\xml\Paris1\meshes\map_10_osm_buildings-wall.ply"
OUT = r"E:\SionnaProjects\ue_positions.txt"

# 首轮里 (480,-620) 为室内,已剔除
DONE = [(-380.0, -600.0), (600.0, 260.0)]   # 已跑完的位置,固定保留
N_TOTAL = 10              # 目标总数
MIN_SEP = 220.0           # 两两最小间隔 [m],保证环境独立
HALF = 800.0              # 只在 |x|, |y| <= 800 m 内选
SAT_AZ = -154.0           # 轴 B 过境的方位角(场景坐标系)


def ply(path):
    """读二进制 PLY 的顶点坐标 [N, 3](假设顶点属性全是 float32)"""
    raw = open(path, "rb").read()
    k = raw.find(b"end_header\n")
    h = raw[:k].decode("ascii", "ignore").splitlines()
    nv = int([l for l in h if l.startswith("element vertex")][0].split()[-1])
    npr = len([l for l in h if l.startswith("property float")])
    return np.frombuffer(raw[k + 11:k + 11 + nv * npr * 4],
                         dtype="<f4").reshape(nv, npr)[:, :3]


V = ply(WALL)
foot = V[V[:, 2] < 1.0][:, :2].astype(float)   # 墙脚点 = z < 1 m 的墙面顶点
tree = cKDTree(foot)

# ★ 室内判定(必须有)。只要求"距最近墙脚 6-12 m"**不保证在室外** ——
#   院子里、大楼内部都满足。首轮选的 10 个点里有 3 个在室内
#   ((480,-620)/(270,800)/(-260,800)),其中一个 60° 仰角下 99.68% 的
#   功率来自穿屋顶的折射径,整段结果作废。
#   判据:UE 若落在某个屋顶三角形的水平投影内,即为室内。
import os as _os
ROOF = _os.path.join(_os.path.dirname(WALL),
                     "map_10_osm_buildings-roof.ply")


def _roof_tris():
    """读屋顶 PLY,返回全部三角形的 xy 投影 [N, 3, 2]

    面块的格式:每个面先是 1 字节的顶点数 c,再跟 c 个 int32 顶点索引。
    多边形只取前三个顶点(Blosm 导出的面已是三角形)。
    """
    raw = open(ROOF, "rb").read()
    k = raw.find(b"end_header\n")
    h = raw[:k].decode("ascii", "ignore").splitlines()
    nv = int([l for l in h if l.startswith("element vertex")][0].split()[-1])
    nf = [l for l in h if l.startswith("element face")]
    nf = int(nf[0].split()[-1]) if nf else 0
    npr = len([l for l in h if l.startswith("property float")])
    off = k + 11
    RV = np.frombuffer(raw[off:off + nv * npr * 4],
                       dtype="<f4").reshape(nv, npr)[:, :3].astype(float)
    buf = raw[off + nv * npr * 4:]
    F, q = [], 0
    for _ in range(nf):
        c = buf[q]; q += 1
        F.append(np.frombuffer(buf[q:q + 4 * c], dtype="<i4")); q += 4 * c
    return RV[np.array([f[:3] for f in F if len(f) >= 3])][:, :, :2]


TRI = _roof_tris()
TRI_TREE = cKDTree(TRI.mean(1))
print("屋顶三角形 %d 个(用于室内判定)" % len(TRI))


def indoors(p):
    """点 p(xy)是否落在任一屋顶三角形的水平投影内

    只检查质心在 60 m 内的三角形;用重心坐标 (u, v) 判断:
    u >= 0、v >= 0、u + v <= 1 即在三角形内(容差 1e-9)。
    """
    idx = TRI_TREE.query_ball_point(p, r=60.0)
    if not idx:
        return False
    t = TRI[idx]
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


def street_dir(p):
    """UE 周围 40 m 内墙脚点的主方向 [度, 0-180],点太少(< 30)返回 None

    协方差矩阵最大特征值对应的特征向量 = 墙脚点分布最长的方向 = 街道走向。
    """
    idx = tree.query_ball_point(p, r=40.0)
    if len(idx) < 30:
        return None
    q = foot[idx] - foot[idx].mean(0)
    _, v = np.linalg.eigh(q.T @ q)
    return float(np.degrees(np.arctan2(v[1, -1], v[0, -1])) % 180.0)


# 10 m 网格上筛候选:离最近墙脚 6-12 m,且 100 m 内墙脚点 > 1000(建筑密集)
g = np.arange(-HALF, HALF + 1, 10.0)
X, Y = np.meshgrid(g, g)
P = np.column_stack([X.ravel(), Y.ravel()])
dmin, _ = tree.query(P, k=1)
dens = np.array([len(i) for i in tree.query_ball_point(P, r=100.0)])
ok = (dmin > 6.0) & (dmin < 12.0) & (dens > 1000)
cand, cd, cm = P[ok], dens[ok], dmin[ok]
keep = np.array([not indoors(p) for p in cand])
print("  其中室内 %d 个,已剔除" % (~keep).sum())
cand, cd, cm = cand[keep], cd[keep], cm[keep]
print("候选点 %d 个(距最近楼 6-12 m,100 m 内墙脚点 > 1000)" % len(cand))

chosen = list(DONE)
dirs = [street_dir(np.array(p)) for p in DONE]

# 贪心:每次挑"离已选点最远 + 走向最新"的候选
while len(chosen) < N_TOTAL:
    best, bscore = None, -1e9
    for i in range(len(cand)):
        p = cand[i]
        sep = min(np.hypot(p[0] - c[0], p[1] - c[1]) for c in chosen)
        if sep < MIN_SEP:
            continue
        sd = street_dir(p)
        if sd is None:
            continue
        dgap = min(min(abs(sd - x), 180 - abs(sd - x))
                   for x in dirs if x is not None)
        # 归一化后加权:间隔(/800)、走向差(/90)、密度(/3000)
        score = sep / 800.0 + 1.5 * dgap / 90.0 + 0.3 * cd[i] / 3000.0
        if score > bscore:
            best, bscore = i, score
    if best is None:
        print("再也找不到满足间隔 %.0f m 的点,提前停在 %d 个"
              % (MIN_SEP, len(chosen)))
        break
    p = cand[best]
    chosen.append((float(p[0]), float(p[1])))
    dirs.append(street_dir(p))

print("\n%3s %9s %9s %10s %9s %11s %11s"
      % ("#", "x", "y", "最近楼m", "街道走向", "街-星夹角", "100m墙脚点"))
with open(OUT, "w", encoding="utf-8") as f:
    f.write("# 轴 B 的 UE 位置(场景 ENU, m)。由 pick_ue_positions.py 生成\n")
    f.write("# x  y  street_dir_deg\n")
    for i, ((x, y), sd) in enumerate(zip(chosen, dirs)):
        j = int(np.argmin(np.hypot(cand[:, 0] - x, cand[:, 1] - y)))
        # 街道走向与卫星方位的夹角,折到 0-90°(0 = 沿街,90 = 穿街)
        rel = abs(((sd - SAT_AZ + 90) % 180) - 90)
        tag = " (已跑)" if (x, y) in DONE else ""
        print("%3d %9.0f %9.0f %10.2f %9.0f %11.0f %11d%s"
              % (i + 1, x, y, cm[j], sd, rel, cd[j], tag))
        f.write("%.1f %.1f %.1f\n" % (x, y, sd))
print("\n已写入", OUT)

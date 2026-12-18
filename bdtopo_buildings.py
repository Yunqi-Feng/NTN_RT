# -*- coding: utf-8 -*-
"""用 IGN BD TOPO 重建 Paris1 的建筑,生成新的 Sionna 场景 Paris1_bdtopo

为什么不在原场景上改高度:Blosm 导出的建筑没有逐栋对象(所有墙合在
map_10_osm_buildings-wall.ply 一个文件里,屋顶按颜色分组),改不了单栋楼的高。
所以直接从 BD TOPO 轮廓拉伸出新建筑;道路、水体、植被、地面等非建筑图层
原样沿用 xml/Paris1 的网格和材质。

几何:
  - 每栋楼 = 轮廓(含天井内环)从 z = 0 拉伸到高度 h 的平顶块。地面保持平面
    (地形对几何 LOS 的影响 <= 0.3 个百分点,见 scene_audit/bdtopo_compare.py)。
  - 屋顶:轮廓做三角剖分(耳切法 + 内环桥接;失败时退回"加密 Delaunay +
    质心在内"),逐栋核对剖分面积与多边形面积。
  - 墙:沿每条轮廓边每 <= 1 m 取一段,在边外侧 0.25 m 处取样点,看它落在哪些
    其他建筑内,取其最高者为邻楼高 hn;只生成 hn 到 h 的那一段墙(hn >= h 不生成)。
    这样相邻楼的公共界墙不会出现两层重合的面(PITFALLS 2.7 的共面问题),
    整排街坊的外墙只有一层。
  - 高度优先级:BD TOPO hauteur(檐口高)> nombre_d_etages 换算 > 原场景
    (OSM/Blosm)在该轮廓内的屋顶高 > 默认 9 m。每栋楼的来源记录在输出里。
  - 坐标:与 bdtopo_compare.py 相同的局部平面投影(原点 = OSM 导入范围中心)。
    运行时先用原场景屋顶做一次平移配准检查,偏差大于 0.5 m 才会报警,不自动平移。

★ hauteur 是檐口高,不含 mansard 屋顶;BD TOPO 的屋顶最高海拔字段全空。
  所以这个场景仍是平顶,只是楼高来源从"39% Blosm 默认值"变成"约 91% BD TOPO"。

【项目索引】
  所属    1. 场景构建与核查(BD TOPO 重建版本)
  论文    目前未用;用于检查楼高 / 轮廓对 LSP、相关距离、LOS 概率的影响
  输入    bdtopo/bdtopo_batiment_paris1.geojson(scene_audit/fetch_bdtopo.py)
          xml/Paris1/Paris1_sionna.xml 及 meshes/(非建筑图层、原屋顶高度)
          results/elev_sweep/dcorr_el10.npz、results/axis_c/c_az066_el10.npz、
          ue_positions.txt(只用 UE 坐标做室内外复核)
  输出    xml/Paris1_bdtopo/Paris1_bdtopo_sionna.xml
          xml/Paris1_bdtopo/meshes/bdtopo_walls.ply、bdtopo_roofs.ply + 复制的非建筑图层
          results/bdtopo_scene/buildings.npz   逐栋:高度、来源、面积、质心
          results/bdtopo_scene/ue_recheck.npz  各批 UE 在新轮廓下的室内 / 离墙距离
  依赖    numpy、scipy、matplotlib(不需要 sionna)
  运行    D:/Anaconda/envs/sionna/python.exe bdtopo_buildings.py   约 1-3 分钟
  状态    2026-11-25 新建
"""
import json
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from matplotlib.path import Path
from scipy.spatial import Delaunay, cKDTree

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"E:\SionnaProjects"
BD = os.path.join(ROOT, "bdtopo", "bdtopo_batiment_paris1.geojson")
SRC_DIR = os.path.join(ROOT, "xml", "Paris1")
SRC_XML = os.path.join(SRC_DIR, "Paris1_sionna.xml")
OUT_DIR = os.path.join(ROOT, "xml", "Paris1_bdtopo")
OUT_XML = os.path.join(OUT_DIR, "Paris1_bdtopo_sionna.xml")
RES_DIR = os.path.join(ROOT, "results", "bdtopo_scene")

# 与 scene_audit/bdtopo_compare.py 相同的投影(场景原点 = OSM 导入范围中心)
LAT0 = 0.5 * (48.85466003417969 + 48.87255859375)
LON0 = 0.5 * (2.309959888458252 + 2.3377699851989746)
MD = 6378137.0 * np.pi / 180.0
CL = np.cos(np.radians(LAT0))

WALL_PIECE = 1.0       # 墙沿边的取样段长 [m]
PROBE = 0.25           # 邻楼探测点离边的距离 [m]
MIN_WALL = 0.05        # 低于此高差不生成墙 [m]
DEFAULT_H = 9.0        # 实在没有高度时的默认值 [m]
FLOOR_H = 3.0          # 层高 [m],用于 nombre_d_etages 换算的斜率


def proj(lon, lat):
    """经纬度 -> 场景局部平面坐标 [m](x 东,y 北)"""
    return np.c_[(np.asarray(lon) - LON0) * MD * CL,
                 (np.asarray(lat) - LAT0) * MD]


def fnum(v):
    """BD TOPO 属性转 float;None 或非数值返回 NaN"""
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# ================================================================ PLY 读写
def read_ply(path):
    """读二进制小端 PLY(与 run_elev_sweep.read_ply 相同格式),返回 (顶点 [N, 3], 面列表)"""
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


def write_ply(path, V, T):
    """写二进制小端 PLY:顶点只有 x y z,面为三角形(1 字节顶点数 + 3 个 int32)"""
    V = np.asarray(V, "<f4")
    T = np.asarray(T, "<i4")
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(V)}\nproperty float x\nproperty float y\n"
            "property float z\n"
            f"element face {len(T)}\nproperty list uchar int vertex_indices\n"
            "end_header\n").encode("ascii")
    face = np.zeros(len(T), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    face["n"] = 3
    face["i"] = T
    with open(path, "wb") as f:
        f.write(head)
        f.write(V.tobytes())
        f.write(face.tobytes())


# ================================================================ 多边形工具
def signed_area(P):
    """多边形有向面积(逆时针为正)"""
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def clean_ring(P, tol=0.01):
    """去掉闭合重复点、相距 < tol 的相邻重复点和共线点;退化环返回 None"""
    P = np.asarray(P, float)
    if len(P) > 1 and np.allclose(P[0], P[-1]):
        P = P[:-1]
    changed = True
    while changed and len(P) >= 3:
        changed = False
        d = np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1)
        keep = d >= tol
        if not keep.all():
            P = P[keep]; changed = True; continue
        a, b, c = np.roll(P, 1, axis=0), P, np.roll(P, -1, axis=0)
        cr = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                    - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        lab = np.linalg.norm(c - a, axis=1)
        col = cr <= tol * np.maximum(lab, 1e-9)       # 到弦的距离 < tol
        if col.any():
            i = int(np.argmax(col)); P = np.delete(P, i, axis=0); changed = True
    if len(P) < 3 or abs(signed_area(P)) < 0.05:
        return None
    return P


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _cross_proper(p, q, r, s, eps=1e-9):
    """线段 pq 与 rs 是否真相交(端点接触、共线不算)"""
    d1, d2 = _orient(p, q, r), _orient(p, q, s)
    d3, d4 = _orient(r, s, p), _orient(r, s, q)
    return (d1 * d2 < -eps) and (d3 * d4 < -eps)


def bridge_holes(outer, holes):
    """把内环(顺时针)用零宽桥接进外环(逆时针),返回一条弱简单的环"""
    poly = [tuple(p) for p in outer]
    holes = sorted(holes, key=lambda H: -H[:, 0].max())
    rest = [[tuple(p) for p in H] for H in holes]
    for hi, H in enumerate(rest):
        m = int(np.argmax([p[0] for p in H]))
        M = H[m]
        edges = []
        for ring in [poly] + rest[hi:]:
            n = len(ring)
            edges += [(ring[i], ring[(i + 1) % n]) for i in range(n)]
        order = sorted(range(len(poly)),
                       key=lambda j: (poly[j][0] - M[0]) ** 2 + (poly[j][1] - M[1]) ** 2)
        pick = None
        for j in order:
            P = poly[j]
            ok = True
            for a, b in edges:
                if a in (P, M) or b in (P, M):
                    continue
                if _cross_proper(M, P, a, b):
                    ok = False
                    break
            if ok:
                pick = j
                break
        if pick is None:
            return None
        loop = H[m:] + H[:m + 1]
        poly = poly[:pick + 1] + loop + poly[pick:]
    return np.array(poly, float)


def earclip(P):
    """耳切法三角剖分(逆时针弱简单多边形),返回 [n, 3] 顶点序号;失败返回 None"""
    n = len(P)
    if n < 3:
        return None
    idx = list(range(n))
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 10 * n * n:
        guard += 1
        m = len(idx)
        cut = False
        I = np.array(idx)
        Q = P[I]
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            if _orient(a, b, c) <= 1e-10:          # 凹角或退化
                continue
            # 其他顶点(与 a/b/c 重合的桥接重复点除外)是否落在三角形内
            oth = np.ones(m, bool)
            oth[[(k - 1) % m, k, (k + 1) % m]] = False
            R = Q[oth]
            same = (np.all(np.abs(R - a) < 1e-9, axis=1)
                    | np.all(np.abs(R - b) < 1e-9, axis=1)
                    | np.all(np.abs(R - c) < 1e-9, axis=1))
            R = R[~same]
            if len(R):
                w1 = (b[0] - a[0]) * (R[:, 1] - a[1]) - (b[1] - a[1]) * (R[:, 0] - a[0])
                w2 = (c[0] - b[0]) * (R[:, 1] - b[1]) - (c[1] - b[1]) * (R[:, 0] - b[0])
                w3 = (a[0] - c[0]) * (R[:, 1] - c[1]) - (a[1] - c[1]) * (R[:, 0] - c[0])
                if np.any((w1 >= -1e-10) & (w2 >= -1e-10) & (w3 >= -1e-10)):
                    continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            cut = True
            break
        if not cut:
            # 只剩零面积的"耳朵"(桥接处的共线点):删掉面积最小的一个顶点
            ar = [abs(_orient(P[idx[k - 1]], P[idx[k]], P[idx[(k + 1) % m]]))
                  for k in range(m)]
            k = int(np.argmin(ar))
            if ar[k] > 1e-6:
                return None
            idx.pop(k)
    if len(idx) == 3 and _orient(P[idx[0]], P[idx[1]], P[idx[2]]) > 1e-10:
        tris.append(tuple(idx))
    return np.array(tris, int) if tris else None


class ring_path:
    """带洞多边形的点包含测试:在外环内且不在任何内环内

    ★ 不能用 matplotlib 的复合 Path(外环 + 内环一起):实测它把天井里的点
      也判为在内(2026-11-25 发现,342 个"楼内"UE 里有 88 个其实在天井里)。
    """

    def __init__(self, rings):
        self.outer = Path(rings[0])
        self.holes = [Path(h) for h in rings[1:]]

    def contains_points(self, X):
        X = np.atleast_2d(X)
        m = self.outer.contains_points(X)
        for h in self.holes:
            if m.any():
                m[m] &= ~h.contains_points(X[m])
        return m

    def contains_point(self, x):
        return bool(self.contains_points(np.asarray(x, float)[None])[0])


def fallback_tri(outer, holes, path):
    """耳切失败时的退路:边界加密到 0.5 m 后 Delaunay,保留质心在多边形内的三角形"""
    pts = []
    for R in [outer] + holes:
        for p, q in zip(R, np.roll(R, -1, axis=0)):
            k = max(1, int(math.ceil(np.linalg.norm(q - p) / 0.5)))
            pts += [p + (q - p) * t for t in np.arange(k) / k]
    pts = np.array(pts)
    tri = Delaunay(pts).simplices
    cen = pts[tri].mean(1)
    keep = path.contains_points(cen)
    T = tri[keep]
    # 统一成逆时针
    a, b, c = pts[T[:, 0]], pts[T[:, 1]], pts[T[:, 2]]
    cw = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
          - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) < 0
    T[cw] = T[cw][:, [0, 2, 1]]
    return pts, T


def tri_area(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


# ================================================================ 主流程
def main():
    t0 = time.time()
    os.makedirs(os.path.join(OUT_DIR, "meshes"), exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)

    # ---------------------------------------------------- 1. 读 BD TOPO,清理轮廓
    FS = json.load(open(BD, encoding="utf-8"))["features"]
    parts = []          # 每个多边形部件: dict(b=建筑序号, outer, holes)
    B = []              # 每栋楼的属性
    n_bad_ring = 0
    for bi, f in enumerate(FS):
        g, p = f["geometry"], f["properties"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        B.append(dict(id=p.get("cleabs"), h_bd=fnum(p.get("hauteur")),
                      et=fnum(p.get("nombre_d_etages")),
                      legere=bool(p.get("construction_legere")),
                      mur=p.get("materiaux_des_murs"),
                      toit=p.get("materiaux_de_la_toiture")))
        for poly in polys:
            rings = [clean_ring(proj([q[0] for q in r], [q[1] for q in r]))
                     for r in poly]
            if rings[0] is None:
                n_bad_ring += 1
                continue
            outer = rings[0] if signed_area(rings[0]) > 0 else rings[0][::-1]
            holes = []
            for H in rings[1:]:
                if H is None:
                    n_bad_ring += 1
                    continue
                holes.append(H if signed_area(H) < 0 else H[::-1])
            parts.append(dict(b=bi, outer=outer, holes=holes))
    print("BD TOPO: %d 栋,%d 个多边形部件,丢弃退化环 %d 个"
          % (len(B), len(parts), n_bad_ring))

    # ---------------------------------------------------- 2. 与原场景的配准检查
    # 原场景近水平屋顶三角的质心与面积;看落在 BD TOPO 轮廓内的面积占比随平移的变化
    import glob
    C, A = [], []
    for fn in sorted(glob.glob(os.path.join(SRC_DIR, "meshes", "*buildings*.ply"))):
        V, F = read_ply(fn)
        idx = np.array([q[:3] for q in F if len(q) >= 3])
        if not len(idx):
            continue
        T = V[idx]
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nn = np.linalg.norm(nrm, axis=1)
        up = np.abs(nrm[:, 2]) / np.maximum(nn, 1e-12) > 0.95
        C.append(T[up].mean(1)); A.append(0.5 * nn[up])
    C, A = np.vstack(C), np.concatenate(A)
    paths = [ring_path([q["outer"]] + q["holes"]) for q in parts]
    bbox = np.array([[q["outer"][:, 0].min(), q["outer"][:, 1].min(),
                      q["outer"][:, 0].max(), q["outer"][:, 1].max()] for q in parts])
    cen_part = 0.5 * (bbox[:, :2] + bbox[:, 2:])
    rad_part = 0.5 * np.linalg.norm(bbox[:, 2:] - bbox[:, :2], axis=1)

    def inside_any(X):
        """点集 X 中每点所在的部件序号列表(按部件循环,用点集 KD 树筛候选)"""
        tree = cKDTree(X)
        hit = [[] for _ in range(len(X))]
        for k, (c, r) in enumerate(zip(cen_part, rad_part)):
            ii = tree.query_ball_point(c, r + 1e-6)
            if not ii:
                continue
            ii = np.asarray(ii)
            m = paths[k].contains_points(X[ii])
            for i in ii[m]:
                hit[i].append(k)
        return hit

    rng = np.random.default_rng(0)
    sub = rng.choice(len(C), size=min(60000, len(C)), replace=False, p=A / A.sum())
    best = None
    print("\n配准检查:原场景屋顶面积落在 BD TOPO 轮廓内的比例(按面积抽 %d 点)" % len(sub))
    for dx in (-1.0, -0.5, 0.0, 0.5, 1.0):
        row = []
        for dy in (-1.0, -0.5, 0.0, 0.5, 1.0):
            h = inside_any(C[sub, :2] + [dx, dy])
            fr = np.mean([len(x) > 0 for x in h])
            row.append(fr)
            if best is None or fr > best[0]:
                best = (fr, dx, dy)
        print("  dx=%+.1f  " % dx + "  ".join("%.4f" % v for v in row))
    print("  最佳平移 (%.1f, %.1f) m,比例 %.4f" % (best[1], best[2], best[0]))
    if abs(best[1]) > 0.5 or abs(best[2]) > 0.5:
        print("  ⚠️ 最佳平移超过 0.5 m,投影可能与 Blosm 不一致,需人工检查(本脚本不自动平移)")

    # ---------------------------------------------------- 3. 每栋楼的高度
    # 原场景高度:轮廓内屋顶三角的面积加权中位 z(与 bdtopo_compare.py 相同的做法)
    hit = inside_any(C[:, :2])
    zs_b = [[] for _ in B]
    ws_b = [[] for _ in B]
    for i, ks in enumerate(hit):
        for k in ks:
            zs_b[parts[k]["b"]].append(C[i, 2]); ws_b[parts[k]["b"]].append(A[i])
    for b, z, w in zip(B, zs_b, ws_b):
        if z:
            z, w = np.array(z), np.array(w)
            o = np.argsort(z)
            b["h_scene"] = float(z[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.5)])
        else:
            b["h_scene"] = np.nan

    # nombre_d_etages -> 高度:h ≈ FLOOR_H * n + c,c 取两者都有的楼上的中位残差
    both = np.array([(b["h_bd"], b["et"]) for b in B
                     if b["h_bd"] > 0 and b["et"] > 0])
    c_et = float(np.median(both[:, 0] - FLOOR_H * both[:, 1])) if len(both) else 0.0
    res = both[:, 0] - (FLOOR_H * both[:, 1] + c_et)
    print("\n层数换算: h = %.1f * n + %.2f m(%d 栋同时有两者,|残差| 中位 %.2f m)"
          % (FLOOR_H, c_et, len(both), np.median(np.abs(res))))

    SRC_NAMES = ["bdtopo_hauteur", "bdtopo_etages", "scene_osm", "default"]
    for b in B:
        if b["h_bd"] > 0:
            b["h"], b["src"] = b["h_bd"], 0
        elif b["et"] > 0:
            b["h"], b["src"] = FLOOR_H * b["et"] + c_et, 1
        elif b["h_scene"] > 0.5:
            b["h"], b["src"] = b["h_scene"], 2
        else:
            b["h"], b["src"] = DEFAULT_H, 3
    src = np.array([b["src"] for b in B])
    print("高度来源:" + ",".join("%s %d" % (n, (src == i).sum())
                               for i, n in enumerate(SRC_NAMES)))
    hh = np.array([b["h"] for b in B])
    print("高度:中位 %.1f m,p90 %.1f m,最高 %.1f m" % tuple(np.percentile(hh, [50, 90, 100])))

    # ---------------------------------------------------- 4. 屋顶三角剖分
    RV, RT = [], []
    nv = 0
    n_fb, area_bad = 0, []
    for k, q in enumerate(parts):
        h = B[q["b"]]["h"]
        a_ref = signed_area(q["outer"]) + sum(signed_area(H) for H in q["holes"])
        P = bridge_holes(q["outer"], q["holes"]) if q["holes"] else q["outer"]
        T = earclip(P) if P is not None else None
        if T is None or abs(tri_area(P, T).sum() - a_ref) > 0.005 * a_ref + 0.05:
            P, T = fallback_tri(q["outer"], q["holes"], paths[k])
            n_fb += 1
        err = abs(tri_area(P, T).sum() - a_ref) / a_ref
        if err > 0.005:
            area_bad.append((k, err))
        RV.append(np.c_[P, np.full(len(P), h)])
        RT.append(T + nv)
        nv += len(P)
    RV, RT = np.vstack(RV), np.vstack(RT)
    print("\n屋顶:%d 个三角形;耳切失败改用加密 Delaunay %d 个部件;"
          "剖分面积偏差 > 0.5%% 的部件 %d 个" % (len(RT), n_fb, len(area_bad)))
    for k, e in area_bad[:10]:
        print("   部件 %d(建筑 %s):面积偏差 %.1f%%" % (k, B[parts[k]["b"]]["id"], 100 * e))

    # ---------------------------------------------------- 5. 墙:只生成高于邻楼的部分
    seg = []            # (部件序号, p0, p1, 外法向)
    for k, q in enumerate(parts):
        for R in [q["outer"]] + q["holes"]:
            for p, r in zip(R, np.roll(R, -1, axis=0)):
                L = float(np.linalg.norm(r - p))
                n = int(math.ceil(L / WALL_PIECE))
                d = (r - p) / L
                nrm = np.array([d[1], -d[0]])          # 外环逆时针 / 内环顺时针时,右侧 = 楼外
                for i in range(n):
                    seg.append((k, p + (r - p) * i / n, p + (r - p) * (i + 1) / n, nrm))
    own = np.array([s[0] for s in seg])
    p0 = np.array([s[1] for s in seg]); p1 = np.array([s[2] for s in seg])
    nr = np.array([s[3] for s in seg])
    probe = 0.5 * (p0 + p1) + PROBE * nr
    hn = np.zeros(len(seg))
    hit = inside_any(probe)
    for i, ks in enumerate(hit):
        for k in ks:
            if k != own[i]:
                hn[i] = max(hn[i], B[parts[k]["b"]]["h"])
    hb = np.array([B[parts[k]["b"]]["h"] for k in own])

    WV, WT = [], []
    nv = 0
    n_full = n_step = n_hidden = 0
    i = 0
    while i < len(seg):
        # 同一条边上连续、邻楼高相同的小段合并成一块墙
        j = i
        while (j + 1 < len(seg) and own[j + 1] == own[i]
               and np.allclose(p0[j + 1], p1[j]) and np.allclose(nr[j + 1], nr[i])
               and abs(hn[j + 1] - hn[i]) < 0.01):
            j += 1
        h, z0 = hb[i], hn[i]
        if h - z0 > MIN_WALL:
            a, b = p0[i], p1[j]
            WV += [[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], h], [a[0], a[1], h]]
            WT += [[nv, nv + 1, nv + 2], [nv, nv + 2, nv + 3]]
            nv += 4
            if z0 > 0:
                n_step += j - i + 1
            else:
                n_full += j - i + 1
        else:
            n_hidden += j - i + 1
        i = j + 1
    WV, WT = np.array(WV), np.array(WT)
    L_all = np.linalg.norm(p1 - p0, axis=1)
    print("墙:%d 个三角形。按长度:临街整面墙 %.1f km,高出邻楼的台阶墙 %.1f km,"
          "被邻楼遮住不生成 %.1f km"
          % (len(WT), L_all[hn == 0].sum() / 1e3,
             L_all[(hn > 0) & (hb - hn > MIN_WALL)].sum() / 1e3,
             L_all[hb - hn <= MIN_WALL].sum() / 1e3))

    # ---------------------------------------------------- 6. 写网格与 XML
    write_ply(os.path.join(OUT_DIR, "meshes", "bdtopo_walls.ply"), WV, WT)
    write_ply(os.path.join(OUT_DIR, "meshes", "bdtopo_roofs.ply"), RV, RT)

    tree = ET.parse(SRC_XML)
    root = tree.getroot()
    n_drop = 0
    for s in list(root.findall("shape")):
        fn = s.find("string[@name='filename']").get("value")
        if "buildings" in os.path.basename(fn):
            root.remove(s); n_drop += 1
        else:
            shutil.copy2(os.path.join(SRC_DIR, fn), os.path.join(OUT_DIR, fn))
    for name, mat in (("bdtopo_walls", "facade"), ("bdtopo_roofs", "roof")):
        s = ET.SubElement(root, "shape", {"type": "ply", "id": name, "name": name})
        ET.SubElement(s, "string", {"name": "filename", "value": f"meshes/{name}.ply"})
        ET.SubElement(s, "boolean", {"name": "face_normals", "value": "true"})
        ET.SubElement(s, "ref", {"id": mat, "name": "bsdf"})
    ET.indent(tree, "\t")
    tree.write(OUT_XML, encoding="utf-8")
    print("\n场景:%s(去掉原建筑 shape %d 个,加入 bdtopo_walls / bdtopo_roofs)"
          % (OUT_XML, n_drop))
    print("三角形:原建筑 vs 新建筑 —— 新:墙 %d + 屋顶 %d" % (len(WT), len(RT)))

    np.savez(os.path.join(RES_DIR, "buildings.npz"),
             cleabs=np.array([b["id"] for b in B]),
             h=hh, src=src, src_names=np.array(SRC_NAMES),
             h_bdtopo=np.array([b["h_bd"] for b in B]),
             h_scene=np.array([b["h_scene"] for b in B]),
             etages=np.array([b["et"] for b in B]),
             legere=np.array([b["legere"] for b in B]),
             mat_mur=np.array([str(b["mur"]) for b in B]),
             mat_toit=np.array([str(b["toit"]) for b in B]),
             c_etages=c_et, align_best=np.array(best))

    # ---------------------------------------------------- 7. UE 室内 / 离墙复核
    # 新轮廓下:是否落在楼内;到最近临街墙(墙脚在地面)的水平距离
    foot = []
    for a, b, z0 in zip(p0, p1, hn):
        if z0 == 0:
            L = np.linalg.norm(b - a)
            k = max(1, int(math.ceil(L / 0.25)))
            foot += list(a + (b - a) * (np.arange(k + 1) / k)[:, None])
    FT = cKDTree(np.array(foot))
    sets = {}
    d = np.load(os.path.join(ROOT, "results", "elev_sweep", "dcorr_el10.npz"))
    sets["elev_sweep"] = (np.c_[d["px"], d["py"]], 2.0)
    d = np.load(os.path.join(ROOT, "results", "axis_c", "c_az066_el10.npz"))
    sets["axis_c"] = (np.c_[d["px"], d["py"]], 2.0)
    ue = np.loadtxt(os.path.join(ROOT, "ue_positions.txt"), comments="#",
                    encoding="utf-8")[:, :2]
    sets["axis_b"] = (ue, 6.0)
    out = {}
    print("\nUE 复核(新轮廓):")
    for name, (X, dmin) in sets.items():
        indoor = np.array([len(x) > 0 for x in inside_any(X)])
        dw = FT.query(X)[0]
        near = (~indoor) & (dw < dmin)
        print("  %-10s %5d 点:落在楼内 %d(%.1f%%),离墙 < %.0f m %d(%.1f%%)"
              % (name, len(X), indoor.sum(), 100 * indoor.mean(), dmin,
                 near.sum(), 100 * near.mean()))
        if name == "axis_b":
            for (x, y), ins, w in zip(X, indoor, dw):
                print("      (%7.1f, %7.1f)  %s  离墙 %.1f m" % (x, y, "楼内" if ins else "室外", w))
        out[name + "_xy"] = X
        out[name + "_indoor"] = indoor
        out[name + "_dwall"] = dw
    np.savez(os.path.join(RES_DIR, "ue_recheck.npz"), **out)
    print("\n完成,用时 %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

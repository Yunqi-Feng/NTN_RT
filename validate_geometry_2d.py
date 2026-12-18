# -*- coding: utf-8 -*-
"""先验证几何,再跑 RT:二维区域 + 距离分箱能把偏差压到多少?

教训:轴 A 的 60 m 轨迹跑完才发现估计器偏差 0.25×(真值 10 m 回 2.51 m)。
这次**先**在候选几何的真实坐标上跑合成场,选到偏差可接受的配置再开 RT。

估计器换成**二维距离分箱**(北京那套,也是 3GPP 文档步骤 5 描述的做法),
去趋势用全区域一阶平面拟合,而不是逐轨迹 —— 后者是偏差的主因。


【项目索引】
  所属    6. 相关距离(估计器验证,二维布点)
  论文    不出图;二维距离分箱估计器的依据
  输入    xml/Paris1/meshes/ 下的屋顶与墙面 PLY(只用来在真实街道几何上布点)
  输出    只打印
  依赖    无项目内依赖(合成指数相关高斯场)
  运行    python validate_geometry_2d.py
  状态    已完成;后续优化见 validate_subsample.py、validate_span.py
"""
import os
import sys
import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")
MESH = r"E:\SionnaProjects\xml\Paris1\meshes"
TRUE = [1.5, 3.0, 7.0, 10.0, 20.0]
N_REAL = 25
RNG = np.random.default_rng(17)
CANDS = [(100.0, 1.5), (100.0, 2.0), (150.0, 2.0)]   # 半边长, Δd
# 100x100@1.0 与 200x200@1.0 已测:0.75x / 1.03x @真值10m
# 本轮找"保住跨度、减少点数"的省算力变体


def read_ply(path):
    """读二进制小端 PLY,返回 (顶点 [N, 3] float, 面列表);面块为 1 字节顶点数 + int32 索引"""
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
TRI = RV[np.array([f[:3] for f in RF if len(f) >= 3])][:, :, :2]
TT = cKDTree(TRI.mean(1))
WV, _ = read_ply(os.path.join(MESH, "map_10_osm_buildings-wall.ply"))
WT = cKDTree(WV[WV[:, 2] < 1.0][:, :2])


def indoors(p):
    """点 p(xy)是否落在任一屋顶三角形的水平投影内(重心坐标法;只查 60 m 内的三角形)"""
    idx = TT.query_ball_point(p, r=60.0)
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


def make_grid(cx, cy, half, step):
    """以 (cx, cy) 为中心、半宽 half 的 step 间距网格上的室外点"""
    g = np.arange(-half, half + 1e-9, step)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel() + cx, Y.ravel() + cy])
    keep = (WT.query(P)[0] >= 2.0)
    P = P[keep]
    keep2 = np.array([not indoors(p) for p in P])
    return P[keep2]


def dcorr_2d(P, D, v, step, max_lag, min_pairs=300):
    """D 传 None 时分块计算距离,避免物化 N^2 矩阵(1.8 万点要 6.3 GB)"""
    A = np.c_[np.ones(len(v)), P[:, 0], P[:, 1]]
    v = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    var = v.var()
    bins = np.arange(0, max_lag + step, step)
    num = np.zeros(len(bins) - 1); cnt = np.zeros(len(bins) - 1)
    B = 1500
    for i in range(0, len(v), B):
        d = (D[i:i + B] if D is not None else
             np.linalg.norm(P[i:i + B, None, :] - P[None, :, :], axis=2))
        p = v[i:i + B, None] * v[None, :]
        idx = np.digitize(d.ravel(), bins) - 1
        ok = (idx >= 0) & (idx < len(num))
        np.add.at(num, idx[ok], p.ravel()[ok]); np.add.at(cnt, idx[ok], 1)
    acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < min_pairs] = np.nan
    ctr = .5 * (bins[:-1] + bins[1:])
    th = 1 / np.e
    pc, pa = 0.0, 1.0
    for c, a in zip(ctr, acf):
        if np.isfinite(a) and a < th <= pa:
            # 线性插值,减轻 bin 量化(直接返回 bin 中心会把短 dc 抬高)
            return float(pc + (pa - th) / (pa - a) * (c - pc))
        if np.isfinite(a):
            pc, pa = c, a
    return np.nan


print("候选几何(中心取轴 B 的 1 号 UE 附近 (-380,-600))")
print("%-18s %9s %9s %10s  %s"
      % ("配置", "候选点", "室外点", "保留率", "合成场回收 真值->估计"))
for half, step in CANDS:
    P = make_grid(-380.0, -600.0, half, step)
    n0 = int((2 * half / step + 1) ** 2)
    if len(P) < 200:
        print("%-18s %9d %9d  点太少" % ("%.0fx%.0f m, %.1f m"
                                          % (2 * half, 2 * half, step),
                                          n0, len(P)))
        continue
    D = None if len(P) > 9000 else np.linalg.norm(
        P[:, None, :] - P[None, :, :], axis=2)
    line = ""
    for dc in TRUE:
        DD = D if D is not None else np.linalg.norm(
            P[:, None, :] - P[None, :, :], axis=2)
        C = np.exp(-DD / dc) + 1e-8 * np.eye(len(P))
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            line += "  %.0f->chol失败" % dc
            continue
        est = [dcorr_2d(P, DD, L @ RNG.standard_normal(len(P)), step,
                        min(half * 1.4, 6 * dc)) for _ in range(N_REAL)]
        line += "  %.0f->%.1f(%.2fx)" % (dc, np.nanmean(est),
                                         np.nanmean(est) / dc)
    print("%-18s %9d %9d %9.0f%% %s"
          % ("%.0fx%.0f m, %.1f m" % (2 * half, 2 * half, step),
             n0, len(P), 100 * len(P) / n0, line))

print("""
选型判据:在真值 7-10 m 处回收比 >= 0.8 才算够用。
点数 = 室外点 x 仰角数,即 RT 求解次数。
""")

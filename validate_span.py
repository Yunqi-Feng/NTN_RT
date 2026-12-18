# -*- coding: utf-8 -*-
"""把抽稀省下的算力买跨度:多大的区域才能可靠覆盖 20-30 m?

动机:25° 实测 CL 的 d_corr 已达 8.5 m,低仰角(10-20°)遮挡更重,
d_corr 很可能更长。200 m 跨度在真值 20 m 处只回收 0.73x,30 m 更差。
随机抽稀不损失精度(validate_subsample.py),所以应当**加跨度、保点数**。


【项目索引】
  所属    6. 相关距离(估计器验证:区域跨度)
  论文    估计器回收曲线(真值 7/10/20/30/40/50/70 m -> 回收 1.05/0.93/0.92/0.85/0.75/
          0.71/0.59,数值抄录于 report_dcorr_final.py 文件头);"400 x 400 m 区域" 的依据
  输入    xml/Paris1/meshes/ 下的屋顶与墙面 PLY(布点)
  输出    只打印
  依赖    无项目内依赖
  运行    python validate_span.py
  状态    已完成
"""
import os
import sys
import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")
MESH = r"E:\SionnaProjects\xml\Paris1\meshes"
TRUE = [20.0, 30.0, 40.0, 50.0, 70.0]
N_REAL = 20
RNG = np.random.default_rng(31)
# (中心, 半边长, 母网格步长, 目标点数)
# 正式扫描用的就是 (半边长 200, 1500 点/区域)。这里补测 30-70 m 这一段,
# 因为 10° 实测 CL 的 1/e 穿越已达 28-39 m,原先只在真值 7-30 m 上验证过,
# 不能把 0.80x 的回收比外推到 40-50 m 上去反推真值。
CASES = [((-380.0, -600.0), 200.0, 2.0, 1500),
         ((600.0, 260.0), 200.0, 2.0, 1500),
         ((-380.0, -600.0), 300.0, 2.0, 1500),
         ((0.0, 0.0), 400.0, 2.0, 1500)]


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


def outdoor(cx, cy, half, step):
    """以 (cx, cy) 为中心、半宽 half、间距 step 的网格上的室外点"""
    g = np.arange(-half, half + 1e-9, step)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel() + cx, Y.ravel() + cy])
    P = P[(np.abs(P[:, 0]) <= 950) & (np.abs(P[:, 1]) <= 950)]
    P = P[WT.query(P)[0] >= 2.0]
    return P[[not indoors(p) for p in P]]


def dcorr_2d(P, D, v, step, max_lag, min_pairs=300):
    """二维距离分箱 ACF -> 1/e 相关距离:全集一阶平面去趋势,按 step 分箱到 max_lag,点对数 < min_pairs 的 bin 作废;D 为 None 时分块算距离"""
    A = np.c_[np.ones(len(v)), P[:, 0], P[:, 1]]
    v = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    var = v.var()
    bins = np.arange(0, max_lag + step, step)
    num = np.zeros(len(bins) - 1); cnt = np.zeros(len(bins) - 1)
    for i in range(0, len(v), 1500):
        d = D[i:i + 1500]
        p = v[i:i + 1500, None] * v[None, :]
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
            return float(pc + (pa - th) / (pa - a) * (c - pc))
        if np.isfinite(a):
            pc, pa = c, a
    return np.nan


print("%-22s %7s %7s %8s  %s"
      % ("方案", "点数", "母网格", "2-4m对", "合成场回收 真值->估计"))
for (cx, cy), half, step, want in CASES:
    B = outdoor(cx, cy, half, step)
    if len(B) < want:
        print("%-22s 母网格只有 %d 点,不足 %d" % ("", len(B), want)); continue
    P = B[RNG.permutation(len(B))[:want]]
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    n24 = int(((D > 2.0 - 1e-9) & (D < 4.0)).sum())
    line = ""
    for dc in TRUE:
        C = np.exp(-D / dc) + 1e-8 * np.eye(len(P))
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            line += "  %.0f->chol失败" % dc; continue
        est = [dcorr_2d(P, D, L @ RNG.standard_normal(len(P)), 2.0,
                        min(half * 1.4, 6 * dc)) for _ in range(N_REAL)]
        line += "  %.0f->%.1f(%.2fx)" % (dc, np.nanmean(est),
                                         np.nanmean(est) / dc)
    print("%-22s %7d %7d %8d %s"
          % ("%.0fx%.0f m" % (2 * half, 2 * half), len(P), len(B), n24, line))

# -*- coding: utf-8 -*-
"""省点数的布点方案:随机抽稀 与 多尺度(密核+疏外圈)

距离分箱 ACF **不要求规则网格** —— 这是可以省算力的地方。
随机抽稀 40% 点数只掉 40%,但短 lag 的点对数仍远超最低要求,
因为抽稀后仍有一部分近邻保留下来。

多尺度布点:密核提供短 lag,疏外圈提供长 lag。这是"同时要分辨率
和跨度"的标准做法,点数能再省。

全部在真实巴黎坐标上做合成场验证,与 validate_geometry_2d.py 同一个估计器。


【项目索引】
  所属    6. 相关距离(估计器验证:随机抽稀 vs 多尺度布点)
  论文    不出图;"每区 1500 个随机点" 的依据
  输入    xml/Paris1/meshes/ 下的屋顶与墙面 PLY(布点)
  输出    只打印
  依赖    无项目内依赖
  运行    python validate_subsample.py
  状态    已完成;结论:随机抽稀不损失精度
"""
import os
import sys
import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")
MESH = r"E:\SionnaProjects\xml\Paris1\meshes"
TRUE = [3.0, 7.0, 10.0, 20.0]
N_REAL = 20
RNG = np.random.default_rng(23)
CENTER = (-380.0, -600.0)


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


def outdoor_grid(half, step):
    """场景中心半宽 half、间距 step 的网格上的室外点"""
    g = np.arange(-half, half + 1e-9, step)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel() + CENTER[0], Y.ravel() + CENTER[1]])
    P = P[WT.query(P)[0] >= 2.0]
    return P[[not indoors(p) for p in P]]


# 一次性算好最密的母网格,子方案都从它里面取,保证"室外"判定一致
BASE = outdoor_grid(100.0, 2.0)
print("母网格 200x200 m @2 m:%d 个室外点" % len(BASE))
BT = cKDTree(BASE)


def pick_multiscale(core_half, core_step, out_step):
    """密核 + 疏外圈,都对齐到母网格"""
    c = outdoor_grid(core_half, core_step)
    o = outdoor_grid(100.0, out_step)
    P = np.vstack([c, o])
    # 去重
    _, u = np.unique(np.round(P, 3), axis=0, return_index=True)
    return P[np.sort(u)]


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


CASES = [("全网格 @2 m", BASE),
         ("随机抽 50%", BASE[RNG.permutation(len(BASE))[:len(BASE) // 2]]),
         ("随机抽 33%", BASE[RNG.permutation(len(BASE))[:len(BASE) // 3]]),
         ("随机抽 25%", BASE[RNG.permutation(len(BASE))[:len(BASE) // 4]]),
         ("密核60m@2+外@6", pick_multiscale(30.0, 2.0, 6.0)),
         ("密核40m@2+外@5", pick_multiscale(20.0, 2.0, 5.0))]

print("\n%-16s %7s %7s  %7s %s"
      % ("布点方案", "点数", "省算力", "2-4m点对", "合成场回收 真值->估计"))
for nm, P in CASES:
    if len(P) < 300:
        print("%-16s %7d  点太少" % (nm, len(P))); continue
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
                        min(140.0, 6 * dc)) for _ in range(N_REAL)]
        line += "  %.0f->%.1f(%.2fx)" % (dc, np.nanmean(est),
                                         np.nanmean(est) / dc)
    print("%-16s %7d %6.1fx %8d %s"
          % (nm, len(P), len(BASE) / len(P), n24, line))

print("""
判据:真值 7-20 m 回收比 >= 0.8,且 2-4 m 的点对数 >= 300
(角度类 LSP 的 d_corr 约 4.4 m,必须在 2-4 m 有统计量)。
""")

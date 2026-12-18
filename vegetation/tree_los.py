# -*- coding: utf-8 -*-
"""S3 第 2 步:几何估算 —— S2 的 LOS 点里,卫星射线有多少穿过树冠、穿过多长、相当于多少 dB

点与 LOS:固定验证点集 4,500 点(results/validation/points.npz),LOS 状态取 RT S2_s42 的
mech_los > 0(即对建筑 + LiDAR 屋顶是 LOS)。卫星方位 -154°,仰角 10/30/50/70°,UE 高 1.5 m。

两种树冠模型(给出范围,不是二选一):
  M1 椭球  vegetation/tree_crowns.py 的每棵树椭球(异速关系冠半径、LiDAR 树顶、假设冠底),
           射线-椭球解析求弦长,对所有树求和。敏感性:冠半径 x0.7 / x1.4,冠底 ±1.5 m。
  M2 栅格  LiDAR MNH 包络(5x5 闭运算)直接当树冠顶面:像素不在楼内、离清单树 <= 12 m、
           包络 >= 最近那棵树的冠底;树冠占据 [冠底, 包络]。成行树冠连成片的情况它能表示,M1 不能。
           射线按 0.25 m 水平步长采样。

衰减:穿过长度 L 换成 dB 用 Weissberger 修正指数衰减模型的短深度段(d <= 14 m):
      A = 0.45 f^0.284 d,f = 2 GHz 时 0.55 dB/m(有叶)。这是常用经验值,不是本场景实测;
      同时给 0.3 与 1.0 dB/m 两档。只考虑 LOS 直射分量的衰减,NLOS 路径穿树冠的影响要等 RT。

【项目索引】
  所属    10. 植被(S3 第 2 步)
  论文    不出图
  输入    results/trees/crowns.npz;results/validation/points.npz、S2_s42_el*.npz;lidar/mnh/*.tif;
          bdtopo/bdtopo_batiment_paris1.geojson
  输出    results/trees/tree_los.txt、tree_los.npz(每点每仰角的 L:M1、M2 与各敏感性情形)
  依赖    vegetation/tree_crowns.py(mosaic、building_mask);scene_audit/lidar_roof_los.py(scene_to_pix)
  运行    python vegetation/tree_los.py      约 5-10 分钟(CPU)
  状态    2026-11-26 新建
"""
import os, sys, io
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scene_audit"))
sys.path.insert(0, os.path.join(ROOT, "vegetation"))
sys.stdout.reconfigure(encoding="utf-8")
from tree_crowns import mosaic, building_mask           # noqa
from lidar_roof_los import scene_to_pix                 # noqa

VAL = os.path.join(ROOT, "results", "validation")
OUT = os.path.join(ROOT, "results", "trees")
AZ, UE_Z, DS = -154.0, 1.5, 0.25
ELS = [10, 30, 50, 70]
GAMMA = [0.3, 0.55, 1.0]                                 # dB/m;0.55 = Weissberger 2 GHz
NEAR_TREE = 12.0


def chord_ellipsoids(P, d, cx, cy, cz, r, a):
    """P [n,3] 起点,d 单位方向;椭球 (cx,cy,cz) 水平半轴 r、竖直半轴 a。返回每点穿过总长 [n]"""
    L = np.zeros(len(P))
    for k in range(0, len(P), 200):
        p = P[k:k + 200]
        ox = (p[:, :1] - cx) / r; oy = (p[:, 1:2] - cy) / r; oz = (p[:, 2:3] - cz) / a
        dx = d[0] / r; dy = d[1] / r; dz = d[2] / a
        A = dx * dx + dy * dy + dz * dz
        B = 2 * (ox * dx + oy * dy + oz * dz)
        Cq = ox * ox + oy * oy + oz * oz - 1
        disc = B * B - 4 * A * Cq
        ok = disc > 0
        sq = np.sqrt(np.where(ok, disc, 0))
        t1 = (-B - sq) / (2 * A); t2 = (-B + sq) / (2 * A)
        t1 = np.maximum(t1, 0)
        L[k:k + 200] = np.where(ok & (t2 > 0), t2 - t1, 0).sum(axis=1)
    return L


def main():
    os.makedirs(OUT, exist_ok=True)
    buf = io.StringIO()

    def say(s=""):
        print(s, flush=True); buf.write(s + "\n")

    T = np.load(os.path.join(OUT, "crowns.npz"))
    ok = T["ok"]
    tx, ty, H, zb, r = T["x"][ok], T["y"][ok], T["H"][ok], T["zb"][ok], T["r"][ok]
    f = np.load(os.path.join(VAL, "points.npz"))
    X = np.c_[f["px"], f["py"]]; reg = np.asarray(f["region"], int)
    n = len(X)
    a = np.radians(AZ)

    # ---- M2 栅格树冠
    M, e0, n0 = mosaic()
    NR, NC = M.shape
    bld = building_mask(M.shape, e0, n0)
    E = ndimage.grey_closing(M, size=5); del M
    # 像素 -> 场景坐标用局部线性化(2 km 范围内 LCC 的非线性 << 1 像素)
    # 像素中心 -> 场景坐标:用 scene_to_pix 的局部线性化(在场景中心附近求雅可比)
    c00, r00 = scene_to_pix(0.0, 0.0, e0, n0)
    cx_, rx_ = scene_to_pix(1.0, 0.0, e0, n0); cy_, ry_ = scene_to_pix(0.0, 1.0, e0, n0)
    J = np.array([[cx_ - c00, cy_ - c00], [rx_ - r00, ry_ - r00]])
    Ji = np.linalg.inv(J)
    kd = cKDTree(np.c_[tx, ty])
    # 只处理点集周围的子图(三个区各 ±200 m,再加 R_MAX)
    say("树冠:椭球 %d 棵;冠底中位 %.1f m;M2 只在离清单树 <= %.0f m 的非楼像素上"
        % (ok.sum(), np.median(zb), NEAR_TREE))

    def m2_canopy(sub):
        """sub = (r0, r1, c0, c1);返回该子图的 (top, base) 数组,非树冠处 top = 0"""
        r0, r1, c0, c1 = sub
        rr, cc = np.mgrid[r0:r1, c0:c1]
        dxy = np.einsum("ij,jkl->ikl", Ji, np.stack([cc - c00, rr - r00]).astype(float))
        dist, idx = kd.query(np.c_[dxy[0].ravel(), dxy[1].ravel()])
        dist = dist.reshape(rr.shape); idx = idx.reshape(rr.shape)
        base = zb[idx]
        top = E[r0:r1, c0:c1]
        can = (~bld[r0:r1, c0:c1]) & (dist <= NEAR_TREE) & (top >= base) & (top >= 2.5)
        return np.where(can, top, 0.0).astype(np.float32), base.astype(np.float32)

    zmax = max(H.max(), 40.0)
    res = {}
    for el in ELS:
        e = np.radians(el)
        d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        los = np.load(os.path.join(VAL, "S2_s42_el%02d.npz" % el))["mech_los"] > 0
        P = np.c_[X, np.full(n, UE_Z)]
        # M1 + 敏感性:只算 LOS 点,只用射线水平投影附近的树
        Rh = (zmax - UE_Z) / np.tan(e)
        out = {}
        cases = {"M1": (1.0, 0.0), "M1 r×0.7": (0.7, 0.0), "M1 r×1.4": (1.4, 0.0),
                 "M1 冠底−1.5": (1.0, -1.5), "M1 冠底+1.5": (1.0, 1.5)}
        idx = np.where(los)[0]
        for nm, (fr, dzb) in cases.items():
            z0 = np.minimum(np.maximum(zb + dzb, 2.0), H - 0.5)
            cz, az = (z0 + H) / 2, (H - z0) / 2
            rr = r * fr
            L = np.zeros(n)
            # 候选树:到射线水平线段的距离 < r + 1
            u = d[:2] / np.linalg.norm(d[:2])
            for k in range(0, len(idx), 300):
                ii = idx[k:k + 300]
                q = np.c_[tx, ty][None] - X[ii][:, None]            # [p, t, 2]
                along = q @ u
                perp = np.abs(q[..., 0] * u[1] - q[..., 1] * u[0])
                cand = np.where(((perp < rr + 1) & (along > -rr - 1) & (along < Rh + rr)).any(axis=0))[0]
                if len(cand):
                    L[ii] = chord_ellipsoids(P[ii], d, tx[cand], ty[cand], cz[cand], rr[cand], az[cand])
            out[nm] = L
        # M2 栅格
        L2 = np.zeros(n)
        s = np.arange(0.0, Rh + DS, DS)
        z = UE_Z + s * np.tan(e)
        step3 = DS / np.cos(e)
        for k in range(0, len(idx), 200):
            ii = idx[k:k + 200]
            sx = X[ii, :1] + s * d[0] / np.cos(e); sy = X[ii, 1:] + s * d[1] / np.cos(e)
            c, rw = scene_to_pix(sx, sy, e0, n0)
            c = np.rint(c).astype(int); rw = np.rint(rw).astype(int)
            r0, r1 = max(rw.min(), 0), min(rw.max() + 1, NR); c0, c1 = max(c.min(), 0), min(c.max() + 1, NC)
            top, base = m2_canopy((r0, r1, c0, c1))
            inb = (rw >= r0) & (rw < r1) & (c >= c0) & (c < c1)
            rl = np.clip(rw - r0, 0, r1 - r0 - 1); cl = np.clip(c - c0, 0, c1 - c0 - 1)
            tt = np.where(inb, top[rl, cl], 0); bb = base[rl, cl]
            inside = (tt > 0) & (z >= bb) & (z <= tt)
            L2[ii] = inside.sum(axis=1) * step3
        out["M2"] = L2
        res[el] = (los, out)

    # ---- 汇总
    say("\nLOS 点(对 S2 的建筑与屋顶)中,卫星射线穿过树冠的情况;每格 R1 / R2 / R3")
    say("衰减按 Weissberger 短深度段 0.55 dB/m(有叶,2 GHz);'≥3 dB' 与 '≥10 dB' 为 LOS 点占比")
    for el in ELS:
        los, out = res[el]
        say("\n仰角 %d°   S2 LOS 概率 %s" % (el, " / ".join("%.1f%%" % (100 * los[reg == g].mean()) for g in range(3))))
        say("  %-13s | %-20s | %-20s | %-20s | %-20s" % ("模型", "穿过树冠 %", "L 中位 m(穿过者)", "≥3 dB %", "≥10 dB %"))
        for nm, L in out.items():
            cols = []
            for fn in (lambda L, m: 100 * np.mean(L[m] > 0),
                       lambda L, m: np.median(L[m][L[m] > 0]) if np.any(L[m] > 0) else 0,
                       lambda L, m: 100 * np.mean(0.55 * L[m] >= 3),
                       lambda L, m: 100 * np.mean(0.55 * L[m] >= 10)):
                cols.append(" / ".join("%5.1f" % fn(L, los & (reg == g)) for g in range(3)))
            say("  %-13s | %-20s | %-20s | %-20s | %-20s" % (nm, *cols))
    say("\n衰减档位敏感性(M2,LOS 点中 ≥3 dB 的占比 R1 / R2 / R3):")
    for el in ELS:
        los, out = res[el]
        say("  %2d°  " % el + "   ".join("γ=%.2f: %s" % (gm, " / ".join(
            "%4.1f" % (100 * np.mean(gm * out["M2"][los & (reg == g)] >= 3)) for g in range(3))) for gm in GAMMA))
    # UE 正上方是否有树冠(M2,竖直)
    c, rw = scene_to_pix(X[:, 0], X[:, 1], e0, n0)
    c = np.rint(c).astype(int); rw = np.rint(rw).astype(int)
    over = np.zeros(n, bool)
    for g in range(3):
        m = reg == g
        r0, r1, c0, c1 = rw[m].min(), rw[m].max() + 1, c[m].min(), c[m].max() + 1
        top, base = m2_canopy((r0, r1, c0, c1))
        over[m] = top[rw[m] - r0, c[m] - c0] > 0
    say("\nUE 正上方有树冠(M2):R1 %.1f%%  R2 %.1f%%  R3 %.1f%%"
        % tuple(100 * over[reg == g].mean() for g in range(3)))
    np.savez_compressed(os.path.join(OUT, "tree_los.npz"), els=ELS, region=reg, over=over,
                        **{"los_el%d" % el: res[el][0] for el in ELS},
                        **{"L_%s_el%d" % (nm.replace(" ", "_"), el): L
                           for el in ELS for nm, L in res[el][1].items()})
    open(os.path.join(OUT, "tree_los.txt"), "w", encoding="utf-8").write(buf.getvalue())
    say("\n已写入 results/trees/tree_los.{txt,npz}")


if __name__ == "__main__":
    main()

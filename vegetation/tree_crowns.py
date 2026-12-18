# -*- coding: utf-8 -*-
"""S3 第 1 步:树冠几何 —— 用 LiDAR HD 标定冠幅,给清单里每棵树一个椭球树冠

背景:官方清单(trees/les_arbres_paris1.json,6,389 棵)有位置、树高、胸围、树种,没有冠幅。
foliage_preassess.py(2026-11-13)用的是假设球冠 R = clip(0.25 H, 1.5, 6) m。这里用
LiDAR HD MNH(0.5 m,2023-03-03 飞行,**落叶期**)标定:

  1. MNH 包络:落叶期树冠是"透"的,MNH 在枝条间会掉到地面。先做 5x5(2.5 m)灰度闭运算
     填掉这些洞(闭运算不会把树冠外扩)。楼内像素(BD TOPO 轮廓栅格化)不算树。
  2. 每棵树:树干 2 m 内包络的最大值 = LiDAR 树顶 top。top < 3 m 记为"LiDAR 未检出"。
  3. 径向剖面:32 个方向,0.5 m 步长到 14 m。遇到以下情况停:
       包络 < max(2.5, 0.5 top)(树冠边)、进入楼、进入别的树的 Voronoi 区(离别的树更近)。
     只有因"树冠边"停下的方向才给出冠半径。至少 16 个方向因树冠边停下的树算"孤立树",
     冠半径 = 这些方向停步距离的中位数 − 0.25 m(半个像素)。
  4. 异速关系:孤立树上按树种组(七叶树 / 悬铃木 / 椴树 / 其他)拟合 ln r = a + b ln(胸围),
     用最小二乘;给残差的分位数。
  5. 树冠椭球(每棵树,用于第 2 步):
       水平半轴 r = 异速关系(胸围),裁到 [1, 12] m
       (巴黎行道树多修剪成"帘幕"形,冠边陡:19 m 高的冠 1 m 内降到 0,所以剖面停步是真实冠边)
       树顶 H = LiDAR top(检出时;2023 年实测,比清单新)否则清单树高
       冠底 zb = max(CB_MIN, CB_FRAC x H)  —— **假设**,LiDAR 的 MNH 只有顶面,量不到冠底;
                 巴黎行道树修剪后通行净空约 3.5-4.5 m,CB_MIN = 3.5 m。第 2 步对它做敏感性。
       椭球中心 z = (zb + H)/2,竖直半轴 (H − zb)/2

【项目索引】
  所属    10. 植被(S3 第 1 步)
  论文    不出图
  输入    trees/les_arbres_paris1.json;lidar/mnh/*.tif(scene_audit/lidar_fetch_mnh.py);
          bdtopo/bdtopo_batiment_paris1.geojson
  输出    results/trees/crowns.npz(每棵树:x y 树顶 H 冠底 zb 半径 r、LiDAR 量的 top / r_lidar、组别)
          results/trees/crowns.txt(统计与拟合);results/trees/crowns.png(散点 + 示例区地图)
  依赖    bdtopo_buildings(proj、clean_ring、BD);scene_audit/lidar_roof_los(lonlat_to_l93、scene_to_pix);
          scene_audit/lidar_fetch_mnh(load_tiles)
  运行    python vegetation/tree_crowns.py      约 3-5 分钟(CPU)
  状态    2026-11-26 新建
"""
import os, sys, io, json
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from matplotlib.path import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scene_audit"))
sys.stdout.reconfigure(encoding="utf-8")
from bdtopo_buildings import proj, clean_ring, BD          # noqa
from lidar_roof_los import lonlat_to_l93, scene_to_pix     # noqa
from lidar_fetch_mnh import load_tiles                     # noqa

TREES = os.path.join(ROOT, "trees", "les_arbres_paris1.json")
OUT = os.path.join(ROOT, "results", "trees")
NDIR, STEP, RMAX = 32, 0.5, 14.0
CB_MIN, CB_FRAC = 3.5, 0.35
GROUPS = ["Marronnier", "Platane", "Tilleul", "other"]


def mosaic():
    """MNH 拼接图 [行, 列],左上角 = 西北角瓦片 (e0, n0)"""
    T = load_tiles()
    es = sorted({k[0] for k in T}); ns = sorted({k[1] for k in T}, reverse=True)
    M = np.zeros((2000 * len(ns), 2000 * len(es)), np.float32)
    for (e, n), Z in T.items():
        i, j = ns.index(n), es.index(e)
        M[i * 2000:(i + 1) * 2000, j * 2000:(j + 1) * 2000] = Z
    return M, es[0], ns[0]


def building_mask(shape, e0, n0):
    """BD TOPO 轮廓(外环减内院)栅格化到 MNH 像素"""
    NR, NC = shape
    bld = np.zeros(shape, bool)
    for f in json.load(open(BD, encoding="utf-8"))["features"]:
        g = f["geometry"]
        for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
            R = [clean_ring(proj([q[0] for q in r], [q[1] for q in r])) for r in poly]
            if R[0] is None:
                continue
            pc = np.c_[scene_to_pix(R[0][:, 0], R[0][:, 1], e0, n0)]
            c0, r0 = np.maximum(np.floor(pc.min(axis=0)).astype(int), 0)
            c1, r1 = np.minimum(np.ceil(pc.max(axis=0)).astype(int), [NC - 1, NR - 1])
            if c0 > c1 or r0 > r1:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
            q = np.c_[cc.ravel(), rr.ravel()].astype(float)
            ins = Path(pc).contains_points(q)
            for Hh in R[1:]:
                if Hh is not None:
                    ins &= ~Path(np.c_[scene_to_pix(Hh[:, 0], Hh[:, 1], e0, n0)]).contains_points(q)
            bld[rr.ravel()[ins], cc.ravel()[ins]] = True
    return bld


def load_trees():
    D = json.load(open(TREES, encoding="utf-8"))
    lon = np.array([r["geo_point_2d"]["lon"] for r in D]); lat = np.array([r["geo_point_2d"]["lat"] for r in D])
    xy = proj(lon, lat); x, y = xy[:, 0], xy[:, 1]
    H = np.array([float(r["hauteurenm"] or 0) for r in D])
    C = np.array([float(r["circonferenceencm"] or 0) for r in D])
    name = [r["libellefrancais"] or "" for r in D]
    grp = np.array([GROUPS.index(n) if n in GROUPS[:3] else 3 for n in name])
    aln = np.array([r["domanialite"] == "Alignement" for r in D])
    return x, y, H, C, grp, aln


def main():
    os.makedirs(OUT, exist_ok=True)
    buf = io.StringIO()

    def say(s=""):
        print(s, flush=True); buf.write(s + "\n")

    x, y, Hinv, C, grp, aln = load_trees()
    n = len(x)
    say("清单:%d 棵(行道树 %d);树高缺失 %d,胸围缺失 %d" % (n, aln.sum(), (Hinv <= 0).sum(), (C <= 0).sum()))

    M, e0, n0 = mosaic()
    NR, NC = M.shape
    bld = building_mask(M.shape, e0, n0)
    E = ndimage.grey_closing(M, size=5)                    # 落叶期树冠包络
    E[bld] = 0.0
    say("MNH 拼接 %d x %d;楼内像素 %.1f%%" % (NR, NC, 100 * bld.mean()))

    pc, pr = scene_to_pix(x, y, e0, n0)
    inside = (pc >= 30) & (pc < NC - 30) & (pr >= 30) & (pr < NR - 30)
    # 树顶:树干 2 m 内包络最大值
    top = np.zeros(n)
    k = np.arange(-4, 5)
    dc, dr = np.meshgrid(k, k); disk = (dc ** 2 + dr ** 2) <= 16
    for i in np.where(inside)[0]:
        c, r = int(round(pc[i])), int(round(pr[i]))
        top[i] = E[r - 4:r + 5, c - 4:c + 5][disk].max()
    det = inside & (top >= 3.0)
    say("LiDAR 检出(树顶 >= 3 m):%d / %d(%.1f%%);未检出中幼树占 %.0f%%"
        % (det.sum(), inside.sum(), 100 * det.sum() / inside.sum(),
           100 * np.mean(Hinv[inside & ~det] <= 6)))
    m = det & (Hinv > 0)
    d = top[m] - Hinv[m]
    say("LiDAR 树顶 − 清单树高:p10/中位/p90 = %.1f / %.1f / %.1f m(%d 棵)"
        % (*np.percentile(d, [10, 50, 90]), m.sum()))

    # 径向剖面
    kd = cKDTree(np.c_[x, y])
    ang = np.linspace(0, 2 * np.pi, NDIR, endpoint=False)
    s = np.arange(STEP, RMAX + 1e-9, STEP)
    r_lidar = np.full(n, np.nan); n_edge = np.zeros(n, int)
    for i in np.where(det)[0]:
        sx = x[i] + np.outer(np.cos(ang), s); sy = y[i] + np.outer(np.sin(ang), s)
        c, r = scene_to_pix(sx, sy, e0, n0)
        c = np.clip(np.rint(c).astype(int), 0, NC - 1); r = np.clip(np.rint(r).astype(int), 0, NR - 1)
        thr = max(2.5, 0.5 * top[i])
        low = E[r, c] < thr
        inb = bld[r, c]
        own = kd.query(np.c_[sx.ravel(), sy.ravel()])[1].reshape(sx.shape) != i
        stop = low | inb | own
        first = np.where(stop.any(axis=1), stop.argmax(axis=1), len(s) - 1)
        why_low = low[np.arange(NDIR), first] & ~inb[np.arange(NDIR), first] & ~own[np.arange(NDIR), first] \
            & stop.any(axis=1)
        n_edge[i] = why_low.sum()
        if n_edge[i] >= NDIR // 2:
            r_lidar[i] = np.median(s[first[why_low]]) - 0.25
    iso = np.isfinite(r_lidar) & (C > 0)
    say("孤立树(>= %d 个方向停在树冠边):%d 棵;LiDAR 冠半径 中位 %.1f m(p10 %.1f,p90 %.1f)"
        % (NDIR // 2, iso.sum(), np.nanmedian(r_lidar[iso]), *np.nanpercentile(r_lidar[iso], [10, 90])))

    # 异速关系
    coef = np.zeros((4, 2)); spread = np.zeros((4, 2))
    say("\n异速关系 ln r = a + b ln(胸围 cm),孤立树上拟合")
    say("  %-10s %5s %7s %6s | 残差 p10/p90 | r(胸围 50/100/200 cm)" % ("组", "n", "a", "b"))
    for g in range(4):
        mm = iso & (grp == g)
        if mm.sum() < 20:                                   # 样本太少就用全体
            mm = iso
        A = np.c_[np.ones(mm.sum()), np.log(C[mm])]
        sol, *_ = np.linalg.lstsq(A, np.log(r_lidar[mm]), rcond=None)
        res = np.log(r_lidar[mm]) - A @ sol
        coef[g] = sol; spread[g] = np.percentile(res, [10, 90])
        pred = np.exp(sol[0] + sol[1] * np.log([50, 100, 200]))
        say("  %-10s %5d %7.2f %6.2f | %+.2f / %+.2f   | %.1f / %.1f / %.1f m"
            % (GROUPS[g], mm.sum(), sol[0], sol[1], *spread[g], *pred))

    # 树冠椭球
    Cc = np.where(C > 0, C, np.median(C[C > 0]))
    r = np.clip(np.exp(coef[grp, 0] + coef[grp, 1] * np.log(Cc)), 1.0, 12.0)
    Ht = np.where(det, top, np.where(Hinv > 0, Hinv, np.median(Hinv[Hinv > 0])))
    zb = np.maximum(CB_MIN, CB_FRAC * Ht)
    zb = np.minimum(zb, Ht - 1.0)                            # 极矮的树至少 1 m 厚的冠
    ok = Ht > CB_MIN                                          # 比冠底假设还矮的树不建冠
    say("\n树冠椭球:建 %d 棵(树顶 <= %.1f m 的 %d 棵不建);半径 中位 %.1f m(p90 %.1f);"
        "冠底 中位 %.1f m;冠厚 中位 %.1f m;foliage_preassess 的假设半径中位 %.1f m"
        % (ok.sum(), CB_MIN, (~ok).sum(), np.median(r[ok]), np.percentile(r[ok], 90),
           np.median(zb[ok]), np.median((Ht - zb)[ok]), np.median(np.clip(0.25 * Ht, 1.5, 6))))
    np.savez_compressed(os.path.join(OUT, "crowns.npz"), x=x, y=y, H=Ht, zb=zb, r=r, ok=ok,
                        top_lidar=top, r_lidar=r_lidar, detected=det, isolated=iso, grp=grp,
                        aln=aln, H_inv=Hinv, circ=C, coef=coef, groups=np.array(GROUPS),
                        cb_min=CB_MIN, cb_frac=CB_FRAC)

    # 图
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.5))
    cols = ["C0", "C1", "C2", "0.5"]
    for g in range(4):
        mm = iso & (grp == g)
        ax[0].scatter(C[mm], r_lidar[mm], s=6, c=cols[g], alpha=.5, label=GROUPS[g])
        cc = np.linspace(20, 400, 50)
        ax[0].plot(cc, np.exp(coef[g, 0] + coef[g, 1] * np.log(cc)), c=cols[g])
    cc = np.linspace(20, 400, 50)
    ax[0].set(xlabel="circumference [cm]", ylabel="LiDAR crown radius [m]", title="isolated trees")
    ax[0].legend(); ax[0].grid(alpha=.3)
    mm = det & (Hinv > 0)
    ax[1].scatter(Hinv[mm] + np.random.default_rng(0).uniform(-.3, .3, mm.sum()), top[mm], s=4, alpha=.3)
    ax[1].plot([0, 35], [0, 35], "k--"); ax[1].set(xlabel="inventory height [m]",
                                                     ylabel="LiDAR top [m]", title="tree height")
    ax[1].grid(alpha=.3)
    # 示例:树密区 R3 中心 (-200, 500) 周围 120 m
    W = 60                                                   # R3 (-200, 500) ±200 m 内树最多的 120 m 窗口
    gx = np.arange(-340, -59, 10.0); gy = np.arange(360, 641, 10.0)
    cnt = [[np.sum((np.abs(x - u) < W) & (np.abs(y - v) < W)) for u in gx] for v in gy]
    j, i = np.unravel_index(np.argmax(cnt), np.shape(cnt)); cx, cy = gx[i], gy[j]
    c0, r0 = scene_to_pix(cx - W, cy + W, e0, n0); c1, r1 = scene_to_pix(cx + W, cy - W, e0, n0)
    c0, r0, c1, r1 = int(c0), int(r0), int(c1), int(r1)
    # 拼接图行向下 = 北向南;场景 y 向北。这里只画示意(轴按像素→米近似)
    ax[2].imshow(np.where(bld[r0:r1, c0:c1], np.nan, E[r0:r1, c0:c1]), cmap="Greens", vmin=0, vmax=25,
                 extent=[cx - W, cx + W, cy - W, cy + W])
    ax[2].imshow(np.where(bld[r0:r1, c0:c1], 1, np.nan), cmap="Greys", vmin=0, vmax=2,
                 extent=[cx - W, cx + W, cy - W, cy + W])
    sel = ok & (np.abs(x - cx) < W) & (np.abs(y - cy) < W)
    for i in np.where(sel)[0]:
        ax[2].add_patch(Circle((x[i], y[i]), r[i], fill=False, ec="r", lw=.7))
    ax[2].plot(x[sel], y[sel], "r.", ms=2)
    ax[2].set(title="R3 window (%.0f, %.0f): MNH envelope, BD TOPO (grey), crowns (red)" % (cx, cy), xlabel="x [m]", ylabel="y [m]")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "crowns.png"), dpi=130)
    open(os.path.join(OUT, "crowns.txt"), "w", encoding="utf-8").write(buf.getvalue())
    say("\n已写入 results/trees/crowns.{npz,txt,png}")


if __name__ == "__main__":
    main()

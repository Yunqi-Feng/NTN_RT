# -*- coding: utf-8 -*-
"""曼哈顿 S3 第 1 步:树冠几何 —— 用 2017 NYC LiDAR 标定冠幅,给公园局树点里每棵现存树一个椭球树冠

与巴黎 vegetation/tree_crowns.py 同一做法,差别:
  * 输入是自己从点云做的 0.5 m 离地高栅格(scene_audit/nyc_lidar_chm.py,未分类点 = 植被 + 人工物),
    不是现成的 MNH;楼用 map_11 场景的 roofs.ply 栅格化后外扩 BLD_DIL m 扣掉(OSM 轮廓与 LiDAR 有米级错位)。
  * 2017-05 飞行,叶况报告没写(NOAA 元数据说约一半落叶,未核实),与巴黎落叶期一样先做 5x5 闭运算。
  * 清单没有树高,只有胸径(英寸):LiDAR 没检出的树用检出树上拟合的 ln H = a + b ln dbh 给树高。
  * 种植日期晚于飞行(2017-05-04)的树,LiDAR 里不可能有,一律当作未检出(检出的是别的东西)。
  * 异速关系用胸径(英寸)而不是胸围;树种组 = 最常见 4 种 + 其他。
步骤:
  1. 包络 E = 5x5 灰度闭运算(CHM);楼内(外扩后)置 0。
  2. 树顶:树干 2 m 内 E 的最大值;>= 3 m 记为检出;树顶裁到 TOP_CAP(高于它当作楼残留,记为未检出)。
  3. 径向剖面(32 方向,0.5 m 步长到 14 m),停步条件与巴黎相同;>= 16 个方向停在树冠边的是孤立树。
  4. 异速关系 ln r = a + b ln dbh(孤立树),每组 >= 20 棵,否则用全体。
  5. 椭球:r 裁到 [1, 12] m;H = LiDAR 树顶(检出)否则 ln H 拟合;冠底 zb = max(CB_MIN, CB_FRAC H)(假设,与巴黎同值)。

【项目索引】
  所属    10. 植被(曼哈顿 S3 第 1 步)
  论文    不出图
  输入    results/nyc_lidar/{chm_scene,trees_scene}.npz(scene_audit/nyc_lidar_chm.py);
          xml/Manhattan_map11/meshes/roofs.ply;results/manhattan_formal/points.npz
  输出    results/trees_nyc/crowns.{npz,txt,png}(npz 另存 M2 用的包络 E,float16)
  运行    python -I vegetation/nyc_tree_crowns.py      约 3-5 分钟(CPU)
  状态    2026-12-10 新建
"""
import os, sys, io
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
CHM = os.path.join(ROOT, "results", "nyc_lidar", "chm_scene.npz")
TRS = os.path.join(ROOT, "results", "nyc_lidar", "trees_scene.npz")
ROOF = os.path.join(ROOT, "xml", "Manhattan_map11", "meshes", "roofs.ply")
PTS = os.path.join(ROOT, "results", "manhattan_formal", "points.npz")
OUT = os.path.join(ROOT, "results", "trees_nyc")
NDIR, STEP, RMAX = 32, 0.5, 14.0
CB_MIN, CB_FRAC = 3.5, 0.35          # 冠底假设,与巴黎相同
BLD_DIL = 1.0                         # 楼掩码外扩 [m]
TOP_CAP = 35.0                        # 树顶上限 [m],高于它当作楼残留
FLIGHT = "2017-05-04"
REG = {0: "LCZ1", 1: "LCZ2a", 2: "LCZ2b"}


def read_tri_ply(path):
    """manhattan_scene 写的二进制 PLY(只有 x y z,面全是三角形)"""
    raw = open(path, "rb").read()
    k = raw.find(b"end_header\n")
    h = raw[:k].decode("ascii").splitlines()
    nv = int([l for l in h if l.startswith("element vertex")][0].split()[-1])
    nf = int([l for l in h if l.startswith("element face")][0].split()[-1])
    off = k + 11
    V = np.frombuffer(raw[off:off + nv * 12], "<f4").reshape(nv, 3).astype(float)
    F = np.frombuffer(raw[off + nv * 12:off + nv * 12 + nf * 13],
                      dtype=[("n", "u1"), ("i", "<i4", (3,))])
    assert (F["n"] == 3).all()
    return V, F["i"]


def roof_mask(shape, x0, res):
    """roofs.ply 的三角形栅格化(格心在三角形内),行 = y,列 = x"""
    V, T = read_tri_ply(ROOF)
    M = np.zeros(shape, bool)
    P = (V[:, :2] - x0) / res - 0.5                          # 连续格坐标(格心为整数)
    for a, b, c in T:
        A, B, C = P[a], P[b], P[c]
        lo = np.maximum(np.floor(np.minimum(np.minimum(A, B), C)).astype(int), 0)
        hi = np.minimum(np.ceil(np.maximum(np.maximum(A, B), C)).astype(int), [shape[1] - 1, shape[0] - 1])
        if (lo > hi).any():
            continue
        cx, cy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        d = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1])
        if abs(d) < 1e-12:
            continue
        l1 = ((B[1] - C[1]) * (cx - C[0]) + (C[0] - B[0]) * (cy - C[1])) / d
        l2 = ((C[1] - A[1]) * (cx - C[0]) + (A[0] - C[0]) * (cy - C[1])) / d
        ins = (l1 >= -1e-9) & (l2 >= -1e-9) & (1 - l1 - l2 >= -1e-9)
        M[cy[ins], cx[ins]] = True
    return M, len(T)


def main():
    os.makedirs(OUT, exist_ok=True)
    buf = io.StringIO()

    def say(s=""):
        print(s, flush=True); buf.write(s + "\n")

    D = np.load(CHM)
    chm = D["chm"].astype(np.float32); x0 = float(D["x0"]); res = float(D["res"])
    NR, NC = chm.shape
    bld, ntri = roof_mask(chm.shape, x0, res)
    bldd = ndimage.binary_dilation(bld, iterations=int(round(BLD_DIL / res)))
    E = ndimage.grey_closing(chm, size=5)
    E[bldd] = 0.0
    say("CHM %d x %d(%.1f m);屋顶三角形 %d,楼内格 %.1f%%,外扩 %.1f m 后 %.1f%%;楼外离地 >= 3 m 的格 %.1f%%"
        % (NR, NC, res, ntri, 100 * bld.mean(), BLD_DIL, 100 * bldd.mean(), 100 * np.mean(E >= 3)))

    T = np.load(TRS)
    x, y, dbh, sp, pl = T["x"], T["y"], T["dbh"], T["sp"], T["planted"]
    n = len(x)
    late = np.array([p > FLIGHT for p in pl])                  # 空字符串 < 任何日期
    say("现存树 %d;胸径缺失 %d;种植日期晚于飞行 %d、缺失 %d"
        % (n, np.sum(~(dbh > 0)), late.sum(), np.sum(pl == "")))

    def pix(xx, yy):
        return (xx - x0) / res, (yy - x0) / res               # 列, 行(x0 = y0)

    pc, pr = pix(x, y)
    inside = (pc >= 30) & (pc < NC - 30) & (pr >= 30) & (pr < NR - 30)
    k = np.arange(-4, 5)
    dc, dr = np.meshgrid(k, k); disk = (dc ** 2 + dr ** 2) <= 16
    top = np.zeros(n)
    for i in np.where(inside)[0]:
        c, r = int(round(pc[i])), int(round(pr[i]))
        top[i] = E[r - 4:r + 5, c - 4:c + 5][disk].max()
    inbld = np.zeros(n, bool)
    inbld[inside] = bldd[np.rint(pr[inside]).astype(int), np.rint(pc[inside]).astype(int)]
    capd = top > TOP_CAP
    det = inside & (top >= 3.0) & ~capd & ~late
    say("树干落在(外扩后)楼掩码内 %d 棵;树顶 > %.0f m(楼残留)%d 棵;晚种 %d 棵不算检出"
        % (inbld.sum(), TOP_CAP, capd.sum(), (late & inside).sum()))
    say("LiDAR 检出(树顶 3 到 %.0f m):%d / %d(%.1f%%);其中树顶 3 到 4.5 m(可能是车辆或街道设施)%d 棵"
        % (TOP_CAP, det.sum(), inside.sum(), 100 * det.sum() / inside.sum(), np.sum(det & (top < 4.5))))
    say("检出树树顶 [m]:p10/中位/p90 = %.1f / %.1f / %.1f" % tuple(np.percentile(top[det], [10, 50, 90])))
    say("\n按胸径(英寸)分箱:n、检出率、树顶中位")
    for a_, b_ in ((0, 4), (4, 8), (8, 12), (12, 18), (18, 24), (24, 99)):
        m = inside & (dbh >= a_) & (dbh < b_)
        if m.sum():
            say("  %2d 到 %2d  n %5d  检出 %5.1f%%  树顶 %.1f m"
                % (a_, b_, m.sum(), 100 * det[m].mean(), np.median(top[m & det]) if (m & det).any() else np.nan))

    # 径向剖面
    kd = cKDTree(np.c_[x, y])
    ang = np.linspace(0, 2 * np.pi, NDIR, endpoint=False)
    s = np.arange(STEP, RMAX + 1e-9, STEP)
    r_lidar = np.full(n, np.nan); n_edge = np.zeros(n, int)
    ar = np.arange(NDIR)
    for i in np.where(det)[0]:
        sx = x[i] + np.outer(np.cos(ang), s); sy = y[i] + np.outer(np.sin(ang), s)
        c, r = pix(sx, sy)
        c = np.clip(np.rint(c).astype(int), 0, NC - 1); r = np.clip(np.rint(r).astype(int), 0, NR - 1)
        thr = max(2.5, 0.5 * top[i])
        low = E[r, c] < thr
        inb = bldd[r, c]
        own = kd.query(np.c_[sx.ravel(), sy.ravel()])[1].reshape(sx.shape) != i
        stop = low | inb | own
        first = np.where(stop.any(axis=1), stop.argmax(axis=1), len(s) - 1)
        why_low = low[ar, first] & ~inb[ar, first] & ~own[ar, first] & stop.any(axis=1)
        n_edge[i] = why_low.sum()
        if n_edge[i] >= NDIR // 2:
            r_lidar[i] = np.median(s[first[why_low]]) - 0.25
    iso = np.isfinite(r_lidar) & (dbh > 0)
    say("\n孤立树(>= %d 个方向停在树冠边):%d 棵;LiDAR 冠半径 中位 %.1f m(p10 %.1f,p90 %.1f)"
        % (NDIR // 2, iso.sum(), np.nanmedian(r_lidar[iso]), *np.nanpercentile(r_lidar[iso], [10, 90])))

    # 树种组 = 最常见 4 种 + 其他
    u, cnt = np.unique(sp, return_counts=True)
    GROUPS = list(u[np.argsort(-cnt)][:4]) + ["other"]
    grp = np.array([GROUPS.index(q) if q in GROUPS[:4] else 4 for q in sp])
    coef = np.zeros((5, 2)); spread = np.zeros((5, 2))
    say("\n异速关系 ln r = a + b ln(胸径 in),孤立树上拟合")
    say("  %-32s %5s %7s %6s | 残差 p10/p90 | r(胸径 6/12/24 in)" % ("组", "n", "a", "b"))
    for g in range(5):
        mm = iso & (grp == g)
        if mm.sum() < 20:
            mm = iso
        A = np.c_[np.ones(mm.sum()), np.log(dbh[mm])]
        sol, *_ = np.linalg.lstsq(A, np.log(r_lidar[mm]), rcond=None)
        res_ = np.log(r_lidar[mm]) - A @ sol
        coef[g] = sol; spread[g] = np.percentile(res_, [10, 90])
        pred = np.exp(sol[0] + sol[1] * np.log([6, 12, 24]))
        say("  %-32s %5d %7.2f %6.2f | %+.2f / %+.2f   | %.1f / %.1f / %.1f m"
            % (GROUPS[g][:32], mm.sum(), sol[0], sol[1], *spread[g], *pred))

    # 树高:检出树上 ln H = a + b ln dbh(给未检出 / 晚种的树)
    mh = det & (dbh > 0)
    hc, *_ = np.linalg.lstsq(np.c_[np.ones(mh.sum()), np.log(dbh[mh])], np.log(top[mh]), rcond=None)
    say("\n树高拟合(检出树 %d 棵):ln H = %.2f + %.2f ln dbh;dbh 4/12/24 in → %.1f / %.1f / %.1f m"
        % (mh.sum(), hc[0], hc[1], *np.exp(hc[0] + hc[1] * np.log([4, 12, 24]))))

    dd = np.where(dbh > 0, dbh, np.median(dbh[dbh > 0]))
    r = np.clip(np.exp(coef[grp, 0] + coef[grp, 1] * np.log(dd)), 1.0, 12.0)
    Ht = np.where(det, top, np.exp(hc[0] + hc[1] * np.log(dd)))
    zb = np.minimum(np.maximum(CB_MIN, CB_FRAC * Ht), Ht - 1.0)
    ok = (Ht > CB_MIN) & ~inbld
    say("\n树冠椭球:建 %d 棵(树顶 <= %.1f m 或树干在楼掩码内的 %d 棵不建);半径 中位 %.1f m(p90 %.1f);"
        "树顶 中位 %.1f m;冠底 中位 %.1f m;冠厚 中位 %.1f m"
        % (ok.sum(), CB_MIN, (~ok).sum(), np.median(r[ok]), np.percentile(r[ok], 90),
           np.median(Ht[ok]), np.median(zb[ok]), np.median((Ht - zb)[ok])))

    # 三个 LCZ 区:点集范围内的树、点离最近树冠边的距离
    P = np.load(PTS); px, py, preg = P["px"], P["py"], np.asarray(P["region"], int)
    kdo = cKDTree(np.c_[x[ok], y[ok]])
    say("\n三个区(正式扫描点集,每区前 1000 点):点集外包框内的树、点在树冠水平投影下的比例、离最近树干 <= 10 m 的点比例")
    for g, nm in REG.items():
        sel = np.where(preg == g)[0][:1000]
        bx0, bx1, by0, by1 = px[sel].min(), px[sel].max(), py[sel].min(), py[sel].max()
        inb = ok & (x >= bx0) & (x <= bx1) & (y >= by0) & (y <= by1)
        area = (bx1 - bx0) * (by1 - by0) / 1e4
        dist, j = kdo.query(np.c_[px[sel], py[sel]])
        under = dist <= r[ok][j]
        say("  %-6s 框 %.0f x %.0f m:树 %d 棵(%.0f 棵/公顷),树冠半径中位 %.1f m;点在冠下 %.1f%%,离树干 <= 10 m %.1f%%"
            % (nm, bx1 - bx0, by1 - by0, inb.sum(), inb.sum() / area,
               np.median(r[inb]) if inb.any() else np.nan, 100 * under.mean(), 100 * np.mean(dist <= 10)))

    np.savez_compressed(os.path.join(OUT, "crowns.npz"), x=x, y=y, H=Ht, zb=zb, r=r, ok=ok,
                        top_lidar=top, r_lidar=r_lidar, detected=det, isolated=iso, grp=grp,
                        dbh=dbh, sp=sp, late=late, in_bld=inbld, coef=coef, hcoef=hc,
                        groups=np.array(GROUPS), cb_min=CB_MIN, cb_frac=CB_FRAC,
                        E=E.astype(np.float16), bld=bldd, x0=x0, res=res)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.5))
    cols = ["C0", "C1", "C2", "C3", "0.5"]
    dg = np.linspace(2, 40, 50)
    for g in range(5):
        mm = iso & (grp == g)
        ax[0].scatter(dbh[mm], r_lidar[mm], s=6, c=cols[g], alpha=.5, label=GROUPS[g][:24])
        ax[0].plot(dg, np.exp(coef[g, 0] + coef[g, 1] * np.log(dg)), c=cols[g])
    ax[0].set(xlabel="DBH [in]", ylabel="LiDAR crown radius [m]", title="isolated trees")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    ax[1].scatter(dbh[mh], top[mh], s=4, alpha=.3)
    ax[1].plot(dg, np.exp(hc[0] + hc[1] * np.log(dg)), "k-")
    ax[1].set(xlabel="DBH [in]", ylabel="LiDAR top [m]", title="tree height (detected)"); ax[1].grid(alpha=.3)
    # 示例:LCZ2b 点集周围树最多的 120 m 窗口
    W = 60
    sel = np.where(preg == 2)[0][:1000]
    gx = np.arange(px[sel].min(), px[sel].max(), 10.0); gy = np.arange(py[sel].min(), py[sel].max(), 10.0)
    cntw = [[np.sum(ok & (np.abs(x - a) < W) & (np.abs(y - b) < W)) for a in gx] for b in gy]
    j, i = np.unravel_index(np.argmax(cntw), np.shape(cntw)); cx, cy = gx[i], gy[j]
    c0, r0 = [int(v) for v in pix(cx - W, cy - W)]; c1, r1 = [int(v) for v in pix(cx + W, cy + W)]
    ext = [cx - W, cx + W, cy - W, cy + W]
    ax[2].imshow(np.where(bldd[r0:r1, c0:c1], np.nan, E[r0:r1, c0:c1]), cmap="Greens", vmin=0, vmax=20,
                 extent=ext, origin="lower")
    ax[2].imshow(np.where(bldd[r0:r1, c0:c1], 1, np.nan), cmap="Greys", vmin=0, vmax=2, extent=ext, origin="lower")
    sw = ok & (np.abs(x - cx) < W) & (np.abs(y - cy) < W)
    for i in np.where(sw)[0]:
        ax[2].add_patch(Circle((x[i], y[i]), r[i], fill=False, ec="r", lw=.7))
    ax[2].plot(x[sw], y[sw], "r.", ms=2)
    ax[2].set(title="LCZ2b window (%.0f, %.0f): envelope, roofs+%.0f m (grey), crowns (red)" % (cx, cy, BLD_DIL),
              xlabel="x [m]", ylabel="y [m]")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "crowns.png"), dpi=130)
    open(os.path.join(OUT, "crowns.txt"), "w", encoding="utf-8").write(buf.getvalue())
    say("\n已写入 results/trees_nyc/crowns.{npz,txt,png}")


if __name__ == "__main__":
    main()

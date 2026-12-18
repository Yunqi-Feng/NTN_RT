# -*- coding: utf-8 -*-
"""S2 场景:在 S1(BD TOPO 楼高)上加 LiDAR HD 实测的檐口以上屋顶体积

设计(依据 scene_audit/lidar_roof_los.py 的结论,2026-11-25):
  * 墙、檐口高 h、平屋顶 —— 与 S1 完全相同(直接复制 S1 的 PLY)。不降低任何楼:
    LiDAR 比 h 低的地方多出现在轮廓边 1 m 内,0.5 m 栅格下分不清是真实还是错位。
  * 新增一个网格 bdtopo_roofs_lidar.ply(材质 roof):檐口以上的屋顶曲面
        Δ = clip(MNH_med − h, 0, 30 m),Δ < 0.5 m 视为 0(噪声);
        离街道/内院立面 <= D_EDGE = 2 m、爱丽舍宫禁拍区内、MNH 覆盖外,Δ = 0;
        (立面带:取 1 m 时最小三角形(斜边 1.6 m)会从 Δ > 0 的节点跨到墙外,斜面伸出墙线,
         墙线处高度约 h + Δ/4,等于抬高了檐口 —— 实测 9.7 万个这样的三角形;取 2 m 后只剩 74 个)
        曲面高度 Z = h + Δ;它的边界落在 Δ = 0 处,即正好贴在 S1 平屋顶上。
    MNH_med = 0.5 m MNH 的 3x3 中值(去掉烟囱、天线等细尖峰)。
  * 网格化:场景坐标下 2049 x 2049 规则网格(间距 1.125 m,覆盖 2304 m),
    用 RTIN(右三角不规则网,Martini 算法的向量化实现)在容差 TOL 内自适应简化,
    无裂缝;只保留至少有一个顶点 Δ > 0 的三角形。
    网格外(街道)的节点高度取最近楼的 h,这样跨立面的三角不会斜到地面。

已知近似:
  * 新网格与 S1 平屋顶是两个物体,新网格的边界棱在 Sionna 里会被当作"边缘绕射"
    (单面屏)。边界处是凹角、几乎共面,物理上绕射很弱;冒烟测试里看绕射占比是否异常。
  * 共用墙两侧 h 不同时,跨墙的三角可能把低楼一侧的一小块屋顶抹掉(全部顶点 Δ = 0 被丢)。
  * 立面带 2 m 内不抬升,屋顶从离立面约 2.25 m 的节点才开始高出檐口(实测剖面 1.25 m 处已有约 +1.7 m),
    相当于 mansard 下段陡坡向内移了约 1 m;对 LOS 偏保守(少挡)。
  * 三角形多:容差 0.25 m 时约 86 万(S1 全场景约 20 万),1 m 容差也有 44 万 —— 屋顶本身碎。

【项目索引】
  所属    1. 场景(S2 = S1 + LiDAR 屋顶)
  论文    不出图
  输入    xml/Paris1_bdtopo/(S1)、lidar/mnh/*.tif、bdtopo/bdtopo_batiment_paris1.geojson、
          results/bdtopo_scene/buildings.npz
  输出    xml/Paris1_bdtopo_s2/Paris1_bdtopo_s2_sionna.xml 及 meshes/(含 bdtopo_roofs_lidar.ply)、
          results/bdtopo_scene/s2_roofs.npz(节点网格 Δ、楼号,供核对)
  依赖    bdtopo_buildings.py、scene_audit/lidar_fetch_mnh.py、scene_audit/lidar_roof_los.py
  运行    python bdtopo_roofs_lidar.py
  状态    2026-11-25 新建
"""
import os, sys, json, shutil, time
import numpy as np
from scipy import ndimage
from matplotlib.path import Path

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scene_audit"))
sys.stdout.reconfigure(encoding="utf-8")
from bdtopo_buildings import clean_ring, proj, write_ply, BD          # noqa
from lidar_fetch_mnh import load_tiles                               # noqa
from lidar_roof_los import scene_to_pix, ELYSEE                      # noqa

S1_DIR = os.path.join(ROOT, "xml", "Paris1_bdtopo")
S1_XML = os.path.join(S1_DIR, "Paris1_bdtopo_sionna.xml")
OUT_DIR = os.path.join(ROOT, "xml", "Paris1_bdtopo_s2")
OUT_XML = os.path.join(OUT_DIR, "Paris1_bdtopo_s2_sionna.xml")
BNPZ = os.path.join(ROOT, "results", "bdtopo_scene", "buildings.npz")
RES = os.path.join(ROOT, "results", "bdtopo_scene", "s2_roofs.npz")

K = 11                      # 网格 2^K + 1 个节点
TS = 2 ** K
SP = 1.125                  # 节点间距 [m]
X0, Y0 = -1100.0, -1110.0   # 网格左下角(场景坐标),覆盖 BD TOPO 范围 x -1085..1183, y -1062..1060
TOL = 0.25                  # RTIN 容差 [m]
D_EDGE = 2.0                # 离立面 <= 2 m 的节点 Δ = 0(见下方"立面带"说明)
MED = 3                     # MNH 中值滤波窗口 [0.5 m 像素]
D_MIN, D_MAX = 0.5, 30.0    # Δ 噪声阈值与上限


# ------------------------------------------------------------------ RTIN(Martini,向量化)
def _decode(ids, T):
    """三角形编号 -> 顶点 (a, b, c) 网格坐标;同一层的编号位长相同,逐位并行解码"""
    odd = (ids & 1).astype(bool)
    ax = np.where(odd, 0, T); ay = np.where(odd, 0, T)
    bx = np.where(odd, T, 0); by = np.where(odd, T, 0)
    cx = np.where(odd, T, 0); cy = np.where(odd, 0, T)
    nbits = int(ids[0]).bit_length() - 1
    i = ids.copy()
    for _ in range(nbits - 1):
        i >>= 1
        mx, my = (ax + bx) >> 1, (ay + by) >> 1
        o = (i & 1).astype(bool)
        nax = np.where(o, cx, bx); nay = np.where(o, cy, by)
        nbx = np.where(o, ax, cx); nby = np.where(o, ay, cy)
        ax, ay, bx, by, cx, cy = nax, nay, nbx, nby, mx, my
    return ax, ay, bx, by, cx, cy


def rtin_errors(Z):
    """Martini 的误差图:每个节点 = 以它为斜边中点的三角形(及其所有子三角形)的最大插值误差"""
    size = Z.shape[0]; T = size - 1
    E = np.zeros_like(Z, dtype=np.float32)
    L_max = 2 * int(np.log2(T))
    for L in range(L_max, 0, -1):                      # 从最细层到最粗层
        ids = np.arange(2 ** L, 2 ** (L + 1), dtype=np.int64)
        ax, ay, bx, by, cx, cy = _decode(ids, T)
        mx, my = (ax + bx) >> 1, (ay + by) >> 1
        err = np.abs(0.5 * (Z[ay, ax] + Z[by, bx]) - Z[my, mx]).astype(np.float32)
        if L < L_max:
            lx, ly = (ax + cx) >> 1, (ay + cy) >> 1
            rx, ry = (bx + cx) >> 1, (by + cy) >> 1
            err = np.maximum(err, np.maximum(E[ly, lx], E[ry, rx]))
        np.maximum.at(E, (my, mx), err)
    return E


def rtin_mesh(E, tol):
    """自顶向下按误差细分;返回三角形顶点网格坐标 [n, 3, 2](x, y)"""
    T = E.shape[0] - 1
    tri = np.array([[0, 0, T, T, T, 0], [T, T, 0, 0, 0, T]], dtype=np.int64)
    out = []
    while len(tri):
        ax, ay, bx, by, cx, cy = tri.T
        mx, my = (ax + bx) >> 1, (ay + by) >> 1
        split = ((np.abs(ax - cx) + np.abs(ay - cy)) > 1) & (E[my, mx] > tol)
        out.append(tri[~split])
        s = tri[split]
        if not len(s):
            break
        ax, ay, bx, by, cx, cy = s.T
        mx, my = (ax + bx) >> 1, (ay + by) >> 1
        tri = np.vstack([np.c_[cx, cy, ax, ay, mx, my], np.c_[bx, by, cx, cy, mx, my]])
    return np.vstack(out).reshape(-1, 3, 2)


def _rtin_selftest():
    """小网格自检:平面只剩 2 个三角;随机曲面 tol=0 时全细分;tol>0 时无 T 形接头(无裂缝)"""
    n = 33
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    assert len(rtin_mesh(rtin_errors(0.3 * xx + 0.1 * yy), 1e-6)) == 2
    S = np.random.default_rng(1).normal(size=(n, n))
    assert len(rtin_mesh(rtin_errors(S), 0.0)) == 2 * (n - 1) ** 2
    S = np.where(np.hypot(xx - 12, yy - 20) < 7, 5.0, 0.0) + 0.05 * S
    tri = rtin_mesh(rtin_errors(S), 0.5)
    ed = {}
    for t in tri:
        for u, v in ((0, 1), (1, 2), (2, 0)):
            k = tuple(sorted((tuple(t[u]), tuple(t[v]))))
            ed[k] = ed.get(k, 0) + 1
    for (p, q), c in ed.items():                      # 只出现一次的边必须在外边界上
        if c == 1:
            assert (p[0] == q[0] in (0, n - 1)) or (p[1] == q[1] in (0, n - 1)), (p, q)
    cr = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    assert abs(0.5 * np.abs(cr(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])).sum() - (n - 1) ** 2) < 1e-9


# ------------------------------------------------------------------ 主流程
def main(tol=None, d_edge=None, med=None, dry=False):
    global TOL, D_EDGE, MED
    TOL = TOL if tol is None else tol
    D_EDGE = D_EDGE if d_edge is None else d_edge
    MED = MED if med is None else med
    t0 = time.time()
    _rtin_selftest()
    size = TS + 1
    gx = X0 + SP * np.arange(size); gy = Y0 + SP * np.arange(size)
    NX, NY = np.meshgrid(gx, gy)                        # [行 = y, 列 = x]

    # ---- 1. 节点所属的楼(外环减内院)
    FS = json.load(open(BD, encoding="utf-8"))["features"]
    H = np.load(BNPZ)["h"]
    lab = np.full((size, size), -1, np.int32)
    for bi, f in enumerate(FS):
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            R = [clean_ring(proj([q[0] for q in r], [q[1] for q in r])) for r in poly]
            if R[0] is None:
                continue
            c0 = max(int(np.floor((R[0][:, 0].min() - X0) / SP)), 0)
            c1 = min(int(np.ceil((R[0][:, 0].max() - X0) / SP)), TS)
            r0 = max(int(np.floor((R[0][:, 1].min() - Y0) / SP)), 0)
            r1 = min(int(np.ceil((R[0][:, 1].max() - Y0) / SP)), TS)
            if c0 > c1 or r0 > r1:
                continue
            q = np.c_[NX[r0:r1 + 1, c0:c1 + 1].ravel(), NY[r0:r1 + 1, c0:c1 + 1].ravel()]
            ins = Path(R[0]).contains_points(q)
            for Hh in R[1:]:
                if Hh is not None:
                    ins &= ~Path(Hh).contains_points(q)
            sub = lab[r0:r1 + 1, c0:c1 + 1].ravel()
            sub[ins] = bi
            lab[r0:r1 + 1, c0:c1 + 1] = sub.reshape(r1 - r0 + 1, c1 - c0 + 1)
    bld = lab >= 0
    D = ndimage.distance_transform_edt(bld) * SP          # 到街道/内院立面(街坊级)
    _, (ir, ic) = ndimage.distance_transform_edt(~bld, return_indices=True)
    hnode = H[lab[ir, ic]].astype(np.float64)             # 楼内 = 本楼 h;楼外 = 最近楼的 h
    print("网格 %d x %d,间距 %.3f m;楼内节点 %d(%.2f km²)"
          % (size, size, SP, bld.sum(), bld.sum() * SP * SP / 1e6))

    # ---- 2. MNH(3x3 中值)采样到节点
    T = load_tiles()
    es = sorted({k[0] for k in T}); ns = sorted({k[1] for k in T}, reverse=True)
    M = np.zeros((2000 * len(ns), 2000 * len(es)), np.float32)
    for (e, n), Zt in T.items():
        i, j = ns.index(n), es.index(e)
        M[i * 2000:(i + 1) * 2000, j * 2000:(j + 1) * 2000] = Zt
    M = ndimage.median_filter(M, size=MED)
    pc, pr = scene_to_pix(NX, NY, es[0], ns[0])
    pc = np.rint(pc).astype(int); pr = np.rint(pr).astype(int)
    cov = (pc >= 0) & (pc < M.shape[1]) & (pr >= 0) & (pr < M.shape[0])
    mnh = np.where(cov, M[np.clip(pr, 0, M.shape[0] - 1), np.clip(pc, 0, M.shape[1] - 1)], 0.0)
    del M
    zic = Path(ELYSEE).contains_points(np.c_[NX.ravel(), NY.ravel()]).reshape(NX.shape)

    dl = np.clip(mnh - hnode, 0.0, D_MAX)
    dl[(dl < D_MIN) | ~bld | (D <= D_EDGE) | zic | ~cov] = 0.0
    Z = hnode + dl
    print("Δ > 0 的节点 %d(楼内节点的 %.1f%%);Δ 中位 %.2f m,p90 %.2f m;禁拍区内楼节点 %d 置零"
          % ((dl > 0).sum(), 100 * (dl > 0).sum() / bld.sum(), np.median(dl[dl > 0]),
             np.percentile(dl[dl > 0], 90), (zic & bld).sum()))

    # ---- 3. RTIN
    E = rtin_errors(Z)
    tri = rtin_mesh(E, TOL)
    vi = tri[:, :, 1] * size + tri[:, :, 0]               # 节点线性编号 [n, 3]
    keep = (dl.ravel()[vi] > 0).any(axis=1)
    tri, vi = tri[keep], vi[keep]
    out_v = (~bld.ravel()[vi]).any(axis=1).sum()
    print("RTIN(容差 %.2f m):保留 %d 个三角形;有顶点在轮廓外的 %d 个(高度 = 最近楼 h,即檐口高的小外沿)"
          % (TOL, len(tri), out_v))

    # 精度核对:Δ > 0 的节点上,网格插值面与 Z 的偏差(用重心坐标在所属三角里插值,抽样)
    used, inv = np.unique(vi.ravel(), return_inverse=True)
    V = np.c_[NX.ravel()[used], NY.ravel()[used], Z.ravel()[used]]
    F = inv.reshape(-1, 3)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    up = np.cross(b - a, c - a)[:, 2] > 0
    F[~up] = F[~up][:, [0, 2, 1]]                          # 法向朝上
    u2, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
    area = 0.5 * np.abs(u2[:, 0] * v2[:, 1] - u2[:, 1] * v2[:, 0])
    print("新网格:%d 顶点,%d 三角形;水平投影面积 %.3f km²;最大高出檐口 %.1f m"
          % (len(V), len(F), area.sum() / 1e6, dl.max()))
    if dry:
        return

    # ---- 4. 场景:复制 S1,加新网格
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    shutil.copytree(S1_DIR, OUT_DIR)
    os.remove(os.path.join(OUT_DIR, os.path.basename(S1_XML)))
    write_ply(os.path.join(OUT_DIR, "meshes", "bdtopo_roofs_lidar.ply"), V, F)
    xml = open(S1_XML, encoding="utf-8").read()
    add = ('\t<shape type="ply" id="bdtopo_roofs_lidar" name="bdtopo_roofs_lidar">\n'
           '\t\t<string name="filename" value="meshes/bdtopo_roofs_lidar.ply" />\n'
           '\t\t<boolean name="face_normals" value="true" />\n'
           '\t\t<ref id="roof" name="bsdf" />\n'
           '\t</shape>\n</scene>')
    assert xml.rstrip().endswith("</scene>")
    open(OUT_XML, "w", encoding="utf-8").write(xml.rstrip()[:-len("</scene>")] + add)
    np.savez_compressed(RES, x0=X0, y0=Y0, sp=SP, lab=lab, delta=dl.astype(np.float32),
                        h=hnode.astype(np.float32), tol=TOL, d_edge=D_EDGE)
    print("场景:%s(%.0f s)" % (OUT_XML, time.time() - t0))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float); ap.add_argument("--edge", type=float)
    ap.add_argument("--med", type=int); ap.add_argument("--dry", action="store_true",
                                                         help="只统计三角形数,不写场景")
    ap.add_argument("--tag", default="", help="变体后缀:写到 xml/Paris1_bdtopo_s2<tag>/ 与 s2_roofs<tag>.npz,不覆盖 S2")
    a = ap.parse_args()
    if a.tag:
        OUT_DIR = os.path.join(ROOT, "xml", "Paris1_bdtopo_s2" + a.tag)
        OUT_XML = os.path.join(OUT_DIR, "Paris1_bdtopo_s2%s_sionna.xml" % a.tag)
        RES = os.path.join(ROOT, "results", "bdtopo_scene", "s2_roofs%s.npz" % a.tag)
    main(a.tol, a.edge, a.med, a.dry)

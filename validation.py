# -*- coding: utf-8 -*-
"""场景逐步改进的固定验证框架(C 层:射线追踪子集)

背景:场景要从四个角度逐步改进(楼高 -> 屋顶形状 -> 植被 -> 交通)。
没有实测,每一步能验证的只有"做对了没有"和"改变了多少"。这个脚本给每个
场景版本跑同一组固定的验证用例,并和上一版本、和蒙特卡洛噪声比较。

场景版本(新版本往 SCENES 里加一行即可):
  S0  原 OSM/Blosm 场景(论文用)
  S1  S0 的建筑换成 BD TOPO 轮廓 + 高度(bdtopo_buildings.py)

固定点集(子命令 points,只生成一次,之后所有版本共用,不要再改):
  * 三个 400 x 400 m 区域:R1 (-380, -600)、R2 (600, 260) 是论文的两个测量区;
    R3 (-200, 500) 是树密区(foliage_preassess.py 选出),给植被这一步留出信号
  * 2 m 母网格上同时满足:
      - S0 和 S1 中都不在楼内,且离两边的墙脚都 >= 2 m
      - 不在机动车道路面上(以后交通这一步会在路面上放车)
      - 离官方清单里的树干 >= 2 m(以后植被这一步会放树)
    每区随机抽 1500 点(种子固定)
  * 所以这套点是"行人可能站的室外位置",与论文仰角扫描的点集不同,
    S0 的结果不会与论文数字逐一相等;它只用于版本之间的对比

求解(子命令 run):与仰角扫描相同的设置(FastSolver,2e6 采样,max_depth 4,
  绕射全开),仰角 10/30/50/70°,方位 -154°。每个 (版本, 种子, 仰角) 一个文件,
  已存在的文件自动跳过,可中断续跑。
  噪声基准 = 同一场景换随机种子重跑(S0 种子 42 vs 43)。

比较(子命令 compare A B [--noise C]):
  * 逐点配对差:CL、lgDS、lgASA、lgZSA、XPR 的 |B - A| 中位数
  * 均值差、LOS 概率差、机制功率占比
  * 相关距离(analyze_elev_sweep.one(),含可信性闸门):R1+R2 合并、R3 单独
  * 与噪声基准对比:|Δ| 超过噪声 2 倍才算这一步"有影响"(事先定的判据)

【项目索引】
  所属    场景逐步改进的验证(2026-11-25 新建)
  论文    暂未用;将支撑"楼高 / 屋顶 / 植被 / 交通"各自影响的敏感性分析
  输入    xml/Paris1/、xml/Paris1_bdtopo/ 的场景与网格;trees/les_arbres_paris1.json
  输出    results/validation/points.npz
          results/validation/{版本}_s{种子}_el{仰角}.npz(字段同仰角扫描)
          results/validation/compare_{B}_vs_{A}.txt
  依赖    fast_solver.FastSolver;analyze_elev_sweep.one;bdtopo_buildings.read_ply / proj
  运行    python validation.py points
          python validation.py run S0 --seed 42      每个版本约 2 小时(18,000 次求解)
          python validation.py compare S0_s42 S1_s42 --noise S0_s43
          python validation.py compare S1_s42 S2_s42 --noise S0_s43 --noise-base S0_s42
  状态    在用
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import sys
import json
import time
import argparse

import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT)
from bdtopo_buildings import read_ply, proj       # noqa: E402

OUT = os.path.join(ROOT, "results", "validation")
SCENES = {
    "S0": os.path.join(ROOT, "xml", "Paris1", "Paris1_sionna.xml"),
    "S1": os.path.join(ROOT, "xml", "Paris1_bdtopo", "Paris1_bdtopo_sionna.xml"),
    "S2": os.path.join(ROOT, "xml", "Paris1_bdtopo_s2", "Paris1_bdtopo_s2_sionna.xml"),
}
CENTERS = [(-380.0, -600.0), (600.0, 260.0), (-200.0, 500.0)]
HALF, STEP, N_PER = 200.0, 2.0, 1500
SEED_PTS = 2025
ELEVS = [10.0, 30.0, 50.0, 70.0]
AZ, FREQ, PROXY, SAMPLES = -154.0, 2e9, 20.0, 2_000_000
MIN_WALL, MIN_TREE = 2.0, 2.0
MOTOR = ["primary", "secondary", "tertiary", "residential", "service", "unclassified"]


# ================================================================ 点集
def _tris(path):
    V, F = read_ply(path)
    return V[np.array([f[:3] for f in F if len(f) >= 3])]


def _mark_inside(X, Y, T2):
    """规则网格 (X, Y 为一维坐标) 上落在任一三角形(水平投影)内的格点 -> 布尔 [ny, nx]"""
    m = np.zeros((len(Y), len(X)), bool)
    x0, dx, y0 = X[0], X[1] - X[0], Y[0]
    for t in T2:
        lo, hi = t.min(0), t.max(0)
        i0 = max(0, int(np.ceil((lo[0] - x0) / dx))); i1 = min(len(X) - 1, int(np.floor((hi[0] - x0) / dx)))
        j0 = max(0, int(np.ceil((lo[1] - y0) / dx))); j1 = min(len(Y) - 1, int(np.floor((hi[1] - y0) / dx)))
        if i1 < i0 or j1 < j0:
            continue
        gx, gy = np.meshgrid(X[i0:i1 + 1], Y[j0:j1 + 1])
        a, b, c = t
        w1 = (b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])
        w2 = (c[0] - b[0]) * (gy - b[1]) - (c[1] - b[1]) * (gx - b[0])
        w3 = (a[0] - c[0]) * (gy - c[1]) - (a[1] - c[1]) * (gx - c[0])
        inn = ((w1 >= 0) & (w2 >= 0) & (w3 >= 0)) | ((w1 <= 0) & (w2 <= 0) & (w3 <= 0))
        m[j0:j1 + 1, i0:i1 + 1] |= inn
    return m


def _foot_tree(T, zmax=0.5, step=0.25):
    """墙三角形里两端都贴地(z < zmax)的边,加密成点,建 KD 树(用于"离墙脚距离")"""
    pts = []
    for t in T:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if a[2] < zmax and b[2] < zmax:
                L = np.linalg.norm(b[:2] - a[:2])
                k = max(1, int(np.ceil(L / step)))
                pts.append(a[:2] + (b[:2] - a[:2]) * (np.arange(k + 1) / k)[:, None])
    return cKDTree(np.vstack(pts))


def make_points():
    """生成固定点集并保存;已存在则拒绝覆盖"""
    fn = os.path.join(OUT, "points.npz")
    if os.path.exists(fn):
        print("points.npz 已存在,固定点集不重新生成(要重做请先手动删除)")
        return
    os.makedirs(OUT, exist_ok=True)
    M0 = os.path.join(ROOT, "xml", "Paris1", "meshes")
    M1 = os.path.join(ROOT, "xml", "Paris1_bdtopo", "meshes")
    print("读网格…", flush=True)
    # 原场景的室内判定:所有 buildings 网格里的近水平三角(屋顶;彩色分组里也有屋顶)
    roof0 = np.vstack([_tris(os.path.join(M0, f)) for f in os.listdir(M0) if "buildings" in f])
    n = np.cross(roof0[:, 1] - roof0[:, 0], roof0[:, 2] - roof0[:, 0])
    roof0 = roof0[np.abs(n[:, 2]) > 0.95 * np.maximum(np.linalg.norm(n, axis=1), 1e-12)]
    wall0 = _tris(os.path.join(M0, "map_10_osm_buildings-wall.ply"))
    roof1 = _tris(os.path.join(M1, "bdtopo_roofs.ply"))
    wall1 = _tris(os.path.join(M1, "bdtopo_walls.ply"))
    road = np.vstack([_tris(os.path.join(M0, "map_10_osm_roads_%s.ply" % r)) for r in MOTOR])
    F0, F1 = _foot_tree(wall0), _foot_tree(wall1)
    trees = json.load(open(os.path.join(ROOT, "trees", "les_arbres_paris1.json"), encoding="utf-8"))
    TT = cKDTree(proj([r["geo_point_2d"]["lon"] for r in trees],
                      [r["geo_point_2d"]["lat"] for r in trees]))

    rng = np.random.default_rng(SEED_PTS)
    PTS, REG, STAT = [], [], []
    for ri, (cx, cy) in enumerate(CENTERS):
        X = np.arange(cx - HALF, cx + HALF + 1e-9, STEP)
        Y = np.arange(cy - HALF, cy + HALF + 1e-9, STEP)
        sel = lambda T: T[(T[:, :, 0].max(1) >= X[0]) & (T[:, :, 0].min(1) <= X[-1])
                          & (T[:, :, 1].max(1) >= Y[0]) & (T[:, :, 1].min(1) <= Y[-1])][:, :, :2]
        in0 = _mark_inside(X, Y, sel(roof0))
        in1 = _mark_inside(X, Y, sel(roof1))
        onr = _mark_inside(X, Y, sel(road))
        gx, gy = np.meshgrid(X, Y)
        G = np.c_[gx.ravel(), gy.ravel()]
        d0, d1, dt = F0.query(G)[0], F1.query(G)[0], TT.query(G)[0]
        ok = (~in0.ravel()) & (~in1.ravel()) & (d0 >= MIN_WALL) & (d1 >= MIN_WALL)
        st = dict(grid=len(G), out0=int((~in0.ravel() & (d0 >= MIN_WALL)).sum()),
                  out_both=int(ok.sum()))
        ok &= ~onr.ravel()
        st["not_road"] = int(ok.sum())
        ok &= dt >= MIN_TREE
        st["not_tree"] = int(ok.sum())
        P = G[ok]
        P = P[rng.permutation(len(P))[:N_PER]]
        PTS.append(P); REG.append(np.full(len(P), ri)); STAT.append(st)
        print("  R%d (%.0f, %.0f): 母网格 %d -> S0 室外 %d -> 两场景都室外 %d -> 去路面 %d"
              " -> 离树 >= 2 m %d -> 抽 %d"
              % (ri + 1, cx, cy, st["grid"], st["out0"], st["out_both"], st["not_road"],
                 st["not_tree"], len(P)), flush=True)
    np.savez(fn, px=np.concatenate([p[:, 0] for p in PTS]),
             py=np.concatenate([p[:, 1] for p in PTS]), region=np.concatenate(REG),
             centers=np.array(CENTERS), stats=json.dumps(STAT), seed=SEED_PTS)
    print("已保存", fn)


def load_points():
    f = np.load(os.path.join(OUT, "points.npz"))
    return np.c_[f["px"], f["py"]], np.asarray(f["region"], int)


# ================================================================ 求解
def run(scene, seed, elevs):
    from fast_solver import FastSolver
    P, reg = load_points()
    S = FastSolver(SCENES[scene], freq_hz=FREQ, proxy_km=PROXY, samples=SAMPLES,
                   edge_diffraction=True, seed=seed)
    print("%s 种子 %d:%d 点 x %d 仰角" % (scene, seed, len(P), len(elevs)), flush=True)
    for el in elevs:
        fn = os.path.join(OUT, "%s_s%d_el%02.0f.npz" % (scene, seed, el))
        if os.path.exists(fn):
            print("  %s 已存在,跳过" % os.path.basename(fn), flush=True)
            continue
        rows, pdps, apss = [], [], []
        t0 = time.perf_counter()
        for i, (x, y) in enumerate(P):
            g, pd, ap = S.lsp(S.solve([x, y, 1.5], el, AZ))
            rows.append(g); pdps.append(pd); apss.append(ap)
            if (i + 1) % 500 == 0:
                e = time.perf_counter() - t0
                print("    %s el %.0f  %5d/%d  %.1f min(剩约 %.1f min)"
                      % (scene, el, i + 1, len(P), e / 60, e / (i + 1) * (len(P) - i - 1) / 60),
                      flush=True)
        ks = sorted({k for r in rows for k in r})
        out = {k: np.array([float(r.get(k, np.nan)) for r in rows]) for k in ks}
        np.savez_compressed(fn, px=P[:, 0], py=P[:, 1], region=reg, elev=el, azim=AZ,
                            samples=SAMPLES, seed=seed, scene=scene,
                            pdp=np.stack(pdps), aps=np.stack(apss), **out)
        print("  已保存 %s(%.1f min)" % (os.path.basename(fn), (time.perf_counter() - t0) / 60),
              flush=True)
    del S


# ================================================================ 比较
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True), ("asa_deg", "lgASA", True),
        ("zsa_deg", "lgZSA", True), ("xpr_db", "XPR", False)]
MECH = ["mech_los", "mech_specular", "mech_diffuse", "mech_diffraction", "mech_refraction"]


def _load(tag, el):
    fn = os.path.join(OUT, "%s_el%02.0f.npz" % (tag, el))
    return np.load(fn) if os.path.exists(fn) else None


def _val(f, key, lg):
    x = np.asarray(f[key], float)
    return np.log10(np.maximum(x, 1e-3)) if lg else x


def compare(A, B, noise=None, noise_base=None):
    nb = noise_base or A        # 噪声 = |noise - noise_base|;默认与 A 相比(仅当 A 与 noise 是同一场景时才对)
    from analyze_elev_sweep import one
    lines = []
    pr = lambda s="": (print(s), lines.append(s))
    pr("比较 %s(新)vs %s(基准)%s" % (B, A, ";噪声基准 %s vs %s" % (noise, nb) if noise else ""))
    pr("判据:|Δ| > 2 × 噪声 记为 ★(有影响)")
    for el in ELEVS:
        fa, fb = _load(A, el), _load(B, el)
        fn_ = _load(noise, el) if noise else None
        fnb = _load(nb, el) if noise else None
        if fa is None or fb is None:
            pr("\n仰角 %.0f°:缺数据,跳过" % el)
            continue
        P = np.c_[fa["px"], fa["py"]]; reg = np.asarray(fa["region"], int)
        assert np.allclose(P, np.c_[fb["px"], fb["py"]]), "点集不一致"
        losA, losB = np.asarray(fa["mech_los"]) > 1e-9, np.asarray(fb["mech_los"]) > 1e-9
        pr("\n" + "=" * 100)
        pr("仰角 %.0f°" % el)
        pr("=" * 100)
        row = "LOS 概率 [%]   " + "   ".join(
            "R%d %.1f -> %.1f" % (r + 1, 100 * losA[reg == r].mean(), 100 * losB[reg == r].mean())
            for r in np.unique(reg))
        if fn_ is not None:
            ln = np.asarray(fn_["mech_los"]) > 1e-9
            row += "   (噪声:LOS 判定翻转 %.2f%% 的点)" % (100 * (ln != (np.asarray(fnb["mech_los"]) > 1e-9)).mean())
        pr(row)
        pr("  LOS 判定翻转:%.1f%% 的点(新旧场景之间)" % (100 * (losA != losB).mean()))

        pr("\n逐点配对差(两场景都是 NLOS 的点),|Δ| 中位数:")
        both = ~losA & ~losB
        for key, lab, lg in LSPS:
            a, b = _val(fa, key, lg), _val(fb, key, lg)
            m = both & np.isfinite(a) & np.isfinite(b)
            d = np.median(np.abs(b[m] - a[m]))
            s = "  %-6s 新旧 %.3f   均值 %.3f -> %.3f" % (lab, d, np.mean(a[m]), np.mean(b[m]))
            if fn_ is not None:
                c = _val(fn_, key, lg)
                mn = m & np.isfinite(c)
                cb = _val(fnb, key, lg)
                mn = m & np.isfinite(c) & np.isfinite(cb)
                dn = np.median(np.abs(c[mn] - cb[mn]))
                s += "   噪声 %.3f   %s" % (dn, "★" if d > 2 * dn else "")
            pr(s)

        pr("\n机制功率占比(全部点平均):")
        for k in MECH:
            if k in fa and k in fb:
                pr("  %-18s %.3f -> %.3f" % (k, np.nanmean(fa[k]), np.nanmean(fb[k])))

        pr("\n相关距离 d_corr [m](R1+R2 合并 / R3 单独;状态按各自场景判定;— = 未过闸门)")
        for grp, rs in (("R1+R2", (0, 1)), ("R3", (2,))):
            g = np.isin(reg, rs)
            for state in ("NLOS", "LOS"):
                out = []
                tags = [(A, fa, losA), (B, fb, losB)]
                if fn_ is not None:
                    tags.append((noise, fn_, np.asarray(fn_["mech_los"]) > 1e-9))
                for key, lab, lg in LSPS:
                    vals = []
                    for _, f, los in tags:
                        st = g & (~los if state == "NLOS" else los)
                        x = _val(f, key, lg)
                        s = st & np.isfinite(x)
                        dc = one(P[s], reg[s], x[s])[0] if s.sum() >= 400 else np.nan
                        vals.append("%.1f" % dc if np.isfinite(dc) else "—")
                    out.append("%s %s" % (lab, "/".join(vals)))
                pr("  %-6s %-5s %s" % (grp, state, "   ".join(out)))
        pr("  (每项依次为 %s%s)" % ("/".join([A, B]), "/" + noise if noise else ""))
    fn = os.path.join(OUT, "compare_%s_vs_%s.txt" % (B, A))
    open(fn, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n已写入", fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("points")
    r = sub.add_parser("run"); r.add_argument("scene", choices=sorted(SCENES))
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--elevs", type=float, nargs="*", default=ELEVS)
    c = sub.add_parser("compare"); c.add_argument("A"); c.add_argument("B")
    c.add_argument("--noise", default=None)
    c.add_argument("--noise-base", default=None, help="噪声基准的配对版本,默认 A;A 不是噪声场景时必须给,例 S0_s42")
    a = ap.parse_args()
    if a.cmd == "points":
        make_points()
    elif a.cmd == "run":
        run(a.scene, a.seed, a.elevs)
    else:
        compare(a.A, a.B, a.noise, a.noise_base)

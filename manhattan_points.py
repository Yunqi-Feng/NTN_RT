# -*- coding: utf-8 -*-
"""曼哈顿 map_11 正式扫描的固定点集:三个 400 × 400 m 区域,规则对齐巴黎 validation.py

巴黎的做法(validation.py make_points):三个 400 × 400 m 区域,2 m 母网格,室外、离墙 ≥ 2 m、
不在机动车道、离树干 ≥ 2 m,每区随机抽 1500 点(正式扫描用每区前 1000 点)。
曼哈顿照搬,区别:
  * 只有一个场景(巴黎要求 S0、S1 两个场景都室外);
  * 室内判定用竖直向上的射线(1.5 m 高处向上被挡 = 楼内或悬挑下方,一并排除),
    离墙判定用 1.5 m 高处 8 个水平方向 2 m 射线(同 manhattan_cenni.py);
  * 车道判定同 manhattan_cenni.py:OSM 车行道中心线 ± 半宽 + 1 m;
  * 场景里没有树,不做离树干判定(假设;以后加树时再按树干位置剔点);
  * 区域整体必须在中心区内(离建筑外包矩形边界 ≥ 300 m,边缘检查见 scene_audit/edge_check_real.py)。

区域按形态选(子命令 scan):中心区内 50 m 步长滑动 400 × 400 m 窗,5 m 网格竖直向下打射线得楼顶高度图,
每窗统计覆盖率、楼高均值 / p90、≥ 60 m 面积占比;材质占比用 parts.npz 的楼块代表点按足迹面积加权。
三类:
  HR  高楼区:≥ 60 m 覆盖面积占比最大的窗;
  CI  铸铁中层区:castiron(铸铁立面,LPC 记录)面积占比最大的窗;
  LR  低层密集区:覆盖率 ≥ 中心区窗中位数的窗里,楼高均值最低者。
按 HR → CI → LR 贪心选取,互不重叠。
★ 2026-12-08 用户改为按 Stewart & Oke 2012 的局地气候区(LCZ,Table 2/3)定区,见 scene_audit/lcz_classify.py:
  曼哈顿中心区只有 LCZ 1(紧凑高层)和 LCZ 2(紧凑中层);上面形态法选出的 CI、LR 都属 LCZ 2。
  正式点集改用 REGIONS(LCZ 1 唯一一个六项全达标且不重叠的窗;LCZ 2 两个最居中且互不重叠的窗)。
  形态法的旧点集改名 points_morph_superseded_20261208.npz 保留,不再使用。scan 子命令仍保留,只作形态参考。

【项目索引】
  所属    2. 正式扫描(曼哈顿)
  输入    xml/Manhattan_map11/、results/manhattan_scene_Manhattan_map11/parts.npz、osm/osm/map_11.osm
  输出    results/manhattan_formal/{scan.txt, scan.npz, points.npz, points.txt, points_map.png}
  依赖    sionna.rt、mitsuba、manhattan_cenni(场景路径、车道判定)、bdtopo_buildings.read_ply、matplotlib
  运行    python -I manhattan_points.py scan      (约 1 min)
          python -I manhattan_points.py points    (固定点集;已存在则拒绝覆盖)
          python -I manhattan_points.py plot
  状态    2026-12-08 新建;同日改为 LCZ 定区(REGIONS)
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import sys
import glob
import json
import argparse
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT)
import manhattan_cenni as MC                   # noqa: E402

OUT = os.path.join(ROOT, "results", "manhattan_formal")
HALF, STEP, MIN_WALL = 200.0, 2.0, 2.0
N_PER, SEED_PTS = 1500, 2026
CORE_D = 300.0
GRID_H, WIN_STEP, TALL = 5.0, 50.0, 60.0
NAMES = {"HR": "高楼区", "CI": "铸铁中层区", "LR": "低层密集区",
         "LCZ1": "LCZ 1 紧凑高层", "LCZ2a": "LCZ 2 紧凑中层 a", "LCZ2b": "LCZ 2 紧凑中层 b"}
REGIONS = [("LCZ1", (-498.0, -431.0)), ("LCZ2a", (202.0, -181.0)), ("LCZ2b", (-198.0, 519.0))]
lines = []


def pr(s=""):
    print(s, flush=True); lines.append(s)


def scene():
    import sionna.rt as rt
    from bdtopo_buildings import read_ply
    ms = rt.load_scene(MC.SCENE).mi_scene
    V = np.vstack([read_ply(p)[0] for pat in ("walls_*.ply", "roofs.ply") for p in glob.glob(os.path.join(MC.MESH, pat))])
    return ms, (V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), V[:, 1].max())


def caster(ms):
    import mitsuba as mi

    def hit(O, D, tmax):
        out_v, out_t = [], []
        for s in range(0, len(O), 200_000):
            o, d = O[s:s + 200_000], D[s:s + 200_000]
            r = mi.Ray3f(mi.Point3f(*[mi.Float(np.ascontiguousarray(o[:, k], np.float32)) for k in range(3)]),
                         mi.Vector3f(*[mi.Float(np.ascontiguousarray(d[:, k], np.float32)) for k in range(3)]))
            r.maxt = tmax
            si = ms.ray_intersect(r)
            out_v.append(np.array(si.is_valid(), bool)); out_t.append(np.array(si.t))
        return np.concatenate(out_v), np.concatenate(out_t)
    return hit


def latlon(x, y):
    lat0, lon0 = np.load(MC.PARTS)["origin"]
    MD = 6378137.0 * np.pi / 180.0
    return lat0 + y / MD, lon0 + x / (MD * np.cos(np.radians(lat0)))


def cmd_scan():
    os.makedirs(OUT, exist_ok=True)
    ms, (X0, X1, Y0, Y1) = scene()
    hit = caster(ms)
    cx0, cx1, cy0, cy1 = X0 + CORE_D, X1 - CORE_D, Y0 + CORE_D, Y1 - CORE_D
    xs = np.arange(cx0 + GRID_H / 2, cx1, GRID_H)
    ys = np.arange(cy0 + GRID_H / 2, cy1, GRID_H)
    gx, gy = np.meshgrid(xs, ys)
    O = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, 1000.0)]
    v, t = hit(O, np.tile([0, 0, -1.0], (len(O), 1)), 2000.0)
    H = np.where(v, 1000.0 - t, 0.0).reshape(gx.shape)
    H[H < 2.0] = 0.0                            # 地面、路面、植被地被
    pa = np.load(MC.PARTS)
    R, A, M = pa["rep"], pa["area"], pa["mat"]
    win = []
    for wx in np.arange(cx0 + HALF, cx1 - HALF + 1e-6, WIN_STEP):
        for wy in np.arange(cy0 + HALF, cy1 - HALF + 1e-6, WIN_STEP):
            m = (np.abs(gx - wx) <= HALF) & (np.abs(gy - wy) <= HALF)
            h = H[m]; cov = h > 0
            k = (np.abs(R[:, 0] - wx) <= HALF) & (np.abs(R[:, 1] - wy) <= HALF)
            ak = A[k].sum()
            sh = {c: float(A[k & (M == c)].sum() / ak) if ak > 0 else 0.0 for c in ("glass", "castiron", "brick", "concrete", "metal")}
            win.append(dict(x=float(wx), y=float(wy), cov=float(cov.mean()), hmean=float(h[cov].mean()),
                            hp90=float(np.percentile(h[cov], 90)), tall=float((h >= TALL).mean()), **sh))
    covmed = np.median([w["cov"] for w in win])

    def overl(a, b):
        return abs(a["x"] - b["x"]) < 2 * HALF and abs(a["y"] - b["y"]) < 2 * HALF
    rules = [("HR", lambda w: w["tall"], True), ("CI", lambda w: w["castiron"], True),
             ("LR", lambda w: (-w["hmean"] if w["cov"] >= covmed else -1e9), True)]
    chosen = []
    for key, f, _ in rules:
        cand = sorted([w for w in win if not any(overl(w, c) for _, c in chosen)], key=f, reverse=True)
        chosen.append((key, cand[0]))
    pr("中心区(离建筑外包矩形 ≥ %.0f m):x %.0f…%.0f、y %.0f…%.0f m;滑窗 %d 个,覆盖率中位 %.2f"
       % (CORE_D, cx0, cx1, cy0, cy1, len(win), covmed))
    pr("  %-4s %-10s %8s %8s %14s %6s %8s %7s %6s %7s %7s %7s %7s" % (
        "区", "", "中心 x", "中心 y", "lat, lon", "覆盖", "楼高均值", "楼高p90", "≥60m", "glass", "铸铁", "brick", "混凝土"))
    for key, w in chosen:
        la, lo = latlon(w["x"], w["y"])
        pr("  %-4s %-10s %8.0f %8.0f %7.4f,%8.4f %6.2f %8.1f %7.1f %6.2f %7.2f %7.2f %7.2f %7.2f" % (
            key, NAMES[key], w["x"], w["y"], la, lo, w["cov"], w["hmean"], w["hp90"], w["tall"],
            w["glass"], w["castiron"], w["brick"], w["concrete"]))
    allw = {k: np.array([w[k] for w in win]) for k in win[0]}
    pr("对照:全部滑窗的 覆盖 %.2f–%.2f,楼高均值 %.0f–%.0f m,≥60m 占比 %.2f–%.2f,铸铁 %.2f–%.2f"
       % (allw["cov"].min(), allw["cov"].max(), allw["hmean"].min(), allw["hmean"].max(),
          allw["tall"].min(), allw["tall"].max(), allw["castiron"].min(), allw["castiron"].max()))
    np.savez(os.path.join(OUT, "scan.npz"), H=H, xs=xs, ys=ys, core=np.array([cx0, cx1, cy0, cy1]),
             keys=[k for k, _ in chosen], centers=np.array([[w["x"], w["y"]] for _, w in chosen]),
             win=json.dumps(win))
    open(os.path.join(OUT, "scan.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def cmd_points():
    fn = os.path.join(OUT, "points.npz")
    if os.path.exists(fn):
        print("points.npz 已存在,固定点集不重新生成(要重做请先手动删除)"); return
    keys, centers = [k for k, _ in REGIONS], np.array([c for _, c in REGIONS])
    ms, _ = scene()
    hit = caster(ms)
    T, hw = MC.carriageway_tree()
    rng = np.random.default_rng(SEED_PTS)
    PTS, REG, STAT = [], [], []
    for ri, ((cx, cy), key) in enumerate(zip(centers, keys)):
        X = np.arange(cx - HALF, cx + HALF + 1e-9, STEP)
        Y = np.arange(cy - HALF, cy + HALF + 1e-9, STEP)
        gx, gy = np.meshgrid(X, Y)
        G = np.c_[gx.ravel(), gy.ravel()]
        O = np.c_[G, np.full(len(G), 1.5)]
        ok = ~hit(O, np.tile([0, 0, 1.0], (len(G), 1)), 2000.0)[0]
        st = dict(grid=len(G), outdoor=int(ok.sum()))
        for a in np.arange(8) * np.pi / 4:
            idx = np.flatnonzero(ok)
            ok[idx] &= ~hit(O[idx], np.tile([np.cos(a), np.sin(a), 0.0], (len(idx), 1)), MIN_WALL)[0]
        st["wall2m"] = int(ok.sum())
        for i in np.flatnonzero(ok):
            q = T.query_ball_point(G[i], 7.0)
            if q and np.any(np.linalg.norm(T.data[q] - G[i], axis=1) <= hw[q] + 1.0):
                ok[i] = False
        st["not_road"] = int(ok.sum())
        P = G[ok]
        P = P[rng.permutation(len(P))[:N_PER]]
        PTS.append(P); REG.append(np.full(len(P), ri)); STAT.append(st)
        pr("  R%d %s %s (%.0f, %.0f):母网格 %d → 室外 %d → 离墙 ≥ 2 m %d → 去车道 %d → 抽 %d"
           % (ri + 1, key, NAMES[key], cx, cy, st["grid"], st["outdoor"], st["wall2m"], st["not_road"], len(P)))
    np.savez(fn, px=np.concatenate([p[:, 0] for p in PTS]), py=np.concatenate([p[:, 1] for p in PTS]),
             region=np.concatenate(REG), centers=centers, keys=keys, stats=json.dumps(STAT), seed=SEED_PTS)
    open(os.path.join(OUT, "points.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("已保存", fn)


def cmd_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    sc = np.load(os.path.join(OUT, "scan.npz"))
    H, xs, ys = sc["H"], sc["xs"], sc["ys"]
    fig, ax = plt.subplots(figsize=(9, 8.5))
    im = ax.imshow(np.where(H > 0, H, np.nan), origin="lower", cmap="viridis",
                   extent=[xs[0] - 2.5, xs[-1] + 2.5, ys[0] - 2.5, ys[-1] + 2.5], vmin=0, vmax=150)
    plt.colorbar(im, ax=ax, label="building top height [m] (clipped at 150)")
    pf = os.path.join(OUT, "points.npz")
    P = np.load(pf) if os.path.exists(pf) else None
    cols = ["tab:red", "tab:orange", "tab:cyan"]
    for ri, ((cx, cy), key) in enumerate(zip([c for _, c in REGIONS], [k for k, _ in REGIONS])):
        ax.add_patch(Rectangle((cx - HALF, cy - HALF), 2 * HALF, 2 * HALF, fill=False, ec=cols[ri], lw=2))
        ax.text(cx - HALF + 8, cy + HALF - 30, "R%d %s" % (ri + 1, key), color=cols[ri], fontsize=12, weight="bold")
        if P is not None:
            m = P["region"] == ri
            ax.plot(P["px"][m][:1000], P["py"][m][:1000], ".", ms=1.5, color=cols[ri])
    ax.set_xlabel("x [m] (east)"); ax.set_ylabel("y [m] (north)")
    ax.set_title("Manhattan map_11 core: regions and fixed UE set (first 1000 per region)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "points_map.png"), dpi=130)
    print("已保存", os.path.join(OUT, "points_map.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "points", "plot"])
    a = ap.parse_args()
    {"scan": cmd_scan, "points": cmd_points, "plot": cmd_plot}[a.cmd]()

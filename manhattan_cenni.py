# -*- coding: utf-8 -*-
"""曼哈顿(Manhattan_map11)按 Cenni et al. 2026 的设定做对照:我们的设定 vs Cenni 的设定,逐步拆分

Cenni et al.(IEEE TAP 2026,博洛尼亚 UniBo RT,S/C 频段手持)的设定:
  墙 / 屋顶:一种"等效材料" εr 5、σ 0.01 S/m(不按楼区分),S 0.4
  地面(含路面):εr 5、σ 0.01 S/m,S 0.5(密集城区;车辆按占地比例折进地面 S)
  方向图:单瓣 ((1 + cos ψ_R)/2)^α_R,α_R = 2(= Sionna DirectivePattern(2))
  反射用半空间 Fresnel 系数;没有穿楼透射(表 III 只有反射、绕射、散射)
  Kx 未报 → 保持 0.1;车辆、植被不建几何
我们的设定(BASE):按楼 ITU 材质(砖 / 混凝土 / 玻璃 / 金属,0.5 / 0.03 / 0.01 m 厚板)、
  屋顶混凝土 0.2 m、地面 medium_dry_ground、路面 asphalt_concrete,S 0.3、Lambertian、Kx 0.1,透射开。

累积阶梯(每一步在上一步基础上只改一项,相邻两步之差 = 该项的效应,各步之和 = 总差):
  BASE   我们的设定
  NOREF  + 关透射(Cenni 无穿楼路径)
  MAT    + 墙 / 屋顶 / 地面全部换成 εr 5、σ 0.01,厚 10 m(≈ 半空间 Fresnel;σ 0.01 时 10 m 往返衰减 > 140 dB)
  SCAT   + S:墙 / 屋顶 0.4、地面 0.5
  CENNI  + 方向图:全部 DirectivePattern(α_R 2)  = Cenni 设定
噪声基准:BASE 换种子(43)。

点集(points,只生成一次):Manhattan_map11 建筑外包矩形内、离边界 ≥ 300 m 的中心区(边缘检查:
  中心区假 LOS ≤ 0.3%),随机撒点,保留 UE 高 1.5 m 处向上无遮挡、水平 8 方向 2 m 内无墙、
  不在机动车道路面上(车道中线 ± 半宽 + 1 m,OSM highway 车行类,宽度表同 manhattan_scene.py)。
  方位:仿 Cenni 6 个方位(间隔 60°),每点分到一个 {26, 86, 146, 206, 266, 326}°(轮流),
  所以按仰角汇总的统计是 6 方位的平均。所有配置同点同方位,逐点配对。

每点指标:lsp() 的 CL(dual 和,比较时 +3.01 dB)、DS、ASA、ZSA、XPR、机制 / 材质功率占比;
  另算 K(只对有且仅有一条 LOS 径的点):K_dual(2x2 功率和)、K_RR(两端 RHCP 共极化)、
  K_RV(卫星 RHCP、UE 垂直线极化,= Cenni 手持用例的极化组合)。权重同 microgrid.rx_weights。

【项目索引】
  所属    2. 求解器与参数标定(与 Cenni 2026 的设定对照,曼哈顿)
  输入    xml/Manhattan_map11/、osm/osm/map_11.osm(车道)、results/manhattan_scene_Manhattan_map11/parts.npz(原点)
  输出    results/manhattan_cenni/points.npz、{配置}_s{种子}_el{仰角}.npz、compare.txt
  依赖    fast_solver.FastSolver、sionna.rt(DirectivePattern)、mitsuba
  运行    python -I manhattan_cenni.py points
          python -I manhattan_cenni.py test
          python -I manhattan_cenni.py run BASE NOREF MAT SCAT CENNI [--seed 42] [--n 1500]
          python -I manhattan_cenni.py compare
  状态    2026-12-08 新建;同日全量跑完,结果见 results/manhattan_cenni/compare.txt;
          同日查明 BASE 的透射是空壳楼假象,改以 NOREF 为基线(compare 里的 '总*' 行)
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import sys
import time
import glob
import ctypes
import argparse
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT)

SCENE = os.path.join(ROOT, "xml", "Manhattan_map11", "Manhattan_map11_sionna.xml")
MESH = os.path.join(ROOT, "xml", "Manhattan_map11", "meshes")
OSM = os.path.join(ROOT, "osm", "osm", "map_11.osm")
PARTS = os.path.join(ROOT, "results", "manhattan_scene_Manhattan_map11", "parts.npz")
OUT = os.path.join(ROOT, "results", "manhattan_cenni")
FREQ, PROXY, SAMPLES = 2e9, 20.0, 2_000_000
ELEVS = [10, 30, 50, 70, 90]
AZS6 = [26.0, 86.0, 146.0, 206.0, 266.0, 326.0]
CORE_D, N_PTS, SEED_PTS = 300.0, 1500, 2026
LADDER = ["BASE", "NOREF", "MAT", "SCAT", "CENNI"]
GROUND = ("ground", "vegetation_ground", "asphalt")
EPS_C, SIG_C, THICK_C = 5.0, 0.01, 10.0
S_WALL_C, S_GND_C, ALPHA_C = 0.4, 0.5, 2
# 车行类(manhattan_scene.STREET_HW 去掉 pedestrian)与默认宽度(同 manhattan_scene.ROAD_W)
VEH_W = {"motorway": 12, "motorway_link": 7, "trunk": 12, "trunk_link": 7, "primary": 10, "primary_link": 7,
         "secondary": 9, "secondary_link": 6, "tertiary": 8, "tertiary_link": 6, "residential": 7,
         "unclassified": 7, "living_street": 5, "service": 4}
DUAL = 10 * np.log10(2.0)          # cl_db 是 2x2 四项功率和 → +3.01 dB(见 memory cl-definition-offset)


def keep_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def fnum(v):
    try:
        return float(str(v).split()[0])
    except Exception:
        return None


# ================================================================ 点集
def carriageway_tree():
    lat0, lon0 = np.load(PARTS)["origin"]
    MD = 6378137.0 * np.pi / 180.0
    CL = np.cos(np.radians(lat0))
    nodes, pts, hw = {}, [], []
    for ev, el in ET.iterparse(OSM):
        if el.tag == "node":
            nodes[el.get("id")] = (float(el.get("lon")), float(el.get("lat")))
        elif el.tag == "way":
            t = {c.get("k"): c.get("v") for c in el if c.tag == "tag"}
            h = t.get("highway")
            if h in VEH_W and t.get("area") != "yes" and t.get("tunnel") not in ("yes", "building_passage", "covered") \
                    and (fnum(t.get("layer")) or 0) >= 0 and t.get("bridge") in (None, "no") and t.get("covered") != "yes":
                ll = np.array([nodes[c.get("ref")] for c in el if c.tag == "nd" and c.get("ref") in nodes])
                if len(ll) >= 2:
                    Q = np.c_[(ll[:, 0] - lon0) * MD * CL, (ll[:, 1] - lat0) * MD]
                    w = fnum(t.get("width")) or VEH_W[h]
                    for a, b in zip(Q[:-1], Q[1:]):
                        n = max(int(np.ceil(np.linalg.norm(b - a) / 0.5)), 1)
                        s = np.linspace(0, 1, n + 1)[:, None]
                        pts.append(a + s * (b - a)); hw.append(np.full(n + 1, 0.5 * w))
            el.clear()
    return cKDTree(np.vstack(pts)), np.concatenate(hw)


def cmd_points():
    import mitsuba as mi
    import sionna.rt as rt
    from bdtopo_buildings import read_ply
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, "points.npz")
    if os.path.exists(fn):
        print("points.npz 已存在,不重新生成(固定点集)"); return
    ms = rt.load_scene(SCENE).mi_scene
    V = np.vstack([read_ply(p)[0] for pat in ("walls_*.ply", "roofs.ply") for p in glob.glob(os.path.join(MESH, pat))])
    X0, Y0, X1, Y1 = V[:, 0].min(), V[:, 1].min(), V[:, 0].max(), V[:, 1].max()

    def hit(O, D, tmax):
        r = mi.Ray3f(mi.Point3f(*[mi.Float(np.ascontiguousarray(O[:, k], np.float32)) for k in range(3)]),
                     mi.Vector3f(*[mi.Float(np.ascontiguousarray(D[:, k], np.float32)) for k in range(3)]))
        r.maxt = tmax
        return np.array(ms.ray_intersect(r).is_valid(), bool)

    rng = np.random.default_rng(SEED_PTS)
    C = np.c_[rng.uniform(X0 + CORE_D, X1 - CORE_D, 60000), rng.uniform(Y0 + CORE_D, Y1 - CORE_D, 60000)]
    O = np.c_[C, np.full(len(C), 1.5)]
    ok = ~hit(O, np.tile([0, 0, 1.0], (len(C), 1)), 2000.0)
    n_up = int(ok.sum())
    for a in np.arange(8) * np.pi / 4:
        ok &= ~hit(O, np.tile([np.cos(a), np.sin(a), 0.0], (len(C), 1)), 2.0)
    n_wall = int(ok.sum())
    T, hw = carriageway_tree()
    on_road = np.zeros(len(C), bool)
    for i in np.flatnonzero(ok):
        q = T.query_ball_point(C[i], 7.0)
        if q:
            d = np.linalg.norm(T.data[q] - C[i], axis=1)
            on_road[i] = bool(np.any(d <= hw[q] + 1.0))
    ok &= ~on_road
    sel = np.flatnonzero(ok)[:N_PTS]
    P = C[sel]
    az = np.array([AZS6[i % 6] for i in range(len(P))])
    np.savez(fn, P=P, az=az, extent=np.array([X0, X1, Y0, Y1]), core_d=CORE_D, seed=SEED_PTS)
    print("候选 %d:向上无遮挡 %d,2 m 内无墙 %d,不在车道上 %d;取前 %d 个"
          % (len(C), n_up, n_wall, int(ok.sum()), len(P)))
    print("中心区 x %.0f…%.0f、y %.0f…%.0f m;每个方位 %s 点"
          % (X0 + CORE_D, X1 - CORE_D, Y0 + CORE_D, Y1 - CORE_D, np.unique(az, return_counts=True)[1]))


# ================================================================ 配置
def make_solver(tag, seed=42):
    from fast_solver import FastSolver
    from sionna.rt import DirectivePattern
    S = FastSolver(SCENE, freq_hz=FREQ, proxy_km=PROXY, samples=SAMPLES, edge_diffraction=True, seed=seed)
    lvl = LADDER.index(tag)
    mats = {o.radio_material.name: o.radio_material for o in S.scene.objects.values()}
    bld = sorted(n for n in mats if n.startswith("wall_") or n == "roof")
    gnd = [n for n in GROUND if n in mats]
    if lvl >= 1:
        S.cfg["refraction"] = False
    for n in bld + gnd:
        m = mats[n]
        if lvl >= 2:
            m.frequency_update_callback = None
            m.relative_permittivity = EPS_C
            m.conductivity = SIG_C
            m.thickness = THICK_C
        if lvl >= 3:
            m.scattering_coefficient = S_WALL_C if n in bld else S_GND_C
        if lvl >= 4:
            m.scattering_pattern = DirectivePattern(alpha_r=ALPHA_C)

    def f(x):
        return float(np.array(x).ravel()[0])
    desc = []
    for n in sorted(mats):
        m = mats[n]
        sp = m.scattering_pattern
        desc.append("%s εr %.2f σ %.4g d %.2f S %.2f Kx %.2f %s" % (
            n, f(m.relative_permittivity), f(m.conductivity), f(m.thickness), f(m.scattering_coefficient),
            f(m.xpd_coefficient), type(sp).__name__ + ("(%d)" % sp.alpha_r if hasattr(sp, "alpha_r") else "")))
    print("[%s] 透射 %s;材质:\n    %s" % (tag, S.cfg["refraction"], "\n    ".join(desc)), flush=True)
    return S


def rx_weights(L):
    """同 microgrid.rx_weights:由 LOS 径的 2x2 增益定 RHCP 收发权重(i = 卫星端,j = UE 端)"""
    s = np.sign(np.real(L[1, 1] / L[0, 0]))
    return np.array([1.0, 1j * s]) / np.sqrt(2), np.array([1.0, -1j]) / np.sqrt(2)


def kdb(num, den):
    if den <= 0:
        return 80.0
    return float(np.clip(10 * np.log10(max(num, 1e-300) / den), -60, 80))


def point_metrics(S, d):
    g = S.lsp(d)[0]
    los = (d["inter"] == 0).all(axis=0) if d["P"].size else np.zeros(0, bool)
    g["n_los"] = float(los.sum())
    if los.sum() == 1:
        A, P = d["A"], d["P"]
        wr, wt = rx_weights(A[:, :, np.flatnonzero(los)[0]])
        rr = np.abs(np.einsum("i,ijp,j->p", wr, A, wt)) ** 2
        rv = np.abs(np.einsum("i,ip->p", wr, A[:, 0, :])) ** 2       # UE 端只取 V 口
        g["k_dual"] = kdb(P[los].sum(), P[~los].sum())
        g["k_rr"] = kdb(rr[los].sum(), rr[~los].sum())
        g["k_rv"] = kdb(rv[los].sum(), rv[~los].sum())
    return g


def load_points():
    f = np.load(os.path.join(OUT, "points.npz"))
    return f["P"], f["az"]


def cmd_run(tags, seed, n):
    keep_awake()
    P, AZ = load_points()
    P, AZ = P[:n], AZ[:n]
    for tag in tags:
        todo = [el for el in ELEVS if not os.path.exists(os.path.join(OUT, "%s_s%d_el%02d.npz" % (tag, seed, el)))]
        if not todo:
            print("[%s s%d] 全部已存在,跳过" % (tag, seed)); continue
        S = make_solver(tag, seed)
        for el in todo:
            fn = os.path.join(OUT, "%s_s%d_el%02d.npz" % (tag, seed, el))
            rows, t0 = [], time.perf_counter()
            for i in range(len(P)):
                rows.append(point_metrics(S, S.solve([P[i, 0], P[i, 1], 1.5], float(el), float(AZ[i]))))
                if (i + 1) % 250 == 0:
                    e = time.perf_counter() - t0
                    print("    %s s%d el %d  %d/%d  %.1f min(本仰角剩约 %.1f min)"
                          % (tag, seed, el, i + 1, len(P), e / 60, e / (i + 1) * (len(P) - i - 1) / 60), flush=True)
            ks = sorted({k for r in rows for k in r})
            out = {k: np.array([float(r.get(k, np.nan)) for r in rows]) for k in ks}
            np.savez_compressed(fn, px=P[:, 0], py=P[:, 1], az=AZ, elev=el, seed=seed, tag=tag, **out)
            print("  已保存 %s(%.1f min)" % (os.path.basename(fn), (time.perf_counter() - t0) / 60), flush=True)
        del S


def cmd_test():
    """每个配置:材质核对 + 6 点 × (10°, 90°) 的单次耗时与 ΔCL(相对 BASE)"""
    P, AZ = load_points()
    ids = np.arange(0, len(P), len(P) // 6)[:6]
    base = {}
    for tag in LADDER:
        S = make_solver(tag)
        for el in (10, 90):
            t0 = time.perf_counter()
            r = [point_metrics(S, S.solve([P[i, 0], P[i, 1], 1.5], float(el), float(AZ[i]))) for i in ids]
            dt = (time.perf_counter() - t0) / len(ids)
            cl = np.array([x["cl_db"] for x in r]) + DUAL
            if tag == "BASE":
                base[el] = cl
            print("  %-5s %2d°  %.2f s/次  CL %s  ΔCL %s  K_rv %s" % (
                tag, el, dt, np.round(cl, 1), np.round(cl - base[el], 1),
                [round(x.get("k_rv", np.nan), 1) for x in r]), flush=True)
        del S


# ================================================================ 比较
def boot_ci(x, rng, n=1000):
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return np.nan, np.nan
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(n)])
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def cmd_compare(seed=42):
    rng = np.random.default_rng(1)
    L = []

    def pr(s=""):
        print(s, flush=True); L.append(s)

    def ld(tag, s, el):
        fn = os.path.join(OUT, "%s_s%d_el%02d.npz" % (tag, s, el))
        return dict(np.load(fn)) if os.path.exists(fn) else None

    pr("曼哈顿 Manhattan_map11 中心区:我们的设定 vs Cenni 2026 设定(累积阶梯);CL 已 +3.01 dB(单极化口径)")
    pr("LOS = 有且仅有一条直射径;K 只在 LOS 点上统计(中位数);lgDS = log10(DS / 1 s) 的均值")
    for el in ELEVS:
        D = {t: ld(t, seed, el) for t in LADDER}
        nz = ld("BASE", 43, el)
        if D["BASE"] is None:
            continue
        pr("\n" + "=" * 100 + "\n仰角 %d°(%d 点,6 方位平均)\n" % (el, len(D["BASE"]["cl_db"])) + "=" * 100)
        pr("  %-6s %6s %9s %9s %9s %8s %7s %7s %8s %8s %8s %8s"
           % ("配置", "LOS%", "CL中位", "CL_LOS", "CL_NLOS", "σ_NLOS", "lgDS", "ZSA°", "K_rv", "K_rr", "K_dual", "散射占比"))
        for t in LADDER:
            d = D[t]
            if d is None:
                pr("  %-6s 未跑" % t); continue
            cl = d["cl_db"] + DUAL
            los = d["n_los"] == 1
            lg = np.log10(d["ds_ns"] * 1e-9)
            pr("  %-6s %6.1f %9.1f %9.1f %9.1f %8.1f %7.2f %7.1f %8.1f %8.1f %8.1f %8.2f" % (
                t, 100 * los.mean(), np.nanmedian(cl), np.nanmedian(cl[los]) if los.any() else np.nan,
                np.nanmedian(cl[~los]), np.nanstd(cl[~los]), np.nanmean(lg), np.nanmedian(d["zsa_deg"]),
                np.nanmedian(d["k_rv"][los]) if "k_rv" in d and los.any() else np.nan,
                np.nanmedian(d["k_rr"][los]) if "k_rr" in d and los.any() else np.nan,
                np.nanmedian(d["k_dual"][los]) if "k_dual" in d and los.any() else np.nan,
                np.nanmean(d["mech_diffuse"])))
        pr("  逐点配对差(均值,括号为 bootstrap 95% CI);'步' = 与上一级之差,'总' = 与 BASE 之差;噪声 = BASE s43 − s42;"
           "'总*' = 与 NOREF 之差(NOREF = 关透射,2026-12-08 起为曼哈顿基线)")
        b = D["BASE"]
        rows = []
        if nz is not None:
            rows.append(("噪声", b, nz))
        for t0, t1 in zip(LADDER[:-1], LADDER[1:]):
            if D[t0] is not None and D[t1] is not None:
                rows.append(("步 %s" % t1, D[t0], D[t1]))
        if D["CENNI"] is not None:
            rows.append(("总 CENNI", b, D["CENNI"]))
            if D["NOREF"] is not None:      # 2026-12-08 起曼哈顿基线 = 关透射(楼是空壳),这一行是修正后的对照
                rows.append(("总*NOREF→CENNI", D["NOREF"], D["CENNI"]))
        for lab, a, c in rows:
            dcl = c["cl_db"] - a["cl_db"]
            dlg = np.log10(c["ds_ns"]) - np.log10(a["ds_ns"])
            lo, hi = boot_ci(dcl, rng)
            both = (a["n_los"] == 1) & (c["n_los"] == 1)
            dk = (c["k_rv"] - a["k_rv"])[both] if "k_rv" in a and "k_rv" in c else np.array([])
            pr("    %-15s ΔCL %+6.2f dB (%+.2f, %+.2f)  |ΔCL| 中位 %.2f  ΔlgDS %+6.3f  ΔK_rv(LOS 点)%+6.2f dB  ΔLOS%% %+5.1f"
               % (lab, np.nanmean(dcl), lo, hi, np.nanmedian(np.abs(dcl)), np.nanmean(dlg),
                  np.nanmean(dk) if dk.size else np.nan, 100 * ((c["n_los"] == 1).mean() - (a["n_los"] == 1).mean())))
    open(os.path.join(OUT, "compare.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["points", "test", "run", "compare"])
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=N_PTS)
    a = ap.parse_args()
    if a.cmd == "points":
        cmd_points()
    elif a.cmd == "test":
        cmd_test()
    elif a.cmd == "run":
        cmd_run(a.tags or LADDER, a.seed, a.n)
    else:
        cmd_compare(a.seed)

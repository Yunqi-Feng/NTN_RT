# -*- coding: utf-8 -*-
"""曼哈顿树冠衰减试点(S3 方案 A,与巴黎正式扫描的树做法相同;用户 2026-12-10 批准"Yes, run pilot")

场景与求解同正式扫描 MH(manhattan_formal_sweep.solver:透射关、2 GHz、20 km 代理、2e6 采样、max_depth 4、绕射全开),
每点求解时多取路径顶点,同一次求解出三个版本:
  MT0   不加树(应与正式扫描 MH 同点同种子一致,作回归核对)
  MT1   M1 椭球树冠(vegetation/nyc_tree_crowns.py:LiDAR 树顶 / 胸径拟合树高、异速冠半径、假设冠底)
  MT2   M2 LiDAR 包络树冠(crowns.npz 的 E:5x5 闭运算、扣楼外扩 1 m;离树干 <= 12 m、>= 最近树冠底、
        上限 = 最近树树高 + 2 m)
衰减:vegetation/tree_atten.py 的 CanopyTracer(逐段穿冠长度)+ Weissberger(有叶),只衰减已有路径,不加散射。
格子:种子 42 × 方位 71 / 206° × 仰角 10 / 30 / 70°(与材质检查同格),3000 点(每区 1000)。

子命令:
  grid      建树冠栅格 results/trees_nyc/canopy_grid.npz(CPU,约 1 分钟)
  test      5 个点:计时、MT0 与 MH 存盘对比
  run       6 格(约 2.5 h GPU),已存在的跳过
  analyze   MT1 / MT2 对 MT0 逐点配对;写 results/manhattan_trees/compare.txt

【项目索引】
  所属    10. 植被(曼哈顿 S3 试点)
  输入    results/trees_nyc/crowns.npz;xml/Manhattan_map11/;results/manhattan_formal/points.npz、MH_*.npz
  输出    results/manhattan_trees/{MT0,MT1,MT2,MTpaths}_s42_az{方位}_el{仰角}.npz、run.log、compare.txt
  依赖    manhattan_formal_sweep(solver、points、fname);manhattan_cenni(rx_weights、kdb);
          vegetation/tree_atten.py(CanopyTracer、attenuate、QZ);torch(GPU)
  运行    python -I manhattan_tree_pilot.py grid | test | run | analyze
  状态    2026-12-10 新建
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import sys
import time
import numpy as np

ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "vegetation"))
sys.stdout.reconfigure(encoding="utf-8")
import manhattan_cenni as MC                               # noqa: E402
import manhattan_formal_sweep as MF                        # noqa: E402

CROWNS = os.path.join(ROOT, "results", "trees_nyc", "crowns.npz")
GRID = os.path.join(ROOT, "results", "trees_nyc", "canopy_grid.npz")
OUT = os.path.join(ROOT, "results", "manhattan_trees")
CELLS = [(42, az, el) for el in (10.0, 30.0, 70.0) for az in (71.0, 206.0)]
MODELS = ["M1", "M2"]
VARS = {"MT0": None, "MT1": 0, "MT2": 1}
RES, QZ = 0.5, 0.25
NEAR_TREE, M2_CAP = 12.0, 2.0


def fname(var, seed, az, el):
    return os.path.join(OUT, "%s_s%d_az%03.0f_el%02.0f.npz" % (var, seed, az % 360, el))


# ================================================================ 树冠栅格
def grid():
    from scipy.spatial import cKDTree
    T = np.load(CROWNS)
    ok = T["ok"]
    tx, ty, H, zb, r = (T[k][ok].astype(float) for k in ("x", "y", "H", "zb", "r"))
    E = T["E"].astype(np.float32); B0 = T["bld"]; ex0 = float(T["x0"]); eres = float(T["res"])
    x0 = np.floor(tx.min() - 15); y0 = np.floor(ty.min() - 15)
    nx = int(np.ceil((tx.max() + 15 - x0) / RES)); ny = int(np.ceil((ty.max() + 15 - y0) / RES))
    print("树 %d 棵;栅格 %d x %d(%.0f x %.0f m)" % (len(tx), nx, ny, nx * RES, ny * RES), flush=True)
    lo = np.zeros((2, ny, nx), np.uint8); hi = np.zeros((2, ny, nx), np.uint8)
    B = np.zeros((ny, nx), bool)
    xx = x0 + (np.arange(nx) + 0.5) * RES
    kd = cKDTree(np.c_[tx, ty])
    for j0 in range(0, ny, 200):                              # M2 与楼掩码
        j1 = min(j0 + 200, ny)
        gx, gy = np.meshgrid(xx, y0 + (np.arange(j0, j1) + 0.5) * RES)
        c = np.clip(np.rint((gx - ex0) / eres).astype(int), 0, E.shape[1] - 1)
        rw = np.clip(np.rint((gy - ex0) / eres).astype(int), 0, E.shape[0] - 1)
        b = B0[rw, c]; B[j0:j1] = b
        dist, idx = kd.query(np.c_[gx.ravel(), gy.ravel()], distance_upper_bound=NEAR_TREE)
        near = np.isfinite(dist).reshape(gx.shape)
        idx = np.minimum(idx, len(tx) - 1).reshape(gx.shape)
        base = zb[idx]
        top = np.minimum(E[rw, c], H[idx] + M2_CAP)
        can = ~b & near & (top >= base) & (top >= 2.5)
        lo[1, j0:j1] = np.where(can, np.clip(np.rint(base / QZ), 1, 255), 0)
        hi[1, j0:j1] = np.where(can, np.clip(np.rint(top / QZ), 1, 255), 0)
    z0 = np.minimum(np.maximum(zb, 2.0), H - 0.5)              # M1 椭球(同巴黎 build_grid)
    cz, az = (z0 + H) / 2, (H - z0) / 2
    rr = np.clip(r, 0.5, None)
    L = np.full((ny, nx), np.inf, np.float32); U = np.full((ny, nx), -np.inf, np.float32)
    for k in range(len(tx)):
        i0 = max(int((tx[k] - rr[k] - x0) / RES), 0); i1 = min(int((tx[k] + rr[k] - x0) / RES) + 1, nx)
        j0 = max(int((ty[k] - rr[k] - y0) / RES), 0); j1 = min(int((ty[k] + rr[k] - y0) / RES) + 1, ny)
        gx, gy = np.meshgrid(xx[i0:i1], y0 + (np.arange(j0, j1) + 0.5) * RES)
        q = 1 - ((gx - tx[k]) ** 2 + (gy - ty[k]) ** 2) / rr[k] ** 2
        h = np.where(q > 0, az[k] * np.sqrt(np.maximum(q, 0)), -1)
        sl = (slice(j0, j1), slice(i0, i1))
        L[sl] = np.where(h >= 0, np.minimum(L[sl], cz[k] - h), L[sl])
        U[sl] = np.where(h >= 0, np.maximum(U[sl], cz[k] + h), U[sl])
    can = np.isfinite(L) & ~B & (U - L >= QZ)
    lo[0] = np.where(can, np.clip(np.rint(np.where(can, L, 0) / QZ), 1, 255), 0)
    hi[0] = np.where(can, np.clip(np.rint(np.where(can, U, 0) / QZ), 1, 255), 0)
    for m, nm in enumerate(MODELS):
        print("  %s 树冠格子 %.3f M(%.2f%% 的栅格),区间高度中位 %.1f m"
              % (nm, (hi[m] > 0).sum() / 1e6, 100 * (hi[m] > 0).mean(),
                 np.median((hi[m].astype(float) - lo[m])[hi[m] > 0]) * QZ), flush=True)
    os.makedirs(os.path.dirname(GRID), exist_ok=True)
    np.savez_compressed(GRID, lo=lo, hi=hi, x0=x0, y0=y0, res=RES, qz=QZ, models=MODELS)
    print("已写入", GRID)


# ================================================================ 求解
class Runner:
    def __init__(self, seed=42):
        import tree_atten as TA
        TA.GRID = GRID                                         # 用曼哈顿栅格(格式与巴黎相同)
        self.TA = TA
        self.S = MF.solver(seed)
        self.Tr = TA.CanopyTracer()
        assert self.Tr.nm == 2

    def metrics(self, d):
        """与 manhattan_formal_sweep.one 相同的指标(lsp + n_los + K)"""
        S = self.S
        g, pd, ap = S.lsp(d)
        los = (d["inter"] == 0).all(axis=0) if d["P"].size else np.zeros(0, bool)
        g["n_los"] = float(los.sum())
        if los.sum() == 1:
            A, P = d["A"], d["P"]
            wr, wt = MC.rx_weights(A[:, :, np.flatnonzero(los)[0]])
            rr = np.abs(np.einsum("i,ijp,j->p", wr, A, wt)) ** 2
            rv = np.abs(np.einsum("i,ip->p", wr, A[:, 0, :])) ** 2
            g["k_dual"] = MC.kdb(P[los].sum(), P[~los].sum())
            g["k_rr"] = MC.kdb(rr[los].sum(), rr[~los].sum())
            g["k_rv"] = MC.kdb(rv[los].sum(), rv[~los].sum())
        return g, pd, ap

    def cell(self, P, az, el, log_every=500, n=None):
        S, Tr, TA = self.S, self.Tr, self.TA
        P = P if n is None else P[:n]
        N = len(P)
        res = {v: ([], [], []) for v in VARS}
        L_los = np.full((2, N), np.nan); A_los = np.full((2, N), np.nan); A_mean = np.full((2, N), np.nan)
        dt = np.zeros(N)
        t0 = time.perf_counter()
        for i, (x, y) in enumerate(P):
            ta = time.perf_counter()
            ue = [float(x), float(y), 1.5]
            d = S.solve(ue, el, az, vertices=True)
            A = None
            if d["P"].size:
                L, A = Tr.lengths(ue, S._sat(ue, el, az), d["vert"], d["inter"])
                A_mean[:, i] = A @ (d["P"] / d["P"].sum())
                lp = np.where((d["inter"] == 0).all(axis=0))[0]
                if len(lp):
                    L_los[:, i] = L[:, lp[0]]; A_los[:, i] = A[:, lp[0]]
            for v, m in VARS.items():
                dd = d if (m is None or A is None) else TA.attenuate(d, A[m])
                g, pd, ap = self.metrics(dd)
                res[v][0].append(g); res[v][1].append(pd); res[v][2].append(ap)
            dt[i] = time.perf_counter() - ta
            if log_every and (i + 1) % log_every == 0:
                e = time.perf_counter() - t0
                print("    az %3.0f el %2.0f  %5d/%d  %.1f min(剩约 %.1f min)"
                      % (az, el, i + 1, N, e / 60, e / (i + 1) * (N - i - 1) / 60), flush=True)
        return res, (L_los, A_los, A_mean), dt

    def save(self, res, paths, P, reg, seed, az, el, dt):
        os.makedirs(OUT, exist_ok=True)
        for v, (rows, pdps, apss) in res.items():
            ks = sorted({k for r in rows for k in r})
            out = {k: np.array([float(r.get(k, np.nan)) for r in rows]) for k in ks}
            np.savez_compressed(fname(v, seed, az, el), px=P[:, 0], py=P[:, 1], region=reg, elev=el, azim=az,
                                samples=MC.SAMPLES, seed=seed, scene=v, base_scene="Manhattan_map11",
                                refraction=False, pdp=np.stack(pdps), aps=np.stack(apss), t_solve=dt, **out)
        L_los, A_los, A_mean = paths
        np.savez_compressed(fname("MTpaths", seed, az, el), models=MODELS, L_los=L_los, A_los=A_los,
                            A_mean=A_mean, region=reg, elev=el, azim=az, t_solve=dt)


def test():
    P, reg = MF.points()
    R = Runner()
    sel = np.array([0, 1, 1000, 2000, 2001])
    for el in (10.0, 30.0):
        az = 206.0
        res, paths, dt = R.cell(P[sel], az, el, log_every=0)
        ref = np.load(MF.fname(42, az, el))
        cl0 = np.array([r.get("cl_db", np.nan) for r in res["MT0"][0]])
        print("el %.0f:每点 %.2f s(中位);MT0 − MH cl_db 最大差 %.2e dB" %
              (el, np.median(dt), np.nanmax(np.abs(cl0 - ref["cl_db"][sel]))))
        for k, i in enumerate(sel):
            print("   点 %4d 区 %d  LOS 穿冠 M1 %.1f m / M2 %.1f m;功率加权衰减 M1 %.2f / M2 %.2f dB;CL MT0/1/2 %.2f / %.2f / %.2f"
                  % (i, reg[i], paths[0][0, k], paths[0][1, k], paths[2][0, k], paths[2][1, k],
                     cl0[k], res["MT1"][0][k].get("cl_db", np.nan), res["MT2"][0][k].get("cl_db", np.nan)))


def run():
    P, reg = MF.points()
    R = Runner()
    t0 = time.time()
    for j, (seed, az, el) in enumerate(CELLS):
        if all(os.path.exists(fname(v, seed, az, el)) for v in list(VARS) + ["MTpaths"]):
            print("  az %.0f el %.0f 已存在,跳过" % (az, el), flush=True); continue
        res, paths, dt = R.cell(P, az, el)
        R.save(res, paths, P, reg, seed, az, el, dt)
        print("  已保存 az %03.0f el %02.0f(%.2f s/点);%d/%d,已用 %.1f h"
              % (az, el, dt.mean(), j + 1, len(CELLS), (time.time() - t0) / 3600), flush=True)
    print("DONE", flush=True)


# ================================================================ 分析
def analyze():
    L = []

    def pr(s=""):
        print(s, flush=True); L.append(s)

    LOG = {"ds_ns", "asa_deg", "zsa_deg"}
    keys = ["cl_db", "ds_ns", "asa_deg", "zsa_deg", "xpr_db", "k_dual", "k_rr", "mech_diffuse"]
    pr("曼哈顿树冠衰减试点(方案 A,有叶 Weissberger):MT1 = M1 椭球,MT2 = M2 LiDAR 包络;对 MT0(同一次求解不加树)逐点配对")
    pr("每格每区每状态:均值差(|Δ| 中位 / p90);ds/asa/zsa 为 log10 差;LOS = mech_los > 1e-9(树不改 LOS 判定)")
    for seed, az, el in CELLS:
        f0 = np.load(fname("MT0", seed, az, el))
        ref = np.load(MF.fname(seed, az, el))
        dref = np.abs(f0["cl_db"] - ref["cl_db"])
        pt = np.load(fname("MTpaths", seed, az, el))
        pr("\n  仰角 %.0f° 方位 %3.0f°   MT0 vs 正式扫描 MH:cl_db |Δ| 最大 %.2e dB" % (el, az, np.nanmax(dref)))
        reg = f0["region"]; los = f0["mech_los"] > 1e-9
        for g, nm in MF_REG.items():
            for st, sm in (("NLOS", ~los), ("LOS", los)):
                m = (reg == g) & sm
                if m.sum() < 20:
                    continue
                for v, mi in (("MT1", 0), ("MT2", 1)):
                    f1 = np.load(fname(v, seed, az, el))
                    s = []
                    for k in keys:
                        if k not in f1.files:
                            continue
                        a, b = f0[k][m], f1[k][m]
                        if k in LOG:
                            a, b = np.log10(a), np.log10(b)
                        dd = b - a
                        dd = dd[np.isfinite(dd)]
                        if len(dd) < 10:
                            continue
                        s.append("%s %+.2f(%.2f/%.2f)" % (k.replace("_db", "").replace("_ns", "").replace("_deg", ""),
                                                          dd.mean(), np.median(np.abs(dd)), np.percentile(np.abs(dd), 90)))
                    extra = ""
                    if st == "LOS":
                        Ll = pt["L_los"][mi][m]
                        extra = "  直射穿冠 >0 的点 %.1f%%,穿冠长中位 %.1f m" % (100 * np.mean(Ll > 0),
                                                                     np.median(Ll[Ll > 0]) if (Ll > 0).any() else 0)
                    pr("    %-6s %-4s n=%4d %s  %s%s" % (nm, st, m.sum(), v, "  ".join(s), extra))
    open(os.path.join(OUT, "compare.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


MF_REG = {0: "LCZ1", 1: "LCZ2a", 2: "LCZ2b"}

if __name__ == "__main__":
    {"grid": grid, "test": test, "run": run, "analyze": analyze}[sys.argv[1]]()

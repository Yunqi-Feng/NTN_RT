# -*- coding: utf-8 -*-
"""S3 第 3 步(方案 A,用户 2026-11-26 选定):RT 路径的树冠衰减后处理

做法:在 S2 场景(BD TOPO + LiDAR 屋顶)上照常做射线追踪(FastSolver,与 validation.py 相同设置
与种子),取出每条路径的交互点 UE -> v1 -> ... -> 卫星,对每一段算穿过树冠的长度 d,
按 Weissberger 修正指数衰减模型换成 dB,乘到该路径的复增益上,再算 LSP。树不产生新路径、
不散射,只衰减已有路径(这是方案 A 的定义,也是它的主要局限:树冠的散射能量被丢掉,
被树挡住的方向不会有"绕过树"的新路径)。

树冠模型(第 2 步的两个模型,统一成"每个 0.5 m 场景格子一段竖直区间 [lo, hi]"):
  M1      椭球(tree_crowns.py:异速关系冠半径、LiDAR 树顶、假设冠底);重叠处取区间并集的包络
  M1r07 / M1r14   冠半径 x0.7 / x1.4(第 2 步里最大的不确定性)
  M2      LiDAR MNH 包络(5x5 闭运算),非楼像素、离清单树 <= 12 m、包络 >= 最近树冠底;
          树冠占据 [冠底, 包络],包络上限 = 最近那棵树(修正后)树高 + 2 m
  树高异常修正:LiDAR 树顶比清单树高高出 > 10 m 的树(多半量到了旁边的楼或构筑物)改用清单树高。
  所有模型都扣掉 BD TOPO 楼内格子(折射路径会穿楼,楼内不能算树冠)。

衰减(f = 2 GHz,d 为一段路径穿过树冠的长度,逐段计算再求和):
  Weissberger:d <= 14 m 时 0.45 f^0.284 d(= 0.548 dB/m);14 < d <= 400 m 时 1.33 f^0.284 d^0.588
  有叶为主情形。落叶(leaf-off)敏感性:dB 乘 LEAF_OFF = 0.74 —— **假设**,依据是陆地移动卫星
  文献里"有叶比无叶衰减大约 35%"的说法(Goldhirsh & Vogel),出处未核实,只作敏感性。

输出版本(validation.py 的同格式文件,可直接 compare):
  S3M1 / S3M1r07 / S3M1r14 / S3M2         有叶
  S3M1off / S3M2off                        落叶
  文件名 results/validation/{版本}_s{种子}_el{仰角}.npz;另存 S3paths_s{种子}_el{仰角}.npz:
  每点每模型的 LOS 径穿冠长度与衰减、全部路径的功率加权平均衰减,用于与第 2 步(tree_los)核对。
  注意 mech_los 不变(LOS 径被衰减但仍在),所以 compare 的"LOS 翻转"恒为 0,
  树的影响要看 LOS 点的 CL 变化 —— 用本脚本的 summary 子命令。

【项目索引】
  所属    10. 植被(S3 第 3 步,方案 A)
  论文    暂未用
  输入    results/trees/crowns.npz;lidar/mnh/*.tif;bdtopo/bdtopo_batiment_paris1.geojson;
          xml/Paris1_bdtopo_s2/;results/validation/points.npz
  输出    results/trees/canopy_grid.npz(子命令 grid);
          results/validation/S3*_s{种子}_el*.npz(子命令 run);results/trees/tree_atten_summary.txt(summary)
  依赖    fast_solver.FastSolver(solve(..., vertices=True));validation(SCENES、点集、设置常量);
          vegetation/tree_crowns.py(mosaic、building_mask);scene_audit/lidar_roof_los.py(scene_to_pix);torch(GPU)
  运行    python vegetation/tree_atten.py grid            约 3-5 分钟(CPU)
          python vegetation/tree_atten.py test            几个点的计时与核对
          python vegetation/tree_atten.py check           不跑 RT:直射段穿冠长度 vs 第 2 步(全部 LOS 点)
          python vegetation/tree_atten.py run --seed 42   约 3 小时(GPU,18,000 次求解)
          python vegetation/tree_atten.py summary
  状态    2026-11-26 新建
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import sys, io, time, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scene_audit"))
sys.path.insert(0, os.path.join(ROOT, "vegetation"))
sys.stdout.reconfigure(encoding="utf-8")

TREES_OUT = os.path.join(ROOT, "results", "trees")
VAL = os.path.join(ROOT, "results", "validation")
GRID = os.path.join(TREES_OUT, "canopy_grid.npz")
RES, QZ = 0.5, 0.25                  # 格子 0.5 m;高度量化 0.25 m(uint8,上限 63.75 m)
                                     # 冠底/冠顶用四舍五入量化:floor/ceil 会把每个冠上下各撑开最多 0.25 m,
                                     # 10° 时每过一个冠边多算约 1.4 m(2026-11-26 实测 M2 偏长)
DS = 0.25                            # 射线采样步长 [m](三维长度)
NEAR_TREE, H_JUMP, M2_CAP = 12.0, 10.0, 2.0
MODELS = ["M1", "M1r07", "M1r14", "M2"]
F_GHZ, LEAF_OFF = 2.0, 0.74
VARIANTS = {"S3M1": ("M1", 1.0), "S3M1r07": ("M1r07", 1.0), "S3M1r14": ("M1r14", 1.0),
            "S3M2": ("M2", 1.0), "S3M1off": ("M1", LEAF_OFF), "S3M2off": ("M2", LEAF_OFF)}
CHUNK = 4_000_000                    # 每批采样点数(GPU 显存 4 GB,与 Sionna 共用)


def weissberger(d):
    """Weissberger 修正指数衰减 [dB],d 为树冠内长度 [m](可为 numpy 或 torch)"""
    k = F_GHZ ** 0.284
    lin = 0.45 * k * d
    if hasattr(d, "clamp"):
        import torch
        return torch.where(d <= 14.0, lin, 1.33 * k * d.clamp(min=1e-6) ** 0.588)
    return np.where(d <= 14.0, lin, 1.33 * k * np.maximum(d, 1e-6) ** 0.588)


# ================================================================ 树冠栅格
def build_grid():
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from tree_crowns import mosaic, building_mask
    from lidar_roof_los import scene_to_pix
    T = np.load(os.path.join(TREES_OUT, "crowns.npz"))
    ok = T["ok"]
    tx, ty, H, zb, r, Hi = (T[k][ok].astype(float) for k in ("x", "y", "H", "zb", "r", "H_inv"))
    bad = (Hi > 0) & (H > Hi + H_JUMP)
    H = np.where(bad, Hi, H)
    zb = np.minimum(zb, H - 1.0)
    print("树 %d 棵;LiDAR 树顶比清单高 > %.0f m 改用清单树高:%d 棵" % (len(tx), H_JUMP, bad.sum()), flush=True)
    x0 = np.floor(tx.min() - 15); y0 = np.floor(ty.min() - 15)
    nx = int(np.ceil((tx.max() + 15 - x0) / RES)); ny = int(np.ceil((ty.max() + 15 - y0) / RES))
    print("栅格 %d x %d(%.0f x %.0f m,%.1f M 格)" % (nx, ny, nx * RES, ny * RES, nx * ny / 1e6), flush=True)
    lo = np.zeros((len(MODELS), ny, nx), np.uint8)
    hi = np.zeros((len(MODELS), ny, nx), np.uint8)
    B = np.zeros((ny, nx), bool)

    # ---- M2 与楼内掩码(逐行块)
    M, e0, n0 = mosaic()
    NR, NC = M.shape
    bld = building_mask(M.shape, e0, n0)
    E = ndimage.grey_closing(M, size=5); del M
    kd = cKDTree(np.c_[tx, ty])
    xx = x0 + (np.arange(nx) + 0.5) * RES
    for j0 in range(0, ny, 200):
        j1 = min(j0 + 200, ny)
        gx, gy = np.meshgrid(xx, y0 + (np.arange(j0, j1) + 0.5) * RES)
        c, rw = scene_to_pix(gx, gy, e0, n0)
        c = np.rint(c).astype(int); rw = np.rint(rw).astype(int)
        inm = (c >= 0) & (c < NC) & (rw >= 0) & (rw < NR)
        c = np.clip(c, 0, NC - 1); rw = np.clip(rw, 0, NR - 1)
        b = bld[rw, c] & inm
        B[j0:j1] = b
        dist, idx = kd.query(np.c_[gx.ravel(), gy.ravel()], distance_upper_bound=NEAR_TREE)
        near = np.isfinite(dist).reshape(gx.shape)
        idx = np.minimum(idx, len(tx) - 1).reshape(gx.shape)
        base = zb[idx]
        top = np.minimum(E[rw, c], H[idx] + M2_CAP)
        can = inm & ~b & near & (top >= base) & (top >= 2.5)
        lo[3, j0:j1] = np.where(can, np.clip(np.rint(base / QZ), 1, 255), 0)
        hi[3, j0:j1] = np.where(can, np.clip(np.rint(top / QZ), 1, 255), 0)
    del E, bld

    # ---- M1 椭球(三种冠半径)
    for m, fr in ((0, 1.0), (1, 0.7), (2, 1.4)):
        z0 = np.minimum(np.maximum(zb, 2.0), H - 0.5)
        cz, az = (z0 + H) / 2, (H - z0) / 2
        rr = np.clip(r * fr, 0.5, None)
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
        lo[m] = np.where(can, np.clip(np.rint(np.where(can, L, 0) / QZ), 1, 255), 0)
        hi[m] = np.where(can, np.clip(np.rint(np.where(can, U, 0) / QZ), 1, 255), 0)
        del L, U
    for m, nm in enumerate(MODELS):
        print("  %-6s 树冠格子 %.2f M(%.1f%% 的栅格),区间高度中位 %.1f m"
              % (nm, (hi[m] > 0).sum() / 1e6, 100 * (hi[m] > 0).mean(),
                 np.median((hi[m].astype(float) - lo[m])[hi[m] > 0]) * QZ), flush=True)
    np.savez_compressed(GRID, lo=lo, hi=hi, x0=x0, y0=y0, res=RES, qz=QZ, models=MODELS,
                        n_h_fixed=int(bad.sum()))
    print("已写入", GRID)


# ================================================================ 路径穿冠长度(GPU)
class CanopyTracer:
    def __init__(self, device="cuda"):
        import torch
        self.t = torch
        f = np.load(GRID)
        self.dev = device
        lo, hi = f["lo"], f["hi"]
        self.nm, self.ny, self.nx = lo.shape
        self.x0, self.y0 = float(f["x0"]), float(f["y0"])
        self.lo = torch.from_numpy(lo.reshape(self.nm, -1)).to(device)
        self.hi = torch.from_numpy(hi.reshape(self.nm, -1)).to(device)
        has = hi > 0
        self.zlo = float(lo[has].min()) * QZ; self.zhi = float(hi.max()) * QZ
        self.xmax = self.x0 + self.nx * RES; self.ymax = self.y0 + self.ny * RES

    def lengths(self, ue, sat, vert, inter):
        """每条路径在各模型树冠内的 (总长 [nm, N], Weissberger dB [nm, N]);逐段算 dB 再求和"""
        torch = self.t
        D, N = inter.shape
        nint = (inter > 0).sum(axis=0)
        S, E, pid = [], [], []
        ue = np.asarray(ue, np.float32); sat = np.asarray(sat, np.float32)
        for k in range(D + 1):
            m = nint >= k
            if not m.any():
                break
            idx = np.where(m)[0]
            st = np.broadcast_to(ue, (len(idx), 3)) if k == 0 else vert[k - 1, idx]
            en = np.where((nint[idx] > k)[:, None], vert[min(k, D - 1), idx], sat)
            S.append(st); E.append(en); pid.append(idx)
        S = torch.from_numpy(np.concatenate(S).astype(np.float32)).to(self.dev)
        E = torch.from_numpy(np.concatenate(E).astype(np.float32)).to(self.dev)
        pid = torch.from_numpy(np.concatenate(pid).astype(np.int64)).to(self.dev)
        dv = E - S
        seglen = torch.linalg.norm(dv, dim=1)
        # 参数 t 裁剪到 z ∈ [zlo, zhi] 与栅格水平范围
        t0 = torch.zeros_like(seglen); t1 = torch.ones_like(seglen)
        for ax, a, b in ((2, self.zlo, self.zhi), (0, self.x0, self.xmax), (1, self.y0, self.ymax)):
            s0, dd = S[:, ax], dv[:, ax]
            par = dd.abs() < 1e-9
            ta = (a - s0) / torch.where(par, torch.ones_like(dd), dd)
            tb = (b - s0) / torch.where(par, torch.ones_like(dd), dd)
            inside = (s0 >= a) & (s0 <= b)
            t0 = torch.where(par, torch.where(inside, t0, torch.ones_like(t0)), torch.maximum(t0, torch.minimum(ta, tb)))
            t1 = torch.where(par, torch.where(inside, t1, torch.zeros_like(t1)), torch.minimum(t1, torch.maximum(ta, tb)))
        Lc = (t1 - t0).clamp(min=0) * seglen
        ns = torch.ceil(Lc / DS).long()
        nseg = len(seglen)
        segL = torch.zeros((self.nm, nseg), device=self.dev)
        live = torch.where(ns > 0)[0]
        if len(live):
            cum = torch.cumsum(ns[live], 0)
            # 按采样点数切批
            starts = [0]
            tot = int(cum[-1])
            for lim in range(CHUNK, tot, CHUNK):
                starts.append(int(torch.searchsorted(cum, torch.tensor(lim, device=self.dev))))
            starts.append(len(live))
            for a, b in zip(starts[:-1], starts[1:]):
                if b <= a:
                    continue
                sl = live[a:b]
                n = ns[sl]
                sid = torch.repeat_interleave(torch.arange(len(sl), device=self.dev), n)
                off = torch.cumsum(n, 0) - n
                kk = torch.arange(len(sid), device=self.dev) - off[sid]
                tt = t0[sl][sid] + (kk.float() + 0.5) * ((t1[sl] - t0[sl]) / n.float())[sid]
                p = S[sl][sid] + tt[:, None] * dv[sl][sid]
                ix = ((p[:, 0] - self.x0) / RES).long().clamp(0, self.nx - 1)
                iy = ((p[:, 1] - self.y0) / RES).long().clamp(0, self.ny - 1)
                cell = iy * self.nx + ix
                zq = p[:, 2] / QZ
                step = (Lc[sl] / n.float())[sid]
                for m in range(self.nm):
                    h = self.hi[m][cell].float()
                    ins = (h > 0) & (zq >= self.lo[m][cell].float()) & (zq <= h)
                    w = torch.zeros(len(sl), device=self.dev).index_add_(0, sid, step * ins)
                    segL[m, sl] = w
                del sid, off, kk, tt, p, ix, iy, cell, zq, step
        Lp = torch.zeros((self.nm, N), device=self.dev).index_add_(1, pid, segL)
        Ap = torch.zeros((self.nm, N), device=self.dev).index_add_(1, pid, weissberger(segL) * (segL > 0))
        return Lp.cpu().numpy(), Ap.cpu().numpy()


def attenuate(d, dB):
    """路径字典 d 的每条路径按 dB 衰减,返回新字典(只改 A 与 P)"""
    g = 10 ** (-dB / 20.0)
    e = dict(d)
    e["A"] = d["A"] * g
    e["P"] = d["P"] * g ** 2
    return e


# ================================================================ 求解
def _solver(seed):
    import validation as V
    from fast_solver import FastSolver
    return V, FastSolver(V.SCENES["S2"], freq_hz=V.FREQ, proxy_km=V.PROXY, samples=V.SAMPLES,
                         edge_diffraction=True, seed=seed)


def one_point(S, Tr, V, x, y, el):
    ue = [float(x), float(y), 1.5]
    d = S.solve(ue, el, V.AZ, vertices=True)
    sat = S._sat(ue, el, V.AZ)
    if d["P"].size == 0:
        return d, np.zeros((len(MODELS), 0)), np.zeros((len(MODELS), 0))
    L, A = Tr.lengths(ue, sat, d["vert"], d["inter"])
    return d, L, A


def test(seed=42):
    """几个点:计时;未衰减 LSP 与已存 S2_s42 一致;LOS 径穿冠长度与 tree_los(第 2 步)一致"""
    V, S = _solver(seed)
    Tr = CanopyTracer()
    P, reg = V.load_points()
    TL = np.load(os.path.join(TREES_OUT, "tree_los.npz"))
    rng = np.random.default_rng(3)
    for el in (10, 70):
        st = np.load(os.path.join(VAL, "S2_s42_el%02d.npz" % el))
        los = st["mech_los"] > 0
        ids = np.r_[rng.choice(np.where(los & (reg == 2))[0], 6, replace=False),
                    rng.choice(np.where(~los)[0], 3, replace=False)]
        for i in ids:
            t0 = time.perf_counter()
            d, L, A = one_point(S, Tr, V, P[i, 0], P[i, 1], el)
            t1 = time.perf_counter()
            g = S.lsp(d)[0]
            dcl = {nm: S.lsp(attenuate(d, A[m]))[0]["cl_db"] - g["cl_db"] for m, nm in enumerate(MODELS)}
            t2 = time.perf_counter()
            lp = np.where((d["inter"] == 0).all(axis=0))[0]
            lmsg = ""
            if len(lp):
                lmsg = "LOS 径 L: M1 %.1f (第2步 %.1f)  M2 %.1f (第2步 %.1f)" % (
                    L[0, lp[0]], TL["L_M1_el%d" % el][i], L[3, lp[0]], TL["L_M2_el%d" % el][i])
            print("el %2d 点 %4d %s 径 %6d  求解+穿冠 %.2f s  LSP x5 %.2f s  CL 复现 Δ %.3f dB  ΔCL %s  %s"
                  % (el, i, "LOS " if los[i] else "NLOS", d["n_full"], t1 - t0, t2 - t1,
                     g["cl_db"] - st["cl_db"][i],
                     " ".join("%s %.2f" % (k, v) for k, v in dcl.items()), lmsg), flush=True)


def check_geom():
    """不跑 RT:所有 S2 LOS 点的直射段(UE -> 卫星)穿冠长度,与第 2 步 tree_los 逐点比较"""
    import validation as V
    Tr = CanopyTracer()
    P, reg = V.load_points()
    TL = np.load(os.path.join(TREES_OUT, "tree_los.npz"))
    inter = np.zeros((1, 1), np.int32); vert = np.zeros((1, 1, 3), np.float32)
    for el in V.ELEVS:
        e, a = np.radians(el), np.radians(V.AZ)
        los = np.load(os.path.join(VAL, "S2_s42_el%02.0f.npz" % el))["mech_los"] > 0
        L = np.zeros((len(MODELS), len(P)))
        for i in np.where(los)[0]:
            ue = [P[i, 0], P[i, 1], 1.5]
            sat = [ue[0] + 2e4 * np.cos(e) * np.cos(a), ue[1] + 2e4 * np.cos(e) * np.sin(a), 1.5 + 2e4 * np.sin(e)]
            L[:, i] = Tr.lengths(ue, sat, vert, inter)[0][:, 0]
        for m, nm in ((0, "M1"), (1, "M1_r×0.7"), (2, "M1_r×1.4"), (3, "M2")):
            b = TL["L_%s_el%d" % (nm, int(el))]
            msg = []
            for g in range(3):
                k = los & (reg == g)
                both = k & ((L[m] > 0) | (b > 0))
                msg.append("R%d %.1f%% vs %.1f%%  中位长 %.1f vs %.1f m  逐点|差|中位 %.2f m" % (
                    g + 1, 100 * np.mean(L[m][k] > 0), 100 * np.mean(b[k] > 0),
                    np.median(L[m][k][L[m][k] > 0]) if (L[m][k] > 0).any() else 0,
                    np.median(b[k][b[k] > 0]) if (b[k] > 0).any() else 0,
                    np.median(np.abs(L[m] - b)[both]) if both.any() else 0))
            print("el %2.0f %-9s " % (el, nm) + " | ".join(msg), flush=True)


def run(seed, elevs):
    V, S = _solver(seed)
    Tr = CanopyTracer()
    P, reg = V.load_points()
    print("S3(S2 + 树冠后处理)种子 %d:%d 点 x %d 仰角;版本 %s"
          % (seed, len(P), len(elevs), " ".join(VARIANTS)), flush=True)
    for el in elevs:
        fns = {v: os.path.join(VAL, "%s_s%d_el%02.0f.npz" % (v, seed, el)) for v in VARIANTS}
        fpath = os.path.join(VAL, "S3paths_s%d_el%02.0f.npz" % (seed, el))
        if all(os.path.exists(f) for f in fns.values()) and os.path.exists(fpath):
            print("  仰角 %.0f 已存在,跳过" % el, flush=True)
            continue
        rows = {v: [] for v in VARIANTS}; pdps = {v: [] for v in VARIANTS}; apss = {v: [] for v in VARIANTS}
        nm = len(MODELS)
        L_los = np.full((nm, len(P)), np.nan); A_los = np.full((nm, len(P)), np.nan)
        A_mean = np.full((nm, len(P)), np.nan); cl0 = np.full(len(P), np.nan)
        t0 = time.perf_counter()
        for i, (x, y) in enumerate(P):
            d, L, A = one_point(S, Tr, V, x, y, el)
            if d["P"].size:
                w = d["P"] / d["P"].sum()
                A_mean[:, i] = A @ w
                lp = np.where((d["inter"] == 0).all(axis=0))[0]
                if len(lp):
                    L_los[:, i] = L[:, lp[0]]; A_los[:, i] = A[:, lp[0]]
                cl0[i] = S.lsp(d)[0]["cl_db"]
            for v, (mod, fac) in VARIANTS.items():
                m = MODELS.index(mod)
                g, pd, ap = S.lsp(attenuate(d, A[m] * fac) if d["P"].size else d)
                rows[v].append(g); pdps[v].append(pd); apss[v].append(ap)
            if (i + 1) % 500 == 0:
                e = time.perf_counter() - t0
                print("    el %.0f  %5d/%d  %.1f min(剩约 %.1f min)"
                      % (el, i + 1, len(P), e / 60, e / (i + 1) * (len(P) - i - 1) / 60), flush=True)
        for v in VARIANTS:
            ks = sorted({k for r in rows[v] for k in r})
            out = {k: np.array([float(r.get(k, np.nan)) for r in rows[v]]) for k in ks}
            np.savez_compressed(fns[v], px=P[:, 0], py=P[:, 1], region=reg, elev=el, azim=V.AZ,
                                samples=V.SAMPLES, seed=seed, scene=v, base_scene="S2",
                                pdp=np.stack(pdps[v]), aps=np.stack(apss[v]), **out)
        np.savez_compressed(fpath, models=MODELS, L_los=L_los, A_los=A_los, A_mean=A_mean, cl_s2=cl0,
                            region=reg, elev=el)
        print("  仰角 %.0f 已保存(%.1f min)" % (el, (time.perf_counter() - t0) / 60), flush=True)


# ================================================================ 汇总
def summary(seed=42):
    import validation as V
    buf = io.StringIO()

    def say(s=""):
        print(s, flush=True); buf.write(s + "\n")

    say("S3(方案 A:S2 路径 + 树冠衰减后处理)相对 S2_s%d;每格 R1 / R2 / R3" % seed)
    say("ΔCL = S3 − S2 [dB](正 = 更大损耗);LOS/NLOS 按 S2 的 mech_los 划分;落叶系数 %.2f 为假设" % LEAF_OFF)
    for el in V.ELEVS:
        fa = V._load("S2_s%d" % seed, el)
        fp = os.path.join(VAL, "S3paths_s%d_el%02.0f.npz" % (seed, el))
        if fa is None or not os.path.exists(fp):
            continue
        reg = np.asarray(fa["region"], int); los = np.asarray(fa["mech_los"]) > 1e-9
        pp = np.load(fp)
        say("\n" + "=" * 96 + "\n仰角 %.0f°   复现核对:重算 S2 与已存 S2_s%d 的 CL |差| 中位 %.4f dB"
            % (el, seed, np.nanmedian(np.abs(pp["cl_s2"] - fa["cl_db"]))))
        say("  %-9s %-5s | %-21s | %-21s | %-21s | %-21s | %-21s"
            % ("版本", "状态", "ΔCL 均值", "ΔCL p90", "ΔCL ≥3 dB %", "ΔlgDS 均值", "K(LOS 功率占比)变化"))
        for v in VARIANTS:
            fb = V._load("%s_s%d" % (v, seed), el)
            if fb is None:
                continue
            dcl = np.asarray(fb["cl_db"]) - np.asarray(fa["cl_db"])
            dds = np.log10(np.maximum(fb["ds_ns"], 1e-3)) - np.log10(np.maximum(fa["ds_ns"], 1e-3))
            dk = np.asarray(fb["mech_los"]) - np.asarray(fa["mech_los"])
            for stn, sm in (("LOS", los), ("NLOS", ~los)):
                cols = []
                for fn, x in ((np.nanmean, dcl), (lambda z: np.nanpercentile(z, 90) if np.isfinite(z).any() else np.nan, dcl),
                              (lambda z: 100 * np.nanmean(z >= 3), dcl), (np.nanmean, dds), (np.nanmean, dk)):
                    cols.append(" / ".join("%5.2f" % fn(x[sm & (reg == g)]) if (sm & (reg == g)).any() else "  —  "
                                           for g in range(3)))
                say("  %-9s %-5s | %-21s | %-21s | %-21s | %-21s | %-21s" % (v, stn, *cols))
        say("  LOS 径穿冠长度与第 2 步(tree_los,LOS 点)的核对:")
        TL = np.load(os.path.join(TREES_OUT, "tree_los.npz"))
        for m, nm in ((0, "M1"), (3, "M2")):
            a = pp["L_los"][m]; b = TL["L_%s_el%d" % (nm, int(el))]
            ok = np.isfinite(a) & los
            say("    %s  穿冠比例 本脚本 %.1f%% vs 第2步 %.1f%%;长度逐点 |差| 中位 %.2f m(穿冠者)"
                % (nm, 100 * np.mean(a[ok] > 0), 100 * np.mean(b[ok] > 0),
                   np.median(np.abs(a[ok] - b[ok])[(a[ok] > 0) | (b[ok] > 0)]) if ((a[ok] > 0) | (b[ok] > 0)).any() else 0))
    fn = os.path.join(TREES_OUT, "tree_atten_summary.txt")
    open(fn, "w", encoding="utf-8").write(buf.getvalue())
    say("\n已写入 " + fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("grid"); sub.add_parser("test"); sub.add_parser("check")
    r = sub.add_parser("run"); r.add_argument("--seed", type=int, default=42)
    r.add_argument("--elevs", type=float, nargs="*", default=[10.0, 30.0, 50.0, 70.0])
    s = sub.add_parser("summary"); s.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.cmd == "grid":
        build_grid()
    elif a.cmd == "test":
        test()
    elif a.cmd == "check":
        check_geom()
    elif a.cmd == "run":
        run(a.seed, a.elevs)
    else:
        summary(a.seed)

# -*- coding: utf-8 -*-
"""正式扫描重跑(方案见 plan_formal_sweep.md,用户 2026-11-29 批准写脚本与基准测试)

最终场景 S2(BD TOPO 楼高 + LiDAR 屋顶,散射基线 S = 0.3 Lambertian)上,
8 个方位 x 8 个仰角(10-80°)+ 90°,每次求解在线做树冠后处理(方案 A),一次求解出三个版本:
  S2     不加树(对照)
  S3M1   椭球树冠,有叶
  S3M2   LiDAR 包络树冠,有叶
求解设置与 validation.py 完全相同(FastSolver,2e6 采样,max_depth 4,绕射全开,20 km 代理)。

点集:固定验证点集 results/validation/points.npz 每区前 1000 点(R1、R2、R3,共 3000 点),
  是 1500 点集的嵌套子集;每个 (方位, 仰角) 用同一组点。
方位:26, 71, 116, 161, 206, 251, 296, 341°(场景坐标,从 +x 逆时针)。206° = 论文 / 验证集的 −154°。
  71/161/251/341 离主街走向 66°/156° 各 5°("沿街");26/116/206/296 离对角 21°/111° 各 5°("对角")。
噪声对照:206° 换种子 43。

子命令:
  reuse            206° 的 10/30/50/70°(种子 42)从验证集已有的 S2 / S3M1 / S3M2 结果切片复用,不重跑
  bench            基准测试:206°/30° 的 100 点回归核对(应与复用文件一致)+ 各仰角计时、80°/90° 显存
  run --stage 1    10/30/50/70° x 8 方位(种子 42)+ 206° 种子 43
  run --stage 2    20/40/60/80° x 8 方位 + 206°/90° + 206° 种子 43(20/40/60/80°)
  run --azims .. --elevs .. --seed ..   任意子集
  status           列出已完成 / 未完成的格子
已存在的文件自动跳过,可中断续跑。

【项目索引】
  所属    5. LSP 与 38.811 对比;6. 相关距离;4. LOS 概率(正式扫描,取代 run_elev_sweep.py + run_axis_c.py)
  论文    将替换 fig09、fig12-21、fig26、fig27 的数据
  输入    xml/Paris1_bdtopo_s2/;results/validation/points.npz;results/trees/canopy_grid.npz;
          复用:results/validation/{S2,S3M1,S3M2,S3paths}_s42_el{10,30,50,70}.npz
  输出    results/formal/{S2,S3M1,S3M2}_s{种子}_az{方位}_el{仰角}.npz(字段同 validation.py)
          results/formal/S3paths_s{种子}_az{方位}_el{仰角}.npz(LOS 径穿冠长度与衰减、功率加权平均衰减)
          results/formal/bench.txt
  依赖    fast_solver.FastSolver;validation(点集、设置);vegetation/tree_atten.py(CanopyTracer、attenuate)
  运行    D:\\Anaconda\\envs\\sionna\\python.exe run_formal_sweep.py reuse | bench | run --stage 1 | status
  规模    第 1 阶段 96,000 次求解,第 2 阶段 111,000 次;每次约 0.5-1.0 s(以 bench 实测为准)
  状态    2026-11-29 新建
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import sys
import time
import argparse
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vegetation"))
sys.stdout.reconfigure(encoding="utf-8")
import validation as V                                     # noqa: E402

OUT = os.path.join(ROOT, "results", "formal")
AZIMS = [26.0, 71.0, 116.0, 161.0, 206.0, 251.0, 296.0, 341.0]
AZ_REF = 206.0                       # = −154°
ELEVS_1 = [10.0, 30.0, 50.0, 70.0]
ELEVS_2 = [20.0, 40.0, 60.0, 80.0]
N_SUB = 1000
VARIANTS = {"S2": None, "S3M1": "M1", "S3M2": "M2"}
TREE_MODELS = ["M1", "M2"]


# ================================================================ 点集与文件名
def subset_index():
    """固定验证点集里每区前 N_SUB 个点的下标(嵌套子集)"""
    _, reg = V.load_points()
    return np.concatenate([np.flatnonzero(reg == r)[:N_SUB] for r in np.unique(reg)])


def points():
    P, reg = V.load_points()
    idx = subset_index()
    return P[idx], reg[idx], idx


def fname(var, seed, az, el):
    return os.path.join(OUT, "%s_s%d_az%03.0f_el%02.0f.npz" % (var, seed, az % 360, el))


def cell_done(seed, az, el):
    return all(os.path.exists(fname(v, seed, az, el)) for v in list(VARIANTS) + ["S3paths"])


def stage_cells(stage):
    """(种子, 方位, 仰角) 列表,仰角优先排序:中途停下时已完成的仰角是完整的 8 方位"""
    if stage == 1:
        els, extra = ELEVS_1, []
    else:
        els, extra = ELEVS_2, [(42, AZ_REF, 90.0)]
    cells = []
    for el in els:
        cells += [(42, az, el) for az in AZIMS]
        cells.append((43, AZ_REF, el))
    return cells + extra


# ================================================================ 求解
class Runner:
    def __init__(self, seed):
        from fast_solver import FastSolver
        import tree_atten as TA
        self.TA = TA
        self.seed = seed
        self.S = FastSolver(V.SCENES["S2"], freq_hz=V.FREQ, proxy_km=V.PROXY, samples=V.SAMPLES,
                            edge_diffraction=True, seed=seed)
        Tr = TA.CanopyTracer()
        keep = [TA.MODELS.index(m) for m in TREE_MODELS]       # 只做 M1、M2 两个模型的穿冠
        Tr.lo, Tr.hi, Tr.nm = Tr.lo[keep], Tr.hi[keep], len(keep)
        self.Tr = Tr

    def cell(self, P, az, el, log_every=500, tag=""):
        """对点集 P 在 (az, el) 求解;返回 {版本: (rows, pdps, apss)}、穿冠数组、逐点耗时"""
        S, Tr, TA = self.S, self.Tr, self.TA
        n, nm = len(P), len(TREE_MODELS)
        res = {v: ([], [], []) for v in VARIANTS}
        L_los = np.full((nm, n), np.nan); A_los = np.full((nm, n), np.nan)
        A_mean = np.full((nm, n), np.nan)
        dt = np.zeros(n)
        t0 = time.perf_counter()
        for i, (x, y) in enumerate(P):
            ta = time.perf_counter()
            ue = [float(x), float(y), 1.5]
            d = S.solve(ue, el, az, vertices=True)
            if d["P"].size:
                L, A = Tr.lengths(ue, S._sat(ue, el, az), d["vert"], d["inter"])
                w = d["P"] / d["P"].sum()
                A_mean[:, i] = A @ w
                lp = np.where((d["inter"] == 0).all(axis=0))[0]
                if len(lp):
                    L_los[:, i] = L[:, lp[0]]; A_los[:, i] = A[:, lp[0]]
            for v, mod in VARIANTS.items():
                if mod is None or not d["P"].size:
                    dd = d
                else:
                    dd = TA.attenuate(d, A[TREE_MODELS.index(mod)])
                g, pd, ap = S.lsp(dd)
                res[v][0].append(g); res[v][1].append(pd); res[v][2].append(ap)
            dt[i] = time.perf_counter() - ta
            if log_every and (i + 1) % log_every == 0:
                e = time.perf_counter() - t0
                print("    %s az %3.0f el %2.0f  %5d/%d  %.1f min(剩约 %.1f min)"
                      % (tag, az, el, i + 1, n, e / 60, e / (i + 1) * (n - i - 1) / 60), flush=True)
        return res, (L_los, A_los, A_mean), dt

    def save(self, res, paths, P, reg, az, el, dt):
        os.makedirs(OUT, exist_ok=True)
        for v, (rows, pdps, apss) in res.items():
            ks = sorted({k for r in rows for k in r})
            out = {k: np.array([float(r.get(k, np.nan)) for r in rows]) for k in ks}
            np.savez_compressed(fname(v, self.seed, az, el), px=P[:, 0], py=P[:, 1], region=reg,
                                elev=el, azim=az, samples=V.SAMPLES, seed=self.seed, scene=v,
                                base_scene="S2", pdp=np.stack(pdps), aps=np.stack(apss), **out)
        L_los, A_los, A_mean = paths
        cl0 = np.array([r["cl_db"] if "cl_db" in r else np.nan for r in res["S2"][0]], float)
        np.savez_compressed(fname("S3paths", self.seed, az, el), models=TREE_MODELS, L_los=L_los,
                            A_los=A_los, A_mean=A_mean, cl_s2=cl0, region=reg, elev=el, azim=az,
                            t_solve=dt)


# ================================================================ 复用
def reuse():
    """206° 的 10/30/50/70°(种子 42):从验证集文件切片(每区前 1000 点),不重跑"""
    idx = subset_index()
    N = len(V.load_points()[0])
    os.makedirs(OUT, exist_ok=True)
    for el in ELEVS_1:
        for v in VARIANTS:
            src = os.path.join(V.OUT, "%s_s42_el%02.0f.npz" % (v, el))
            dst = fname(v, 42, AZ_REF, el)
            if os.path.exists(dst):
                print("  %s 已存在,跳过" % os.path.basename(dst)); continue
            f = np.load(src)
            out = {k: (f[k][idx] if f[k].ndim >= 1 and f[k].shape[0] == N else f[k]) for k in f.files}
            out.update(azim=AZ_REF, scene=v, base_scene="S2", reused_from=os.path.basename(src))
            np.savez_compressed(dst, **out)
            print("  %s <- %s" % (os.path.basename(dst), os.path.basename(src)))
        src = os.path.join(V.OUT, "S3paths_s42_el%02.0f.npz" % el)
        dst = fname("S3paths", 42, AZ_REF, el)
        if os.path.exists(dst):
            print("  %s 已存在,跳过" % os.path.basename(dst)); continue
        f = np.load(src)
        rows = [list(f["models"]).index(m) for m in TREE_MODELS]
        np.savez_compressed(dst, models=TREE_MODELS, L_los=f["L_los"][rows][:, idx],
                            A_los=f["A_los"][rows][:, idx], A_mean=f["A_mean"][rows][:, idx],
                            cl_s2=f["cl_s2"][idx], region=f["region"][idx], elev=el, azim=AZ_REF,
                            t_solve=np.full(len(idx), np.nan), reused_from=os.path.basename(src))
        print("  %s <- %s" % (os.path.basename(dst), os.path.basename(src)))


# ================================================================ 基准测试
def bench():
    lines = []

    def say(s=""):
        print(s, flush=True); lines.append(s)

    import torch
    P, reg, _ = points()
    t_load = time.perf_counter()
    R = Runner(42)
    say("场景 + 树冠栅格载入 %.1f s" % (time.perf_counter() - t_load))

    # 1. 回归核对:206°/30°,100 点,与复用文件(来自验证集)逐点比较
    rng = np.random.default_rng(11)
    ids = np.sort(rng.choice(len(P), 100, replace=False))
    res, paths, dt = R.cell(P[ids], AZ_REF, 30.0, log_every=0)
    say("回归核对 206°/30°,100 点,求解 + 穿冠 + 3 次 LSP 中位 %.2f s/点" % np.median(dt))
    ok = True
    for v in VARIANTS:
        ref = np.load(fname(v, 42, AZ_REF, 30.0))
        for k in ("cl_db", "ds_ns", "asa_deg", "zsa_deg", "xpr_db", "mech_los", "mat_asphalt"):
            new = np.array([r.get(k, np.nan) for r in res[v][0]], float)
            old = np.asarray(ref[k], float)[ids] if k in ref.files else np.full(len(ids), np.nan)
            m = np.isfinite(new) & np.isfinite(old)
            dif = np.max(np.abs(new[m] - old[m])) if m.any() else np.nan
            bad = not (dif <= 1e-6 * max(1.0, np.nanmax(np.abs(old))))
            ok &= not bad
            say("  %-5s %-12s 最大 |Δ| %.3g%s" % (v, k, dif, "   ✗" if bad else ""))
    say("回归核对:%s" % ("通过(与已存结果一致)" if ok else "不通过"))
    # 差值的分布,对照 (a) 验证集树冠运行里存的未衰减 CL(同样 vertices=True)与 (b) 换种子的噪声
    new = np.array([r.get("cl_db", np.nan) for r in res["S2"][0]], float)
    cl_s2 = np.load(fname("S3paths", 42, AZ_REF, 30.0))["cl_s2"][ids]
    ref = np.asarray(np.load(fname("S2", 42, AZ_REF, 30.0))["cl_db"], float)[ids]
    full = subset_index()[ids]
    s0a = np.asarray(np.load(os.path.join(V.OUT, "S0_s42_el30.npz"))["cl_db"], float)[full]
    s0b = np.asarray(np.load(os.path.join(V.OUT, "S0_s43_el30.npz"))["cl_db"], float)[full]
    for nm, x, y in (("新 vs 验证集 S2_s42", new, ref), ("新 vs 树冠运行存的未衰减 CL", new, cl_s2),
                     ("验证集 S2_s42 vs 树冠运行未衰减 CL", ref, cl_s2), ("噪声 S0 种子 42 vs 43", s0a, s0b)):
        d = np.abs(x - y); d = d[np.isfinite(d)]
        say("  CL |Δ| %-34s 中位 %.2e  p90 %.2e  最大 %.2e" % (nm, np.median(d), np.percentile(d, 90), d.max()))
    if os.environ.get("BENCH_REGRESS_ONLY"):
        return

    # 2. 计时:各仰角 40 点(三区均匀),方位轮换;80° 与 90° 顺带看显存
    say()
    say("计时(每格 40 点,三区各约 13 点)")
    sel = np.concatenate([rng.choice(np.flatnonzero(reg == r), 14, replace=False)[:13 + (r == 0)]
                          for r in np.unique(reg)])
    plan = [(71.0, 10.0), (251.0, 20.0), (116.0, 30.0), (341.0, 40.0), (26.0, 50.0),
            (161.0, 60.0), (296.0, 70.0), (206.0, 80.0), (206.0, 90.0)]
    tmed = {}
    for az, el in plan:
        torch.cuda.reset_peak_memory_stats()
        res, paths, dt = R.cell(P[sel], az, el, log_every=0)
        los = np.array([r.get("mech_los", 0) for r in res["S2"][0]]) > 0
        nfull = np.array([r.get("n_full", 0) for r in res["S2"][0]])
        tmed[el] = dt.mean()
        say("  az %3.0f el %2.0f  均值 %.2f s/点(中位 %.2f,最大 %.2f)  LOS %2d/%d  路径数中位 %6.0f"
            "  torch 峰值显存 %.0f MB"
            % (az, el, dt.mean(), np.median(dt), dt.max(), los.sum(), len(sel), np.median(nfull),
               torch.cuda.max_memory_allocated() / 2 ** 20))
    say()
    n1 = {el: 3000 * (len(AZIMS) - 1 + 1) for el in ELEVS_1}          # 7 个新方位 + 种子 43
    n2 = {el: 3000 * (len(AZIMS) + 1) for el in ELEVS_2}              # 8 方位 + 种子 43
    h1 = sum(n * tmed[el] for el, n in n1.items()) / 3600
    h2 = (sum(n * tmed[el] for el, n in n2.items()) + 3000 * tmed[90.0]) / 3600
    say("按实测均值外推:第 1 阶段 %d 次求解约 %.1f h;第 2 阶段 %d 次约 %.1f h;合计约 %.1f h"
        % (sum(n1.values()), h1, sum(n2.values()) + 3000, h2, h1 + h2))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "bench.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ================================================================ 正式运行
def keep_awake():
    """Windows:本进程运行期间阻止系统空闲睡眠(SetThreadExecutionState,进程退出即失效,不改系统设置)"""
    if os.name == "nt":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ok = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        print("阻止空闲睡眠:%s" % ("已生效" if ok else "失败"), flush=True)


def run(cells):
    keep_awake()
    P, reg, _ = points()
    todo = [c for c in cells if not cell_done(*c)]
    print("共 %d 格,已完成 %d,待跑 %d(每格 %d 点)"
          % (len(cells), len(cells) - len(todo), len(todo), len(P)), flush=True)
    runners = {}
    T0 = time.perf_counter()
    for k, (seed, az, el) in enumerate(todo):
        if seed not in runners:
            runners.clear()                       # 一次只保留一个求解器(显存 4 GB)
            runners[seed] = Runner(seed)
        R = runners[seed]
        t0 = time.perf_counter()
        res, paths, dt = R.cell(P, az, el, tag="s%d" % seed)
        R.save(res, paths, P, reg, az, el, dt)
        e = time.perf_counter() - T0
        print("  已保存 s%d az %03.0f el %02.0f(%.1f min,%.2f s/点);总进度 %d/%d,"
              "已用 %.1f h,剩约 %.1f h"
              % (seed, az, el, (time.perf_counter() - t0) / 60, dt.mean(), k + 1, len(todo),
                 e / 3600, e / (k + 1) * (len(todo) - k - 1) / 3600), flush=True)
    print("DONE", flush=True)


def status():
    for st in (1, 2):
        cells = stage_cells(st)
        done = [c for c in cells if cell_done(*c)]
        print("第 %d 阶段:%d/%d 格完成" % (st, len(done), len(cells)))
        for c in cells:
            if not cell_done(*c):
                print("    未完成 s%d az %03.0f el %02.0f" % c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reuse"); sub.add_parser("bench"); sub.add_parser("status")
    a = sub.add_parser("run")
    a.add_argument("--stage", type=int, choices=[1, 2])
    a.add_argument("--azims", type=float, nargs="*")
    a.add_argument("--elevs", type=float, nargs="*")
    a.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.cmd == "reuse":
        reuse()
    elif args.cmd == "bench":
        bench()
    elif args.cmd == "status":
        status()
    else:
        if args.stage:
            cells = stage_cells(args.stage)
        else:
            if not (args.azims and args.elevs):
                ap.error("run 需要 --stage,或同时给 --azims 与 --elevs")
            cells = [(args.seed, az, el) for el in args.elevs for az in args.azims]
        run(cells)

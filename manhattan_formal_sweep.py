# -*- coding: utf-8 -*-
"""曼哈顿 map_11 正式扫描(仿 run_formal_sweep.py;用户 2026-12-08 批准"Start stage 1")

场景 xml/Manhattan_map11(逐楼立面材质,S = 0.3 Lambertian,Kx 0.1),**透射关闭**:
  楼是空壳,0.03 m 玻璃幕墙会让信号几乎无损穿楼(scene_audit/glass_transmission_check.py),用户 2026-12-08 决定关透射。
没有树(曼哈顿场景无树冠数据),所以每次求解只出一个版本 MH(对应巴黎的 S2)。
求解设置同巴黎正式扫描:FastSolver,2 GHz,20 km 代理,2e6 采样,max_depth 4,绕射全开。
点集:results/manhattan_formal/points.npz 每区前 1000 点(manhattan_points.py,按 LCZ 定区):
  R1 LCZ 1 紧凑高层 (-498, -431)、R2 LCZ 2a (202, -181)、R3 LCZ 2b (-198, 519)。
方位:26, 71, …, 341°(场景坐标,从 +x 逆时针,与巴黎相同);噪声对照 206° 换种子 43。
每点除 lsp() 的标量、PDP、APS 外,另存 n_los 与 K(只在恰有一条直射径的点上):
  k_dual(2×2 功率和)、k_rr(卫星 RHCP、UE RHCP)、k_rv(卫星 RHCP、UE V 口),定义同 manhattan_cenni.point_metrics。

子命令:
  bench            回归核对(manhattan_cenni 的 NOREF 存盘,同点同设置)+ 各仰角计时与外推
  run --stage 1    10/30/50/70° × 8 方位(种子 42)+ 206° 种子 43
  run --stage 2    20/40/60/80° × 8 方位 + 206°/90° + 206° 种子 43(20/40/60/80°)
  run --stage 4    2026-12-18 35° × 16 方位 + 206° 种子 43(用户:"开跑纽约35度，带种子对照")
  run --stage 3    2026-12-16 方位加密(用户:"16 个方位，先跑纽约"):8 个新方位 4/49/…/319°(现有方位 + 22.5°,取整)
                   × 10–80°,加新仰角 15/25° × 全部 16 个方位,加 206° 种子 43(15/25°);共 98 格,只算新增格
  status           列出已完成 / 未完成的格子
已存在的文件自动跳过,可中断续跑。

【项目索引】
  所属    2. 正式扫描(曼哈顿)
  输入    xml/Manhattan_map11/;results/manhattan_formal/points.npz
  输出    results/manhattan_formal/MH_s{种子}_az{方位}_el{仰角}.npz(字段同巴黎 results/formal/S2_*,另加 n_los、k_*)
          results/manhattan_formal/bench.txt、stage{1,2}.log
  依赖    fast_solver.FastSolver(refraction=False);manhattan_cenni(rx_weights、kdb、DUAL、NOREF 存盘)
  运行    python -I manhattan_formal_sweep.py bench | run --stage 1 | status
  状态    2026-12-08 新建
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import sys
import time
import argparse
import numpy as np

ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8")
import manhattan_cenni as MC                               # noqa: E402

OUT = os.path.join(ROOT, "results", "manhattan_formal")
AZIMS = [26.0, 71.0, 116.0, 161.0, 206.0, 251.0, 296.0, 341.0]
AZ_REF = 206.0
ELEVS_1 = [10.0, 30.0, 50.0, 70.0]
ELEVS_2 = [20.0, 40.0, 60.0, 80.0]
AZIMS_NEW = [4.0, 49.0, 94.0, 139.0, 184.0, 229.0, 274.0, 319.0]   # 26 + 22.5 + 45k,取整(文件名按整数度)
ELEVS_3 = [15.0, 25.0]
N_SUB = 1000
VAR = "MH"


def points():
    f = np.load(os.path.join(OUT, "points.npz"))
    reg = np.asarray(f["region"], int)
    idx = np.concatenate([np.flatnonzero(reg == r)[:N_SUB] for r in np.unique(reg)])
    return np.c_[f["px"], f["py"]][idx], reg[idx]


def fname(seed, az, el):
    return os.path.join(OUT, "%s_s%d_az%03.0f_el%02.0f.npz" % (VAR, seed, az % 360, el))


def stage_cells(stage):
    if stage == 4:                                     # 2026-12-18 用户:开跑纽约35度，带种子对照
        return [(42, az, 35.0) for az in sorted(AZIMS + AZIMS_NEW)] + [(43, AZ_REF, 35.0)]
    if stage == 3:                                     # 先按仰角从低到高跑种子 42,种子 43 放最后
        cells = []
        for el in sorted(ELEVS_1 + ELEVS_2 + ELEVS_3):
            azs = AZIMS_NEW if el not in ELEVS_3 else sorted(AZIMS + AZIMS_NEW)
            cells += [(42, az, el) for az in azs]
        return cells + [(43, AZ_REF, el) for el in ELEVS_3]
    els, extra = (ELEVS_1, []) if stage == 1 else (ELEVS_2, [(42, AZ_REF, 90.0)])
    cells = []
    for el in els:
        cells += [(42, az, el) for az in AZIMS]
        cells.append((43, AZ_REF, el))
    return cells + extra


def solver(seed):
    from fast_solver import FastSolver
    return FastSolver(MC.SCENE, freq_hz=MC.FREQ, proxy_km=MC.PROXY, samples=MC.SAMPLES,
                      edge_diffraction=True, seed=seed, refraction=False)


def one(S, x, y, az, el):
    d = S.solve([float(x), float(y), 1.5], el, az)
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


def cell(S, P, az, el, log_every=500, tag=""):
    rows, pdps, apss, dt = [], [], [], np.zeros(len(P))
    t0 = time.perf_counter()
    for i, (x, y) in enumerate(P):
        ta = time.perf_counter()
        g, pd, ap = one(S, x, y, az, el)
        rows.append(g); pdps.append(pd); apss.append(ap)
        dt[i] = time.perf_counter() - ta
        if log_every and (i + 1) % log_every == 0:
            e = time.perf_counter() - t0
            print("    %s az %3.0f el %2.0f  %5d/%d  %.1f min(剩约 %.1f min)"
                  % (tag, az, el, i + 1, len(P), e / 60, e / (i + 1) * (len(P) - i - 1) / 60), flush=True)
    return rows, pdps, apss, dt


def save(rows, pdps, apss, P, reg, seed, az, el, dt):
    ks = sorted({k for r in rows for k in r})
    out = {k: np.array([float(r.get(k, np.nan)) for r in rows]) for k in ks}
    np.savez_compressed(fname(seed, az, el), px=P[:, 0], py=P[:, 1], region=reg, elev=el, azim=az,
                        samples=MC.SAMPLES, seed=seed, scene=VAR, base_scene="Manhattan_map11",
                        refraction=False, pdp=np.stack(pdps), aps=np.stack(apss), t_solve=dt, **out)


def bench():
    lines = []

    def say(s=""):
        print(s, flush=True); lines.append(s)

    import torch
    S = solver(42)
    # 1. 回归:manhattan_cenni 的 NOREF(同场景、cfg 里关透射)存盘,前 30 点,30°,其各自方位
    f = np.load(os.path.join(MC.OUT, "NOREF_s42_el30.npz"))
    cl_new = np.array([one(S, f["px"][i], f["py"][i], float(f["az"][i]), 30.0)[0]["cl_db"] for i in range(30)])
    d = np.abs(cl_new - f["cl_db"][:30])
    say("回归核对:30 点 30°,对 manhattan_cenni NOREF_s42 存盘(refraction 参数 vs cfg 覆盖):"
        "CL |Δ| 中位 %.1e、最大 %.1e dB(GPU 非确定性量级约 1e-3)" % (np.median(d), d.max()))
    # 2. 计时:每仰角 40 点(三区各约 13 点)
    P, reg = points()
    rng = np.random.default_rng(11)
    sel = np.concatenate([rng.choice(np.flatnonzero(reg == r), 14, replace=False)[:13 + (r == 0)] for r in np.unique(reg)])
    plan = [(71.0, 10.0), (251.0, 20.0), (116.0, 30.0), (341.0, 40.0), (26.0, 50.0),
            (161.0, 60.0), (296.0, 70.0), (206.0, 80.0), (206.0, 90.0)]
    tm = {}
    for az, el in plan:
        torch.cuda.reset_peak_memory_stats()
        rows, _, _, dt = cell(S, P[sel], az, el, log_every=0)
        tm[el] = dt.mean()
        say("  az %3.0f el %2.0f  均值 %.2f s/点(最大 %.2f)  LOS %2d/%d  路径数中位 %6.0f  torch 峰值 %.0f MB"
            % (az, el, dt.mean(), dt.max(), sum(r.get("n_los", 0) == 1 for r in rows), len(sel),
               np.median([r.get("n_full", 0) for r in rows]), torch.cuda.max_memory_allocated() / 2 ** 20))
    n = len(P)
    h1 = sum(n * (len(AZIMS) + 1) * tm[el] for el in ELEVS_1) / 3600
    h2 = (sum(n * (len(AZIMS) + 1) * tm[el] for el in ELEVS_2) + n * tm[90.0]) / 3600
    say("外推:第 1 阶段 %d 次求解约 %.1f h;第 2 阶段 %d 次约 %.1f h"
        % (n * 9 * 4, h1, n * (9 * 4 + 1), h2))
    with open(os.path.join(OUT, "bench.txt"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(lines) + "\n")


def run(cells):
    MC.keep_awake()
    P, reg = points()
    todo = [c for c in cells if not os.path.exists(fname(*c))]
    print("共 %d 格,已完成 %d,待跑 %d(每格 %d 点)" % (len(cells), len(cells) - len(todo), len(todo), len(P)), flush=True)
    S, cur = None, None
    T0 = time.perf_counter()
    for k, (seed, az, el) in enumerate(todo):
        if seed != cur:
            S = None
            S, cur = solver(seed), seed
        t0 = time.perf_counter()
        rows, pdps, apss, dt = cell(S, P, az, el, tag="s%d" % seed)
        save(rows, pdps, apss, P, reg, seed, az, el, dt)
        e = time.perf_counter() - T0
        print("  已保存 s%d az %03.0f el %02.0f(%.1f min,%.2f s/点);总进度 %d/%d,已用 %.1f h,剩约 %.1f h"
              % (seed, az, el, (time.perf_counter() - t0) / 60, dt.mean(), k + 1, len(todo),
                 e / 3600, e / (k + 1) * (len(todo) - k - 1) / 3600), flush=True)
    print("DONE", flush=True)


def status():
    for st in (1, 2, 3):
        cells = stage_cells(st)
        miss = [c for c in cells if not os.path.exists(fname(*c))]
        print("第 %d 阶段:%d/%d 格完成" % (st, len(cells) - len(miss), len(cells)))
        for c in miss:
            print("    未完成 s%d az %03.0f el %02.0f" % c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bench"); sub.add_parser("status")
    a = sub.add_parser("run")
    a.add_argument("--stage", type=int, choices=[1, 2, 3, 4])
    args = ap.parse_args()
    if args.cmd == "bench":
        bench()
    elif args.cmd == "status":
        status()
    else:
        run(stage_cells(args.stage))

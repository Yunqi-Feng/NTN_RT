# -*- coding: utf-8 -*-
"""
阶段 0 预飞:标定三个参数,为后续大规模扫描提供依据

① K 估计方差    —— 同一位置换 N 个随机种子,看 225 点微网格给出的 K 抖动多少
                   (回答方案 §12 待确认事项 #3;决定噪声去偏的幅度)
② 路径收敛性    —— samples_per_src 取 2e5/4e5/8e5,看 LSP 是否已收敛
                   (显存约束迫使我们用较小采样,必须确认没有漏径)
③ Δθ 采样间隔   —— 细扫仰角,算 PDP 相关性随 Δθ 的衰减
                   (回答 §12 #6;决定轴 B 的步长)

【项目索引】
  所属    2. 求解器与参数标定(最早期,北京场景阶段)
  论文    不引用
  输入    北京场景(经 axis_b_elevation_sweep.py 的配置)
  输出    results/Beijing_NTN/stage0/stage0.npz
  依赖    axis_b_elevation_sweep
  运行    python stage0_preflight.py
  状态    已过时。场景换成 Paris1 后,这三项分别由 bench_solver*.py、
          pretest_mc_noise.py 与 pretest_dtheta.py 在巴黎场景上重做
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"

import time
import numpy as np
import drjit as dr
from sionna.rt import Transmitter, Receiver, PathSolver
from axis_b_elevation_sweep import (build_scene, sat_from_ue, extract_lsp,
                                    SOLVER, FREQ_HZ, N_SIDE)

OUT = r"E:\SionnaProjects\results\Beijing_NTN\stage0"
os.makedirs(OUT, exist_ok=True)
UE = [0.0, 0.0, 1.5]
UES = [[0.0, 0.0, 1.5], [120.0, -80.0, 1.5], [-150.0, 90.0, 1.5]]


def solve(scene, solver, ue, el, **over):
    """在 ue 放发射机、按仰角 el 放代理卫星后求解;**over 覆盖默认求解参数"""
    for n in list(scene.transmitters.keys()):
        scene.remove(n)
    for n in list(scene.receivers.keys()):
        scene.remove(n)
    scene.add(Transmitter("ue", [float(v) for v in ue]))
    scene.add(Receiver("sat", sat_from_ue(ue, el)))
    cfg = dict(SOLVER); cfg.update(over)
    p = solver(scene, **cfg)
    a, tau = p.cir(out_type="numpy", normalize_delays=False)
    dr.sync_thread()
    return p, a, tau


scene = build_scene()
solver = PathSolver()
t0 = time.time()

# ============================================================
# ① K 估计方差
# ============================================================
print("=" * 78)
print("① K 因子估计方差(同一位置、同一几何,仅更换随机种子)")
print("=" * 78)
N_SEED = 20
res1 = {}
for ue_i, ue in enumerate(UES):
    ks, pgs, xprs = [], [], []
    for sd in range(1, N_SEED + 1):
        p, a, tau = solve(scene, solver, ue, 30.0, seed=sd)
        r = extract_lsp(p, a, tau)
        if r:
            ks.append(r["K_mom_db"]); pgs.append(r["pg_db"])
            xprs.append(r["xpr_db"])
    ks, pgs, xprs = map(lambda v: np.array(v, float), (ks, pgs, xprs))
    ks = ks[np.isfinite(ks)]
    res1[ue_i] = dict(K=ks, pg=pgs, xpr=xprs)
    print(f"  UE{ue_i} {np.round(ue,0)}  (θ=30°, {len(ks)} 个种子)")
    print(f"     K   均值 {ks.mean():7.2f} dB   标准差 {ks.std():5.2f} dB")
    print(f"     pg  均值 {pgs.mean():7.2f} dB   标准差 {pgs.std():5.2f} dB")
    print(f"     XPR 均值 {np.nanmean(xprs):7.2f} dB   标准差 {np.nanstd(xprs):5.2f} dB")
print(f"\n  => K 的估计噪声标准差 ≈ {np.mean([res1[i]['K'].std() for i in res1]):.2f} dB")
print("     (用于 §7 步骤6 的噪声去偏;相比 K 的空间标准差才知道占比)")

# ============================================================
# ② 路径收敛性
# ============================================================
print("\n" + "=" * 78)
print("② 路径发现收敛性(samples_per_src 对 LSP 的影响)")
print("=" * 78)
SAMPLES = [100_000, 200_000, 400_000, 800_000]
print(f"  {'samples':>10}{'路径数':>9}{'pg(dB)':>10}{'K(dB)':>9}"
      f"{'DS(ns)':>9}{'ASA(°)':>9}{'耗时s':>8}")
print("  " + "-" * 64)
res2 = {}
for ns in SAMPLES:
    row = []
    ts = time.time()
    for ue in UES:
        p, a, tau = solve(scene, solver, ue, 30.0, samples_per_src=ns, seed=42)
        r = extract_lsp(p, a, tau)
        if r:
            row.append(r)
    dt = (time.time() - ts) / len(UES)
    m = lambda k: np.nanmean([x[k] for x in row])
    res2[ns] = row
    print(f"  {ns:>10d}{m('n_paths'):>9.0f}{m('pg_db'):>10.2f}"
          f"{m('K_mom_db'):>9.2f}{m('ds_ns'):>9.2f}{m('asa_deg'):>9.2f}{dt:>8.2f}")
ref = res2[SAMPLES[-1]]
print("\n  相对最高采样的偏差:")
for ns in SAMPLES[:-1]:
    d_pg = np.nanmean([a["pg_db"] - b["pg_db"] for a, b in zip(res2[ns], ref)])
    d_k = np.nanmean([a["K_mom_db"] - b["K_mom_db"] for a, b in zip(res2[ns], ref)])
    print(f"    {ns:>8d}:  Δpg = {d_pg:+.2f} dB   ΔK = {d_k:+.2f} dB")

# ============================================================
# ③ Δθ 采样间隔
# ============================================================
print("\n" + "=" * 78)
print("③ Δθ 标定:PDP 相关性随仰角变化的衰减")
print("=" * 78)
EL0, EL1, DEL = 20.0, 28.0, 0.25
els = np.arange(EL0, EL1 + 1e-9, DEL)
BIN_NS, MAXD_NS = 2.0, 400.0
bins = np.arange(0, MAXD_NS + BIN_NS, BIN_NS)


def pdp_vec(p, a, tau):
    """把一次求解的有效路径按超量时延分箱成功率时延谱向量(用于 PDP 相关性)"""
    t = np.asarray(tau).reshape(-1)
    v = t > 0
    A = a[0, :, 0, :, :, 0]
    pw = np.sum(np.abs(A) ** 2, axis=(0, 1))[v]
    ex = (t[v] - t[v].min()) * 1e9
    h, _ = np.histogram(ex, bins=bins, weights=pw)
    return h


res3 = {}
for ue_i, ue in enumerate(UES):
    P = []
    for el in els:
        p, a, tau = solve(scene, solver, ue, float(el), seed=42)
        P.append(pdp_vec(p, a, tau))
    P = np.array(P)
    Pl = np.log10(P + P[P > 0].min() * 1e-3 if (P > 0).any() else P + 1e-30)
    cors = []
    for k in range(len(els)):
        c = [np.corrcoef(Pl[i], Pl[i + k])[0, 1]
             for i in range(len(els) - k)]
        cors.append(np.nanmean(c) if c else np.nan)
    res3[ue_i] = np.array(cors)

dth = (np.arange(len(els))) * DEL
mean_cor = np.nanmean([res3[i] for i in res3], axis=0)
print(f"  {'Δθ(°)':>7}" + "".join(f"{f'UE{i}':>9}" for i in res3) + f"{'平均':>9}")
print("  " + "-" * 40)
for k in range(0, len(dth), max(1, len(dth) // 12)):
    print(f"  {dth[k]:>7.2f}" + "".join(f"{res3[i][k]:>9.3f}" for i in res3)
          + f"{mean_cor[k]:>9.3f}")
thr = np.exp(-1)
below = np.where(mean_cor < thr)[0]
d_1e = dth[below[0]] if len(below) else np.nan
print(f"\n  => PDP 的 1/e 去相关仰角 Δθ_corr ≈ {d_1e:.2f}°")
print(f"     建议采样步长 ≤ Δθ_corr/3 ≈ {d_1e/3:.2f}°")

np.savez_compressed(os.path.join(OUT, "stage0.npz"),
                    seed_K={i: res1[i]["K"] for i in res1}.__str__(),
                    K_all=np.array([res1[i]["K"] for i in res1], dtype=object),
                    samples=np.array(SAMPLES),
                    dtheta=dth, pdp_corr=np.array([res3[i] for i in res3]),
                    pdp_corr_mean=mean_cor, d_1e_deg=d_1e, elevations=els)
print(f"\n总耗时 {time.time()-t0:.0f}s")
print("已保存:", os.path.join(OUT, "stage0.npz"))

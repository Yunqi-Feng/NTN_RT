# -*- coding: utf-8 -*-
"""
小尺度衰落的建模依据:用微网格包络实证检验分布形式

核心问题:RT 是**确定性**的,单点只有一组确定射线,没有"随机衰落"。
小尺度衰落是相干叠加的**涌现结果** —— 移动 λ/2,各径相对相位改变,包络起伏。
要得到统计量,必须用**空间采样代替系综平均**(遍历性假设),即 15×15 微网格。

本脚本回答三个问题:
  ① 包络服从什么分布?Rician / Rayleigh 的假设成立吗?(KS 检验)
  ② K 因子的两种估计(矩量法 vs 三段功率比)是否一致?
  ③ 极化是否可以忽略?(标量近似 vs 全极化相干叠加的对比)
     —— 两条极化态正交的射线即使时延相同也不干涉,按标量处理会错误地相干相加
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import drjit as dr
from sionna.rt import Transmitter, Receiver, PathSolver
from axis_b_elevation_sweep import (build_scene, sat_from_ue, SOLVER,
                                    N_SIDE, FREQ_HZ)

OUT = r"E:\SionnaProjects\results\Beijing_NTN"
UES = [[0.0, 0.0, 1.5], [120.0, -80.0, 1.5], [-150.0, 90.0, 1.5]]
ELEVS = [20.0, 50.0, 80.0]


def solve(scene, solver, ue, el):
    for n in list(scene.transmitters.keys()):
        scene.remove(n)
    for n in list(scene.receivers.keys()):
        scene.remove(n)
    scene.add(Transmitter("ue", [float(v) for v in ue]))
    scene.add(Receiver("sat", sat_from_ue(ue, el)))
    p = solver(scene, seed=42, **SOLVER)
    a, tau = p.cir(out_type="numpy", normalize_delays=False)
    dr.sync_thread()
    return p, a, tau


def analyse(p, a, tau):
    t = np.asarray(tau).reshape(-1)
    v = t > 0
    A = a[0, :, 0, :, :, 0]                       # [rx_ant(2), tx_ant(450), P]
    it = np.asarray(p.interactions)
    it = it.reshape(it.shape[0], -1)

    # --- 全极化相干叠加(正确做法):先对路径求和,保留极化维 ---
    h = A.sum(axis=2).reshape(A.shape[0], 2, N_SIDE ** 2)   # [rx_pol, tx_pol, 点]
    env_pol = np.sqrt(np.sum(np.abs(h) ** 2, axis=(0, 1)))  # [225]

    # --- 标量近似(错误做法):忽略极化,把各径幅度当标量相干相加 ---
    amp = np.sqrt(np.sum(np.abs(A) ** 2, axis=0))           # [tx_ant, P] 丢掉极化方向
    phase = np.angle(A[0])                                  # 只取一个极化的相位
    hs = (amp * np.exp(1j * phase)).sum(axis=1).reshape(2, N_SIDE ** 2)
    env_scalar = np.sqrt(np.sum(np.abs(hs) ** 2, axis=0))

    # --- 三段功率比给出的 K(定义2)---
    pw = np.sum(np.abs(A) ** 2, axis=(0, 1))
    has = lambda b: (it == b).any(axis=0)
    los_m = (it == 0).all(axis=0) & v
    spec_m = (~has(2) & ~has(8) & ~has(4) & has(1)) & v
    inc_m = (has(2) | has(8)) & v
    p_coh = pw[los_m].sum() + pw[spec_m].sum()
    p_inc = pw[inc_m].sum()
    K_power = p_coh / max(p_inc, 1e-30)
    return env_pol, env_scalar, K_power, bool(pw[los_m].sum() > 0)


def k_moment(env):
    """Greenstein 矩量法由包络估计 Rician K"""
    m1, m2 = np.mean(env ** 2), np.mean(env ** 4)
    t = 2 * m1 ** 2 - m2
    if t <= 0 or m1 <= np.sqrt(t):
        return np.inf
    return np.sqrt(t) / (m1 - np.sqrt(t))


scene = build_scene()
solver = PathSolver()
rows, samples = [], {}
print("=" * 90)
print(f"小尺度衰落分布检验  {FREQ_HZ/1e9:.1f} GHz  微网格 {N_SIDE}x{N_SIDE}={N_SIDE**2} 点")
print("=" * 90)
print(f"{'UE':>3}{'仰角':>6}{'LOS':>5}{'K_矩量(dB)':>12}{'K_功率比(dB)':>14}"
      f"{'Rice KS p':>11}{'Rayl KS p':>11}{'Nakag KS p':>12}{'极化误差(dB)':>13}")
print("-" * 90)
for ui, ue in enumerate(UES):
    for el in ELEVS:
        p, a, tau = solve(scene, solver, ue, el)
        env, env_s, Kp, has_los = analyse(p, a, tau)
        e = env / env.mean()                         # 归一化包络
        Km = k_moment(env)

        # 分布拟合与 KS 检验
        nu = np.sqrt(max(Km, 0) / (Km + 1)) * np.sqrt(np.mean(e ** 2)) if np.isfinite(Km) else 0
        sg = np.sqrt(np.mean(e ** 2) / (2 * (Km + 1))) if np.isfinite(Km) else 1
        p_rice = stats.kstest(e, "rice", args=(nu / sg, 0, sg)).pvalue if sg > 0 else np.nan
        sr = np.sqrt(np.mean(e ** 2) / 2)
        p_rayl = stats.kstest(e, "rayleigh", args=(0, sr)).pvalue
        nm, nl, ns = stats.nakagami.fit(e, floc=0)
        p_naka = stats.kstest(e, "nakagami", args=(nm, nl, ns)).pvalue

        # 极化被忽略时的误差
        err = 20 * np.log10(env_s.mean() / env.mean())
        rows.append(dict(ue=ui, el=el, los=has_los, Km=Km, Kp=Kp,
                         p_rice=p_rice, p_rayl=p_rayl, p_naka=p_naka,
                         err=err, m=nm))
        samples[(ui, el)] = e
        f = lambda x: f"{x:.2f}" if np.isfinite(x) else "inf"
        print(f"{ui:>3}{el:>6.0f}{'Y' if has_los else 'N':>5}"
              f"{f(10*np.log10(Km)) if np.isfinite(Km) else 'inf':>12}"
              f"{f(10*np.log10(Kp)):>14}"
              f"{p_rice:>11.3f}{p_rayl:>11.3f}{p_naka:>12.3f}{err:>13.2f}")
print("-" * 90)

ks = np.array([r["Km"] for r in rows]); kp = np.array([r["Kp"] for r in rows])
ok = np.isfinite(ks) & np.isfinite(kp) & (ks > 0) & (kp > 0)
print(f"\n两种 K 估计的一致性: 相关系数 "
      f"{np.corrcoef(10*np.log10(ks[ok]), 10*np.log10(kp[ok]))[0,1]:.3f}, "
      f"平均差 {np.mean(10*np.log10(ks[ok])-10*np.log10(kp[ok])):+.2f} dB")
print(f"忽略极化造成的包络均值误差: {np.mean([r['err'] for r in rows]):+.2f} dB "
      f"(范围 {min(r['err'] for r in rows):+.2f} ~ {max(r['err'] for r in rows):+.2f})")
print(f"Nakagami m 参数范围: {min(r['m'] for r in rows):.2f} ~ {max(r['m'] for r in rows):.2f}")

# ---------------- 绘图 ----------------
fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.8))

# (1) 包络 CDF vs 理论分布
key = (0, 50.0)
e = np.sort(samples[key])
cdf = np.arange(1, len(e) + 1) / len(e)
r = [x for x in rows if x["ue"] == key[0] and x["el"] == key[1]][0]
ax[0].plot(20 * np.log10(e), cdf, "o-", ms=3, label="RT micro-grid (225 pts)")
Km = r["Km"]
nu = np.sqrt(Km / (Km + 1)) * np.sqrt(np.mean(e ** 2))
sg = np.sqrt(np.mean(e ** 2) / (2 * (Km + 1)))
xs = np.linspace(e.min() * .5, e.max() * 1.2, 300)
ax[0].plot(20 * np.log10(xs), stats.rice.cdf(xs, nu / sg, 0, sg), "r--", lw=2,
           label=f"Rician fit (K={10*np.log10(Km):.1f} dB)")
sr = np.sqrt(np.mean(e ** 2) / 2)
ax[0].plot(20 * np.log10(xs), stats.rayleigh.cdf(xs, 0, sr), "g:", lw=2,
           label="Rayleigh")
ax[0].set_xlabel("Normalised envelope (dB)"); ax[0].set_ylabel("CDF")
ax[0].set_title(f"A. Envelope distribution  UE0, $\\theta$=50$\\degree$")
ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)

# (2) 两种 K 估计对比
ax[1].plot([0, 30], [0, 30], "k--", lw=1, label="1:1")
for r in rows:
    if np.isfinite(r["Km"]) and r["Kp"] > 0:
        ax[1].scatter(10 * np.log10(r["Kp"]), 10 * np.log10(r["Km"]),
                      c="C3" if r["los"] else "C0", s=45)
ax[1].scatter([], [], c="C3", label="LOS"); ax[1].scatter([], [], c="C0", label="NLOS")
ax[1].set_xlabel("K from power split (coherent/incoherent)  [dB]")
ax[1].set_ylabel("K from envelope moments  [dB]")
ax[1].set_title("B. Two K-factor estimators")
ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)

# (3) KS p 值
lbl = [f"UE{r['ue']}\n{r['el']:.0f}$\\degree$" for r in rows]
x = np.arange(len(rows)); w = 0.27
ax[2].bar(x - w, [r["p_rice"] for r in rows], w, label="Rician")
ax[2].bar(x, [r["p_rayl"] for r in rows], w, label="Rayleigh")
ax[2].bar(x + w, [r["p_naka"] for r in rows], w, label="Nakagami-m")
ax[2].axhline(0.05, color="k", ls="--", lw=1, label="p=0.05")
ax[2].set_xticks(x); ax[2].set_xticklabels(lbl, fontsize=7)
ax[2].set_ylabel("KS test p-value")
ax[2].set_title("C. Goodness of fit (p>0.05 = not rejected)")
ax[2].grid(alpha=.3, axis="y"); ax[2].legend(fontsize=8)

plt.tight_layout()
out = os.path.join(OUT, "small_scale_fading.png")
plt.savefig(out, dpi=130)
print("\n已保存:", out)

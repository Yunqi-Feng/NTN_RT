# -*- coding: utf-8 -*-
"""
大尺度参数随仰角的依赖关系 f(θ) —— 基于已保存的全仰角扫描结果,无需重跑 RT

文档要求:LSP(t) = f(θ(t), 环境) + 空间相关随机偏差,其中 f 由 RT 扫描仰角拟合。
本脚本给出每个 LSP 的 f(θ) 及其离散度,并按 LOS/NLOS 分开(文档明确要求)。

参数化沿用 3GPP 惯例,可直接用于 GBSCM:
  lgDS  = log10(DS / 1 s)      ~ N(mu_lgDS(θ),  sigma_lgDS(θ))
  lgASA = log10(ASA / 1 deg)   ~ N(mu_lgASA(θ), sigma_lgASA(θ))
  lgZSA = log10(ZSA / 1 deg)   ~ N(mu_lgZSA(θ), sigma_lgZSA(θ))
  K, SF 直接以 dB 为单位

Clutter loss 定义为相对自由空间的额外损耗:CL = (-FSPL) - PathGain,
FSPL 按每个 UE 到代理卫星的真实距离逐点计算。
"""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCAN_DIR = r"E:\SionnaProjects\results\Beijing_NTN\lsp\full"
OUT_DIR = r"E:\SionnaProjects\results\Beijing_NTN"
FREQ_HZ = 2e9
PROXY_DIST_M = 20e3          # 与 lsp_correlation.py 的配置一致
AZIMUTH_DEG = 45.0
UE_HEIGHT = 1.5
MIN_N = 200                  # 子集样本下限,低于此不报统计量
C0 = 299792458.0


def sat_position(el_deg):
    el, az = np.radians(el_deg), np.radians(AZIMUTH_DEG)
    d = PROXY_DIST_M
    return np.array([d * np.cos(el) * np.cos(az),
                     d * np.cos(el) * np.sin(az),
                     UE_HEIGHT + d * np.sin(el)])


def stat(v, mask):
    """返回 (均值, 标准差, 样本数);样本不足返回 nan"""
    x = np.asarray(v, float)[mask]
    x = x[np.isfinite(x)]
    if len(x) < MIN_N:
        return np.nan, np.nan, len(x)
    return float(np.mean(x)), float(np.std(x)), len(x)


# ============================================================
# 载入并逐仰角计算
# ============================================================
rows = []
for fn in sorted(glob.glob(os.path.join(SCAN_DIR, "lsp_el*.npz"))):
    d = np.load(fn, allow_pickle=True)
    el = float(d["elevation_deg"])
    ue = d["ue_positions"]
    los = d["has_los"].astype(bool)

    # 逐 UE 的自由空间参考(每个 UE 到代理卫星的真实距离略有不同)
    dist = np.linalg.norm(ue - sat_position(el), axis=1)
    fspl_db = 20 * np.log10(4 * np.pi * dist / (C0 / FREQ_HZ))
    pg = np.asarray(d["pg_db"], float)
    cl = (-fspl_db) - pg          # 相对自由空间的额外损耗(正=更差)

    # 3GPP 风格的对数量
    with np.errstate(divide="ignore", invalid="ignore"):
        lgds = np.log10(np.asarray(d["ds_ns"], float) * 1e-9)   # DS 单位: s
        lgasa = np.log10(np.asarray(d["asa_deg"], float))
        lgzsa = np.log10(np.asarray(d["zsa_deg"], float))

    r = dict(el=el, n_ue=len(ue), P_LoS=float(los.mean()))
    fields = [("CL", cl), ("SF", pg), ("K1", np.asarray(d["K1_db"], float)),
              ("K2", np.asarray(d["K2_db"], float)), ("lgDS", lgds),
              ("lgASA", lgasa), ("lgZSA", lgzsa),
              ("Npath", np.asarray(d["n_paths"], float))]
    for name, v in fields:
        v = np.where(np.isfinite(v), v, np.nan)
        for tag, m in [("all", np.ones(len(v), bool)), ("los", los),
                       ("nlos", ~los)]:
            mu, sd, n = stat(v, m)
            r[f"{name}_{tag}_mu"] = mu
            r[f"{name}_{tag}_sd"] = sd
            r[f"{name}_{tag}_n"] = n
    rows.append(r)

rows.sort(key=lambda x: x["el"])
els = np.array([r["el"] for r in rows])
get = lambda k: np.array([r.get(k, np.nan) for r in rows], float)


def fit_linear(x, y):
    """y = a + b*θ,返回 (a, b, R²)"""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan, np.nan, np.nan
    b, a = np.polyfit(x[m], y[m], 1)
    yy = a + b * x[m]
    ss = 1 - np.sum((y[m] - yy) ** 2) / max(np.sum((y[m] - y[m].mean()) ** 2), 1e-30)
    return a, b, ss


# ============================================================
# 控制台表格
# ============================================================
print("=" * 96)
print(f"大尺度参数随仰角的依赖  北京场景 {FREQ_HZ/1e9:.1f} GHz  "
      f"{rows[0]['n_ue']} 个 UE/仰角")
print("=" * 96)
print(f"{'仰角':>5}{'P_LoS':>7}"
      f"{'CL(LOS)':>10}{'CL(NLOS)':>10}"
      f"{'σSF(LOS)':>10}{'σSF(NLOS)':>11}"
      f"{'K1(LOS)':>10}{'K2':>8}{'μlgDS':>9}{'μlgASA':>9}{'μlgZSA':>9}")
print("-" * 96)
f = lambda x, p=2: ("—".rjust(0) if not np.isfinite(x) else f"{x:.{p}f}")
for r in rows:
    print(f"{r['el']:>5.0f}{r['P_LoS']:>7.2f}"
          f"{f(r['CL_los_mu']):>10}{f(r['CL_nlos_mu']):>10}"
          f"{f(r['SF_los_sd']):>10}{f(r['SF_nlos_sd']):>11}"
          f"{f(r['K1_los_mu']):>10}{f(r['K2_all_mu']):>8}"
          f"{f(r['lgDS_all_mu']):>9}{f(r['lgASA_all_mu']):>9}"
          f"{f(r['lgZSA_all_mu']):>9}")
print("-" * 96)

print("\n线性拟合 f(θ) = a + b·θ  (θ 单位:度)")
print(f"  {'参数':<16}{'a':>10}{'b':>11}{'R²':>8}")
print("  " + "-" * 45)
FITS = [("CL (LOS)", "CL_los_mu"), ("CL (NLOS)", "CL_nlos_mu"),
        ("σ_SF (LOS)", "SF_los_sd"), ("σ_SF (NLOS)", "SF_nlos_sd"),
        ("K1 (LOS)", "K1_los_mu"), ("K2 (all)", "K2_all_mu"),
        ("μ_lgDS", "lgDS_all_mu"), ("σ_lgDS", "lgDS_all_sd"),
        ("μ_lgASA", "lgASA_all_mu"), ("μ_lgZSA", "lgZSA_all_mu")]
for lab, key in FITS:
    a, b, r2 = fit_linear(els, get(key))
    print(f"  {lab:<16}{f(a,3):>10}{f(b,5):>11}{f(r2,3):>8}")
print("=" * 96)

# ============================================================
# 绘图
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(16.5, 9))
ax = axes.ravel()


def band(a, key_mu, key_sd, color, label):
    mu, sd = get(key_mu), get(key_sd)
    a.plot(els, mu, "o-", color=color, lw=2, label=label)
    a.fill_between(els, mu - sd, mu + sd, color=color, alpha=.15)


# 1) Clutter loss
band(ax[0], "CL_los_mu", "CL_los_sd", "C0", "LOS")
band(ax[0], "CL_nlos_mu", "CL_nlos_sd", "C3", "NLOS")
ax[0].set_ylabel("Clutter loss (dB)")
ax[0].set_title("Clutter loss vs elevation (mean $\\pm$ std)")

# 2) sigma_SF
ax[1].plot(els, get("SF_los_sd"), "o-", color="C0", lw=2, label="LOS")
ax[1].plot(els, get("SF_nlos_sd"), "s-", color="C3", lw=2, label="NLOS")
ax[1].set_ylabel("$\\sigma_{SF}$ (dB)")
ax[1].set_title("Shadow-fading std. dev. vs elevation")

# 3) K factors
band(ax[2], "K1_los_mu", "K1_los_sd", "C1", "K-factor def.1 (LOS)")
band(ax[2], "K2_all_mu", "K2_all_sd", "C2", "K-factor def.2 (all)")
ax[2].set_ylabel("K-factor (dB)")
ax[2].set_title("Ricean K-factor vs elevation")

# 4) lgDS
band(ax[3], "lgDS_all_mu", "lgDS_all_sd", "C0", "All")
band(ax[3], "lgDS_los_mu", "lgDS_los_sd", "C1", "LOS")
band(ax[3], "lgDS_nlos_mu", "lgDS_nlos_sd", "C3", "NLOS")
ax[3].set_ylabel("$\\mu_{lgDS}$  [$\\log_{10}$(DS/1s)]")
ax[3].set_title("Delay spread vs elevation")

# 5) angular spreads
band(ax[4], "lgASA_all_mu", "lgASA_all_sd", "C4", "ASA (azimuth)")
band(ax[4], "lgZSA_all_mu", "lgZSA_all_sd", "C5", "ZSA (zenith)")
ax[4].set_ylabel("$\\mu_{lgAS}$  [$\\log_{10}$(AS/1$\\degree$)]")
ax[4].set_title("Angular spreads vs elevation")

# 6) 路径数与 P_LoS
ax[5].plot(els, get("Npath_all_mu"), "o-", color="C6", lw=2,
           label="Mean no. of paths per UE")
ax[5].set_ylabel("Number of paths")
a5 = ax[5].twinx()
a5.plot(els, [r["P_LoS"] for r in rows], "s--", color="C0", lw=2,
        label="$P_{LoS}$")
a5.set_ylabel("$P_{LoS}$", color="C0"); a5.set_ylim(0, 1.05)
h1, l1 = ax[5].get_legend_handles_labels()
h2, l2 = a5.get_legend_handles_labels()
ax[5].legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
ax[5].set_title("Path count and LOS probability vs elevation")

for a in ax:
    a.set_xlabel("Elevation $\\theta$ (deg)")
    a.grid(alpha=.3)
    if a.get_legend() is None:
        a.legend(fontsize=8)

plt.tight_layout()
out = os.path.join(OUT_DIR, "lsp_vs_elevation.png")
plt.savefig(out, dpi=130)
print("已保存:", out)

np.savez(os.path.join(OUT_DIR, "lsp_vs_elevation.npz"),
         elevations=els, **{k: get(k) for k in rows[0] if k != "el"})
print("已保存:", os.path.join(OUT_DIR, "lsp_vs_elevation.npz"))

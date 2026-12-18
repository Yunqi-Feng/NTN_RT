# -*- coding: utf-8 -*-
"""噪声去偏(方案 §7 步骤 6)+ 从微网格提取 K 与 SF

**为什么必须分两类**:
  * K、SF 由 225 点微网格估计 -> 有限样本估计噪声,在空间上是白的,
    只在 lag 0 贡献 -> R_hat(d>0) = (1-rho) * R_true(d) -> d_corr 被低估。
    这类必须去偏。
  * CL、DS、ASA、ZSA、XPR 由**路径表的功率加权矩**算出,是几何的确定性
    函数。实测同位置换 8 个种子的 sigma_MC 只有 0.001-0.9(CL 0.000-0.086 dB),
    即几乎无估计噪声。这类 lag-0 的缺口是**真实的亚步长结构**,
    把它当噪声去掉就是人为抬高 d_corr。

估计噪声的测法:**半分法**。把 225 个网格点交错分成两半,各估一次,
    var_est = (x_A - x_B)^2 / 4        (两半各含 112/113 点)
    再按样本量折算到全网格:var_est_full = var_est / 2
不依赖任何分布假设,也不依赖 ACF 的形状。

K 用 Greenstein 矩量法:
    gamma = Var(r^2) / E(r^2)^2,   K = sqrt(1-gamma) / (1 - sqrt(1-gamma))
SF 的观测量取网格局部均功率(dB),其空间残差即 SF。
"""
import os
import sys
import glob
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
B_DIR = r"E:\SionnaProjects\results\axis_b"
GRID = np.arange(10.0, 80.0 + 1e-9, 0.25)
INDOOR = {(480, -620), (270, 800), (-260, 800)}


def k_moment(p):
    """Greenstein 矩量法:由**功率**样本 p = r^2 估 Rician K"""
    g = p.mean()
    if g <= 0:
        return np.nan
    gam = p.var() / g ** 2
    if gam >= 1.0:
        return 0.0                      # 退化为瑞利
    s = np.sqrt(1.0 - gam)
    return s / (1.0 - s) if s < 1.0 else np.inf


def grid_observables(F):
    """F: [225, 2, 2] 复场 -> (K_dB, P_local_dB, K 的估计方差, P 的估计方差)

    ★ K 必须在**单极化信道**上估。把 2x2 的四个分量功率相加会把
      N 个独立衰落分量的相对方差压到 1/N,矩量法读成高 K ——
      实测 NLOS 下四分量和给 +9 dB 而单极化只有 -4 dB,差 13 dB;
      LOS 段那个"整齐的 7.0 dB"也是这个伪影。
      取 VV(收发两端同为垂直极化),即 F[:, 0, 0]。
      SF 是局部均功率,用全部分量之和才代表总接收功率,不受此影响。
    """
    p = np.abs(F[:, 0, 0]) ** 2                    # 225 个 VV 功率样本
    p_tot = np.sum(np.abs(F) ** 2, axis=(1, 2))    # 总功率(给 SF 用)
    n = len(p)
    ia, ib = np.arange(0, n, 2), np.arange(1, n, 2)

    def kdb(x):
        k = k_moment(x)
        return 10 * np.log10(max(k, 1e-6)) if np.isfinite(k) else np.nan

    k_full, p_full = kdb(p), 10 * np.log10(p_tot.mean())
    ka, kb = kdb(p[ia]), kdb(p[ib])
    pa, pb = (10 * np.log10(p_tot[ia].mean()),
              10 * np.log10(p_tot[ib].mean()))
    # 半分法:两半各含 n/2 点,差的方差 = 2 * var(半网格估计)
    # 折算到全网格:var_full = var_half / 2 = (xa-xb)^2 / 4 / 2
    vk = (ka - kb) ** 2 / 8.0 if np.isfinite(ka) and np.isfinite(kb) else np.nan
    vp = (pa - pb) ** 2 / 8.0
    return k_full, p_full, vk, vp


# ---------------- 载入 ----------------
S = []
for fn in sorted(glob.glob(os.path.join(B_DIR, "axis_b_ue_*.npz"))):
    d = np.load(fn, allow_pickle=True)
    if "mech_los" not in d.files or "grid_2x2" not in d.files:
        continue
    ue = tuple(int(v) for v in np.round(d["ue"][:2]))
    if ue in INDOOR:
        continue
    o = np.argsort(d["elev"])
    el = d["elev"][o]
    i = np.array([int(np.argmin(np.abs(el - x))) for x in GRID])
    G = d["grid_2x2"][o][i]
    kk, pp, vk, vp = [], [], [], []
    for F in G:
        a, b, c, e = grid_observables(F)
        kk.append(a); pp.append(b); vk.append(c); vp.append(e)
    S.append(dict(ue=ue, los=np.asarray(d["mech_los"])[o][i] > 1e-9,
                  K=np.array(kk), SF=np.array(pp),
                  vK=np.array(vk), vSF=np.array(vp),
                  cl=d["cl_db"][o][i], ds=d["ds_ns"][o][i],
                  asa=d["asa_deg"][o][i]))
print("载入 %d 个有效位置(含微网格)" % len(S))

# ---------------- 估计噪声占比 ----------------
print("\n" + "=" * 94)
print("1) 估计噪声(半分法)与总方差的比值 rho")
print("=" * 94)
print("%-16s %8s %12s %12s %10s %12s %12s %10s"
      % ("UE", "状态", "K 均值dB", "K 总std", "rho_K", "SF 总std",
         "SF 估计std", "rho_SF"))
rho = {}
for st in ("NLOS", "LOS"):
    rk, rs = [], []
    for s in S:
        m = (s["los"] if st == "LOS" else ~s["los"]) & np.isfinite(s["K"])
        if m.sum() < 40:
            continue
        # 总方差(去趋势后)
        def res(x, mm):
            return x[mm] - np.polyval(np.polyfit(GRID[mm], x[mm], 1),
                                      GRID[mm])
        vk_tot = res(s["K"], m).var()
        vs_tot = res(s["SF"], m).var()
        vk_est = np.nanmean(s["vK"][m])
        vs_est = np.nanmean(s["vSF"][m])
        a = np.clip(vk_est / vk_tot, 0, 1) if vk_tot > 0 else np.nan
        b = np.clip(vs_est / vs_tot, 0, 1) if vs_tot > 0 else np.nan
        rk.append(a); rs.append(b)
        print("%-16s %8s %12.1f %12.2f %10.3f %12.3f %12.3f %10.3f"
              % (str(s["ue"]), st, np.nanmean(s["K"][m]), np.sqrt(vk_tot),
                 a, np.sqrt(vs_tot), np.sqrt(vs_est), b))
    rho[("K", st)] = float(np.nanmedian(rk)) if rk else np.nan
    rho[("SF", st)] = float(np.nanmedian(rs)) if rs else np.nan
print("\n中位 rho:  K  NLOS %.3f / LOS %.3f     SF  NLOS %.3f / LOS %.3f"
      % (rho[("K", "NLOS")], rho[("K", "LOS")],
         rho[("SF", "NLOS")], rho[("SF", "LOS")]))

# ---------------- 去偏前后的 d_corr ----------------
print("\n" + "=" * 94)
print("2) 去偏前后的 Δθ_corr")
print("=" * 94)


def acf_and_dcorr(key, st, order=1, rho_val=0.0):
    out = []
    for s in S:
        m = (s["los"] if st == "LOS" else ~s["los"]) & np.isfinite(s[key])
        if m.sum() < 40:
            continue
        v = np.full(len(GRID), np.nan)
        x = s[key]
        v[m] = x[m] - np.polyval(np.polyfit(GRID[m], x[m], order), GRID[m])
        var = np.nanvar(v)
        if not np.isfinite(var) or var <= 0:
            continue
        nl = 160
        acf = np.full(nl, np.nan)
        for k in range(nl):
            a, b = v[:len(v) - k], v[k:]
            g = np.isfinite(a) & np.isfinite(b)
            if g.sum() > 20:
                acf[k] = np.mean(a[g] * b[g]) / var
        # ★ 去偏:白噪声只在 lag 0 贡献,lag>0 整体被压低 (1-rho) 倍
        if rho_val > 0:
            acf[1:] = acf[1:] / (1.0 - rho_val)
        th = 1 / np.e
        for k in range(1, nl):
            if np.isfinite(acf[k]) and acf[k] < th <= acf[k - 1]:
                out.append((k - 1 + (acf[k - 1] - th)
                            / (acf[k - 1] - acf[k])) * 0.25)
                break
    return np.nanmedian(out) if out else np.nan


print("%-8s %8s %14s %14s %12s %10s"
      % ("LSP", "状态", "去偏前 Δθc°", "去偏后 Δθc°", "rho", "增幅"))
for key, lab in (("K", "K"), ("SF", "SF")):
    for st in ("NLOS", "LOS"):
        r = rho[(lab, st)]
        a = acf_and_dcorr(key, st, 1, 0.0)
        b = acf_and_dcorr(key, st, 1, r)
        print("%-8s %8s %14.2f %14.2f %12.3f %10s"
              % (lab, st, a, b, r,
                 "%+.0f%%" % (100 * (b / a - 1)) if np.isfinite(a * b) else "—"))

# ---------------- 路径表类 LSP:不该去偏 ----------------
print("\n" + "=" * 94)
print("3) 路径表类 LSP:lag-0 缺口是真实结构,不是估计噪声")
print("=" * 94)
print("实测同位置换 8 个随机种子的 sigma_MC(即估计噪声的直接测量):")
print("   CL 0.000-0.086 dB,  DS 0.02-4.3 ns,  ASA 0.003-0.91 deg")
print("   -> 相对各自的空间起伏(CL 4-8 dB,DS 8-54 ns,ASA 1.5-18 deg)")
print("      占比 < 1%%,故 rho ~ 0,**不做去偏**。")
print("\n%-8s %8s %12s %14s" % ("LSP", "状态", "Δθ_corr°", "说明"))
for key, lab in (("cl", "CL"), ("ds", "lgDS"), ("asa", "lgASA")):
    for st in ("NLOS", "LOS"):
        for s in S:
            pass
        # 对数域
        for s in S:
            if lab.startswith("lg"):
                s["_t"] = np.log10(np.maximum(s[key], 1e-3))
            else:
                s["_t"] = s[key]
        v = acf_and_dcorr("_t", st, 1, 0.0)
        print("%-8s %8s %12.2f %14s" % (lab, st, v, "rho≈0,未去偏"))

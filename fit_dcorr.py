# -*- coding: utf-8 -*-
"""按 3GPP_TR38901_Correlation_Distance_Estimation.md 的步骤 6/8 重做拟合

之前只读 1/e 穿越点,给的是无不确定度的点估计。本脚本补上:

  步骤 6  加权最小二乘拟合指数模型
            d_hat = argmin_dc  sum_k w_k [ rho_hat(d_k) - A*exp(-d_k/dc) ]^2
          * 同时拟合幅度 A。A < 1 的缺口即 lag-0 白噪声占比,
            这样**噪声去偏内置在拟合里**,不必单独做。
          * 权重**不能**直接用点对数 —— 重叠点对不独立(文档明确提醒)。
            改用 bootstrap 得到的 rho_hat 标准差的倒数平方。
  步骤 8  block bootstrap 置信区间 + 模型适配度
          * 块 = **整条轨迹**(轨迹之间才是独立实现)
          * 报告:拟合值、95% CI、独立块数、lag 范围、R^2、
            以及尾部偏离(rho_hat(2d) / exp(-2))

两遍法:第一遍 bootstrap 估各 lag 的方差 -> 定权;第二遍用该权重做
主拟合,并用同一批 bootstrap 复本给 CI。
"""
import os
import sys
import numpy as np
from scipy.optimize import curve_fit

sys.stdout.reconfigure(encoding="utf-8")
A_DIR = r"E:\SionnaProjects\results\axis_a"
D_D = 0.5
NL = 60                      # 最大 lag 30 m
N_BOOT = 400
MIN_PAIRS = 40
RNG = np.random.default_rng(0)

LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]
DIRS = [(0.0, "沿街"), (45.0, "斜向45"), (90.0, "垂直街"), (None, "三向合并")]


def model(d, A, dc):
    """3GPP 假设的指数型"""
    return A * np.exp(-d / dc)


def model_g(d, A, dc):
    """高斯型对照。3GPP 从未验证过指数假设在 RT 场里成不成立;
    A>1 与尾部比<1 同时出现,提示实际形状在零点附近更平、尾部更陡,
    即更接近高斯。dc 定义仍取 1/e 处,故指数记作 exp(-(d/dc)^2)。"""
    return A * np.exp(-(d / dc) ** 2)


def track_residuals(d, key, lg, state, rel, order=1):
    """返回每条轨迹的去趋势残差序列(按 lag 索引,缺口为 NaN)"""
    x = d[key].astype(float)
    if lg:
        x = np.log10(np.maximum(x, 1e-3))
    m0 = (d["los"] if state == "LOS" else ~d["los"]) & np.isfinite(x)
    if rel is not None:
        m0 &= (d["rel"] == rel)
    out = []
    for t in np.unique(d["tid"][m0]):
        s = m0 & (d["tid"] == t)
        if s.sum() < 15:
            continue
        k = np.round(d["lag"][s] / D_D).astype(int)
        v = np.full(k.max() + 1, np.nan)
        v[k] = x[s] - np.polyval(np.polyfit(k * D_D, x[s], order), k * D_D)
        out.append(v)
    return out


def acf_from(tracks):
    num = np.zeros(NL)
    cnt = np.zeros(NL)
    pool = []
    for v in tracks:
        pool.append(v[np.isfinite(v)])
        for j in range(min(NL, len(v))):
            a, b = v[:len(v) - j], v[j:]
            g = np.isfinite(a) & np.isfinite(b)
            num[j] += np.nansum(a[g] * b[g])
            cnt[j] += g.sum()
    if not pool:
        return None, None
    var = np.var(np.concatenate(pool))
    if var <= 0:
        return None, None
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MIN_PAIRS] = np.nan
    return acf, cnt


def cross_1e(acf):
    th = 1 / np.e
    for i in range(1, NL):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return (i - 1 + (acf[i - 1] - th) / (acf[i - 1] - acf[i])) * D_D
    return np.nan


def fit(acf, sigma=None, dc0=2.0, fn=None):
    """在**非零 lag** 上加权拟合 A*exp(-d/dc);返回 (A, dc, R2, lag上限)"""
    lag = np.arange(NL) * D_D
    # lag 范围:从第一个非零 lag 到 rho 降到 0.05 或 3 倍初估 dc
    hi = min(NL - 1, int(max(6, 3 * dc0 / D_D)))
    m = np.isfinite(acf) & (lag > 0) & (lag <= lag[hi]) & (acf > 0.02)
    if m.sum() < 4:
        return np.nan, np.nan, np.nan, np.nan
    s = sigma[m] if sigma is not None else None
    try:
        p, _ = curve_fit(fn or model, lag[m], acf[m],
                         p0=[0.9, max(dc0, 0.3)],
                         sigma=s, absolute_sigma=False, maxfev=20000,
                         bounds=([0.05, 0.05], [1.5, 100.0]))
    except Exception:
        return np.nan, np.nan, np.nan, np.nan
    r = acf[m] - (fn or model)(lag[m], *p)
    ss = 1.0 - r.var() / acf[m].var() if acf[m].var() > 0 else np.nan
    return p[0], p[1], ss, lag[m].max()


def analyse(d, key, lab, lg, state, rel):
    tr = track_residuals(d, key, lg, state, rel)
    nblk = len(tr)
    if nblk < 3:
        return None
    acf, cnt = acf_from(tr)
    if acf is None:
        return None
    c1e = cross_1e(acf)
    dc0 = c1e if np.isfinite(c1e) else 2.0

    # --- bootstrap:按**整条轨迹**重采样 ---
    boots = np.full((N_BOOT, NL), np.nan)
    dcs = []
    for b in range(N_BOOT):
        idx = RNG.integers(0, nblk, nblk)
        a2, _ = acf_from([tr[i] for i in idx])
        if a2 is None:
            continue
        boots[b] = a2
        _, dcb, _, _ = fit(a2, None, dc0)
        if np.isfinite(dcb):
            dcs.append(dcb)
    sig = np.nanstd(boots, axis=0)
    sig[~np.isfinite(sig) | (sig <= 0)] = np.nanmax(sig[np.isfinite(sig)]) \
        if np.isfinite(sig).any() else 1.0

    A, dc, r2, lmax = fit(acf, sig, dc0)
    dcs = np.array(dcs)
    lo, hi = (np.nanpercentile(dcs, [2.5, 97.5]) if len(dcs) > 20
              else (np.nan, np.nan))
    # 尾部适配度:rho_hat(2*dc) 与 exp(-2) 的比
    tail = np.nan
    if np.isfinite(dc):
        j = int(round(2 * dc / D_D))
        if 0 < j < NL and np.isfinite(acf[j]):
            tail = acf[j] / (A * np.exp(-2.0)) if A > 0 else np.nan
    Ag, dcg, r2g, _ = fit(acf, sig, dc0, model_g)
    return dict(n_blk=nblk, c1e=c1e, A=A, dc=dc, lo=lo, hi=hi, r2=r2,
                lmax=lmax, tail=tail, Ag=Ag, dcg=dcg, r2g=r2g,
                rho_noise=1 - A if np.isfinite(A) else np.nan)


for el in (25.0, 60.0):
    f = np.load(os.path.join(A_DIR, "axis_a_dd05_el%02.0f.npz" % el),
                allow_pickle=True)
    d = dict(cl_db=f["cl_db"], ds_ns=f["ds_ns"], asa_deg=f["asa_deg"],
             zsa_deg=f["zsa_deg"], xpr_db=f["xpr_db"],
             los=np.asarray(f["mech_los"]) > 1e-9, rel=f["rel_dir"],
             tid=f["track_id"], lag=f["lag_m"])
    print("\n" + "=" * 108)
    print("仰角 %.0f°   加权指数拟合 + block bootstrap(块=整条轨迹,"
          "B=%d,Δd=%.1f m)" % (el, N_BOOT, D_D))
    print("=" * 108)
    print("%-8s %6s %5s %9s %9s %18s %7s %7s %8s %9s %7s"
          % ("LSP", "状态", "块数", "1/e穿越", "指数dc",
             "95% CI", "A", "R²指数", "尾部比", "高斯dc", "R²高斯"))
    for key, lab, lg in LSPS:
        for st in ("NLOS", "LOS"):
            r = analyse(d, key, lab, lg, st, None)     # 只报三向合并
            if r is None or not np.isfinite(r["dc"]):
                continue
            print("%-8s %6s %5d %9.2f %9.2f  [%5.2f, %6.2f] "
                  "%7.2f %7.2f %8.2f %9.2f %7.2f"
                  % (lab, st, r["n_blk"], r["c1e"], r["dc"],
                     r["lo"], r["hi"], r["A"], r["r2"], r["tail"],
                     r["dcg"], r["r2g"]))
    print("  A = 拟合的 lag-0 截距,1−A 即白噪声占比(噪声去偏已内置)")
    print("  尾部比 = ρ̂(2·dc) / [A·exp(−2)];< 1 表示尾部衰减快于指数")
    print("  高斯型 = A·exp(−(d/dc)²),作为 3GPP 指数假设的对照")
    print("  ⚠ 块数 < 8 时 bootstrap CI 本身不可靠")

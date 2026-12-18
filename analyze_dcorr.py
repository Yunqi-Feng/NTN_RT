# -*- coding: utf-8 -*-
"""相关距离 d_corr(米)—— 对标 38.811 的那张表

这是**轴 A** 的产出,单位是米,和标准里 "Correlation distance in the
horizontal plane [m]" 直接可比。轴 B 的 Δθ_corr(度)是另一回事,
标准里没有,不要混。

七个 LSP:
  路径表类  CL / lgDS / lgASA / lgZSA / XPR   —— 功率加权矩,rho ~ 0,不去偏
  微网格类  K / SF                            —— 225 点估计,K 需去偏
K 必须在**单极化 VV** 上估(四分量功率相加会把 K 虚高 13 dB)。

流程:条件化 -> 逐轨迹去趋势 -> 对数域 -> 按真实 lag 配对 ACF -> 读 1/e。
分三个方向(沿街/斜向/垂直街)报,这是 38.811 没有的一维。
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A_DIR = r"E:\SionnaProjects\results\axis_a"
D_D = 0.5
MIN_PAIRS = 60
DIRS = [(0.0, "沿街"), (45.0, "斜向45"), (90.0, "垂直街")]
# 38.811 dense urban 水平相关距离 (LOS, NLOS)
D38 = {"CL": (37, 50), "lgDS": (30, 40), "lgASA": (15, 50),
       "lgZSA": (15, 50), "SF": (37, 50), "K": (12, None), "XPR": (None, None)}


def k_vv_db(F):
    """Greenstein 矩量法,单极化 VV"""
    p = np.abs(F[:, 0, 0]) ** 2
    g = p.mean()
    if g <= 0:
        return np.nan, np.nan
    def _k(x):
        gg = x.mean()
        if gg <= 0:
            return np.nan
        gam = x.var() / gg ** 2
        if gam >= 1:
            return -60.0
        s = np.sqrt(1 - gam)
        return 10 * np.log10(max(s / (1 - s), 1e-6)) if s < 1 else 60.0
    n = len(p)
    ka, kb = _k(p[0::2]), _k(p[1::2])
    v = (ka - kb) ** 2 / 8.0 if np.isfinite(ka * kb) else np.nan
    return _k(p), v


def sf_db(F):
    """局部均功率 [dB] 及其半分法估计方差"""
    p = np.sum(np.abs(F) ** 2, axis=(1, 2))
    a = 10 * np.log10(p[0::2].mean())
    b = 10 * np.log10(p[1::2].mean())
    return 10 * np.log10(p.mean()), (a - b) ** 2 / 8.0


def load(el):
    d = np.load(os.path.join(A_DIR, "axis_a_dd05_el%02.0f.npz" % el),
                allow_pickle=True)
    G = d["grid_2x2"]
    kk = np.empty(len(G)); vk = np.empty(len(G))
    ss = np.empty(len(G)); vs = np.empty(len(G))
    for i, F in enumerate(G):
        kk[i], vk[i] = k_vv_db(F)
        ss[i], vs[i] = sf_db(F)
    return dict(cl=d["cl_db"], ds=d["ds_ns"], asa=d["asa_deg"],
                zsa=d["zsa_deg"], xpr=d["xpr_db"], K=kk, SF=ss,
                vK=vk, vSF=vs, los=np.asarray(d["mech_los"]) > 1e-9,
                rel=d["rel_dir"], tid=d["track_id"], lag=d["lag_m"])


LSPS = [("cl", "CL", False, False), ("ds", "lgDS", True, False),
        ("asa", "lgASA", True, False), ("zsa", "lgZSA", True, False),
        ("xpr", "XPR", False, False), ("SF", "SF", False, True),
        ("K", "K", False, True)]


def analyse(d, key, lg, state, rel, debias_key=None, order=1):
    """返回 (d_corr, rho)"""
    x = d[key].astype(float)
    if lg:
        x = np.log10(np.maximum(x, 1e-3))
    m0 = (d["rel"] == rel) & (d["los"] if state == "LOS" else ~d["los"]) \
        & np.isfinite(x)
    if m0.sum() < 40:
        return np.nan, np.nan
    nl = 100
    num = np.zeros(nl); cnt = np.zeros(nl); pool = []
    for t in np.unique(d["tid"][m0]):
        s = m0 & (d["tid"] == t)
        if s.sum() < 15:
            continue
        k = np.round(d["lag"][s] / D_D).astype(int)
        v = np.full(k.max() + 1, np.nan)
        v[k] = x[s] - np.polyval(np.polyfit(k * D_D, x[s], order), k * D_D)
        pool.append(v[np.isfinite(v)])
        for j in range(min(nl, len(v))):
            a, b = v[:len(v) - j], v[j:]
            g = np.isfinite(a) & np.isfinite(b)
            num[j] += np.nansum(a[g] * b[g]); cnt[j] += g.sum()
    if not pool:
        return np.nan, np.nan
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore", divide="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MIN_PAIRS] = np.nan
    rho = 0.0
    if debias_key is not None:
        v_est = np.nanmean(d[debias_key][m0])
        rho = float(np.clip(v_est / var, 0.0, 0.9)) if var > 0 else 0.0
        acf[1:] = acf[1:] / (1.0 - rho)
    th = 1 / np.e
    for i in range(1, nl):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return (i - 1 + (acf[i - 1] - th)
                    / (acf[i - 1] - acf[i])) * D_D, rho
    return np.nan, rho


for el in (25.0, 60.0):
    d = load(el)
    print("\n" + "=" * 100)
    print("相关距离 d_corr [m]   仰角 %.0f°,%d 个宏位置,LOS %.1f%%,"
          "Δd = %.1f m" % (el, len(d["cl"]), 100 * d["los"].mean(), D_D))
    print("=" * 100)
    print("%-8s %6s %10s %10s %10s %10s %8s %16s"
          % ("LSP", "状态", "沿街", "斜向45", "垂直街", "三向中位",
             "rho", "38.811 LOS/NLOS"))
    for key, lab, lg, grid in LSPS:
        dbk = {"K": "vK", "SF": "vSF"}.get(key)
        for st in ("NLOS", "LOS"):
            row, rh = [], 0.0
            for rel, _ in DIRS:
                v, r = analyse(d, key, lg, st, rel, dbk)
                row.append(v); rh = max(rh, r if np.isfinite(r) else 0)
            ref = D38[lab]
            rs = ("%s / %s" % ref) if ref[0] else "—"
            if ref[0] and ref[1] is None:
                rs = "%s / N/A" % ref[0]
            print("%-8s %6s %10.1f %10.1f %10.1f %10.1f %8.3f %16s"
                  % (lab, st, *row, np.nanmedian(row), rh, rs))
    print("  lgDS/lgASA/lgZSA 在 log10 域;K 为单极化 VV,已噪声去偏;"
          "SF 为微网格局部均功率")

# -*- coding: utf-8 -*-
"""
相关距离估计改进,第 1 步(2026-12-10):只用已有正式扫描数据,对论文图里画的格子重算三样东西。

  A. 更多 bootstrap 块:每区 4 块(原做法,象限,按均值切)、9 块(3×3)、16 块(4×4)。
     9/16 块按点数等分:先按 x 分位数切成 k 条,每条内再按 y 分位数切成 k 块(块内点数相近、形状紧凑)。
     块在 8 个方位间联合重抽,与原做法相同(analyze_formal_sweep.fit_cell)。
     注意:块越小,相邻块越相关,bootstrap 越可能低估不确定度;块边长应 ≥ 2–3 倍相关距离
     (9 块约 133 m,16 块约 100 m,区域约 400 m)。
  B. 块金敏感性:同一合并 ACF、同一期望 ACF 模型,把块金 f 固定在 0 / 0.2 / 0.4,只拟合 d,
     报告各自的有效 1/e 距离;与自由拟合比较。
  C. 高斯过程最大似然(只 NLOS):模型 y = Xβ + e,X = 每区 [1, x, y](趋势在似然里一起估计,不先去趋势),
     Cov(e) = σ²[(1−f)·exp(−h/d) + f·δ],REML,σ² 每区每方位单独解析剖面,d、f 全组全方位共用。
     对每个 d 节点做一次特征分解 R = UΛUᵀ,所有 f 与所有 LSP 共用(C 的特征值 = (1−f)Λ + f)。
     置信区间 = {eff(d,f) : ℓ ≥ ℓmax − 1.92 κ}(剖面似然区间在网格上的等价写法):
       κ = 1 把 8 个方位当独立(偏窄),κ = 方位数 当完全相关(保守);真值在两者之间。
     另给逐方位 MLE 估计,看方位间差异。
     假设高斯、二阶平稳、指数形状;LOS 场不满足高斯,所以只做 NLOS。

  格子    巴黎 R1+R2、R3:S2 的 lgDS / lgASA / lgZSA,S3M2 的 CL(与论文图一致);
          曼哈顿 LCZ1、LCZ2a、LCZ2b:MH 的 CL / lgDS / lgASA / lgZSA;LOS 与 NLOS(C 只 NLOS);10–90°
  输出    results/dcorr_improve/{city}_{group}.npy(每格一条记录)
  用法    python dcorr_improve.py {paris|manhattan} [--group=R1+R2] [--test];4 块的 CI 取 dcorr_pooled.npz(原分析)
"""
import os
import sys
import time

import numpy as np

ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8")
import analyze_elev_sweep as E                             # noqa: E402
import analyze_formal_sweep as A                           # noqa: E402
import dcorr_model as DM                                   # noqa: E402

OUT = os.path.join(ROOT, "results", "dcorr_improve")
FIX_F = (0.0, 0.2, 0.4)
LAYOUTS = (4, 9, 16)                                       # 4 块只用于点估计;其 CI 取原分析结果
BOOT_LAYOUTS = (9, 16)
GP_D = np.geomspace(1.0, 400.0, 45)
GP_DF = np.geomspace(1.0, 400.0, 400)                      # 似然沿 log d 线性插值到细网格,给 CI 用
GP_F = np.linspace(0.0, 0.8, 41)
LSP = {k[1]: k for k in A.DC_LSPS}                        # 标签 → (字段, 标签, 取对数, 偏移)


def city_cells(city):
    if city == "paris":
        groups = [("R1+R2", (0, 1)), ("R3", (2,))]
        combos = [("S2", "lgDS"), ("S2", "lgASA"), ("S2", "lgZSA"), ("S3M2", "CL")]
    else:
        groups = [("LCZ1", (0,)), ("LCZ2a", (1,)), ("LCZ2b", (2,)), ("all", (0, 1, 2))]   # all:三区合并,只在 --group=all 时跑
        combos = [("MH", "CL"), ("MH", "lgDS"), ("MH", "lgASA"), ("MH", "lgZSA")]
    return groups, combos


def blocks(P, REG, k):
    """每区 k 块;k = 4 用原来的象限(按均值切),9/16 用点数等分的网格"""
    if k == 4:
        return E.blocks_of(P, REG)
    m = int(round(np.sqrt(k)))
    b = np.zeros(len(P), int)
    for r in np.unique(REG):
        ii = np.flatnonzero(REG == r)
        qx = np.quantile(P[ii, 0], np.linspace(0, 1, m + 1)[1:-1])
        ix = np.searchsorted(qx, P[ii, 0])
        for a in range(m):
            jj = ii[ix == a]
            qy = np.quantile(P[jj, 1], np.linspace(0, 1, m + 1)[1:-1])
            iy = np.searchsorted(qy, P[jj, 1])
            b[jj] = k * int(r) + m * a + iy
    return b


def fit_fixed_f(acf, ct, model, fval):
    """块金固定为 fval,只拟合 d(与 DM.fit 同闸门、同权重)"""
    j = int(np.argmin(np.abs(DM.FGRID - fval)))
    d, _, top = DM.fit(acf, ct, model[:, j:j + 1, :])
    return DM.eff(d, DM.FGRID[j]) if np.isfinite(d) else np.nan


# ---------------------------------------------------------------- C. 高斯过程 REML
_EIG = {}
# 每个条目约 45 个 n×n 特征向量矩阵(n=1000 时约 360 MB);5 进程并行时 24 条撑爆内存(LCZ1 于 20:38 崩溃)
EIG_MAX = int(os.environ.get("DCI_EIG_MAX", "24"))


def eig_tables(Q):
    """Q:某区该掩码下的点(n×2)。返回 [(Λ, U) for d in GP_D] 与 X = [1, x, y]"""
    k = Q.tobytes()
    if k not in _EIG:
        if len(_EIG) >= EIG_MAX:
            _EIG.clear()
        D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
        tabs = []
        for d in GP_D:
            lam, U = np.linalg.eigh(np.exp(-D / d))
            tabs.append((np.maximum(lam, 1e-10), U))
        X = np.c_[np.ones(len(Q)), Q - Q.mean(0)]
        _EIG[k] = (tabs, X)
    return _EIG[k]


def reml_grid(Q, y):
    """一区一方位的 REML 对数似然(σ² 已剖面),形状 (len(GP_D), len(GP_F))"""
    tabs, X = eig_tables(Q)
    n, p = X.shape
    L = np.empty((len(GP_D), len(GP_F)))
    for i, (lam, U) in enumerate(tabs):
        yt, Xt = U.T @ y, U.T @ X
        for j, f in enumerate(GP_F):
            w = np.maximum((1 - f) * lam + f, 1e-10)
            Aw = Xt.T @ (Xt / w[:, None])
            beta = np.linalg.solve(Aw, Xt.T @ (yt / w))
            r = yt - Xt @ beta
            q = np.sum(r * r / w)
            L[i, j] = -0.5 * ((n - p) * np.log(q / (n - p)) + np.sum(np.log(w)) + np.linalg.slogdet(Aw)[1])
    return L


def eff_grid(dg):
    Dg, Fg = np.meshgrid(dg, GP_F, indexing="ij")
    return np.where(Fg >= 1 - 1 / np.e, 0.0, Dg * (1 + np.log(1 - Fg)))


EFFG = eff_grid(GP_DF)


def refine(L):
    """节点上的似然 → 细网格(沿 log d 线性插值)"""
    x, xf = np.log(GP_D), np.log(GP_DF)
    return np.stack([np.interp(xf, x, L[:, j]) for j in range(L.shape[1])], axis=1)


def gp_summary(L, kappa):
    L = refine(L)
    i, j = np.unravel_index(np.argmax(L), L.shape)
    inside = L >= L[i, j] - 1.92 * kappa
    return EFFG[i, j], GP_DF[i], GP_F[j], EFFG[inside].min(), EFFG[inside].max(), bool(i == len(GP_DF) - 1)


# ---------------------------------------------------------------- 主体
NO_GP = False
SUF = ""          # "_az16":16 个方位(--az16)


def run(city, test=False, only=None):
    A.configure(city)
    A._cache.clear()
    os.makedirs(OUT, exist_ok=True)
    groups, combos = city_cells(city)
    v0 = combos[0][0]
    f0 = A.load(v0, 42, A.AZ_REF, 10)
    P = np.c_[f0["px"], f0["py"]]
    REG = f0["region"]
    A.REG_ALL = REG
    BL = {k: blocks(P, REG, k) for k in LAYOUTS}
    rng = np.random.default_rng(11)
    ref = np.load(os.path.join(A.OUT, "dcorr_pooled.npz"), allow_pickle=True)
    refk = [str(k) for k in ref["keys"]]
    els = [30] if test else ([int(e) for e in A.elevs_full(v0)] if A.AZ_SET == "16" else [10, 20, 30, 40, 50, 60, 70, 80, 90])
    rows, store = [], {}
    t0 = time.time()
    for g, regs in groups:
        if (only and g != only) or (not only and g == "all"):
            continue
        sel = np.isin(REG, regs)
        for el in els:
            azs = A.azims_at(el)
            for state in ("LOS", "NLOS"):
                for v, lab in combos:
                    if test and not ((g in ("R1+R2", "LCZ1")) and state == "NLOS" and lab in ("lgDS", "lgZSA")):
                        continue
                    key, field_lab, lg, off = LSP[lab]
                    NUM = {k: 0.0 for k in LAYOUTS}; CNT = {k: 0.0 for k in LAYOUTS}
                    tl, Lsum, Laz, naz = [], 0.0, [], 0
                    for az in azs:
                        f = A.load(v, 42, az, el)
                        x = A.val(f, key, lg, off)
                        s = A.smask(f, sel, state, x)
                        if s.sum() < A.N_REG:
                            Laz.append(None)
                            continue
                        naz += 1
                        for k in LAYOUTS:
                            nb = BL[k].max() + 1
                            num, cnt = A.iso_sums(P[s], REG[s], x[s], BL[k][s], nb)
                            NUM[k] = NUM[k] + num; CNT[k] = CNT[k] + cnt
                        tl.append(A.tmpl(P, REG, s))
                        if state == "NLOS" and not NO_GP:
                            La = 0.0
                            for r in np.unique(REG[s]):
                                m = s & (REG == r)
                                La = La + reml_grid(P[m], x[m])
                            Laz.append(La)
                            Lsum = Lsum + La
                    if naz == 0:
                        continue
                    acf, ct = A.acf_from(NUM[4], CNT[4], E.MINP)
                    model = DM.model_acf(tl)[0]
                    rec = dict(g=g, el=el, st=state, v=v, lab=lab, naz=naz)
                    dd, ff, _ = DM.fit(acf, ct, model)
                    rec["eff"], rec["f"] = DM.eff(dd, ff), ff
                    for k in BOOT_LAYOUTS:
                        gb = np.unique(BL[k][sel])
                        rc = A.fit_cell(acf, ct, NUM[k], CNT[k], model, gb, rng)
                        rec["ci%d" % k] = rc["ci_eff"]
                    for fv in FIX_F:
                        rec["fix%.1f" % fv] = fit_fixed_f(acf, ct, model, fv)
                    kk = "%s|%d|%s|%s|%s" % (g, el, state, v, lab)
                    rec["ref"] = ref["dc"][refk.index(kk)][0] if kk in refk else np.nan
                    rec["ci4"] = tuple(ref["dc"][refk.index(kk)][1:3]) if kk in refk else (np.nan, np.nan)
                    if state == "NLOS" and np.ndim(Lsum) == 2:
                        e, d, fh, lo1, hi1, top = gp_summary(Lsum, 1.0)
                        _, _, _, lo8, hi8, _ = gp_summary(Lsum, float(naz))
                        rec.update(gp=e, gp_d=d, gp_f=fh, gp_ci1=(lo1, hi1), gp_ci8=(lo8, hi8), gp_top=top,
                                   gp_az=[gp_summary(L, 1.0)[0] if L is not None else np.nan for L in Laz])
                    rows.append(rec)
                    store[kk] = rec
                    if not test:  # 逐格存盘,中途崩溃不丢结果
                        np.save(os.path.join(OUT, "%s_%s%s.npy" % (city, only or "all", SUF)), np.array(rows, dtype=object), allow_pickle=True)
                    print("%-6s %2d %-4s %-4s %-5s eff %5.1f (ref %5.1f) CI4 %s CI9 %s CI16 %s fix %s%s  [%.0f s]"
                          % (g, el, state, v, lab, rec["eff"], rec["ref"],
                             fmtci(rec["ci4"]), fmtci(rec["ci9"]), fmtci(rec["ci16"]),
                             "/".join("%.1f" % rec["fix%.1f" % fv] for fv in FIX_F),
                             ("  GP %.1f f %.2f CI %s|%s" % (rec["gp"], rec["gp_f"], fmtci(rec["gp_ci1"]), fmtci(rec["gp_ci8"]))
                              if "gp" in rec else ""), time.time() - t0), flush=True)
    if not test:
        np.save(os.path.join(OUT, "%s_%s%s.npy" % (city, only or "all", SUF)), np.array(rows, dtype=object), allow_pickle=True)
    return rows


def fmtci(c):
    return "[%5.1f,%6.1f]" % tuple(c) if np.all(np.isfinite(c)) else "[  —  ]"


if __name__ == "__main__":
    if "--az16" in sys.argv:              # 2026-12-18:16 个方位,仰角取 16 方位齐全的;输出 {city}_{group}_az16.npy
        A.AZ_SET, SUF = "16", "_az16"
    NO_GP = "--no-gp" in sys.argv          # 2026-12-11:跳过 REML(城市合并 d_corr 只要 ACF + 16 块 CI)
    grp = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--group=")]
    run(sys.argv[1], test="--test" in sys.argv, only=grp[0] if grp else None)

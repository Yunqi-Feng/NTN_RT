# -*- coding: utf-8 -*-
"""轴 A 二维版分析:距离分箱 ACF + 全区域平面去趋势 + 块 bootstrap

估计器与 validate_geometry_2d.py 里**逐字相同**(1/e 线性插值穿越),
所以合成场给出的回收比 0.95-1.04x(真值 7-10 m)直接适用于这里的数字,
不需要再做偏差校正。

块 bootstrap:每个 200x200 m 区域切成 4 个 100x100 m 象限 -> 共 8 块。
按"点对的第一个点落在哪块"归属,这是总和的一个合法分解,
重采样块即可得到 d_corr 的 CI,而不必重算距离。


【项目索引】
  所属    6. 相关距离(轴 A 二维版的分析)
  论文    方法验证;正式数值见 analyze_elev_sweep.py / report_dcorr_final.py
  输入    results/axis_a2d/axis_a2d_el*.npz
  输出    只打印
  依赖    无项目内依赖
  运行    python analyze_axis_a2d.py
  状态    已完成
"""
import os
import sys
import numpy as np
from scipy.optimize import curve_fit

sys.stdout.reconfigure(encoding="utf-8")
A2 = r"E:\SionnaProjects\results\axis_a2d"
STEP, MAX_LAG, MINP = 2.0, 40.0, 300
NBOOT = 300
RNG = np.random.default_rng(7)
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]
BINS = np.arange(0.0, MAX_LAG + STEP, STEP)
CTR = 0.5 * (BINS[:-1] + BINS[1:])
NB = len(CTR)


def detrend_planar(P, v):
    """每个区域内一阶平面去趋势(调用方按区域切好)"""
    M = np.c_[np.ones(len(v)), P[:, 0], P[:, 1]]
    return v - M @ np.linalg.lstsq(M, v, rcond=None)[0]


def block_sums(P, v, blk, nblk, chunk=1200):
    """逐块累加 ACF 的分子与点对数。返回 (nblk, NB) 两个数组。"""
    num = np.zeros((nblk, NB)); cnt = np.zeros((nblk, NB))
    for i in range(0, len(v), chunk):
        sl = slice(i, i + chunk)
        d = np.linalg.norm(P[sl, None, :] - P[None, :, :], axis=2)
        p = v[sl, None] * v[None, :]
        idx = np.digitize(d.ravel(), BINS) - 1
        bi = np.repeat(blk[sl], len(v))
        ok = (idx >= 0) & (idx < NB)
        np.add.at(num, (bi[ok], idx[ok]), p.ravel()[ok])
        np.add.at(cnt, (bi[ok], idx[ok]), 1.0)
    return num, cnt


def acf_from(num, cnt, var):
    """由分子累加和、点对数与方差得到归一化 ACF;点对数为 0 的 bin 为 NaN"""
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (num.sum(0) / np.maximum(cnt.sum(0), 1)) / var
    a[cnt.sum(0) < MINP] = np.nan
    return a


def cross_1e(acf):
    """与选型验证同一个估计器:首次跌破 1/e,bin 间线性插值"""
    th = 1.0 / np.e
    pc, pa = 0.0, 1.0
    for c, a in zip(CTR, acf):
        if not np.isfinite(a):
            continue
        if a < th <= pa:
            return float(pc + (pa - th) / (pa - a) * (c - pc))
        pc, pa = c, a
    return np.nan


def wfit(acf, cnt_tot, dc0):
    """加权指数拟合(权重 ~ sqrt(点对数)),lag <= 4*dc0"""
    hi = min(MAX_LAG, max(6.0, 4.0 * (dc0 if np.isfinite(dc0) else 5.0)))
    m = np.isfinite(acf) & (CTR <= hi) & (cnt_tot >= MINP)
    if m.sum() < 4:
        return np.nan, np.nan
    w = 1.0 / np.sqrt(cnt_tot[m])
    try:
        p, _ = curve_fit(lambda d, a, dc: a * np.exp(-d / dc), CTR[m], acf[m],
                         p0=[1.0, max(dc0, 1.0)], sigma=w,
                         bounds=([0.2, 0.2], [2.0, 200.0]))
        return float(p[1]), float(p[0])
    except Exception:
        return np.nan, np.nan


for el, state in ((25.0, "NLOS"), (60.0, "LOS")):
    fn = os.path.join(A2, "axis_a2d_el%02.0f.npz" % el)
    if not os.path.exists(fn):
        print("\n[%.0f° 尚未完成,跳过]" % el)
        continue
    f = np.load(fn)
    px, py, reg = f["px"], f["py"], f["region"]
    los = np.asarray(f["mech_los"]) > 1e-9
    sel0 = los if state == "LOS" else ~los
    print("\n" + "=" * 100)
    print("仰角 %.0f°  状态 %s  (%d / %d 点, LOS 占比 %.1f%%)"
          % (el, state, sel0.sum(), len(px), 100 * los.mean()))
    print("=" * 100)
    print("%-7s %8s %8s %9s %9s %9s %9s %9s"
          % ("LSP", "均值", "标准差", "ACF(2m)", "ACF(10m)",
             "d_corr", "95% CI", "拟合dc/a"))
    for key, lab, lg in LSPS:
        x = np.asarray(f[key], float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        sel = sel0 & np.isfinite(x)
        # 分区域去趋势,再合池
        v = np.empty(sel.sum()); P = np.c_[px[sel], py[sel]]
        rr = reg[sel]
        for r in np.unique(rr):
            s = rr == r
            v[s] = detrend_planar(P[s], x[sel][s])
        # 块号 = 区域 x 象限
        blk = np.zeros(len(v), int)
        for r in np.unique(rr):
            s = rr == r
            cx, cy = P[s, 0].mean(), P[s, 1].mean()
            q = (P[s, 0] > cx).astype(int) + 2 * (P[s, 1] > cy).astype(int)
            blk[s] = 4 * int(r) + q
        nblk = blk.max() + 1
        var = v.var()
        num, cnt = block_sums(P, v, blk, nblk)
        acf = acf_from(num, cnt, var)
        dc = cross_1e(acf)
        ct = cnt.sum(0)
        dcf, aa = wfit(acf, ct, dc)
        # 块 bootstrap
        bs = []
        for _ in range(NBOOT):
            pick = RNG.integers(0, nblk, nblk)
            a = acf_from(num[pick], cnt[pick], var)
            d = cross_1e(a)
            if np.isfinite(d):
                bs.append(d)
        ci = (np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)) \
            if len(bs) > 30 else (np.nan, np.nan)
        j2 = int(round(2.0 / STEP)) - 1 if STEP <= 2.0 else 0
        j10 = int(round(10.0 / STEP)) - 1
        print("%-7s %8.2f %8.2f %9.3f %9.3f %9.2f %9s %9s"
              % (lab, np.nanmean(x[sel]), np.nanstd(v),
                 acf[max(j2, 0)], acf[j10] if j10 < NB else np.nan, dc,
                 "%.1f-%.1f" % ci if np.isfinite(ci[0]) else "—",
                 "%.1f/%.2f" % (dcf, aa) if np.isfinite(dcf) else "—"))
    # ACF 曲线逐 bin 打印(CL 与 lgDS)
    print("\n  经验 ACF 逐 bin(括号为点对数,单位 千)")
    for key, lab, lg in (("cl_db", "CL", False), ("ds_ns", "lgDS", True)):
        x = np.asarray(f[key], float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        sel = sel0 & np.isfinite(x)
        P = np.c_[px[sel], py[sel]]; rr = reg[sel]
        v = np.empty(sel.sum())
        for r in np.unique(rr):
            s = rr == r
            v[s] = detrend_planar(P[s], x[sel][s])
        blk = np.zeros(len(v), int)
        num, cnt = block_sums(P, v, blk, 1)
        acf = acf_from(num, cnt, v.var()); ct = cnt.sum(0)
        print("  %-6s" % lab + "".join(
            "%6.3f" % acf[j] if np.isfinite(acf[j]) else "     —"
            for j in range(min(NB, 12))))
        print("  %-6s" % "" + "".join("%6.0f" % (ct[j] / 1e3)
                                      for j in range(min(NB, 12))))
    print("  %-6s" % "lag m" + "".join("%6.0f" % CTR[j]
                                       for j in range(min(NB, 12))))

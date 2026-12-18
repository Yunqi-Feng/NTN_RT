# -*- coding: utf-8 -*-
"""仰角扫描分析:d_corr vs 仰角,对打 38.811 的"相关距离与仰角无关"

估计器与 validate_subsample.py / validate_span.py **逐字相同**
(全区域一阶平面去趋势 + 距离分箱 + 1/e 线性插值穿越),所以那边
给出的回收比(真值 7/10/20/30 m -> 1.05/0.93/0.93/0.80x)直接适用,
不需要再做偏差校正。

三项内置自检:
  1. **平稳性**:400x400 内含 200x200,两者 d_corr 若差异远超 CI,
     说明 400 m 跨度上 LSP 场已不平稳,长程结果要打折
  2. **块 bootstrap**:2 区域 x 4 象限 = 8 块,给 95% CI
  3. **跨度余量**:报 d_corr / 跨度 比值,超过 ~1/8 就说明撞天花板


【项目索引】
  所属    6. 相关距离(仰角扫描的正式分析;估计器的唯一实现)
  论文    fig12_dcorr_single_azimuth、fig13_dcorr_azimuth_mean、fig27_dcorr_los:
          make_figures.py 与 report_dcorr_final.py 都调用这里的 one()
  输入    results/elev_sweep/dcorr_el*.npz
  输出    results/elev_sweep/dcorr_summary.npz(各 LSP、各仰角的 d_corr 与 CI)
  依赖    无项目内依赖
  被调用  make_figures.py、report_dcorr_final.py、analyze_axis_c.py、audit_dcorr_bins.py、
          diag_xpr_kx.py
  估计器  每区平面去趋势 -> 2 m 分箱到 120 m(点对 >= 300)-> 1/e 穿越(线性插值)
          -> 8 块 bootstrap(2 区 x 4 象限);可信性闸门见 audit_dcorr_bins.py
  注意    估计器在真实几何上的回收率随真值下降,约 46 m 处饱和(见 validate_span.py)
  状态    在用
"""
import os
import sys
import numpy as np
from scipy.optimize import curve_fit

sys.stdout.reconfigure(encoding="utf-8")
SW = r"E:\SionnaProjects\results\elev_sweep"
STEP, MAX_LAG, MINP, NBOOT = 2.0, 120.0, 300, 300
BINS = np.arange(0.0, MAX_LAG + STEP, STEP)
CTR = 0.5 * (BINS[:-1] + BINS[1:])
NB = len(CTR)
RNG = np.random.default_rng(11)
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]
# 38.811 水平面相关距离 [m],dense urban;NLOS 一列是街面 UE 的常态
REF_811 = {"CL": (37, 50), "lgDS": (30, 40), "lgASA": (15, 50),
           "lgZSA": (15, 50), "XPR": (None, None)}


def detrend(P, v):
    """一阶平面去趋势 v - (a + b x + c y)(调用方按区域切好)"""
    M = np.c_[np.ones(len(v)), P[:, 0], P[:, 1]]
    return v - M @ np.linalg.lstsq(M, v, rcond=None)[0]


def blocks_of(P, reg):
    """块编号:2 个区域 x 4 个象限(相对区域中心)= 8 块,供块 bootstrap"""
    b = np.zeros(len(P), int)
    for r in np.unique(reg):
        s = reg == r
        cx, cy = P[s, 0].mean(), P[s, 1].mean()
        q = (P[s, 0] > cx).astype(int) + 2 * (P[s, 1] > cy).astype(int)
        b[s] = 4 * int(r) + q
    return b


def pair_sums(P, v, blk, nblk, chunk=1200):
    """逐块累加 ACF 分子与点对数(按点对第一个点所在块归属),分块算距离省内存"""
    num = np.zeros((nblk, NB)); cnt = np.zeros((nblk, NB))
    for i in range(0, len(v), chunk):
        sl = slice(i, i + chunk)
        d = np.linalg.norm(P[sl, None, :] - P[None, :, :], axis=2)
        pr = v[sl, None] * v[None, :]
        idx = np.digitize(d.ravel(), BINS) - 1
        bi = np.repeat(blk[sl], len(v))
        ok = (idx >= 0) & (idx < NB)
        np.add.at(num, (bi[ok], idx[ok]), pr.ravel()[ok])
        np.add.at(cnt, (bi[ok], idx[ok]), 1.0)
    return num, cnt


def to_acf(num, cnt, var):
    """由分子累加和、点对数与方差得到归一化 ACF"""
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (num.sum(0) / np.maximum(cnt.sum(0), 1)) / var
    a[cnt.sum(0) < MINP] = np.nan
    return a


def cross(acf):
    """ACF 首次降到 1/e 处的距离 [m](相邻 bin 线性插值);不穿越返回 NaN"""
    th = 1 / np.e
    pc, pa = 0.0, 1.0
    for c, a in zip(CTR, acf):
        if not np.isfinite(a):
            continue
        if a < th <= pa:
            return float(pc + (pa - th) / (pa - a) * (c - pc))
        pc, pa = c, a
    return np.nan


def one(P, reg, x):
    """返回 (d_corr, CI低, CI高, 拟合dc, 拟合a)"""
    v = np.empty(len(x))
    for r in np.unique(reg):
        s = reg == r
        v[s] = detrend(P[s], x[s])
    blk = blocks_of(P, reg)
    nb = blk.max() + 1
    var = v.var()
    num, cnt = pair_sums(P, v, blk, nb)
    acf = to_acf(num, cnt, var)
    dc = cross(acf)
    bs = [cross(to_acf(num[k], cnt[k], var))
          for k in (RNG.integers(0, nb, nb) for _ in range(NBOOT))]
    bs = [b for b in bs if np.isfinite(b)]
    ci = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) \
        if len(bs) > 30 else (np.nan, np.nan)
    ct = cnt.sum(0)
    # ★ 可信性闸门。实测教训:70° NLOS 只有 705 点,各 2 m bin 的点对数
    #   仅 188-314,多数跌破 MINP 被置 NaN,于是 1/e 穿越是在相隔 14 m
    #   的两个有效 bin 之间插值出来的 —— 那个 7.9 m 完全不可用。
    #   判据:10 m 内至少 3 个有效 bin,且相邻有效 bin 间隔 <= 6 m。
    _ok = np.isfinite(acf) & (ct >= MINP)
    _ok[0] = False                      # bin 0 只有自配对
    _i = np.flatnonzero(_ok)
    if len(_i) == 0 or (CTR[_i] <= 10.0).sum() < 3             or np.max(np.diff(np.r_[0.0, CTR[_i]])) > 6.0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, acf
    hi = min(MAX_LAG, max(8.0, 4.0 * (dc if np.isfinite(dc) else 8.0)))
    m = np.isfinite(acf) & (CTR <= hi) & (ct >= MINP)
    fdc, fa = np.nan, np.nan
    if m.sum() >= 4:
        try:
            p, _ = curve_fit(lambda d, a, s: a * np.exp(-d / s), CTR[m],
                             acf[m], p0=[1.0, max(dc, 1.0)],
                             sigma=1 / np.sqrt(ct[m]),
                             bounds=([0.2, 0.2], [2.0, 300.0]))
            fdc, fa = float(p[1]), float(p[0])
        except Exception:
            pass
    return dc, ci[0], ci[1], fdc, fa, acf


if __name__ == "__main__":
    files = sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el")) \
        if os.path.isdir(SW) else []
    if not files:
        print("还没有 dcorr_el*.npz,先跑 run_elev_sweep.py --scan a")
        sys.exit(0)

    RES = {}
    for fn in files:
        f = np.load(os.path.join(SW, fn))
        el = float(f["elev"])
        P = np.c_[f["px"], f["py"]]
        reg = np.asarray(f["region"], int)
        los = np.asarray(f["mech_los"]) > 1e-9
        print("\n" + "=" * 112)
        print("仰角 %.0f°   %d 点   LOS 占比 %.1f%%   samples=%.0e   edge=%d"
              % (el, len(P), 100 * los.mean(), float(f["samples"]),
                 int(f["edge"])))
        print("=" * 112)
        print("%-7s %-6s %8s %8s %13s %11s %9s %9s %9s"
             % ("LSP", "状态", "点数", "均值", "d_corr(95%CI)", "拟合dc/a",
                "内圈200m", "38.811", "倍数"))
        for state in ("ALL", "NLOS", "LOS"):
            sel0 = {"ALL": np.ones(len(P), bool), "NLOS": ~los, "LOS": los}[state]
            if sel0.sum() < 400:
                continue
            for key, lab, lg in LSPS:
                x = np.asarray(f[key], float)
                if lg:
                    x = np.log10(np.maximum(x, 1e-3))
                s = sel0 & np.isfinite(x)
                dc, lo, hi, fdc, fa, acf = one(P[s], reg[s], x[s])
                # 内圈 200x200 平稳性自检
                ctr = {r: (P[reg == r, 0].mean(), P[reg == r, 1].mean())
                       for r in np.unique(reg)}
                inner = np.array([max(abs(px - ctr[r][0]), abs(py - ctr[r][1]))
                                  <= 100.0
                                  for px, py, r in zip(P[:, 0], P[:, 1], reg)])
                si = s & inner
                dci = one(P[si], reg[si], x[si])[0] if si.sum() > 400 else np.nan
                ref = REF_811[lab][0 if state == "LOS" else 1]
                print("%-7s %-6s %8d %8.2f %13s %11s %9s %9s %9s"
                      % (lab, state, s.sum(), np.nanmean(x[s]),
                         "%.1f (%.1f-%.1f)" % (dc, lo, hi),
                         "%.1f/%.2f" % (fdc, fa) if np.isfinite(fdc) else "—",
                         "%.1f" % dci if np.isfinite(dci) else "—",
                         "%d" % ref if ref else "—",
                         "%.1fx" % (ref / dc) if ref and np.isfinite(dc)
                         else "—"))
                RES.setdefault((lab, state), []).append((el, dc, lo, hi))
            print("  " + "-" * 108)

    # ---------------- 仰角依赖汇总 ----------------
    print("\n" + "=" * 112)
    print("d_corr [m] vs 仰角  —— 38.811 认为这一行应该是常数")
    print("=" * 112)
    els = sorted({e for v in RES.values() for e, *_ in v})
    print("%-7s %-6s" % ("LSP", "状态") + "".join("%9.0f°" % e for e in els)
          + "%10s %9s" % ("最大/最小", "38.811"))
    for (lab, state), v in sorted(RES.items()):
        m = dict((e, d) for e, d, *_ in v)
        vals = [m.get(e, np.nan) for e in els]
        fin = [x for x in vals if np.isfinite(x)]
        ref = REF_811[lab][0 if state == "LOS" else 1]
        print("%-7s %-6s" % (lab, state)
              + "".join("%10.1f" % x if np.isfinite(x) else "%10s" % "—"
                        for x in vals)
              + "%10s %9s" % ("%.2fx" % (max(fin) / min(fin)) if len(fin) > 1
                              else "—", "%d" % ref if ref else "—"))

    np.savez_compressed(os.path.join(SW, "dcorr_summary.npz"),
                        **{"%s|%s" % k: np.array(v) for k, v in RES.items()})
    print("\n汇总已存 dcorr_summary.npz")

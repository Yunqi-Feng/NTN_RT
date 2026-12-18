# -*- coding: utf-8 -*-
"""8 方位路径级 K(双极化、VV、RHCP)的汇总,R1+R2 的 LOS 点,S2,2e6 射线

输入 run_rr_azimuths.py 的 rr_az{az}_el{el}.npz。统计方法同 analyze_k_factor_formal.py:
  均值 / σ [dB](8 方位合并);均值的空间块 bootstrap 95% CI(8 方位联合重抽,500 次,种子 11);
  方位极差 = 8 个方位各自均值的 max − min;90° 只有 206°。
对照(同点比较,逐点差的中位与 95% 分位):
  1. 本次 dual 对正式扫描 mech_los 算出的 K_path(同场景、同射线数、同种子,应几乎相同)
  2. 本次 206° 的 RR 对 run_microgrid_exact 中心阵元的 RR(2e5 射线,fig29 的临时曲线)
  3. 同点 RR − dual(配对差)
38.811 dense urban LOS K μ/σ 抄自 ref_38811。

【项目索引】
  所属    5. LSP 与 38.811 对比(K 因子)
  输入    results/rr_az/rr_az*_el*.npz;results/formal/S2_s42_az*_el*.npz;
          results/microgrid/mgx_el*_s42.npz
  输出    results/rr_az/k_rr_az.txt、results/rr_az/k_rr_az.npz(keys / val:mean, lo, hi, sd, 极差, n)
  依赖    analyze_formal_sweep、analyze_elev_sweep、ref_38811
  运行    python analyze_rr_azimuths.py
  状态    在用(2026-12-02 新建)
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_formal_sweep as A          # noqa
import analyze_elev_sweep as E            # noqa
import ref_38811 as R                     # noqa

RR_DIR = os.path.join(A.ROOT, "results", "rr_az")
MG_DIR = os.path.join(A.ROOT, "results", "microgrid")
EL9 = [10, 20, 30, 40, 50, 60, 70, 80, 90]
KEYS = ("kpath_dual", "kpath_VV", "kpath_RR", "ktap_dual", "ktap_VV", "ktap_RR")


def azs(el):
    return [A.AZ_REF] if el == 90 else A.AZIMS


def full(d, key, n):
    """按正式扫描点号铺成长度 n 的数组,未算的点为 NaN"""
    x = np.full(n, np.nan)
    ok = d["n_los"] == 1
    x[d["idx"][ok]] = d[key][ok]
    return x


def main():
    lines = []

    def pr(s=""):
        print(s, flush=True)
        lines.append(s)

    f0 = A.load("S2", 42, A.AZ_REF, 10)
    P = np.c_[f0["px"], f0["py"]]
    REG = np.asarray(f0["region"])
    N = len(REG)
    BLK = E.blocks_of(P, REG)
    gblk = np.unique(BLK[np.isin(REG, (0, 1))])
    rng = np.random.default_rng(11)
    store = {}

    pr("路径级 / 时延格 K,R1+R2 的 LOS 点,S2,2e6 射线,8 方位合并(90° 只有 206°)")
    pr("格式:均值 (95%% 块 bootstrap CI) / σ  方位极差;38.811 dense urban LOS μ / σ")
    D = {}
    for el in EL9:
        D[el] = [np.load(os.path.join(RR_DIR, "rr_az%03d_el%02d.npz" % (az % 360, el))) for az in azs(el)]
    for key in KEYS:
        pr("\n=== %s ===" % key)
        pr("仰角  点数   均值 (CI) / σ  极差                 38.811")
        for el in EL9:
            K = np.array([full(d, key, N) for d in D[el]])               # (n_az, N)
            ok = np.isfinite(K)
            x = K[ok]
            bs = []
            for _ in range(500):
                kk = rng.choice(gblk, len(gblk), replace=True)
                idx = np.concatenate([np.flatnonzero(BLK == k) for k in kk])
                sub = K[:, idx][ok[:, idx]]
                bs.append(sub.mean())
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            per = np.array([K[i][ok[i]].mean() for i in range(len(K))])
            rg = per.max() - per.min() if len(per) > 1 else np.nan
            store["%s|%d" % (key, el)] = [x.mean(), lo, hi, x.std(ddof=1), rg, len(x)]
            k = int(np.argmin(np.abs(R.ELEV - el)))
            pr("%-4d %6d  %5.2f (%5.2f–%5.2f) / %4.2f  %s   %4.1f / %3.1f"
               % (el, len(x), x.mean(), lo, hi, x.std(ddof=1), A.fmt(rg, "%4.2f"),
                  R.LOS["K_mu"][k], R.LOS["K_sd"][k]))
            if key == "kpath_RR":
                store["%s|per_az|%d" % (key, el)] = list(per) + [np.nan] * (8 - len(per))

    pr("\n=== kpath_RR 各方位均值 [dB] ===")
    pr("仰角 " + "".join("%7d°" % a for a in A.AZIMS))
    for el in EL9:
        v = store["kpath_RR|per_az|%d" % el]
        pr("%-4d " % el + "".join("%8s" % A.fmt(x, "%.2f") for x in v))

    # ---- 对照
    pr("\n=== 对照 1:本次 dual 对正式扫描 mech_los 的 K_path,同点逐点 |Δ| [dB]:中位 / 95% 分位 / 最大;点数 ===")
    for el in EL9:
        dd = []
        for az, d in zip(azs(el), D[el]):
            f = A.load("S2", 42, az, el)
            m = np.asarray(f["mech_los"], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                kf = 10 * np.log10(m / (1 - m))
            x = full(d, "kpath_dual", N)
            s = np.isfinite(x) & np.isfinite(kf)
            dd.append(np.abs(x[s] - kf[s]))
        dd = np.concatenate(dd)
        pr("  %2d°  %.3f / %.3f / %.2f   n=%d" % (el, np.median(dd), np.percentile(dd, 95), dd.max(), len(dd)))

    pr("\n=== 对照 2:206° 的 RR,本次(2e6)对 run_microgrid_exact 中心阵元(2e5),同点 ===")
    pr("  仰角  点数  均值 本次 / 2e5   逐点 |Δ| 中位 / 95% 分位 / 最大")
    for el in EL9:
        d = D[el][azs(el).index(A.AZ_REF)]
        x = full(d, "kpath_RR", N)
        g = np.load(os.path.join(MG_DIR, "mgx_el%02d_s42.npz" % el))
        y = np.full(N, np.nan)
        m = np.isin(g["region"], (0, 1)) & (g["los"] > 0.5) & np.isfinite(g["kpath_RR"])
        y[g["idx"][m]] = g["kpath_RR"][m]
        s = np.isfinite(x) & np.isfinite(y)
        a = np.abs(x[s] - y[s])
        pr("  %2d°  %5d  %5.2f / %5.2f     %.2f / %.2f / %.1f"
           % (el, s.sum(), x[s].mean(), y[s].mean(), np.median(a), np.percentile(a, 95), a.max()))
        store["cmp206|%d" % el] = [x[s].mean(), y[s].mean(), np.median(a), np.percentile(a, 95), a.max(), s.sum()]

    pr("\n=== 对照 3:同点 RR − dual [dB],8 方位合并:均值 / 中位 / 10–90% 分位 ===")
    for el in EL9:
        df = []
        for d in D[el]:
            a, b = full(d, "kpath_RR", N), full(d, "kpath_dual", N)
            s = np.isfinite(a) & np.isfinite(b)
            df.append(a[s] - b[s])
        df = np.concatenate(df)
        q = np.percentile(df, [10, 50, 90])
        pr("  %2d°  %5.2f / %5.2f / %5.2f–%5.2f" % (el, df.mean(), q[1], q[0], q[2]))
        store["rr_minus_dual|%d" % el] = [df.mean(), q[1], q[0], q[2], np.nan, len(df)]

    keys = sorted(store)
    np.savez(os.path.join(RR_DIR, "k_rr_az.npz"), keys=np.array(keys),
             val=np.array([np.r_[store[k], [np.nan] * (8 - len(store[k]))] for k in keys], float))
    open(os.path.join(RR_DIR, "k_rr_az.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("已写入 k_rr_az.txt / k_rr_az.npz")


if __name__ == "__main__":
    main()

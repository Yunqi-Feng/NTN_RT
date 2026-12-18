# -*- coding: utf-8 -*-
"""正式扫描的 K 因子,两种定义,对 38.811(LOS,dense urban)

定义(都只在几何 LOS 点上有值;38.811 的 NLOS K 为 N/A)
  K_path  路径级:直射径功率 / 其余所有径功率 = mech_los / (1 − mech_los)。
          地面反射、近处墙面反射都算在分母里。与 38.901 快衰落生成里 K_R 的含义
          (LOS 射线功率对各簇)最接近。
  K_tap   带宽受限:首个时延格(相对首达径 0–11.7 ns)的功率 / 其余时延格功率,
          用存盘的 PDP(128 格 × 11.72 ns,fast_solver.PDP_BINS / PDP_MAX_NS)。
          LOS 点上首达径就是直射径,所以首格 = 直射径 + 11.7 ns 以内的所有径。
          1.5 m 高 UE 的地面反射比直射径晚 2·h·sinθ/c = 1.7 ns(10°)到 10 ns(90°),
          全在首格里。11.7 ns 约相当于 85 MHz 带宽能分辨的抽头;格宽是存盘时定死的,
          不能改窗口。功率按非相干相加(局部平均),不是某一点上的相干抽头功率。
  两者分子分母都用同一种 2x2 双极化求和,双极化的 3 dB 在比值里抵消;
  散射径里的交叉极化功率进了分母,对单极化 K 略偏低,这里不修正。

统计(R1+R2 为主,R3 单列;8 个方位合并)
  均值 / σ [dB];均值的空间块 bootstrap 95% CI(8 方位联合重抽);方位间极差;
  206° 上种子 42 与 43 的均值差;S3M1 / S3M2(树冠衰减直射径)同样给出。
  相关距离:8 方位合并 ACF(同 analyze_formal_sweep 的估计器与闸门),38.811 LOS K 为 12 m。

【项目索引】
  所属    5. LSP 与 38.811 对比(K 因子)
  输入    results/formal/{S2,S3M1,S3M2}_s{42,43}_az*_el*.npz(mech_los、pdp)
  输出    results/formal/k_factor.txt、results/formal/k_factor.npz、
          results/figures/formal/k_factor.png(预览)
  依赖    analyze_formal_sweep(load、los_of、iso_sums、acf_from、gated、boot_blocks、ci)、
          analyze_elev_sweep(blocks_of、cross、MINP)、ref_38811、fast_solver 常量(只抄数值)
  运行    python analyze_k_factor_formal.py
  状态    在用(2026-12-01 新建)
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_formal_sweep as A          # noqa
import analyze_elev_sweep as E            # noqa
import ref_38811 as R                     # noqa

PDP_NS = 1500.0 / 128                     # fast_solver.PDP_MAX_NS / PDP_BINS(不 import,避免加载 sionna)
EL9 = [10, 20, 30, 40, 50, 60, 70, 80, 90]
DEFS = ("path", "tap")
FIG = os.path.join(A.ROOT, "results", "figures", "formal")


_cache = {}


def load_full(var, seed, az, el):
    """只留 K 需要的字段;PDP 压成 [首格, 其余格之和] 两列,省内存"""
    k = (var, seed, az, el)
    if k not in _cache:
        f = np.load(A.fname(var, seed, az, el))
        p = np.asarray(f["pdp"], float)
        _cache[k] = dict(mech_los=np.asarray(f["mech_los"], float), px=np.asarray(f["px"], float),
                         py=np.asarray(f["py"], float), region=np.asarray(f["region"], int),
                         pdp2=np.c_[p[:, 0], p[:, 1:].sum(1)])
    return _cache[k]


def kvals(f, d):
    """每点 K [dB];非 LOS 点或分母为 0 时 NaN"""
    if d == "path":
        m = np.asarray(f["mech_los"], float)
        num, den = m, 1 - m
    else:
        num, den = f["pdp2"][:, 0], f["pdp2"][:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 10 * np.log10(num / den)
    k[~A.los_of(f) | ~np.isfinite(k)] = np.nan
    return k


def files(var, el):
    return [load_full(var, 42, az, el) for az in ([A.AZ_REF] if el == 90 else A.AZIMS)]


def main():
    lines = []

    def pr(s=""):
        print(s, flush=True)
        lines.append(s)

    f0 = load_full("S2", 42, A.AZ_REF, 10)
    P = np.c_[f0["px"], f0["py"]]
    REG = f0["region"]
    BLK = E.blocks_of(P, REG)
    NBLK = BLK.max() + 1
    rng = np.random.default_rng(11)
    groups = {"R1+R2": np.isin(REG, (0, 1)), "R3": REG == 2}
    gblk = {g: np.unique(BLK[m]) for g, m in groups.items()}
    store = {}

    pr("K 因子,两种定义(K_path:直射径 / 其余;K_tap:0–%.1f ns 首格 / 其余),LOS 点,8 方位合并" % PDP_NS)
    pr("括号:均值的空间块 bootstrap 95% CI;方位极差 = 8 个方位均值的 max − min;种子 = 206° 上 s43 − s42")
    pr("90° 只有 206° 一个方位。38.811 dense urban LOS K μ/σ 见末列。")
    for g, gm in groups.items():
        for var in A.VARS:
            pr("\n=== %s  %s ===" % (g, var))
            pr("%-4s %6s | %-31s | %-31s | %s" % ("仰角", "LOS点", "K_path 均值 (CI) / σ  极差 种子",
                                                 "K_tap 均值 (CI) / σ  极差 种子", "38.811"))
            for el in EL9:
                fs = files(var, el)
                row = []
                for d in DEFS:
                    K = np.array([kvals(f, d) for f in fs])            # (n_az, N)
                    ok = np.isfinite(K) & gm[None, :]
                    x = K[ok]
                    if len(x) < 30:
                        row.append(None); continue
                    bs = []
                    for _ in range(500):
                        kk = rng.choice(gblk[g], len(gblk[g]), replace=True)
                        idx = np.concatenate([np.flatnonzero(BLK == k) for k in kk])
                        sub = K[:, idx][ok[:, idx]]
                        bs.append(sub.mean() if len(sub) else np.nan)
                    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                    per = np.array([K[i][ok[i]].mean() if ok[i].sum() >= 30 else np.nan for i in range(len(K))])
                    rg = np.nanmax(per) - np.nanmin(per) if np.isfinite(per).sum() >= 2 else np.nan
                    sd_ = np.nan
                    if el != 90:
                        a42 = kvals(load_full(var, 42, A.AZ_REF, el), d)
                        a43 = kvals(load_full(var, 43, A.AZ_REF, el), d)
                        m = gm & np.isfinite(a42) & np.isfinite(a43)
                        sd_ = a43[m].mean() - a42[m].mean()
                    row.append((len(x), x.mean(), lo, hi, x.std(ddof=1), rg, sd_))
                    store["%s|%s|%s|%d" % (g, var, d, el)] = [x.mean(), lo, hi, x.std(ddof=1), rg, len(x)]
                k = int(np.argmin(np.abs(R.ELEV - el)))
                n = row[0][0] if row[0] else 0
                cells = []
                for r in row:
                    cells.append("%-31s" % ("—" if r is None else "%5.2f (%5.2f–%5.2f) / %4.2f  %4.2f %+5.2f"
                                            % (r[1], r[2], r[3], r[4], r[5], r[6])))
                pr("%-4d %6d | %s | %s | %4.1f / %3.1f" % (el, n, cells[0], cells[1],
                                                          R.LOS["K_mu"][k], R.LOS["K_sd"][k]))

    # ---- 相关距离(R1+R2,S2,8 方位合并)
    pr("\n=== K 的相关距离 [m],R1+R2,S2,8 方位合并(95%% CI;38.811 LOS K = %d m) ===" % R.DCORR["LOS"]["K"])
    gm = groups["R1+R2"]
    for el in EL9[:-1]:
        out = []
        for d in DEFS:
            NUM = CNT = 0.0
            for f in files("S2", el):
                x = kvals(f, d)
                s = gm & np.isfinite(x)
                for r in (0, 1):                                   # 每区点数太少的不用(同 N_REG)
                    if (s & (REG == r)).sum() < A.N_REG:
                        s &= REG != r
                if s.sum() < A.N_REG:
                    continue
                num, cnt = A.iso_sums(P[s], REG[s], x[s], BLK[s], NBLK)
                NUM = NUM + num
                CNT = CNT + cnt
            if np.ndim(NUM) == 0:
                out.append("—"); continue
            acf, ct = A.acf_from(NUM, CNT, E.MINP)
            dc = A.gated(acf, ct, E.MINP)
            bs = [E.cross(A.acf_from(NUM[kk], CNT[kk], E.MINP)[0])
                  for kk in (A.boot_blocks(gblk["R1+R2"], rng) for _ in range(300))]
            lo, hi = A.ci(bs)
            store["dc|%s|%d" % (d, el)] = [dc, lo, hi]
            out.append("%s %s (%s–%s)" % (d, A.fmt(dc), A.fmt(lo), A.fmt(hi)))
        pr("%-4d %s" % (el, "   ".join(out)))

    keys = sorted(store)
    np.savez(os.path.join(A.OUT, "k_factor.npz"), keys=np.array(keys),
             val=np.array([np.r_[store[k], [np.nan] * (6 - len(store[k]))] for k in keys], float))
    fn = os.path.join(A.OUT, "k_factor.txt")
    open(fn, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("已写入", fn)

    # ---- 预览图
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for d, mk, c in (("path", "o-", "#c0392b"), ("tap", "s--", "#2980b9")):
        y = np.array([store["R1+R2|S2|%s|%d" % (d, e)] for e in EL9])
        ax.errorbar(EL9, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt=mk, color=c, mfc="w",
                    capsize=3, label={"path": "RT, path level (direct / rest)",
                                      "tap": "RT, first 11.7 ns tap / rest"}[d])
        y3 = np.array([store["R3|S3M2|%s|%d" % (d, e)][0] for e in EL9])
        ax.plot(EL9, y3, mk[0] + ":", color=c, alpha=0.6, label="R3 with trees (S3M2), %s" % d)
    ax.errorbar(R.ELEV, R.LOS["K_mu"], R.LOS["K_sd"], fmt="k^-.", capsize=3, alpha=0.8,
                label=r"TR 38.811 LOS $\mu_K \pm \sigma_K$")
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("K-factor [dB]")
    ax.set_title("LOS K-factor, R1+R2 (95% CI), 8 azimuths pooled", fontsize=9)
    ax.legend(fontsize=7); fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "k_factor.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()

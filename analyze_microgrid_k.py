# -*- coding: utf-8 -*-
"""包络 K(逐阵元真实追踪微网格)与路径级 / 时延格 K 的同点比较,对 38.811

输入 run_microgrid_exact.py 的 results/microgrid/mgx_el*_s{42,43}.npz(206°,每区 334 点)。
三种定义在同一次求解、同一批点上:
  K_path  中心阵元:直射径 / 其余径(dual、VV、RR 三种极化)
  K_tap   中心阵元:0–11.72 ns / 其余
  K_env   49 点(1.5 m 层,kenvh)或 98 点(两层,kenv3)的 Greenstein 包络 K(VV、RR)
统计方式:
  - Greenstein 估计在 γ ≥ 1(比瑞利更散)时取下限 −30 dB,所以 dB 均值会被下限拉低。
    这里给中位数、四分位距、落在下限的比例,并给"线性均值再换 dB"作参考;38.811 给的是 dB 均值。
  - 单点估计噪声:半分法方差的中位数开方。
  - 种子噪声:前 20 点 / 区换种子 43,逐点 |ΔK| 中位数。
  - 一致性检查:K_path(dual,2e5 射线,中心阵元)对正式扫描同点的 K_path(2e6 射线,mech_los)。

【项目索引】
  所属    5. LSP 与 38.811 对比(K 因子)
  输入    results/microgrid/mgx_el*_s{42,43}.npz、results/formal/S2_s42_az206_el*.npz
  输出    results/microgrid/k_envelope.txt、results/figures/formal/k_envelope.png
  依赖    analyze_formal_sweep(load、los_of)、ref_38811
  运行    python analyze_microgrid_k.py
  状态    2026-12-01 新建
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_formal_sweep as AF          # noqa
import ref_38811 as R                      # noqa

MG = os.path.join(AF.ROOT, "results", "microgrid")
FIG = os.path.join(AF.ROOT, "results", "figures", "formal")
ELS = [10, 20, 30, 40, 50, 60, 70, 80, 90]
DEF_LOS = ["kpath_dual", "kpath_VV", "kpath_RR", "ktap_dual", "ktap_VV", "ktap_RR",
           "kenvh_VV", "kenvh_RR", "kenv3_VV", "kenv3_RR"]
DEF_NLOS = ["kenvh_VV", "kenvh_RR", "kenv3_VV", "kenv3_RR"]
FLOOR = -30.0


def stats(x):
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return None
    q1, md, q3 = np.percentile(x, [25, 50, 75])
    lin = 10 * np.log10(np.mean(10 ** (x / 10)))
    return dict(n=len(x), med=md, q1=q1, q3=q3, mean=x.mean(), sd=x.std(ddof=1),
                floor=100 * np.mean(x <= FLOOR + 1e-9), lin=lin)


def main():
    lines = []

    def pr(s=""):
        print(s, flush=True)
        lines.append(s)

    D = {el: dict(np.load(os.path.join(MG, "mgx_el%02d_s42.npz" % el))) for el in ELS
         if os.path.exists(os.path.join(MG, "mgx_el%02d_s42.npz" % el))}
    N = {el: dict(np.load(os.path.join(MG, "mgx_el%02d_s43.npz" % el))) for el in ELS
         if os.path.exists(os.path.join(MG, "mgx_el%02d_s43.npz" % el))}
    els = sorted(D)
    pr("包络 K 与路径级 / 时延格 K,同点比较(206°,S2,每区 334 点;真实逐阵元追踪,每源 2e5 射线)")
    pr("每格:中位 [四分位距] / dB 均值 ± σ / 落在 −30 dB 下限的比例;线性均值(dB)作参考")
    store = {}
    for g, rs in (("R1+R2", (0, 1)), ("R3", (2,))):
        for state, defs in (("LOS", DEF_LOS), ("NLOS", DEF_NLOS)):
            pr("\n" + "=" * 100)
            pr("%s  %s" % (g, state))
            pr("=" * 100)
            for k in defs:
                pr("\n  %s" % k)
                for el in els:
                    d = D[el]
                    m = np.isin(d["region"], rs) & ((d["los"] > 0.5) if state == "LOS" else (d["los"] < 0.5))
                    s = stats(d[k][m]) if k in d else None
                    kk = int(np.argmin(np.abs(R.ELEV - el)))
                    ref = "%4.1f / %3.1f" % (R.LOS["K_mu"][kk], R.LOS["K_sd"][kk]) if state == "LOS" else "N/A"
                    if s is None:
                        pr("   %2d°  点数不足" % el)
                        continue
                    store[(g, state, k, el)] = s
                    vn = ""
                    if "v" + k in d:
                        vn = "  单点噪声 %.1f dB" % np.sqrt(np.nanmedian(d["v" + k][m]))
                    pr("   %2d°  n=%4d  %6.1f [%6.1f,%6.1f]  %6.1f ± %4.1f  下限 %4.1f%%  线性 %6.1f%s   38.811 %s"
                       % (el, s["n"], s["med"], s["q1"], s["q3"], s["mean"], s["sd"], s["floor"], s["lin"], vn, ref))

    pr("\n" + "=" * 100)
    pr("种子噪声(前 20 点 / 区,种子 43 对 42):逐点 |ΔK| 中位数 [dB]")
    pr("=" * 100)
    for el in els:
        if el not in N:
            continue
        a, b = D[el], N[el]
        pos = {int(i): j for j, i in enumerate(a["idx"])}
        ia = np.array([pos[int(i)] for i in b["idx"]])
        row = []
        for k in ("kpath_dual", "ktap_dual", "kenvh_VV", "kenvh_RR", "kenv3_VV", "kenv3_RR"):
            x, y = a[k][ia], b[k]
            for st, m in (("L", a["los"][ia] > 0.5), ("N", a["los"][ia] < 0.5)):
                ok = m & np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 5:
                    row.append("%s%s %.2f" % (k.replace("_", ""), st, np.median(np.abs(x[ok] - y[ok]))))
        pr("  %2d°  %s" % (el, "  ".join(row)))

    pr("\n一致性:中心阵元 K_path(dual,2e5)对正式扫描同点 K_path(2e6,mech_los),LOS 点")
    for el in els:
        if el == 90 and not os.path.exists(AF.fname("S2", 42, AF.AZ_REF, 90)):
            continue
        f = AF.load("S2", 42, AF.AZ_REF, el)
        d = D[el]
        ml = f["mech_los"][d["idx"]]
        with np.errstate(divide="ignore"):
            kf = 10 * np.log10(ml / (1 - ml))
        m = (d["los"] > 0.5) & AF.los_of(f)[d["idx"]] & np.isfinite(kf)
        agree = np.mean((d["los"] > 0.5) == AF.los_of(f)[d["idx"]])
        pr("  %2d°  LOS 判定一致 %.1f%%;K_path 均值 微网格 %.2f / 正式 %.2f dB,逐点差中位 %.2f dB"
           % (el, 100 * agree, d["kpath_dual"][m].mean(), kf[m].mean(), np.median(np.abs(d["kpath_dual"][m] - kf[m]))))

    fn = os.path.join(MG, "k_envelope.txt")
    open(fn, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("已写入", fn)

    # 预览图:R1+R2 LOS,中位数
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    sty = {"kpath_dual": ("o:", "#7f8c8d", "path, 2x2 power sum (formal sweep)"),
           "kpath_VV": ("o-", "#c0392b", "path, VV"), "kpath_RR": ("o--", "#e67e22", "path, RHCP"),
           "ktap_VV": ("s-", "#2980b9", "11.7 ns tap, VV"), "ktap_RR": ("s--", "#5dade2", "11.7 ns tap, RHCP"),
           "kenvh_VV": ("^-", "#27ae60", "envelope 1.5 m, VV"), "kenvh_RR": ("^--", "#82e0aa", "envelope 1.5 m, RHCP"),
           "kenv3_VV": ("d-", "#8e44ad", "envelope 2 layers, VV"), "kenv3_RR": ("d--", "#bb8fce", "envelope 2 layers, RHCP")}
    for k, (mk, c, lb) in sty.items():
        y = [store.get(("R1+R2", "LOS", k, el), {}).get("med", np.nan) for el in els]
        ax.plot(els, y, mk, color=c, mfc="w", label=lb)
    ax.errorbar(R.ELEV, R.LOS["K_mu"], R.LOS["K_sd"], fmt="k^-.", capsize=3, alpha=0.8, label=r"TR 38.811 $\mu_K\pm\sigma_K$")
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("K-factor [dB], median over LOS positions")
    ax.set_title("LOS K-factor by definition, R1+R2, azimuth 206°", fontsize=9)
    ax.legend(fontsize=6.5, ncol=2); fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "k_envelope.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()

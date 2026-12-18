# -*- coding: utf-8 -*-
"""相关距离方案 2:双尺度模型拟合(与方案 1 并列,结果单独存放,不覆盖方案 1)

模型:ρ(h) = (1−f)·[w·exp(−h/d1) + (1−w)·exp(−h/d2)] + f·δ(h),d1 < d2。
  d1 = 短尺度,d2 = 长尺度,w = 短分量在相关部分中的权重,f = 块金(短于网格的无关变化)。
  短尺度方差份额 s = f + (1−f)·w;长尺度份额 1 − s。
  方案 1(单指数 + 块金)是 w = 0 的特例,同一网格上一起拟合,给出 SSE 比值作对照。
估计:与 dcorr_model.py 相同的"估计器期望 ACF":同一组点、每区平面去趋势、2 m 分箱,
  Σ 对模板线性,所以由方案 1 存下的模板(dcorr_cells.pkl)直接组合,不再算矩阵。
  网格搜索(d 45 个对数点 0.5–400 m,w 0–1 步 0.05,f 0–0.8 步 0.1),Cressie 加权最小二乘;
  块 bootstrap(与方案 1 同样的块)给 CI。
可辨识性:最短有效滞后约 2.4 m(dcorr_model.RES)。d1 < 2.4 m 时短分量与块金分不开,
  只有份额 s 有意义。合成验证发现:单指数场也会被拟成两个相近的尺度(如 16.5/20.7 m),
  所以另要求 d2/d1 ≥ 3。每格按 bootstrap 归类:双尺度(≥ 90%)、短分量低于网格、单尺度、不定。
  只有"双尺度"时报 d1;其余只报 s 与 d2。

【项目索引】
  所属    相关距离方法学(方案 2)
  输入    results/formal/dcorr_cells.pkl(analyze_formal_sweep.py 写)
  输出    results/formal/dcorr_two_scale.{txt,npz};synth:results/formal/dcorr_two_scale_synth.txt
  运行    python dcorr_two_scale.py synth [重复次数]    # 合成场验证
          python dcorr_two_scale.py run
  状态    2026-12-05 新建
"""
import os
import sys
import pickle
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import analyze_elev_sweep as E                             # noqa
import dcorr_model as DM                                   # noqa

OUT = os.path.join(ROOT, "results", "formal")
DG = np.geomspace(0.5, 400.0, 45)
WG = np.linspace(0.0, 1.0, 21)
FG = np.linspace(0.0, 0.8, 9)
I1, I2 = np.triu_indices(len(DG), 1)                       # d1 < d2
NBOOT = 200
_LN = np.log(DM.DNODE)


def _interp(A):
    """模板节点 → DG,沿 log d 线性插值"""
    x = np.log(DG)
    j = np.clip(np.searchsorted(_LN, x) - 1, 0, len(_LN) - 2)
    t = ((x - _LN[j]) / (_LN[j + 1] - _LN[j])).reshape((-1,) + (1,) * (A.ndim - 1))
    return A[j] * (1 - t) + A[j + 1] * t


def fit_bins(ct):
    ok = (ct >= E.MINP) & (E.CTR <= DM.FIT_MAX)
    ok[0] = False
    i = np.flatnonzero(ok)
    if len(i) == 0 or (E.CTR[i] <= 10.0).sum() < 3 or np.max(np.diff(np.r_[0.0, E.CTR[i]])) > 6.0:
        return None
    return i


def tensor(tl, bi):
    """期望 ACF[d 对, w, f, 箱](只取拟合箱 bi)"""
    num, cnt = 0.0, 0.0
    w = WG[None, :, None, None]
    f = FG[None, None, :, None]
    for T in tl:
        NR = _interp(T["NR"])[:, bi]
        TR = _interp(T["TR"])
        nr = w * NR[I1][:, None, None, :] + (1 - w) * NR[I2][:, None, None, :]
        tr = w * TR[I1][:, None, None, None] + (1 - w) * TR[I2][:, None, None, None]
        num = num + ((1 - f) * nr + f * T["NI"][bi]) / (((1 - f) * tr + f * T["TI"]) / T["n"])
        cnt = cnt + T["cnt"][bi]
    return num / np.maximum(cnt, 1)


def best(acf, ct, M):
    """返回 (d1, d2, w, f, sse2, sse1);sse1 为 w = 0(方案 1 形式)的最优"""
    g = np.maximum(1.0 - M, DM.GFLOOR)
    sse = np.sum(ct / g ** 2 * (acf - M) ** 2, axis=3)
    k = np.unravel_index(np.argmin(sse), sse.shape)
    return DG[I1[k[0]]], DG[I2[k[0]]], WG[k[1]], FG[k[2]], sse[k], np.min(sse[:, 0, :])


def summarize(B):
    """B 行 = (d1, d2, w, f, s);返回中位与 2.5/97.5%"""
    B = np.asarray(B, float)
    return np.nanpercentile(B, [50, 2.5, 97.5], axis=0)


RATIO = 3.0


def classify(B):
    """每行 (d1, d2, w, f, s) 归类:two = 双尺度(d1 ≥ RES、0.05 ≤ w ≤ 0.95、d2/d1 ≥ RATIO);
    unres = 短分量低于网格(d1 < RES 且 w ≥ 0.05);single = 其余(w 近 0 或 1,或两尺度太接近)"""
    B = np.atleast_2d(np.asarray(B, float))
    two = (B[:, 0] >= DM.RES) & (B[:, 2] >= 0.05) & (B[:, 2] <= 0.95) & (B[:, 1] / B[:, 0] >= RATIO)
    unres = ~two & (B[:, 0] < DM.RES) & (B[:, 2] >= 0.05)
    return np.where(two, "two", np.where(unres, "unres", "single"))


def resolved(B):
    """bootstrap 中 ≥ 90% 归为双尺度才算'双尺度已分辨'"""
    c = classify(B)
    return bool(len(c) >= 30 and np.mean(c == "two") >= 0.9)


def cell_class(B):
    c = classify(B)
    fr = {k: float(np.mean(c == k)) for k in ("two", "unres", "single")}
    if fr["two"] >= 0.9:
        lab = "双尺度"
    elif fr["unres"] >= 0.5:
        lab = "短分量低于网格"
    elif fr["single"] >= 0.5:
        lab = "单尺度"
    else:
        lab = "不定"
    return lab, fr


def fit_cell(c, rng):
    import analyze_formal_sweep as AF
    NUM, CNT = c["NUM"], c["CNT"]
    ct = CNT.sum(0)
    acf = NUM.sum(0) / np.maximum(ct, 1)
    bi = fit_bins(ct)
    if bi is None:
        return None
    M = tensor(c["tl"], bi)
    d1, d2, w, f, s2, s1 = best(acf[bi], ct[bi], M)
    B = []
    for _ in range(NBOOT):
        kk = AF.boot_blocks(c["gb"], rng)
        c_ = CNT[kk].sum(0)
        a_ = NUM[kk].sum(0) / np.maximum(c_, 1)
        if np.any(c_[bi] < 1):
            continue
        b1, b2, bw, bf, _, _ = best(a_[bi], c_[bi], M)
        B.append((b1, b2, bw, bf, bf + (1 - bf) * bw))
    Q = summarize(B)
    lab, fr = cell_class(B)
    return dict(d1=d1, d2=d2, w=w, f=f, s=f + (1 - f) * w, sse_ratio=s2 / s1, q=Q, resolved=resolved(B),
                nboot=len(B), cls=lab, frac=fr)


def fmt_cell(r):
    q = r["q"]
    short = ("d1 %5.1f (%4.1f–%5.1f)" % (r["d1"], q[1, 0], q[2, 0])) if r["resolved"] else "d1    —             "
    fr = r["frac"]
    return ("%-8s [双 %.2f 低 %.2f 单 %.2f]  %s  d2 %5.1f (%5.1f–%5.1f)  w %.2f  f %.1f  短份额 s %.2f (%.2f–%.2f)  SSE2/SSE1 %.2f"
            % (r["cls"], fr["two"], fr["unres"], fr["single"], short, r["d2"], q[1, 1], q[2, 1], r["w"], r["f"],
               r["s"], q[1, 4], q[2, 4], r["sse_ratio"]))


def cmd_run():
    lines = []

    def pr(s=""):
        print(s, flush=True); lines.append(s)

    D = pickle.load(open(os.path.join(OUT, "dcorr_cells.pkl"), "rb"))
    P1 = np.load(os.path.join(OUT, "dcorr_pooled.npz"))
    k1 = [str(k) for k in P1["keys"]]
    rng = np.random.default_rng(21)
    pr("相关距离 方案 2:双尺度拟合 ρ = (1−f)[w·e^(−h/d1) + (1−w)·e^(−h/d2)] + f·δ。与方案 1 并列,不覆盖。")
    pr("归类(按 bootstrap 比例):双尺度 = ≥ 90%% 满足 d1 ≥ %.1f m、0.05 ≤ w ≤ 0.95、d2/d1 ≥ %.0f(只有此时报 d1);"
       "短分量低于网格 = ≥ 50%% 为 d1 < %.1f m(短分量与块金分不开,只报短份额 s);单尺度 = ≥ 50%% 为 w 近 0/1 或两尺度太接近。"
       % (DM.RES, RATIO, DM.RES))
    pr("末列 [方案 1] 为同一格的有效 1/e 距离与块金 f(来自 dcorr_pooled.npz),仅作对照。")
    out = {}
    for key, c in D["cells"].items():
        r = fit_cell(c, rng)
        if r is None:
            pr("  %-28s 未过闸门" % key); continue
        out[key] = r
        i = k1.index(key)
        pr("  %-28s %s  | [方案 1] 有效 1/e %s, f %.2f"
           % (key, fmt_cell(r), DM.fmt_eff(P1["dc"][i][0]), P1["nugget"][i][0]))
    ks = list(out)
    np.savez(os.path.join(OUT, "dcorr_two_scale.npz"), keys=np.array(ks),
             est=np.array([[out[k][n] for n in ("d1", "d2", "w", "f", "s", "sse_ratio")] for k in ks]),
             q=np.array([out[k]["q"] for k in ks]), resolved=np.array([out[k]["resolved"] for k in ks]),
             cls=np.array([out[k]["cls"] for k in ks]),
             frac=np.array([[out[k]["frac"][c] for c in ("two", "unres", "single")] for k in ks]),
             cols=np.array(["d1", "d2", "w", "f", "s"]), res=DM.RES)
    open(os.path.join(OUT, "dcorr_two_scale.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def cmd_synth(nrep):
    """在真实点位上生成已知双尺度场,检验回收与'未分辨'判定"""
    import analyze_formal_sweep as AF
    lines = []

    def pr(s=""):
        print(s, flush=True); lines.append(s)

    f0 = AF.load("S2", 42, AF.AZ_REF, 10)
    Pall = np.c_[f0["px"], f0["py"]]
    REGall = f0["region"]
    AF.REG_ALL = REGall
    sel = REGall < 2
    idx = np.flatnonzero(sel)
    P, REG = Pall[idx], REGall[idx]
    BLK = E.blocks_of(P, REG)
    sups = {"all": [np.ones(len(P), bool)] * 8, "NLOS50": []}
    for az in AF.AZIMS:
        f = AF.load("S2", 42, az, 50)
        sups["NLOS50"].append(AF.smask(f, sel, "NLOS", f["cl_db"])[idx])
    regs = [np.flatnonzero(REG == r) for r in (0, 1)]
    Dr = [np.linalg.norm(P[ir][:, None] - P[ir][None], axis=2) for ir in regs]
    cases = [("单指数 d=20 f=0.1", 0.0, 1.0, 20.0, 0.1),
             ("双尺度 d1=4 d2=30 w=0.5 f=0.05", 0.5, 4.0, 30.0, 0.05),
             ("双尺度 d1=6 d2=60 w=0.4 f=0.2", 0.4, 6.0, 60.0, 0.2),
             ("短尺度不可分辨 d1=1 d2=30 w=0.6 f=0", 0.6, 1.0, 30.0, 0.0)]
    rng = np.random.default_rng(3)
    pr("方案 2 合成验证(R1+R2 真实点位,8 个方位独立实现,每例 %d 次)" % nrep)
    pr("列:d1、d2、w、f、短份额 s 的中位 [10–90%%];归类:双 = d1 ≥ %.1f m、0.05 ≤ w ≤ 0.95、d2/d1 ≥ %.0f;"
       "低 = 短分量低于网格;单 = 其余" % (DM.RES, RATIO))
    for name, w, d1, d2, fn in cases:
        Ls = [np.linalg.cholesky((1 - fn) * (w * np.exp(-D / d1) + (1 - w) * np.exp(-D / d2))
                                 + (fn + 1e-9) * np.eye(len(D))) for D in Dr]
        s_true = fn + (1 - fn) * w
        for sk, ms in sups.items():
            tl = [DM.template_az(P, REG, m) for m in ms if m.any()]
            R = []
            for _ in range(nrep):
                NUM = CNT = 0.0
                for m in ms:
                    z = np.empty(len(P))
                    for ir, L in zip(regs, Ls):
                        z[ir] = L @ rng.standard_normal(len(ir))
                    import analyze_formal_sweep as AF2
                    num, cnt = AF2.iso_sums(P[m], REG[m], z[m], BLK[m], BLK.max() + 1)
                    NUM = NUM + num.sum(0); CNT = CNT + cnt.sum(0)
                acf = NUM / np.maximum(CNT, 1)
                bi = fit_bins(CNT)
                M = tensor(tl, bi)
                b1, b2, bw, bf, _, _ = best(acf[bi], CNT[bi], M)
                R.append((b1, b2, bw, bf, bf + (1 - bf) * bw))
            R = np.array(R)
            q = np.percentile(R, [10, 50, 90], axis=0)
            c = classify(R)
            pr("  %-34s %-6s d1 %5.1f [%4.1f–%5.1f]  d2 %5.1f [%5.1f–%5.1f]  w %.2f  f %.2f  s %.2f [%.2f–%.2f](真 %.2f)  归类 双 %d 低 %d 单 %d"
               % (name, sk, q[1, 0], q[0, 0], q[2, 0], q[1, 1], q[0, 1], q[2, 1], q[1, 2], q[1, 3],
                  q[1, 4], q[0, 4], q[2, 4], s_true, (c == "two").sum(), (c == "unres").sum(), (c == "single").sum()))
    open(os.path.join(OUT, "dcorr_two_scale_synth.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def cmd_fig():
    """fig31(仅预览 PNG):R1+R2、S2 的长尺度 d2 与短份额 s 随仰角;实心 = 双尺度,空心 = 其余归类。
    键与方案 1 的 dc_ 完全分开。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import make_figures as MF
    Z = np.load(os.path.join(OUT, "dcorr_two_scale.npz"))
    keys = [str(k) for k in Z["keys"]]
    els = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for row, st in enumerate(("LOS", "NLOS")):
        for lab, mk in zip(MF.LAB4, ("o", "s", "^", "d")):
            col = MF.COL[lab]
            for j, (ax, ci) in enumerate(zip(axs[row], (1, 4))):
                xs, y, lo, hi, two = [], [], [], [], []
                for el in els:
                    k = "R1+R2|%d|%s|S2|%s" % (el, st, lab)
                    if k not in keys:
                        continue
                    i = keys.index(k)
                    xs.append(el + (MF.LAB4.index(lab) - 1.5) * 0.8)
                    y.append(Z["est"][i][ci]); lo.append(Z["q"][i][1, ci]); hi.append(Z["q"][i][2, ci])
                    two.append(Z["frac"][i][0] >= 0.9)
                y, lo, hi = map(np.array, (y, lo, hi))
                ax.errorbar(xs, y, [np.maximum(y - lo, 0), np.maximum(hi - y, 0)], fmt="-", color=col, lw=1,
                            capsize=2, label=MF.DISP.get(lab, lab) if j == 0 else None)
                for x, v, t in zip(xs, y, two):
                    ax.plot(x, v, mk, color=col, mfc=col if t else "w", ms=6)
        axs[row, 0].set_yscale("log"); axs[row, 0].set_ylim(5, 500)
        axs[row, 0].set_ylabel("long scale $d_2$ [m]")
        axs[row, 1].set_ylim(0, 1); axs[row, 1].set_ylabel("short share $s = f + (1-f)w$")
        for ax in axs[row]:
            ax.set_title("%s, R1+R2, 8 azimuths pooled (scheme 2, two-scale fit)" % st, fontsize=9)
            ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    axs[0, 1].text(0.02, 0.03, "\n".join(["filled: two-scale resolved (≥90% bootstrap)",
                                          "hollow: indeterminate, short scale below 2.4 m, or single-scale",
                                          "bars: bootstrap 10–90%"]), transform=axs[0, 1].transAxes, fontsize=7)
    for ax in axs[1]:
        ax.set_xlabel("Elevation [deg]")
    fig.tight_layout()
    os.makedirs(MF.FIGF, exist_ok=True)
    fig.savefig(os.path.join(MF.FIGF, "fig31_dcorr_two_scale.png")); plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "synth":
        cmd_synth(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif sys.argv[1] == "fig":
        cmd_fig()
    else:
        cmd_run()

# -*- coding: utf-8 -*-
"""轴 B v2 分析:Doppler / 稳态时间 / 簇生灭

三项交付:
  1. Doppler shift(几何)、drift rate、**spread**(信道量)vs 仰角
  2. Stationary time = Δθ_corr / (dθ/dt)
  3. Cluster birth & death:显著簇的数量、生灭率、寿命分布

★ 簇数在深度 NLOS 下封顶 128(按 38.811 自己的簇内粒度 3.9 ns/15°/7°,
  功率散布在 >128 个簇上)。所以 n_cluster 与"覆盖 90% 所需簇数"在
  封顶处是**删失值**,本脚本一律标出并排除出统计,不当作实测。
  可报的是**显著簇**(功率占比 >= 1%),它不封顶。

★ 与 v1(绕射关闭)对比,量化那个 bug 的影响。


【项目索引】
  所属    3. 轨道、Doppler、稳态时间(轴 B v2 的分析)
  论文    Doppler、稳态时间、簇生灭三节的数字(图由 make_figures.py / gen_matlab.py 另画)
  输入    results/axis_b2/b2_ue*_{coarse,fine}.npz(run_axis_b_v2.py)
          results/axis_b/axis_b_ue_*.npz(v1,用于对比绕射开关的影响)
  输出    只打印
  依赖    无项目内依赖
  运行    python analyze_axis_b_v2.py
  状态    已完成
"""
import os
import sys
import glob
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
B2 = r"E:\SionnaProjects\results\axis_b2"
B1 = r"E:\SionnaProjects\results\axis_b"
BANDS = [(10, 25), (25, 40), (40, 55), (55, 70), (70, 81)]
MAX_CL = 128


def load(tag):
    """读入全部 UE 的 b2_ue*_{tag}.npz,返回列表(tag = coarse 或 fine)"""
    out = []
    for fn in sorted(glob.glob(os.path.join(B2, "b2_ue*_%s.npz" % tag))):
        out.append(np.load(fn, allow_pickle=True))
    return out


def acf_1e(theta, x, nbin=40, minp=20):
    """按 Δθ 分箱的 ACF -> 1/e 穿越(度)。先去一阶趋势。"""
    g = np.isfinite(x)
    th, v = theta[g], x[g]
    if len(th) < 20:
        return np.nan
    o = np.argsort(th)
    th, v = th[o], v[o]
    v = v - np.polyval(np.polyfit(th, v, 1), th)
    step = np.median(np.diff(th))
    if not np.isfinite(step) or step <= 0:
        return np.nan
    bins = np.arange(0, nbin * step + 1e-12, step)
    ctr = 0.5 * (bins[:-1] + bins[1:])
    num = np.zeros(len(ctr))
    cnt = np.zeros(len(ctr))
    D = np.abs(th[:, None] - th[None, :])
    P = v[:, None] * v[None, :]
    idx = np.digitize(D.ravel(), bins) - 1
    ok = (idx >= 0) & (idx < len(ctr))
    np.add.at(num, idx[ok], P.ravel()[ok])
    np.add.at(cnt, idx[ok], 1.0)
    with np.errstate(invalid="ignore"):
        a = (num / np.maximum(cnt, 1)) / v.var()
    a[cnt < minp] = np.nan
    t = 1 / np.e
    pc, pa = 0.0, 1.0
    for c, y in zip(ctr, a):
        if not np.isfinite(y):
            continue
        if y < t <= pa:
            return float(pc + (pa - t) / (pa - y) * (c - pc))
        pc, pa = c, y
    return np.nan


C = load("coarse")
print("轴 B v2:%d 个 UE,coarse 每个 %d 快照(10-80°,Δθ=0.25°)"
      % (len(C), len(C[0]["elev"])))

# ---------------- 1) Doppler ----------------
print("\n" + "=" * 100)
print("1) Doppler vs 仰角  (绕射开启)")
print("=" * 100)
print("%-10s %12s %12s %12s %12s %12s"
      % ("仰角档", "shift kHz", "rate Hz/s", "spread Hz", "w99 Hz",
         "未缩放对照"))
for lo, hi in BANDS:
    v = {k: [] for k in ("fd_los_hz", "dfd_dt_hz_s", "fd_spread_hz",
                         "fd_w99_hz", "fd_spread_uncorr_hz")}
    for d in C:
        m = (d["elev"] >= lo) & (d["elev"] < hi)
        for k in v:
            v[k].append(np.asarray(d[k], float)[m])
    v = {k: np.concatenate(a) for k, a in v.items()}
    print("%-10s %12.2f %12.1f %12.3f %12.3f %12.1f"
          % ("%d-%d°" % (lo, hi), np.nanmedian(v["fd_los_hz"]) / 1e3,
             np.nanmedian(v["dfd_dt_hz_s"]), np.nanmedian(v["fd_spread_hz"]),
             np.nanmedian(v["fd_w99_hz"]),
             np.nanmedian(v["fd_spread_uncorr_hz"])))
print("  注:未缩放对照 = 不做代理距离角度缩放的 spread,"
      "两者比值应约等于 R_slant/R_proxy。")

# ---------------- 2) 稳态时间 ----------------
print("\n" + "=" * 100)
print("2) 稳态时间 = Δθ_corr / (dθ/dt)")
print("=" * 100)
# Δθ_corr 是角度自相关降至 1/e 时的特征角度尺度；除以角速度可换算为
# 对应的特征时间。该解释假设局部角速度近似恒定，它不是严格的系统收敛时间。
print("  注: Δθ_corr 为角度自相关降至 1/e 的特征角度尺度；除以局部 |dθ/dt|"
    "换算为特征时间，假设局部角速度近似恒定，并非严格的收敛时间。")
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("fd_spread_hz", "Doppler spread", True)]
rate = {}
for lo, hi in BANDS:
    rate[(lo, hi)] = np.nanmedian(np.concatenate(
        [np.abs(np.asarray(d["dtheta_dt"], float))[
            (d["elev"] >= lo) & (d["elev"] < hi)] for d in C]))
print("%-16s" % "仰角档" + "".join("%16s" % ("%d-%d°" % b) for b in BANDS))
print("%-16s" % "dθ/dt [°/s]" + "".join("%16.4f" % rate[b] for b in BANDS))
for key, lab, lg in LSPS:
    line = "%-16s" % lab
    for b in BANDS:
        dcs = []
        for d in C:
            m = (d["elev"] >= b[0]) & (d["elev"] < b[1])
            if m.sum() < 25:
                continue
            x = np.asarray(d[key], float)[m]
            if lg:
                x = np.log10(np.maximum(x, 1e-6))
            dc = acf_1e(np.asarray(d["elev"], float)[m], x)
            if np.isfinite(dc):
                dcs.append(dc)
        if not dcs:
            line += "%16s" % "—"
            continue
        dth = float(np.median(dcs))
        line += "%16s" % ("%.2f° / %.1f s" % (dth, dth / rate[b]))
    print(line)

# ---------------- 3) 簇 ----------------
print("\n" + "=" * 100)
print("3) 簇:数量、生灭率(coarse,Δθ=0.25°)")
print("=" * 100)
print("%-10s %10s %12s %12s %12s %12s %10s"
      % ("仰角档", "显著簇数", "全簇数", "封顶比例", "生/0.25°",
         "灭/0.25°", "LOS占比"))
for lo, hi in BANDS:
    ns, na, nb, nd, cap, los = [], [], [], [], [], []
    for d in C:
        m = (d["elev"] >= lo) & (d["elev"] < hi)
        ns.append(np.asarray(d["n_cluster_strong"], float)[m])
        a = np.asarray(d["n_cluster"], float)[m]
        cap.append(a >= MAX_CL)
        na.append(np.where(a >= MAX_CL, np.nan, a))
        nb.append(np.asarray(d["n_birth"], float)[m])
        nd.append(np.asarray(d["n_death"], float)[m])
        los.append(np.asarray(d["mech_los"], float)[m] > 1e-9)
    ns, na = np.concatenate(ns), np.concatenate(na)
    nb, nd = np.concatenate(nb), np.concatenate(nd)
    cap, los = np.concatenate(cap), np.concatenate(los)
    print("%-10s %10.1f %12s %11.0f%% %12.2f %12.2f %9.0f%%"
          % ("%d-%d°" % (lo, hi), np.nanmedian(ns),
             "%.0f" % np.nanmedian(na) if np.isfinite(np.nanmedian(na))
             else "全删失", 100 * cap.mean(), nb.mean(), nd.mean(),
             100 * los.mean()))
print("  注:全簇数在封顶(>=128)处为删失值,已排除;"
      "显著簇 = 功率占比 >= 1%,不封顶。")

# ---------------- 4) 簇寿命(细窗)----------------
print("\n" + "=" * 100)
print("4) 显著簇的寿命(细窗,Δθ=0.02°)")
print("=" * 100)
print("""  ★ 不能用"完整轨道的中位寿命":被窗口截断的恰恰是**长寿命**簇,
     排除它们等于只统计短命簇 —— 实测 fine75 的 101x15 个快照里只有
     81 条"完整"轨道,绝大多数簇贯穿整个 2° 窗口却被扔掉,
     于是中位寿命落到 0.020°(= 采样步长)。这是选择性偏差,不是物理。
  ★ 改用 Little 定律:稳态下 平均寿命 = 平均簇数 / 新生率。
     它对截断免疫。另报"贯穿全窗比例"作为长尾的直接度量。""")
print("%-9s %8s %9s %10s %11s %11s %11s %10s"
      % ("细窗", "dθ/dt", "平均簇数", "新生率/°", "Little 寿命°",
         "Little 寿命s", "贯穿全窗%", "删失轨道%"))
for tag in ("fine15", "fine45", "fine75"):
    F = load(tag)
    if not F:
        continue
    N, BR, span, rr = [], [], [], []
    surv, cens, ntot = 0, 0, 0
    for d in F:
        el = np.asarray(d["elev"], float)
        ids = np.asarray(d["cl_ids"])
        w = float(el.max() - el.min())
        N.append(np.asarray(d["n_cluster_strong"], float).mean())
        BR.append(np.asarray(d["n_birth"], float).sum() / max(w, 1e-9))
        span.append(w)
        rr.append(float(np.nanmedian(np.abs(
            np.asarray(d["dtheta_dt"], float)))))
        seen = {}
        for i in range(len(el)):
            for j in ids[i]:
                if j < 0:
                    continue
                if j not in seen:
                    seen[j] = [i, i]
                else:
                    seen[j][1] = i
        ntot += len(seen)
        for j, (a, b) in seen.items():
            if a == 0 and b == len(el) - 1:
                surv += 1
            if a == 0 or b == len(el) - 1:
                cens += 1
    n_bar = float(np.mean(N))
    br = float(np.mean(BR))
    life = n_bar / br if br > 0 else np.nan
    r = float(np.nanmean(rr))
    print("%-9s %8.4f %9.2f %10.1f %11.4f %11.3f %11.0f%% %9.0f%%"
          % (tag, r, n_bar, br, life, life / r if r > 0 else np.nan,
             100 * surv / max(ntot, 1), 100 * cens / max(ntot, 1)))
print("  注:新生率在细窗(Δθ=0.02°)比粗扫(0.25°)高约 9 倍 —— "
      "粗扫整步跨过了短命簇,整个看不见。")

# ---------------- 5) v1 vs v2 ----------------
print("\n" + "=" * 100)
print("5) v1(绕射关)vs v2(绕射开)—— 量化那个 bug 的影响")
print("=" * 100)
old = [np.load(f, allow_pickle=True)
       for f in sorted(glob.glob(os.path.join(B1, "axis_b_ue_*.npz")))]
print("%-10s %22s %22s %22s"
      % ("仰角档", "CL dB  v1 -> v2", "DS ns  v1 -> v2",
         "spread Hz  v1 -> v2"))
for lo, hi in BANDS:
    r = []
    for key in ("cl_db", "ds_ns", "fd_spread_hz"):
        a = np.concatenate([np.asarray(d[key], float)[
            (d["elev"] >= lo) & (d["elev"] < hi)] for d in old
            if key in d.files])
        b = np.concatenate([np.asarray(d[key], float)[
            (d["elev"] >= lo) & (d["elev"] < hi)] for d in C])
        r.append((np.nanmedian(a), np.nanmedian(b)))
    print("%-10s %22s %22s %22s"
          % ("%d-%d°" % (lo, hi),
             "%7.2f -> %7.2f (%+.2f)" % (r[0][0], r[0][1],
                                         r[0][1] - r[0][0]),
             "%7.1f -> %7.1f (%+.0f%%)" % (r[1][0], r[1][1],
                                           100 * (r[1][1] / r[1][0] - 1)),
             "%7.3f -> %7.3f (%+.0f%%)" % (r[2][0], r[2][1],
                                           100 * (r[2][1] / r[2][0] - 1))))
print("  注:v1 与 v2 的 UE 位置、轨道、快照完全相同,唯一差别是"
      "edge_diffraction;v1 的 mech_diffraction 实测为精确的 0。")

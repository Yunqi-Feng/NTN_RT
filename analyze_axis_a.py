# -*- coding: utf-8 -*-
"""轴 A:UE 水平位移的相关距离,以及与轴 B 的自洽对比

流程与轴 B 一致(方案 §7):条件化 -> 去趋势 -> 对数域 -> ACF -> 读 1/e。
额外给出**各向异性**(沿街 / 斜向 / 垂直街),这是 38.811 只给标量的破口。

⚠️ 轨迹有大量缺口:200 m 直线上只有约 1/3 的点在室外(奥斯曼街区密度)。
   ACF 按**真实 lag**配对、跳过缺失点,lag 结构不破坏,但每个 lag 的
   样本数不均匀(短 lag 多、长 lag 少),故对样本数不足的 lag 置 NaN。
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
A_DIR = r"E:\SionnaProjects\results\axis_a"
B_DIR = r"E:\SionnaProjects\results\axis_b"
D_D = 0.5
MIN_PAIRS = 60
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]
DIRNAME = {0.0: "沿街", 45.0: "斜向 45°", 90.0: "垂直街"}


def load(el):
    d = np.load(os.path.join(A_DIR, "axis_a_dd05_el%02.0f.npz" % el),
                allow_pickle=True)
    return d


def acf_dir(d, key, lg, state, rel, order=1):
    """某个方向、某个状态下的 ACF"""
    x = d[key].astype(float)
    if lg:
        x = np.log10(np.maximum(x, 1e-3))
    los = np.asarray(d["mech_los"]) > 1e-9
    m0 = (d["rel_dir"] == rel) & (los if state == "LOS" else ~los)
    if m0.sum() < 30:
        return None, None, 0
    nl = 120                                    # 最大 lag 60 m
    num = np.zeros(nl)
    cnt = np.zeros(nl)
    vals = []
    for tid in np.unique(d["track_id"][m0]):
        s = m0 & (d["track_id"] == tid)
        if s.sum() < 10:
            continue
        k = np.round(d["lag_m"][s] / D_D).astype(int)
        v = np.full(k.max() + 1, np.nan)
        xs = x[s]
        p = np.polyfit(k * D_D, xs, order)       # 逐轨迹去趋势
        v[k] = xs - np.polyval(p, k * D_D)
        vals.append(v[np.isfinite(v)])
        for j in range(min(nl, len(v))):
            a, b = v[:len(v) - j], v[j:]
            g = np.isfinite(a) & np.isfinite(b)
            num[j] += np.nansum(a[g] * b[g])
            cnt[j] += g.sum()
    if not vals:
        return None, None, 0
    var = np.var(np.concatenate(vals))
    with np.errstate(invalid="ignore", divide="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MIN_PAIRS] = np.nan
    return np.arange(nl) * D_D, acf, int(m0.sum())


def dc(lag, acf, method="cross"):
    """1/e 相关距离

    method="cross": 直接读 ACF 穿过 1/e 的位置。**受采样步长限制** ——
                    若 d_corr 与 Δd 同量级,只有 1-2 个 lag 点,读不准。
    method="fit"  : 对 lag >= Δd 的部分拟合 A*exp(-x/d)。
                    排除 lag 0 自动完成方案步骤 6 的**噪声去偏**:
                    白噪声只在 lag 0 贡献,拟合外推回 0 得到的 A < 1,
                    缺口即噪声方差占比。返回的 d 不受该噪声影响。
    """
    th = 1 / np.e
    if method == "cross":
        for i in range(1, len(acf)):
            if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
                return lag[i - 1] + (acf[i - 1] - th) / (acf[i - 1] - acf[i])                     * (lag[1] - lag[0])
        return np.nan
    m = np.isfinite(acf) & (lag > 0) & (acf > 0.05)
    if m.sum() < 3:
        return np.nan
    k = np.polyfit(lag[m], np.log(acf[m]), 1)
    return -1.0 / k[0] if k[0] < 0 else np.nan


def noise_frac(lag, acf):
    """lag 0 处的白噪声方差占比 = 1 - 拟合外推到 0 的值"""
    m = np.isfinite(acf) & (lag > 0) & (acf > 0.05)
    if m.sum() < 3:
        return np.nan
    k = np.polyfit(lag[m], np.log(acf[m]), 1)
    return float(np.clip(1.0 - np.exp(k[1]), 0.0, 1.0))


D38 = {"CL": (37, 50), "lgDS": (30, 40), "lgASA": (15, 50),
       "lgZSA": (15, 50), "XPR": (None, None)}

results = {}
for el in (25.0, 60.0):
    d = load(el)
    los = np.asarray(d["mech_los"]) > 1e-9
    print("\n" + "=" * 98)
    print("仰角 %.0f°   %d 个宏位置,LOS %.1f%%" % (el, len(los),
                                                   100 * los.mean()))
    print("=" * 98)
    print("%-8s %6s %12s %12s %12s %16s"
          % ("LSP", "状态", "沿街", "斜向45°", "垂直街", "38.811(LOS/NLOS)"))
    for key, lab, lg in LSPS:
        for st in ("NLOS", "LOS"):
            row = []
            for rel in (0.0, 45.0, 90.0):
                lag, acf, n = acf_dir(d, key, lg, st, rel)
                v = dc(lag, acf) if acf is not None else np.nan
                row.append(v)
                results[(el, lab, st, rel)] = (lag, acf, v)
            ref = D38[lab]
            rs = ("%s / %s" % ref) if ref[0] else "—"
            print("%-8s %6s %12.1f %12.1f %12.1f %16s"
                  % (lab, st, *row, rs))
    print("  单位:m。38.811 列为 dense urban 的 LOS / NLOS 水平相关距离")
    print("\n  两种估计法对照(垂直街方向)与 lag-0 噪声占比:")
    print("  %-8s %6s %12s %12s %12s"
          % ("LSP", "状态", "1/e 穿越", "指数拟合", "噪声占比%"))
    for key2, lab2, lg2 in LSPS:
        for st2 in ("NLOS", "LOS"):
            lag2, acf2, _ = acf_dir(d, key2, lg2, st2, 90.0)
            if acf2 is None:
                continue
            print("  %-8s %6s %12.1f %12.1f %12.1f"
                  % (lab2, st2, dc(lag2, acf2, "cross"),
                     dc(lag2, acf2), 100 * noise_frac(lag2, acf2)))

# ---------------- 各向异性 ----------------
print("\n" + "=" * 98)
print("各向异性:垂直街 / 沿街 的比值")
print("=" * 98)
print("%-8s %10s %12s %12s" % ("LSP", "状态", "25°", "60°"))
for key, lab, lg in LSPS:
    for st in ("NLOS", "LOS"):
        r = []
        for el in (25.0, 60.0):
            a = results[(el, lab, st, 0.0)][2]
            b = results[(el, lab, st, 90.0)][2]
            r.append(b / a if np.isfinite(a) and np.isfinite(b) and a > 0
                     else np.nan)
        print("%-8s %10s %12.2f %12.2f" % (lab, st, *r))
print("  比值 >1 表示垂直街方向去相关更慢。38.811 只给标量,没有这一维。")

# ---------------- 与轴 B 自洽对比 ----------------
print("\n" + "=" * 98)
print("自洽对比:仰角驱动 vs 位移驱动(同一场景、同一提取流程)")
print("=" * 98)
import glob
C0, PROXY_M = 299792458.0, 20e3
GRID = np.arange(10.0, 80.0 + 1e-9, 0.25)
INDOOR = {(480, -620), (270, 800), (-260, 800)}
SB = []
for fn in sorted(glob.glob(os.path.join(B_DIR, "axis_b_ue_*.npz"))):
    db = np.load(fn, allow_pickle=True)
    if "mech_los" not in db.files:
        continue
    ue = tuple(int(v) for v in np.round(db["ue"][:2]))
    if ue in INDOOR:
        continue
    o = np.argsort(db["elev"])
    e = db["elev"][o]
    i = np.array([int(np.argmin(np.abs(e - x))) for x in GRID])
    r = {k: db[k][o][i] for k, _, _ in LSPS}
    r["los"] = np.asarray(db["mech_los"])[o][i] > 1e-9
    SB.append(r)
print("轴 B 有效位置 %d 个" % len(SB))


def dcorr_b(key, lg, state, order=1):
    out = []
    for s in SB:
        m = s["los"] if state == "LOS" else ~s["los"]
        if m.sum() < 40:
            continue
        x = s[key].astype(float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        v = np.full(len(GRID), np.nan)
        v[m] = x[m] - np.polyval(np.polyfit(GRID[m], x[m], order), GRID[m])
        var = np.nanvar(v)
        if not np.isfinite(var) or var <= 0:
            continue
        nl = 160
        acf = np.full(nl, np.nan)
        for k in range(nl):
            a, b = v[:len(v) - k], v[k:]
            g = np.isfinite(a) & np.isfinite(b)
            if g.sum() > 20:
                acf[k] = np.mean(a[g] * b[g]) / var
        out.append(dc(np.arange(nl) * 0.25, acf))
    return np.nanmedian(out) if out else np.nan


DTH = {25: 0.193, 60: 0.536}          # dθ/dt,来自 leo_orbit
V_UE = 1.0
print("\n%-8s %6s %10s %12s %12s %12s %10s"
      % ("LSP", "状态", "仰角", "d_corr m", "t_UE s", "Δθcorr °",
         "T_corr s"))
for key, lab, lg in LSPS:
    for st in ("NLOS", "LOS"):
        dth = dcorr_b(key, lg, st)
        for el in (25.0, 60.0):
            dd = np.nanmedian([results[(el, lab, st, r)][2]
                               for r in (0.0, 45.0, 90.0)])
            tu = dd / V_UE
            tc = dth / DTH[int(el)]
            print("%-8s %6s %10.0f %12.1f %12.1f %12.2f %10.1f  %s"
                  % (lab, st, el, dd, tu, dth, tc,
                     "卫星快 %.1fx" % (tu / tc) if np.isfinite(tu / tc)
                     else ""))

# ---------------- 图 ----------------
fig, axes = plt.subplots(2, 5, figsize=(17, 6.5), sharex=True, sharey=True)
for j, (key, lab, lg) in enumerate(LSPS):
    for i, st in enumerate(("NLOS", "LOS")):
        ax = axes[i, j]
        for rel, c in ((0.0, "C0"), (45.0, "C1"), (90.0, "C2")):
            lag, acf, v = results[(60.0, lab, st, rel)]
            if acf is None:
                continue
            ax.semilogy(lag, np.maximum(acf, 1e-3), color=c, lw=1.2,
                        label="%s  %.0f m" % (DIRNAME[rel], v))
        ax.axhline(1 / np.e, color="0.7", lw=0.8)
        ax.set_ylim(1e-2, 1.4); ax.set_xlim(0, 60); ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
        if i == 0:
            ax.set_title(lab)
        if j == 0:
            ax.set_ylabel(st + "\nACF")
        if i == 1:
            ax.set_xlabel("Distance lag (m)")
fig.suptitle("Axis A: distance-domain ACF at 60 deg elevation, "
             "by trajectory direction relative to the street")
fig.tight_layout()
p = os.path.join(A_DIR, "axis_a_acf.png")
fig.savefig(p, dpi=130)
print("\nsaved", p)

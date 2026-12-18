# -*- coding: utf-8 -*-
"""各大尺度参数的空间自相关函数可视化

图 1  距离域 ACF(轴 A):每个 LSP 一格,含
        实测 ACF + block bootstrap 95% 带 + 指数拟合 + 高斯拟合 + 1/e 线
      重点看形状:3GPP 假设 exp(-d/dc),半对数坐标下应为直线。
图 2  (a) 把 lag 按各自 d_corr 归一化后叠放,看是否塌缩到同一条曲线
      (b) 仰角域 ACF(轴 B),与距离域对照
"""
import os
import sys
import glob
import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
A_DIR = r"E:\SionnaProjects\results\axis_a"
B_DIR = r"E:\SionnaProjects\results\axis_b"
OUT = r"E:\SionnaProjects\results"
D_D, NL, NBOOT, MIN_PAIRS = 0.5, 60, 300, 40
INDOOR = {(480, -620), (270, 800), (-260, 800)}
RNG = np.random.default_rng(1)

LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]


def f_exp(d, A, dc):
    return A * np.exp(-d / dc)


def f_gau(d, A, dc):
    return A * np.exp(-(d / dc) ** 2)


def residual_tracks(d, key, lg, state, step, lagkey, idkey, order=1):
    x = d[key].astype(float)
    if lg:
        x = np.log10(np.maximum(x, 1e-3))
    m0 = (d["los"] if state == "LOS" else ~d["los"]) & np.isfinite(x)
    out = []
    for t in np.unique(d[idkey][m0]):
        s = m0 & (d[idkey] == t)
        if s.sum() < 15:
            continue
        k = np.round(d[lagkey][s] / step).astype(int)
        v = np.full(k.max() + 1, np.nan)
        v[k] = x[s] - np.polyval(np.polyfit(k * step, x[s], order), k * step)
        out.append(v)
    return out


def acf_of(tracks, nl):
    num = np.zeros(nl); cnt = np.zeros(nl); pool = []
    for v in tracks:
        pool.append(v[np.isfinite(v)])
        for j in range(min(nl, len(v))):
            a, b = v[:len(v) - j], v[j:]
            g = np.isfinite(a) & np.isfinite(b)
            num[j] += np.nansum(a[g] * b[g]); cnt[j] += g.sum()
    if not pool:
        return None
    var = np.var(np.concatenate(pool))
    if var <= 0:
        return None
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MIN_PAIRS] = np.nan
    return acf


def fit_both(lag, acf, dc0):
    hi = min(len(acf) - 1, int(max(6, 3 * dc0 / (lag[1] - lag[0]))))
    m = np.isfinite(acf) & (lag > 0) & (lag <= lag[hi]) & (acf > 0.02)
    res = {}
    for nm, fn in (("exp", f_exp), ("gau", f_gau)):
        if m.sum() < 4:
            res[nm] = (np.nan, np.nan)
            continue
        try:
            p, _ = curve_fit(fn, lag[m], acf[m], p0=[0.9, max(dc0, .3)],
                             bounds=([.05, .05], [1.6, 100]), maxfev=20000)
            res[nm] = tuple(p)
        except Exception:
            res[nm] = (np.nan, np.nan)
    return res


def cross1e(lag, acf):
    th = 1 / np.e
    for i in range(1, len(acf)):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return lag[i - 1] + (acf[i - 1] - th) / (acf[i - 1] - acf[i]) \
                * (lag[1] - lag[0])
    return np.nan


# ---------------- 载入轴 A ----------------
AX = {}
for el in (25.0, 60.0):
    f = np.load(os.path.join(A_DIR, "axis_a_dd05_el%02.0f.npz" % el),
                allow_pickle=True)
    AX[el] = dict(cl_db=f["cl_db"], ds_ns=f["ds_ns"], asa_deg=f["asa_deg"],
                  zsa_deg=f["zsa_deg"], xpr_db=f["xpr_db"],
                  los=np.asarray(f["mech_los"]) > 1e-9,
                  lag_m=f["lag_m"], track_id=f["track_id"])

# ---------------- 图 1 ----------------
lag = np.arange(NL) * D_D
fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=True)
store = {}
for j, (key, lab, lg) in enumerate(LSPS):
    for i, (el, st) in enumerate(((25.0, "NLOS"), (60.0, "LOS"))):
        ax = axes[i, j]
        tr = residual_tracks(AX[el], key, lg, st, D_D, "lag_m", "track_id")
        if len(tr) < 3:
            ax.set_visible(False)
            continue
        acf = acf_of(tr, NL)
        if acf is None:
            ax.set_visible(False)
            continue
        c1e = cross1e(lag, acf)
        fits = fit_both(lag, acf, c1e if np.isfinite(c1e) else 2.0)
        # bootstrap 带
        B = np.full((NBOOT, NL), np.nan)
        for b in range(NBOOT):
            idx = RNG.integers(0, len(tr), len(tr))
            a2 = acf_of([tr[q] for q in idx], NL)
            if a2 is not None:
                B[b] = a2
        lo = np.nanpercentile(B, 2.5, axis=0)
        hi = np.nanpercentile(B, 97.5, axis=0)
        store[(lab, st)] = (acf, fits, c1e)

        ax.fill_between(lag, np.maximum(lo, 1e-3), np.maximum(hi, 1e-3),
                        color="C0", alpha=.18, lw=0, label="95% CI (bootstrap)")
        ax.semilogy(lag, np.maximum(acf, 1e-3), "o-", ms=2.5, lw=1.2,
                    color="C0", label="measured")
        if np.isfinite(fits["exp"][1]):
            ax.semilogy(lag, f_exp(lag, *fits["exp"]), "--", lw=1.1,
                        color="C3",
                        label=r"exp, $d_c$=%.2f m" % fits["exp"][1])
        if np.isfinite(fits["gau"][1]):
            ax.semilogy(lag, f_gau(lag, *fits["gau"]), ":", lw=1.4,
                        color="C2",
                        label=r"Gauss, $d_c$=%.2f m" % fits["gau"][1])
        ax.axhline(1 / np.e, color=".6", lw=.8)
        ax.set_xlim(0, 10); ax.set_ylim(2e-2, 1.6)
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=6, loc="lower left")
        if i == 0:
            ax.set_title(lab, fontsize=11)
        if j == 0:
            ax.set_ylabel("%s %.0f$^\\circ$\nACF" % (st, el))
        if i == 1:
            ax.set_xlabel("Distance lag (m)")
fig.suptitle("Spatial ACF of large-scale parameters, Paris dense urban, "
             "2 GHz  ($\\Delta d$ = 0.5 m; grey line = 1/e; "
             "straight on semilog = 3GPP exponential model holds)")
fig.tight_layout()
p1 = os.path.join(OUT, "acf_distance.png")
fig.savefig(p1, dpi=130)
print("saved", p1)

# ---------------- 图 2 ----------------
fig2, ax2 = plt.subplots(1, 2, figsize=(13, 4.6))
# (a) 归一化塌缩
xs = np.linspace(0, 4, 200)
for (lab, st), (acf, fits, c1e) in store.items():
    dc = fits["exp"][1]
    if not np.isfinite(dc):
        continue
    ax2[0].semilogy(lag / dc, np.maximum(acf, 1e-3), "o-", ms=2.5, lw=.9,
                    alpha=.8, label="%s %s" % (lab, st))
ax2[0].semilogy(xs, np.exp(-xs), "k--", lw=1.6, label="exp(-x)")
ax2[0].semilogy(xs, np.exp(-xs ** 2), "k:", lw=1.6, label="exp(-x$^2$)")
ax2[0].axhline(1 / np.e, color=".6", lw=.8)
ax2[0].set_xlim(0, 4); ax2[0].set_ylim(2e-2, 1.6)
ax2[0].set_xlabel(r"Normalised lag  $d\,/\,d_{corr}$")
ax2[0].set_ylabel("ACF")
ax2[0].set_title("(a) Do all LSPs collapse onto one shape?")
ax2[0].grid(alpha=.3, which="both"); ax2[0].legend(fontsize=6, ncol=2)

# (b) 仰角域(轴 B)
GRID = np.arange(10.0, 80.0 + 1e-9, 0.25)
SB = []
for fn in sorted(glob.glob(os.path.join(B_DIR, "axis_b_ue_*.npz"))):
    dd = np.load(fn, allow_pickle=True)
    if "mech_los" not in dd.files:
        continue
    ue = tuple(int(v) for v in np.round(dd["ue"][:2]))
    if ue in INDOOR:
        continue
    o = np.argsort(dd["elev"]); e = dd["elev"][o]
    ii = np.array([int(np.argmin(np.abs(e - x))) for x in GRID])
    SB.append(dict(cl_db=dd["cl_db"][o][ii], ds_ns=dd["ds_ns"][o][ii],
                   asa_deg=dd["asa_deg"][o][ii], zsa_deg=dd["zsa_deg"][o][ii],
                   xpr_db=dd["xpr_db"][o][ii],
                   los=np.asarray(dd["mech_los"])[o][ii] > 1e-9))
nlb = 120
lagb = np.arange(nlb) * 0.25
for key, lab, lg in LSPS:
    tr = []
    for s in SB:
        m = ~s["los"] & np.isfinite(s[key])
        if m.sum() < 40:
            continue
        x = s[key].astype(float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        v = np.full(len(GRID), np.nan)
        v[m] = x[m] - np.polyval(np.polyfit(GRID[m], x[m], 1), GRID[m])
        tr.append(v)
    a = acf_of(tr, nlb)
    if a is not None:
        ax2[1].semilogy(lagb, np.maximum(a, 1e-3), lw=1.3, label=lab)
ax2[1].axhline(1 / np.e, color=".6", lw=.8)
ax2[1].set_xlim(0, 12); ax2[1].set_ylim(2e-2, 1.6)
ax2[1].set_xlabel(r"Elevation lag $\Delta\theta$ (deg)")
ax2[1].set_ylabel("ACF")
ax2[1].set_title("(b) Elevation-domain ACF (axis B, NLOS, 15 UEs)")
ax2[1].grid(alpha=.3, which="both"); ax2[1].legend(fontsize=7)
fig2.tight_layout()
p2 = os.path.join(OUT, "acf_summary.png")
fig2.savefig(p2, dpi=130)
print("saved", p2)

print("\n%-10s %6s %10s %10s %10s" % ("LSP", "状态", "1/e", "exp dc", "gauss dc"))
for (lab, st), (acf, fits, c1e) in store.items():
    print("%-10s %6s %10.2f %10.2f %10.2f"
          % (lab, st, c1e, fits["exp"][1], fits["gau"][1]))

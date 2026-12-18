# -*- coding: utf-8 -*-
"""生成全部与仰角依赖 / 过顶时间相关的图

两阶段:先把重计算(d_corr、kappa、方位统计)算一遍缓存到 npz,
再统一出图。加 --recompute 强制重算。

所有 d_corr 都经过 analyze_elev_sweep.one() 的可信性闸门,
不可信的格子返回 NaN,不会画出来。

2026-12-01:LOS 概率、d_corr、LSP、机制 / 材质、方位比改用正式扫描
(results/formal/figdata.npz,见 formal_figdata.py),预览图写到 results/figures/formal/,
编号与论文 MATLAB 脚本(gen_matlab.py)一致。旧的 S0 版本函数保留但不再调用;
旧图备份在 _backup_before_formal_figs_20261201/。
"""
import os
import sys
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from analyze_elev_sweep import one, LSPS                      # noqa
import ref_38811 as R                                         # noqa

SW = r"E:\SionnaProjects\results\elev_sweep"
AC = r"E:\SionnaProjects\results\axis_c"
B2 = r"E:\SionnaProjects\results\axis_b2"
B1 = r"E:\SionnaProjects\results\axis_b"
FIG = r"E:\SionnaProjects\results\figures"
CACHE = os.path.join(FIG, "_cache.npz")
AZS = [21.0, 66.0, 111.0, 156.0, 201.0, 246.0, 291.0, 336.0, -154.0]
ELC = [10.0, 30.0, 50.0, 70.0]
STREET = (66.0, 156.0)
KAPPA0 = 28.0
BANDS = [(10, 25), (25, 40), (40, 55), (55, 70), (70, 81)]
# 显示名:去趋势残差画出来的是 shadow fading,不是 CL
DISP = {"CL": "SF"}
BC = [17.5, 32.5, 47.5, 62.5, 75.5]
COL = dict(CL="#c0392b", lgDS="#2980b9", lgASA="#27ae60",
           lgZSA="#8e44ad", XPR="#d35400")
plt.rcParams.update({"font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150,
                     "axes.titlesize": 10})


def is_along(az):
    d = min(min(abs((az - s) % 180.0), 180.0 - abs((az - s) % 180.0))
            for s in STREET)
    return d < 25


def load_c(az, el):
    if az > -100:
        fn = os.path.join(AC, "c_az%03.0f_el%02.0f.npz" % (az % 360, el))
        return np.load(fn) if os.path.exists(fn) else None
    f = np.load(os.path.join(SW, "dcorr_el%02.0f.npz" % el))
    r = np.load(os.path.join(AC, "c_az021_el%02.0f.npz" % el))
    key = {(round(x, 3), round(y, 3)): i
           for i, (x, y) in enumerate(zip(f["px"], f["py"]))}
    idx = np.array([key[(round(x, 3), round(y, 3))]
                    for x, y in zip(r["px"], r["py"])])
    return {k: (np.asarray(f[k])[idx]
                if np.asarray(f[k]).shape[:1] == f["px"].shape else f[k])
            for k in f.files}


def indicator_kappa(P, b):
    """二值 LOS 指示场的 1/e 相关距离;不去趋势"""
    p = float(b.mean())
    n_min = min(int(b.sum()), int(len(b) - b.sum()))
    if p <= 1e-6 or p >= 1 - 1e-6 or n_min < 100:
        return np.nan
    step, mx, minp = 2.0, 160.0, 300
    bins = np.arange(0.0, mx + step, step)
    ctr = 0.5 * (bins[:-1] + bins[1:])
    num = np.zeros(len(ctr)); cnt = np.zeros(len(ctr))
    for i in range(0, len(b), 1200):
        sl = slice(i, i + 1200)
        d = np.linalg.norm(P[sl, None, :] - P[None, :, :], axis=2)
        pr = b[sl, None] * b[None, :]
        idx = np.digitize(d.ravel(), bins) - 1
        ok = (idx >= 0) & (idx < len(ctr)) & (d.ravel() > 1e-9)
        np.add.at(num, idx[ok], pr.ravel()[ok]); np.add.at(cnt, idx[ok], 1.0)
    with np.errstate(invalid="ignore"):
        rho = (num / np.maximum(cnt, 1) - p * p) / (p * (1 - p))
    rho[cnt < minp] = np.nan
    th = 1 / np.e
    pc, pa = 0.0, 1.0
    for c, r in zip(ctr, rho):
        if not np.isfinite(r):
            continue
        if r < th <= pa:
            return float(pc + (pa - th) / (pa - r) * (c - pc))
        pc, pa = c, r
    return np.nan


def build_cache():
    out = {}
    # --- 单方位 8 仰角 d_corr(LOS / NLOS)---
    els8, d8 = [], {}
    for fn in sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el")):
        f = np.load(os.path.join(SW, fn))
        el = float(f["elev"]); els8.append(el)
        P = np.c_[f["px"], f["py"]]
        reg = np.asarray(f["region"], int)
        los = np.asarray(f["mech_los"]) > 1e-9
        for st in ("LOS", "NLOS"):
            sel0 = los if st == "LOS" else ~los
            for key, lab, lg in LSPS:
                x = np.asarray(f[key], float)
                if lg:
                    x = np.log10(np.maximum(x, 1e-3))
                s = sel0 & np.isfinite(x)
                v = np.nan
                if s.sum() >= 400:
                    v = one(P[s], reg[s], x[s])[0]
                d8.setdefault("%s|%s" % (lab, st), []).append(v)
        # LSP 均值 / 机制 / 材质
        for st in ("LOS", "NLOS"):
            sel0 = los if st == "LOS" else ~los
            if sel0.sum() < 20:
                for k in ("lgDS", "lgASA", "lgZSA", "CL", "XPR", "SFsd"):
                    d8.setdefault("mu_%s|%s" % (k, st), []).append(np.nan)
                continue
            cl = np.asarray(f["cl_db"], float)[sel0]
            for k, v in (("lgDS", np.log10(np.maximum(
                    np.asarray(f["ds_ns"], float)[sel0], 1e-3)) - 9.0),
                    ("lgASA", np.log10(np.maximum(
                        np.asarray(f["asa_deg"], float)[sel0], 1e-3))),
                    ("lgZSA", np.log10(np.maximum(
                        np.asarray(f["zsa_deg"], float)[sel0], 1e-3))),
                    ("CL", cl),
                    ("XPR", np.asarray(f["xpr_db"], float)[sel0])):
                d8.setdefault("mu_%s|%s" % (k, st), []).append(
                    float(np.nanmean(v)))
            d8.setdefault("mu_SFsd|%s" % st, []).append(float(np.nanstd(cl)))
        for k in f.files:
            if k.startswith("mech_") or k.startswith("mat_"):
                d8.setdefault("sh_" + k, []).append(
                    100 * float(np.mean(np.asarray(f[k])[~los])))
        d8.setdefault("losfrac", []).append(100 * float(los.mean()))
    out["els8"] = np.array(els8)
    for k, v in d8.items():
        out["d8_" + k] = np.array(v, float)

    # --- 轴 C:9 方位 x 4 仰角 ---
    for az in AZS:
        for el in ELC:
            d = load_c(az, el)
            if d is None:
                continue
            tag = "%+04.0f_%02.0f" % (az, el)
            los = np.asarray(d["mech_los"]) > 1e-9
            P = np.c_[d["px"], d["py"]]
            reg = np.asarray(d["region"], int)
            out["c_los_" + tag] = 100 * float(los.mean())
            out["c_kap_" + tag] = indicator_kappa(P, los.astype(float))
            st = "LOS" if el >= 70 else "NLOS"
            sel0 = los if st == "LOS" else ~los
            for key, lab, lg in LSPS:
                x = np.asarray(d[key], float)
                if lg:
                    x = np.log10(np.maximum(x, 1e-3))
                s = sel0 & np.isfinite(x)
                out["c_dc_%s_%s" % (lab, tag)] = (
                    one(P[s], reg[s], x[s])[0] if s.sum() >= 400 else np.nan)
    np.savez_compressed(CACHE, **out)
    print("缓存已写 %s" % CACHE)
    return dict(np.load(CACHE, allow_pickle=True))


# ======================================================================
def fig_pass_geometry(C):
    fs = sorted(glob.glob(os.path.join(B2, "b2_ue*_coarse.npz")))
    d = np.load(fs[0], allow_pickle=True)
    el = np.asarray(d["elev"], float)
    dth = np.abs(np.asarray(d["dtheta_dt"], float))
    sl = np.asarray(d["slant_m"], float) / 1e3
    fd = np.asarray(d["fd_los_hz"], float) / 1e3
    # 由 dθ/dt 积分出时间
    t = np.concatenate([[0], np.cumsum(np.diff(el) / dth[1:])])
    fig, ax = plt.subplots(2, 2, figsize=(9, 6))
    ax[0, 0].plot(t, el, "k-")
    ax[0, 0].set_xlabel("Time from 10° [s]"); ax[0, 0].set_ylabel("Elevation [deg]")
    ax[0, 0].set_title("(a) Elevation along the pass")
    ax[0, 1].plot(el, dth, "k-")
    ax[0, 1].set_xlabel("Elevation [deg]"); ax[0, 1].set_ylabel(r"$d\theta/dt$ [deg/s]")
    ax[0, 1].set_title("(b) Angular rate")
    ax[1, 0].plot(el, sl, "k-")
    ax[1, 0].set_xlabel("Elevation [deg]"); ax[1, 0].set_ylabel("Slant range [km]")
    ax[1, 0].set_title("(c) Slant range")
    ax[1, 1].plot(el, fd, "k-")
    ax[1, 1].set_xlabel("Elevation [deg]"); ax[1, 1].set_ylabel("LOS Doppler [kHz]")
    ax[1, 1].set_title("(d) Doppler shift")
    fig.suptitle("Near-zenith LEO pass: geometry and Doppler", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "fig01_pass_geometry.png")); plt.close(fig)


def _band(fs, key, lo, hi, agg=np.nanmedian):
    v = []
    for fn in fs:
        d = np.load(fn, allow_pickle=True)
        el = np.asarray(d["elev"], float)
        m = (el >= lo) & (el < hi)
        if m.any():
            v.append(np.asarray(d[key], float)[m])
    return agg(np.concatenate(v)) if v else np.nan


def fig_doppler(C):
    fs = sorted(glob.glob(os.path.join(B2, "b2_ue*_coarse.npz")))
    sh = [_band(fs, "fd_los_hz", *b) / 1e3 for b in BANDS]
    rt = [_band(fs, "dfd_dt_hz_s", *b) for b in BANDS]
    sp = [_band(fs, "fd_spread_hz", *b) for b in BANDS]
    su = [_band(fs, "fd_spread_uncorr_hz", *b) for b in BANDS]
    w9 = [_band(fs, "fd_w99_hz", *b) for b in BANDS]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].plot(BC, sh, "o-", color="k"); ax[0].set_ylabel("Doppler shift [kHz]")
    ax[0].set_title("(a) Shift")
    ax[1].plot(BC, rt, "s-", color="#c0392b"); ax[1].set_ylabel("Doppler rate [Hz/s]")
    ax[1].set_title("(b) Rate")
    ax[2].semilogy(BC, sp, "o-", color="#2980b9", label="RMS spread (corrected)")
    ax[2].semilogy(BC, w9, "^-", color="#27ae60", label="99 % width")
    ax[2].semilogy(BC, su, "x--", color="#7f8c8d",
                   label="RMS without proxy-range\nangular rescaling")
    ax[2].set_ylabel("Doppler spread [Hz]"); ax[2].legend(fontsize=7)
    ax[2].set_title("(c) Spread — the dashed curve is the uncorrected control")
    for a in ax:
        a.set_xlabel("Elevation [deg]")
    fig.suptitle("Doppler along the pass (15 users × 281 snapshots)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(FIG, "fig02_doppler.png")); plt.close(fig)


def fig_stationary(C):
    from analyze_stationary_time import acf_1e
    fs = sorted(glob.glob(os.path.join(B1, "axis_b_ue_*.npz")))
    fs2 = sorted(glob.glob(os.path.join(B2, "b2_ue*_coarse.npz")))
    keys = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
            ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
            ("fd_spread_hz", "Doppler spread", True)]
    rate = [_band(fs2, "dtheta_dt", *b, agg=lambda a: np.nanmedian(np.abs(a)))
            for b in BANDS]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for key, lab, lg in keys:
        dth, T = [], []
        for (lo, hi), r in zip(BANDS, rate):
            v = []
            for fn in fs2:
                d = np.load(fn, allow_pickle=True)
                el = np.asarray(d["elev"], float)
                m = (el >= lo) & (el < hi)
                if m.sum() < 25:
                    continue
                x = np.asarray(d[key], float)[m]
                if lg:
                    x = np.log10(np.maximum(x, 1e-6))
                c = acf_1e(el[m], x)
                if np.isfinite(c):
                    v.append(c)
            dth.append(np.median(v) if v else np.nan)
            T.append(dth[-1] / r if v else np.nan)
        c = COL.get(lab, "#555")
        ax[0].plot(BC, dth, "o-", color=c, label=DISP.get(lab, lab))
        ax[1].plot(BC, T, "o-", color=c, label=DISP.get(lab, lab))
    ax[0].set_ylabel(r"$\Delta\theta_{corr}$ [deg]"); ax[0].set_ylim(0, 2)
    ax[0].set_title("(a) Angular decorrelation — nearly constant")
    ax[1].set_ylabel("Stationary time [s]")
    ax[1].set_title(r"(b) $T_{stat}=\Delta\theta_{corr}/(d\theta/dt)$")
    for a in ax:
        a.set_xlabel("Elevation [deg]"); a.legend(fontsize=7)
    fig.suptitle("Stationary time is shortened by the angular rate, "
                 "not by the channel", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(FIG, "fig03_stationary_time.png")); plt.close(fig)


def fig_los_prob(C):
    fig, ax = plt.subplots(figsize=(6, 4))
    mean = []
    for az in AZS:
        v = [float(C["c_los_%+04.0f_%02.0f" % (az, el)]) for el in ELC]
        ax.plot(ELC, v, "-", lw=0.9, alpha=0.55,
                color="#c0392b" if is_along(az) else "#2980b9")
        mean.append(v)
    m = np.nanmean(np.array(mean), axis=0)
    ax.plot(ELC, m, "ko-", lw=2.2, ms=6, label="RT, 9-azimuth mean", zorder=5)
    ax.plot(R.ELEV, R.LOS_PROB["dense_urban"], "k--^", lw=1.8,
            label="TR 38.811 Table 6.6.1-1")
    ax.plot([], [], "-", color="#c0392b", label="along-street azimuths")
    ax.plot([], [], "-", color="#2980b9", label="diagonal azimuths")
    for e, a, b in zip(ELC, m, R.LOS_PROB["dense_urban"][[0, 2, 4, 6]]):
        ax.annotate("%.2f×" % (b / a), (e, (a + b) / 2), fontsize=7,
                    ha="center", color="#555")
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("LOS probability [%]")
    ax.set_xlim(5, 92); ax.legend(fontsize=8)
    ax.set_title("LOS probability: the standard is accurate above 30°")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig04_los_probability.png")); plt.close(fig)


def fig_kappa(C):
    fig, ax = plt.subplots(figsize=(6, 4))
    allv = []
    for az in AZS:
        v = [float(C["c_kap_%+04.0f_%02.0f" % (az, el)]) for el in ELC]
        ax.plot(ELC, v, "-", lw=0.9, alpha=0.55,
                color="#c0392b" if is_along(az) else "#2980b9")
        allv.append(v)
    m = np.nanmean(np.array(allv), axis=0)
    ax.plot(ELC, m, "ko-", lw=2.2, ms=6, label="RT, 9-azimuth mean", zorder=5)
    th = np.linspace(8, 80, 100)
    ax.plot(th, KAPPA0 * np.tan(np.radians(th)), "k--", lw=1.8,
            label=r"$\kappa(\theta)=\kappa_0\tan\theta$, $\kappa_0=28$ m")
    ax.plot([], [], "-", color="#c0392b", label="along-street")
    ax.plot([], [], "-", color="#2980b9", label="diagonal")
    ax.set_xlabel("Elevation [deg]")
    ax.set_ylabel("LOS-state correlation distance [m]")
    ax.set_ylim(0, 110); ax.set_xlim(5, 82); ax.legend(fontsize=8)
    ax.set_title("Measured persistence is flat; the tangent law predicts 15.6×")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig05_kappa.png")); plt.close(fig)


def fig_dcorr(C):
    els8 = C["els8"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    for key, lab, lg in LSPS:
        if lab == "XPR":
            continue
        y = C["d8_%s|NLOS" % lab]
        ax[0].plot(els8, y, "o-", color=COL[lab], label=DISP.get(lab, lab), lw=1.7, ms=5)
        ref = R.DCORR["NLOS"].get(
            dict(CL="SF", lgDS="DS", lgASA="ASA", lgZSA="ZSA")[lab])
        if ref:
            ax[0].axhline(ref, color=COL[lab], ls=":", lw=1.0, alpha=0.7)
        ya = [np.nanmean([C["c_dc_%s_%+04.0f_%02.0f" % (lab, az, el)]
                          for az in AZS]) for el in ELC]
        ax[1].plot(ELC, ya, "s-", color=COL[lab], label=DISP.get(lab, lab), lw=1.7, ms=6)
        if ref:
            ax[1].axhline(ref, color=COL[lab], ls=":", lw=1.0, alpha=0.7)
    ax[0].set_title("(a) Single azimuth (−154°), 8 elevations, NLOS")
    ax[1].set_title("(b) 9-azimuth mean, 4 elevations\n"
                    "(70° in the LOS state)")
    for a in ax:
        a.set_xlabel("Elevation [deg]"); a.set_ylabel(r"$d_{corr}$ [m]")
        a.set_yscale("log"); a.legend(fontsize=8, ncol=2)
    fig.suptitle("Correlation distance vs elevation — dotted lines are "
                 "TR 38.811 constants", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(os.path.join(FIG, "fig06_dcorr_elevation.png")); plt.close(fig)


def fig_lsp_means(C):
    els8 = C["els8"]
    items = [("lgDS", "lgDS_mu", r"$\mu_{lgDS}$"),
             ("lgASA", "lgASA_mu", r"$\mu_{lgASA}$"),
             ("lgZSA", "lgZSA_mu", r"$\mu_{lgZSA}$"),
             ("CL", "CL_mu", "CL [dB]"),
             ("SFsd", "SF_sd", r"$\sigma_{SF}$ [dB]"),
             ("XPR", "XPR_mu", "XPR [dB]")]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6))
    for a, (k, rk, lb) in zip(ax.ravel(), items):
        for st, mk in (("NLOS", "o-"), ("LOS", "s--")):
            y = C["d8_mu_%s|%s" % (k, st)]
            a.plot(els8, y, mk, ms=4, lw=1.5, label="RT %s" % st)
            ref = R.LOS if st == "LOS" else R.NLOS
            v = ref.get(rk)
            if v is not None:
                a.plot(R.ELEV, v, mk[0] + ":", ms=3, lw=1.2, alpha=0.7,
                       label="38.811 %s" % st)
        a.set_xlabel("Elevation [deg]"); a.set_ylabel(lb); a.legend(fontsize=6)
    fig.suptitle("Large-scale parameter statistics vs TR 38.811 "
                 "(Tables 6.7.2-1a / 2a)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG, "fig07_lsp_means.png")); plt.close(fig)


def fig_mechanism(C):
    els8 = C["els8"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for nm, c in (("specular", "#c0392b"), ("diffuse", "#2980b9"),
                  ("diffraction", "#27ae60"), ("refraction", "#8e44ad")):
        k = "d8_sh_mech_" + nm
        if k in C:
            ax[0].plot(els8, C[k], "o-", color=c, label=nm, lw=1.6, ms=4)
    ax[0].plot(els8, C["d8_losfrac"], "k--", lw=1.2,
               label="LOS position fraction")
    ax[0].set_title("(a) Propagation mechanism, NLOS power share")
    # ★ asphalt 不画:旧 fast_solver 查表 bug 使存盘的 mat_asphalt 无效
    #   (见 fast_solver.py 文件头),其余材质不受影响
    for k in sorted(x for x in C.files if x.startswith("d8_sh_mat_")
                    and x != "d8_sh_mat_asphalt"):
        y = C[k]
        if np.nanmax(y) < 0.5:
            continue
        ax[1].plot(els8, y, "o-", label=k.replace("d8_sh_mat_", ""),
                   lw=1.6, ms=4)
    ax[1].set_title("(b) Scatterer material, NLOS power share")
    for a in ax:
        a.set_xlabel("Elevation [deg]"); a.set_ylabel("Power share [%]")
        a.legend(fontsize=7)
    fig.suptitle("Mechanism and scatterer transition with elevation",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(FIG, "fig08_mechanism.png")); plt.close(fig)


def fig_cluster(C):
    fs = sorted(glob.glob(os.path.join(B2, "b2_ue*_coarse.npz")))
    ns = [_band(fs, "n_cluster_strong", *b, agg=np.nanmean) for b in BANDS]
    nb = [_band(fs, "n_birth", *b, agg=np.nanmean) for b in BANDS]
    nd = [_band(fs, "n_death", *b, agg=np.nanmean) for b in BANDS]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4))
    ax[0].plot(BC, ns, "ko-", lw=1.8, ms=5, label="RT, significant clusters")
    ax[0].axhline(4, color="#c0392b", ls="--", lw=1.3, label="38.811 N = 4 (NLOS)")
    ax[0].axhline(3, color="#2980b9", ls=":", lw=1.3, label="38.811 N = 3 (LOS)")
    ax[0].set_ylabel("Number of clusters"); ax[0].legend(fontsize=7)
    ax[0].set_title("(a) Cluster count")
    ax[1].semilogy(BC, nb, "o-", color="#27ae60", label="births")
    ax[1].semilogy(BC, nd, "s--", color="#c0392b", label="deaths")
    ax[1].set_ylabel("Events per 0.25°"); ax[1].legend(fontsize=7)
    ax[1].set_title("(b) Birth and death rate")
    life, cen = [], [15.0, 45.0, 75.0]
    for tag in ("fine15", "fine45", "fine75"):
        ff = sorted(glob.glob(os.path.join(B2, "b2_ue*_%s.npz" % tag)))
        N, BR, rr = [], [], []
        for fn in ff:
            d = np.load(fn, allow_pickle=True)
            el = np.asarray(d["elev"], float)
            w = float(el.max() - el.min())
            N.append(np.asarray(d["n_cluster_strong"], float).mean())
            BR.append(np.asarray(d["n_birth"], float).sum() / max(w, 1e-9))
            rr.append(float(np.nanmedian(np.abs(
                np.asarray(d["dtheta_dt"], float)))))
        life.append(np.mean(N) / np.mean(BR) / np.nanmean(rr))
    ax[2].plot(cen, life, "o-", color="#8e44ad", lw=1.8, ms=6)
    ax[2].set_ylabel("Cluster lifetime [s]"); ax[2].set_ylim(0, 3)
    ax[2].set_title("(c) Lifetime (Little's law)")
    for a in ax:
        a.set_xlabel("Elevation [deg]")
    fig.suptitle("Cluster birth and death along the pass", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(FIG, "fig09_cluster.png")); plt.close(fig)


def fig_polarization(C):
    els8 = C["els8"]
    fs = sorted(glob.glob(os.path.join(B1, "axis_b_ue_*.npz")))
    F_TX = np.array([1.0, 1j]) / np.sqrt(2.0)
    rr = {st: [] for st in ("LOS", "NLOS")}
    for lo, hi in BANDS:
        for st in ("LOS", "NLOS"):
            acc = []
            for fn in fs:
                d = np.load(fn, allow_pickle=True)
                el = np.asarray(d["elev"], float)
                los = np.asarray(d["mech_los"], float) > 1e-9
                m = (el >= lo) & (el < hi) & (los if st == "LOS" else ~los)
                if not m.any():
                    continue
                G = np.asarray(d["grid_2x2"])[m].astype(np.complex128)
                e = np.einsum("...ij,j->...i", G, F_TX)
                p1 = np.abs(e[..., 0]) ** 2; p2 = np.abs(e[..., 1]) ** 2
                tot = np.maximum(p1 + p2, 1e-300)
                a = (p1 - p2) / (2 * tot)
                b = np.real(e[..., 0] * np.conj(e[..., 1])) / tot
                acc.append(np.hypot(a, b).ravel())
            rr[st].append(np.nanmedian(np.concatenate(acc))
                          if acc else np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for st, mk in (("NLOS", "o-"), ("LOS", "s--")):
        ax[0].plot(els8, C["d8_mu_XPR|%s" % st], mk, ms=4, lw=1.5,
                   label="RT %s" % st)
        v = (R.LOS if st == "LOS" else R.NLOS)["XPR_mu"]
        ax[0].plot(R.ELEV, v, mk[0] + ":", ms=3, lw=1.2, alpha=0.7,
                   label="38.811 %s" % st)
    ax[0].set_ylabel("XPR [dB]"); ax[0].legend(fontsize=7)
    ax[0].set_title("(a) Cross-polarisation ratio")
    for st, mk, c in (("NLOS", "o-", "#c0392b"), ("LOS", "s--", "#2980b9")):
        worst = [-10 * np.log10(max(0.5 - r, 1e-12)) for r in rr[st]]
        best = [-10 * np.log10(0.5 + r) for r in rr[st]]
        ax[1].plot(BC, worst, mk, color=c, lw=1.6, ms=5,
                   label="%s worst attitude" % st)
        ax[1].plot(BC, best, mk, color=c, lw=1.0, ms=3, alpha=0.5,
                   label="%s best attitude" % st)
    ax[1].axhline(3.01, color="k", ls="--", lw=1.4,
                  label="TR 38.811 fixed 3 dB (= median)")
    ax[1].set_ylabel("CP→LP mismatch loss [dB]"); ax[1].legend(fontsize=6)
    ax[1].set_title("(b) The 3 dB allowance is the median, not the range")
    for a in ax:
        a.set_xlabel("Elevation [deg]")
    fig.suptitle("Polarisation vs elevation", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(FIG, "fig10_polarization.png")); plt.close(fig)


def fig_azimuth(C):
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, lab, lg in LSPS:
        if lab == "XPR":
            continue
        rat = []
        for el in ELC:
            a = [C["c_dc_%s_%+04.0f_%02.0f" % (lab, az, el)]
                 for az in AZS if is_along(az)]
            b = [C["c_dc_%s_%+04.0f_%02.0f" % (lab, az, el)]
                 for az in AZS if not is_along(az)]
            a = [x for x in a if np.isfinite(x)]
            b = [x for x in b if np.isfinite(x)]
            rat.append(np.mean(a) / np.mean(b) if a and b else np.nan)
        ax.plot(ELC, rat, "o-", color=COL[lab], label=DISP.get(lab, lab), lw=1.7, ms=6)
    ax.axhline(1.0, color="k", ls="--", lw=1.2)
    ax.set_xlabel("Elevation [deg]")
    ax.set_ylabel(r"$d_{corr}$ along-street / diagonal")
    ax.legend(fontsize=8)
    ax.set_title("Azimuth dependence: coherent only near 30°")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig11_azimuth_ratio.png")); plt.close(fig)




def fig_los_dense(C):
    """稠密 P_LOS(θ):几何地平线法,90 仰角 x 720 方位"""
    f = np.load(os.path.join(SW, "..", "horizon", "los_surface.npz"))
    el = np.asarray(f["elev"], float)
    P = np.asarray(f["P"], float)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(el, P.min(1), P.max(1), color="#2980b9", alpha=0.18,
                    lw=0, label="azimuth range (720 azimuths)")
    ax.plot(el, P.mean(1), "-", color="#2980b9", lw=2.0,
            label="RT geometry, azimuth mean")
    ax.plot(R.ELEV, R.LOS_PROB["dense_urban"], "k--^", lw=1.6, ms=5,
            label="TR 38.811 Table 6.6.1-1")
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("LOS probability [%]")
    ax.set_xlim(1, 90); ax.set_ylim(0, 100); ax.legend(fontsize=8)
    ax.set_title("LOS probability, dense sampling; curves cross near 45°")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig12_los_dense.png")); plt.close(fig)


def fig_los_surface(C):
    """P_LOS(θ, φ) 二维曲面 —— 方位依赖的完整形态"""
    f = np.load(os.path.join(SW, "..", "horizon", "los_surface.npz"))
    el = np.asarray(f["elev"], float)
    az = np.asarray(f["azim"], float)
    P = np.asarray(f["P"], float)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.pcolormesh(az, el, P, cmap="viridis", shading="auto",
                       vmin=0, vmax=100)
    cs = ax.contour(az, el, P, levels=[10, 30, 50, 70, 90],
                    colors="w", linewidths=0.8)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%d%%")
    for s in (66, 156, 246, 336):
        ax.axvline(s, color="w", ls=":", lw=1.1, alpha=0.8)
    ax.set_xlabel("Satellite azimuth [deg, scene frame]")
    ax.set_ylabel("Elevation [deg]")
    ax.set_xlim(0, 360); ax.set_xticks(np.arange(0, 361, 60))
    fig.colorbar(im, ax=ax, label="LOS probability [%]")
    ax.set_title("Dotted: street-grid directions 66° / 156° and opposites")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig13_los_surface.png")); plt.close(fig)



# ==================================================================== 正式扫描
# 读 results/formal/figdata.npz(formal_figdata.py 生成),出与论文 MATLAB 脚本同编号的预览图,
# 写到 results/figures/formal/。论文用的 .m 由 gen_matlab.py 从同一个文件生成。
FIGDATA = r"E:\SionnaProjects\results\formal\figdata.npz"
FIGF = os.path.join(FIG, "formal")
LAB4 = ["CL", "lgDS", "lgASA", "lgZSA"]
MK4 = ["o-", "s--", "^-.", "d:"]


def _save(fig, name):
    os.makedirs(FIGF, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGF, name + ".png"))
    plt.close(fig)


def ffig09_los(F):
    el = F["el9"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(el, F["plos_min"], F["plos_max"], color="#2980b9", alpha=0.15,
                    lw=0, label="R1+R2, azimuth range")
    m = F["plos_mean"]
    ax.errorbar(el, m, [m - F["plos_lo"], F["plos_hi"] - m], fmt="o-", color="#2980b9",
                capsize=3, label="R1+R2, 8-azimuth mean (95% CI)")
    ax.plot(el, F["plos_r3"], "s--", color="#27ae60", label="R3")
    ax.plot(R.ELEV, R.LOS_PROB["dense_urban"], "k-.^", label="TR 38.811 Table 6.6.1-1")
    ax.set_xlim(5, 92); ax.set_ylim(0, 100)
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("LOS probability [%]")
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, "fig09_los_probability")


def _dc(F, name, el, key, state, ttl, single=False, band=False):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ref = R.DCORR[state]
    n = len(el)
    for lab, mk, rk in zip(LAB4, MK4, ("SF", "DS", "ASA", "ZSA")):
        if single:
            y = F["dc206_%s|%s" % (state, lab)][:n]
            ax.plot(el, y, mk, color=COL[lab], mfc="w", label=DISP.get(lab, lab))
        else:
            y = F[key % lab][:n]
            lo = F[(key % lab) + "_lo"][:n]; hi = F[(key % lab) + "_hi"][:n]
            ax.errorbar(el, y, [y - lo, hi - y], fmt=mk, color=COL[lab], mfc="w", capsize=3,
                        label=DISP.get(lab, lab))
        ax.axhline(ref[rk], color=COL[lab], ls=":", lw=1.1,
                   label="%s, 38.811 = %g m" % (DISP.get(lab, lab), ref[rk]))
    if band:
        res = float(F["dc_res"])
        ax.axhspan(0, res, color="grey", alpha=0.15, label="below grid resolution (%.1f m)" % res)
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel(r"$d_{corr}$ [m]")
    ax.set_ylim(bottom=0); ax.set_title(ttl, fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    _save(fig, name)


def ffig_dcorr(F):
    t = "effective 1/e, expected-ACF fit"
    _dc(F, "fig12_dcorr_single_azimuth", F["el8"], None, "NLOS",
        "NLOS, single azimuth 206°, R1+R2 (%s)" % t, single=True, band=True)
    _dc(F, "fig13_dcorr_azimuth_mean", F["el8"], "dc_NLOS|S2|%s", "NLOS",
        "NLOS, 8 azimuths pooled, R1+R2 (95% CI; " + t + ")", band=True)
    _dc(F, "fig27_dcorr_los", F["el9"], "dc_LOS|S2|%s", "LOS",
        "LOS, 8 azimuths pooled (90°: one azimuth), R1+R2 (95% CI; " + t + ")", band=True)
    for st, el, tag in (("NLOS", F["el8"], "a"), ("LOS", F["el9"], "b")):
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        n = len(el)
        for lab, mk in zip(LAB4, MK4):
            y = F["nug_%s|%s" % (st, lab)][:n]
            lo = F["nug_%s|%s_lo" % (st, lab)][:n]; hi = F["nug_%s|%s_hi" % (st, lab)][:n]
            ax.errorbar(el, y, [y - lo, hi - y], fmt=mk, color=COL[lab], mfc="w", capsize=3, label=DISP.get(lab, lab))
        ax.axhline(1 - np.exp(-1), color="k", ls="--", lw=1, label="f = 0.63 (eff. 1/e < grid)")
        ax.set_ylim(0, 1); ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("Nugget share f")
        ax.set_title("Nugget share, %s, R1+R2, 8 azimuths pooled (95%% CI)" % st, fontsize=9)
        ax.legend(fontsize=7, ncol=2)
        _save(fig, "fig30%s_dcorr_nugget_%s" % (tag, st.lower()))


def ffig_lsp(F):
    el = F["el9"]
    items = [("lgDS", "lgDS_mu", "fig14_lsp_lgds", r"$\mu_{lgDS}$"),
             ("lgASA", "lgASA_mu", "fig15_lsp_lgasa", r"$\mu_{lgASA}$"),
             ("lgZSA", "lgZSA_mu", "fig16_lsp_lgzsa", r"$\mu_{lgZSA}$"),
             ("CL", "CL_mu", "fig17_lsp_cl", "Clutter loss [dB]"),
             ("SFsd", "SF_sd", "fig18_lsp_sfsd", r"$\sigma_{SF}$ [dB]"),
             ("XPR", "XPR_mu", "fig19_lsp_xpr", "XPR [dB]")]
    for k, rk, nm, yl in items:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.plot(el, F["mu_%s|NLOS|S2" % k], "o-", color="#2980b9", mfc="w", label="RT, NLOS")
        ax.plot(el, F["mu_%s|LOS|S2" % k], "s--", color="#c0392b", mfc="w", label="RT, LOS")
        for st, mk, c in (("NLOS", "^-.", "#2980b9"), ("LOS", "v:", "#c0392b")):
            v = (R.NLOS if st == "NLOS" else R.LOS).get(rk)
            if v is not None:
                ax.plot(R.ELEV, v, mk, color=c, alpha=0.7, label="TR 38.811, %s" % st)
        ax.set_xlabel("Elevation [deg]"); ax.set_ylabel(yl); ax.legend(fontsize=7)
        _save(fig, nm)


def ffig_mech(F):
    el8 = F["el8"]
    fig, ax = plt.subplots(figsize=(5.8, 4))
    for nm, mk in zip(("specular", "diffuse", "diffraction", "refraction"), MK4):
        ax.plot(el8, F["sh_mech_" + nm], mk, mfc="w", label=nm)
    ax.plot(F["el9"], F["losfrac"], "-", color="grey", label="LOS position fraction")
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("Power share [%]"); ax.legend(fontsize=7)
    _save(fig, "fig20_mechanism")
    fig, ax = plt.subplots(figsize=(5.8, 4))
    for k in sorted(x for x in F.files if x.startswith("sh_mat_")):
        if np.nanmax(F[k]) >= 0.5:
            ax.plot(el8, F[k], "o-", mfc="w", label=k.replace("sh_mat_", ""))
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("Power share [%]"); ax.legend(fontsize=7)
    _save(fig, "fig21_material")


def ffig26_aniso(F):
    el = F["el8"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (lab, mk) in enumerate(zip(LAB4, MK4)):
        y = F["dir_NLOS|%s" % lab]; lo = F["dir_NLOS|%s_lo" % lab]; hi = F["dir_NLOS|%s_hi" % lab]
        ax.errorbar(el + (i - 1.5) * 0.8, y, [y - lo, hi - y], fmt=mk, color=COL[lab], mfc="w",
                    capsize=3, label=DISP.get(lab, lab))
    ax.axhline(1, color="grey", lw=1.1)
    ax.set_xlim(5, 85)
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel(r"$d_{corr}$ along / across satellite azimuth")
    ax.set_title("NLOS, R1+R2, 8 azimuths pooled; synthetic 3:1 recovered as %.2f"
                 % F["dirsyn_az"][0], fontsize=9)
    ax.legend(fontsize=8)
    _save(fig, "fig26_azimuth_ratio")


def ffig10_surface(F):
    """S2 几何地平线曲面(horizon_s2.py),R1+R2"""
    f = np.load(os.path.join(os.path.dirname(FIG), "horizon_s2", "los_surface.npz"))
    el, az, P = f["elev"], f["azim"], np.asarray(f["P"], float)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.pcolormesh(az, el, P, cmap="viridis", shading="auto", vmin=0, vmax=100)
    cs = ax.contour(az, el, P, levels=[10, 30, 50, 70, 90], colors="w", linewidths=0.8)
    ax.clabel(cs, inline=True, fontsize=7, fmt="%d%%")
    for s in (66, 156, 246, 336):
        ax.axvline(s, color="w", ls=":", lw=1.1, alpha=0.8)
    ax.set_xlabel("Satellite azimuth [deg, scene frame]"); ax.set_ylabel("Elevation [deg]")
    ax.set_xlim(0, 360); ax.set_xticks(np.arange(0, 361, 60))
    fig.colorbar(im, ax=ax, label="LOS probability [%]")
    ax.set_title("S2 geometric horizon, R1+R2 pedestrian positions", fontsize=9)
    _save(fig, "fig10_los_surface")


def ffig11_kappa(F):
    el = F["el8"]; K = F["kappa"]; al = F["kappa_along"] > 0
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in range(len(K)):
        ax.plot(el, K[k], "-" if al[k] else "--", lw=0.9, alpha=0.6,
                color="#c0392b" if al[k] else "#2980b9")
    ax.plot(el, np.nanmean(K, 0), "ko-", lw=2.2, ms=6, label="RT, 8-azimuth mean", zorder=5)
    th = np.linspace(8, 80, 100)
    ax.plot(th, KAPPA0 * np.tan(np.radians(th)), "k-.", lw=1.8,
            label=r"$\kappa(\theta)=\kappa_0\tan\theta$, $\kappa_0=28$ m")
    ax.plot([], [], "-", color="#c0392b", label="along-street"); ax.plot([], [], "--", color="#2980b9", label="diagonal")
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("LOS-state correlation distance [m]")
    ax.set_xlim(5, 82); ax.set_ylim(0, 110); ax.legend(fontsize=8, loc="upper left")
    _save(fig, "fig11_kappa")


def ffig29_kfactor(F):
    """路径级 K:双极化功率和与 RHCP(都是 8 方位),均值 ± 95% CI,阴影 ±σ;对 38.811"""
    el = F["el9"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, mk, c, lb, dx in (("dual", "o-", "#c0392b", "RT, dual-polarised power sum (8 az)", 0),
                               ("rr", "s--", "#2980b9", "RT, RHCP co-polar (8 az)", 0.8)):
        m, sd = F["kf_%s_mean" % key], F["kf_%s_sd" % key]
        lo, hi = F["kf_%s_lo" % key], F["kf_%s_hi" % key]
        ax.fill_between(el, m - sd, m + sd, color=c, alpha=0.12, lw=0)
        ax.errorbar(el + dx, m, [m - lo, hi - m], fmt=mk, color=c, mfc="w", capsize=3, label=lb)
    import ref_38811 as R
    ax.errorbar(R.ELEV - 0.8, R.LOS["K_mu"], R.LOS["K_sd"], fmt="k^-.", capsize=3,
                label=r"TR 38.811 $\mu_K\pm\sigma_K$")
    ax.set_xlim(5, 95)
    ax.set_xlabel("Elevation [deg]"); ax.set_ylabel("Ricean K-factor [dB]")
    ax.set_title("Path-level K (direct / rest), LOS, R1+R2", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, "fig29_kfactor")


def formal_previews():
    F = np.load(FIGDATA)
    for fn in (ffig09_los, ffig10_surface, ffig11_kappa, ffig_dcorr, ffig_lsp, ffig_mech, ffig26_aniso,
               ffig29_kfactor):
        try:
            fn(F)
            print("  ✓ %s" % fn.__name__, flush=True)
        except Exception as e:
            print("  ✗ %s : %s: %s" % (fn.__name__, type(e).__name__, e), flush=True)
    print("正式扫描预览图在 %s" % FIGF)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    if a.recompute or not os.path.exists(CACHE):
        print("计算缓存(约数分钟)…", flush=True)
        C = build_cache()
    C = np.load(CACHE, allow_pickle=True)
    # fig_los_prob / fig_dcorr / fig_lsp_means / fig_mechanism / fig_azimuth / fig_los_dense
    # 是 S0 场景、单方位或轴 C 的旧版本,已由正式扫描替代(formal_previews),不再调用;
    # fig_kappa / fig_los_surface 同样已由 ffig11_kappa / ffig10_surface 替代(2026-12-01)
    for fn in (fig_pass_geometry, fig_doppler, fig_stationary,
               fig_cluster, fig_polarization):
        try:
            fn(C)
            print("  ✓ %s" % fn.__name__, flush=True)
        except Exception as e:
            print("  ✗ %s : %s: %s" % (fn.__name__, type(e).__name__, e),
                  flush=True)
    print("图在 %s" % FIG)
    formal_previews()

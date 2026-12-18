# -*- coding: utf-8 -*-
"""
会议论文用的两城大尺度参数图(2026-12-10):读 results/two_city/figdata.npz(two_city_figdata.py 生成)。

  巴黎   S3M2(S2 + LiDAR 树冠后处理,有叶 Weissberger);树只衰减已有路径,不改 LOS 判定,所以 P_LOS 与 S2 相同。
         lgDS / lgASA / lgZSA 的 d_corr 只在 S2 上算过,巴黎这三项 d_corr 用 S2(图注写明)。
  纽约   MH(无树、关透射)。
  参照   3GPP TR 38.811 稠密城区(黑色虚线);d_corr 为与仰角无关的常数。

  图     fig_plos      P_LOS
         fig_lsp       2 × 5:LOS / NLOS × (lgDS, lgASA, lgZSA, CL, σ_SF)
         fig_dcorr     2 × 4:LOS / NLOS × d_corr(SF, DS, ASA, ZSA),95% CI 阴影
  规则   均值与 σ:该组该仰角样本 < N_MIN 点不画;d_corr:没有估计(nan)不画,0(低于分辨率)不画,
         CI 上限 > 3 × 估计值时画空心标记、不画 CI(不可靠),所有估计点连线;纵轴包含全部估计值与可靠 CI,不截断;该组该状态点数 < N_MIN_DC(1000)不估 d_corr。
  输出   results/paper_figs/*.png、*.pdf
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"E:\SionnaProjects"
o = np.load(os.path.join(ROOT, "results", "two_city", "figdata.npz"))
IMP = {}                                                    # dcorr_improve.py 结果
for _p in __import__("glob").glob(os.path.join(ROOT, "results", "dcorr_improve", "*_*.npy")):
    _c = os.path.basename(_p).split("_")[0]
    for _r in np.load(_p, allow_pickle=True):
        _r = dict(_r)
        IMP[(_c, _r["g"], int(_r["el"]), _r["st"], _r["v"], _r["lab"])] = _r
OUT = os.path.join(ROOT, "results", "paper_figs")
os.makedirs(OUT, exist_ok=True)
el = o["el9"]
N_MIN = 200
N_MIN_DC = 1000                                            # d_corr 至少要这么多点(8 方位合计)

# (键后缀, 图例, 颜色, 标记);巴黎带树
SER = [("paris|R1+R2|S3M2", "Paris R1+R2 (LCZ 2)", "#257de0", "o"),
       ("paris|R3|S3M2", "Paris R3 (~LCZ 5)", "#f47230", "s"),
       ("manhattan|LCZ1|MH", "NYC LCZ 1", "#00b894", "^"),
       ("manhattan|LCZ2a|MH", "NYC LCZ 2a", "#f2a600", "D"),
       ("manhattan|LCZ2b|MH", "NYC LCZ 2b", "#ee7fac", "v")]
REF = dict(color="#222222", ls="--", lw=1.4, label="TR 38.811 dense urban")

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888888", "xtick.color": "#555555", "ytick.color": "#555555",
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, name + "." + ext))
    plt.close(fig)


def legend_row(fig, n_ref=True):
    h = [plt.Line2D([], [], color=c, marker=m, ms=5, lw=1.8, mec="white", mew=0.7) for _, _, c, m in SER]
    lab = [s[1] for s in SER]
    if n_ref:
        h.append(plt.Line2D([], [], **{k: v for k, v in REF.items() if k != "label"})); lab.append(REF["label"])
    fig.legend(h, lab, loc="lower center", ncol=len(lab), bbox_to_anchor=(0.5, -0.02), fontsize=8)


def plot_mean(a, key):
    for tag, _, c, m in SER:
        y = o["%s|%s" % (key, tag)].astype(float).copy()
        lsp, st = key.split("|")[0][3:], key.split("|")[1]
        n = o["n_%s|%s|%s" % (lsp, st, tag)]
        y[n < N_MIN] = np.nan
        a.plot(el, y, color=c, marker=m, ms=4.5, lw=1.8, mec="white", mew=0.7)


def fig_plos():
    fig, a = plt.subplots(figsize=(3.6, 2.8))
    for tag, _, c, m in SER:
        a.plot(el, o["plos|" + tag], color=c, marker=m, ms=4.5, lw=1.8, mec="white", mew=0.7)
    a.plot(el, o["ref_plos_dense"], **{k: v for k, v in REF.items() if k != "label"})
    a.set_xlabel("Elevation angle [°]"); a.set_ylabel("LOS probability [%]")
    a.set_xticks(el); a.set_ylim(0, 102)
    h = [plt.Line2D([], [], color=c, marker=m, ms=4.5, lw=1.8, mec="white", mew=0.7) for _, _, c, m in SER]
    h.append(plt.Line2D([], [], **{k: v for k, v in REF.items() if k != "label"}))
    a.legend(h, [s[1] for s in SER] + [REF["label"]], fontsize=7, loc="upper left")
    save(fig, "fig_plos")


def fig_lsp():
    cols = [("mu_lgDS", "lgDS  [log10(s)]", "ref_lgDS_mu_%s"), ("mu_lgASA", "lgASA  [log10(°)]", "ref_lgASA_mu_%s"),
            ("mu_lgZSA", "lgZSA  [log10(°)]", "ref_lgZSA_mu_%s"), ("mu_CL", "Clutter loss [dB]", None),
            ("sd_CL", "Shadow fading σ [dB]", "ref_sf_%s")]
    fig, ax = plt.subplots(2, 5, figsize=(13, 5.2), sharex=True)
    for i, st in enumerate(("LOS", "NLOS")):
        for j, (k, lab, ref) in enumerate(cols):
            a = ax[i, j]
            plot_mean(a, "%s|%s" % (k, st))
            r = None
            if ref is not None:
                r = o[ref % (st.lower() if k == "sd_CL" else st)]
            elif st == "NLOS":
                r = o["ref_cl_nlos"]
            if r is not None:
                a.plot(el, r, **{kk: v for kk, v in REF.items() if kk != "label"})
            a.set_title("%s, %s" % (lab.split("  ")[0] if "  " in lab else lab, st), fontsize=9)
            a.set_ylabel(lab.replace("  ", " ") if j in (0, 1, 2) else lab)
            a.set_xticks(el[::2])
            if i == 1:
                a.set_xlabel("Elevation angle [°]")
    fig.tight_layout(rect=(0, 0.05, 1, 1)); legend_row(fig)
    save(fig, "fig_lsp")


def dc_series(lab, st, tag):
    v = o["dc_%s|%s|%s" % (lab, st, tag)].astype(float)
    src = tag
    if tag.endswith("S3M2") and lab != "CL" and np.all(np.isnan(v[:, 0])):
        src = tag.replace("S3M2", "S2")                    # 树冠只算了 CL 的 d_corr
        v = o["dc_%s|%s|%s" % (lab, st, src)].astype(float)
    city, g, _ = src.split("|")
    v = np.c_[v[:, :3], np.zeros(len(v))]
    for i, e in enumerate(el):                              # 2026-12-11:CI 改用 16 块 bootstrap,并标块金敏感
        r = IMP.get((city, g, int(e), st, src.split("|")[2], lab))
        if r is not None:
            v[i, 1:3] = r["ci16"]
            fx = [r["fix%.1f" % f] for f in (0.0, 0.2, 0.4)]
            v[i, 3] = float((max(fx) - min(fx)) > 0.5 * r["eff"]) if r["eff"] > 0 else 0.0
        else:
            v[i, 1:3] = np.nan
    v[v[:, 0] <= 0, :3] = np.nan
    n = o["n_%s|%s|%s" % (lab, st, tag)]
    v[n < N_MIN_DC, :3] = np.nan
    return v, src


def unreliable(v):
    """空心点:CI 上限 > 3 倍估计值,或固定块金 0/0.2/0.4 时有效距离变化超过估计值一半"""
    y, hi = v[:, 0], v[:, 2]
    ok = np.isfinite(y)
    return ok & ((~np.isfinite(hi)) | (hi > 3 * y) | (v[:, 3] > 0))


def fig_dcorr():
    cols = [("CL", "SF", "ref_dc_sf"), ("lgDS", "DS", "ref_dc_ds"), ("lgASA", "ASA", "ref_dc_asa"),
            ("lgZSA", "ZSA", "ref_dc_zsa")]
    fig, ax = plt.subplots(2, 4, figsize=(11.5, 5.2), sharex=True)
    for i, st in enumerate(("LOS", "NLOS")):
        for j, (lab, nm, ref) in enumerate(cols):
            a = ax[i, j]; ymax = 0; bads = []
            for tag, _, c, m in SER:
                v, _ = dc_series(lab, st, tag)
                y, lo, hi = v[:, 0], v[:, 1], v[:, 2]
                ok = np.isfinite(y)
                bad = unreliable(v)
                good = ok & ~bad
                a.fill_between(el, np.where(good, lo, np.nan), np.where(good, hi, np.nan), color=c, alpha=0.10, lw=0)
                a.plot(el, np.where(ok, y, np.nan), color=c, lw=1.6)
                a.plot(el[good], y[good], ls="none", marker=m, ms=4.5, color=c, mec="white", mew=0.7)
                bads.append((y, bad, c, m))
                if ok.any():
                    ymax = max(ymax, np.nanmax(y[ok]))
                if good.any():
                    ymax = max(ymax, np.nanmax(hi[good]))
            r = o[ref][0 if st == "LOS" else 1]
            a.axhline(r, **{k: v for k, v in REF.items() if k != "label"})
            top = max(ymax, r) * 1.05
            for y, bad, c, m in bads:                       # 不可靠:空心标记,不连线,超出范围不画
                b = bad
                a.plot(el[b], y[b], ls="none", marker=m, ms=4.5, mfc="white", mec=c, mew=1.0)
            a.set_ylim(0, top)
            a.set_title("d_corr of %s, %s" % (nm, st), fontsize=9)
            a.set_ylabel("Correlation distance [m]")
            a.set_xticks(el[::2])
            if i == 1:
                a.set_xlabel("Elevation angle [°]")
    fig.tight_layout(rect=(0, 0.05, 1, 1)); legend_row(fig)
    save(fig, "fig_dcorr")


def table():
    """把画上去的数写成文本,便于写论文时引用"""
    L = []
    for tag, nm, _, _ in SER:
        L.append("== %s (%s)" % (nm, tag))
        L.append("  P_LOS [%%]   " + " ".join("%6.1f" % v for v in o["plos|" + tag]))
        for st in ("LOS", "NLOS"):
            n = o["n_CL|%s|%s" % (st, tag)]
            for k, f in (("mu_lgDS", "%6.2f"), ("mu_lgASA", "%6.2f"), ("mu_lgZSA", "%6.2f"), ("mu_CL", "%6.1f"), ("sd_CL", "%6.1f")):
                y = o["%s|%s|%s" % (k, st, tag)]
                L.append("  %-4s %-9s " % (st, k) + " ".join("   n/a" if nn < N_MIN else f % v for v, nn in zip(y, n)))
            for lab in ("CL", "lgDS", "lgASA", "lgZSA"):
                v, src = dc_series(lab, st, tag)
                L.append("  %-4s dc_%-6s " % (st, lab) + " ".join("   n/a" if not np.isfinite(x) else "%6.0f" % x for x in v[:, 0])
                         + ("   (S2)" if src != tag else ""))
                bd = unreliable(v)
                L.append("  %-4s ci_%-6s " % (st, lab) + " ".join(
                    "   n/a" if not np.isfinite(x) else ("%3.0f-%-3.0f" % (v[i, 1], v[i, 2])) + ("*" if bd[i] else "")
                    for i, x in enumerate(v[:, 0])))
    L.append("== TR 38.811 dense urban")
    L.append("  P_LOS [%%]   " + " ".join("%6.1f" % v for v in o["ref_plos_dense"]))
    for st in ("LOS", "NLOS"):
        for k in ("lgDS", "lgASA", "lgZSA"):
            L.append("  %-4s mu_%-6s " % (st, k) + " ".join("%6.2f" % v for v in o["ref_%s_mu_%s" % (k, st)]))
        L.append("  %-4s SF sigma  " % st + " ".join("%6.1f" % v for v in o["ref_sf_%s" % st.lower()]))
    L.append("  NLOS CL       " + " ".join("%6.1f" % v for v in o["ref_cl_nlos"]))
    L.append("  d_corr LOS/NLOS: SF %s, DS %s, ASA %s, ZSA %s m" % tuple(
        "/".join("%.0f" % x for x in o[k]) for k in ("ref_dc_sf", "ref_dc_ds", "ref_dc_asa", "ref_dc_zsa")))
    L.append("d_corr CI = 16 块 block bootstrap 95%;* = 不可靠(CI 上限 > 3 倍估计值,或块金敏感),图中画空心点")
    txt = "仰角 " + " ".join("%6d" % e for e in el) + "\n" + "\n".join(L)
    open(os.path.join(OUT, "values.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    fig_plos(); fig_lsp(); fig_dcorr(); table()

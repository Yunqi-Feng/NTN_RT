# -*- coding: utf-8 -*-
"""
两城大尺度参数图的 MATLAB 版(2026-12-10):与 make_paper_lsp_figs.py 画同一组数(直接 import 它的数据与筛选规则)。

约定同 gen_matlab.py:一脚本一图、单 axes、不用 subplot;MATLAB 默认字体与 tex 解释器;数据以字面量写入,脚本自包含。
文件名用 tc 前缀(tc01..tc19),因为 gen_matlab.py 每次运行会删除 fig*.m。
颜色写在 tc_colors.m(不改 ntn_colors.m,它由 gen_matlab.py 生成)。

  巴黎  S3M2(带 LiDAR 树冠);DS / ASA / ZSA 的 d_corr 来自 S2(树冠只算了 CL 的 d_corr)
  纽约  MH(无树、关透射)
  参照  TR 38.811 稠密城区

用法:python gen_matlab_two_city.py [输出目录]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import make_paper_lsp_figs as P                            # noqa: E402  (只 import 数据与规则,不出图)

o, el, SER = P.o, P.el, P.SER
OUT = (sys.argv[1] if len(sys.argv) > 1 else r"E:\OneDrive - UGent\my papers\NTN_EuCAP_2027\scripts")
LS = {"paris": "-", "manhattan": "-."}
MK = ["o", "s", "^", "d", "v"]
CN = ["parisLCZ2", "parisR3", "nycLCZ1", "nycLCZ2a", "nycLCZ2b"]
LEG = ["Paris R1+R2 (LCZ 2)", "Paris R3 (~LCZ 5)", "NYC LCZ 1", "NYC LCZ 2a", "NYC LCZ 2b", "TR 38.811 dense urban"]


def mv(a, fmt="%.4g"):
    a = np.atleast_1d(np.asarray(a, float))
    return "[" + " ".join("NaN" if not np.isfinite(v) else fmt % v for v in a) + "]"


HEAD = """%% {title}
%
%  {desc}
%
%  Data provenance
%    RT simulation : Paris run_formal_sweep.py (scene S2 + LiDAR tree crowns S3M2, leaf-on Weissberger);
%                    New York manhattan_formal_sweep.py (scene Manhattan_map11, no trees, refraction off);
%                    seed 42, 8 azimuths (90 deg: one azimuth), 1000 positions per region
%    Analysis      : analyze_formal_sweep.py -> two_city_figdata.py -> gen_matlab_two_city.py
%
%  Self-contained: the arrays below are literals, no data files are needed.
%  MATLAB default font and default text interpreter are used.
%
%  NTN EuCAP 2027 -- Paris and New York, 2 GHz, Sionna RT 2.1.0

clear; close all;
tc_colors;
figure; hold on;
el = {el};
"""

TAIL = """
xlabel('Elevation [deg]');
ylabel('{ylab}');
xlim([5 95]); xticks(10:10:90);
{ylim}legend(h, {leg}, 'Location', '{loc}');
grid on; box on;
set(gcf, 'Color', 'w');
exportgraphics(gcf, '{name}.pdf', 'ContentType', 'vector');
exportgraphics(gcf, '{name}.png', 'Resolution', 300);
"""

BAND_FN = """
function band(x, lo, hi, c)
% fill the 95% CI between lo and hi, one patch per run of finite values
ok = isfinite(lo) & isfinite(hi);
d = diff([0 ok 0]); s = find(d == 1); e = find(d == -1) - 1;
for k = 1:numel(s)
    i = s(k):e(k);
    if numel(i) > 1
        fill([x(i) fliplr(x(i))], [lo(i) fliplr(hi(i))], c, 'FaceAlpha', 0.12, 'EdgeColor', 'none', ...
             'HandleVisibility', 'off');
    end
end
end
"""


def write(name, title, desc, body, ylab, ylim="", loc="best", fn=""):
    leg = "{" + ", ".join("'%s'" % s for s in LEG) + "}"
    txt = (HEAD.format(title=title, desc=desc, el=mv(el, "%g")) + body
           + TAIL.format(ylab=ylab, ylim=ylim, leg=leg, loc=loc, name=name) + fn)
    with open(os.path.join(OUT, name + ".m"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("  " + name + ".m")


def colors():
    s = "%% tc_colors.m -- palette for the two-city figures (tc*.m)\n%  One colour per region group; Paris solid lines, New York dash-dot lines.\n\nC = struct();\n"
    for (tag, lab, c, _), cn in zip(SER, CN):
        rgb = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        s += "C.%-9s = [%.3f %.3f %.3f];   %% %s\n" % (cn, rgb[0], rgb[1], rgb[2], lab)
    s += "C.std       = [0 0 0];               % TR 38.811 dense urban\n"
    with open(os.path.join(OUT, "tc_colors.m"), "w", encoding="utf-8") as f:
        f.write(s)
    print("  tc_colors.m")


def line(k, var, filled=True):
    tag = SER[k][0]
    city = tag.split("|")[0]
    mfc = "C.%s" % CN[k] if filled else "'w'"
    return ("h(%d) = plot(el, %s, '%s%s', 'Color', C.%s, 'MarkerFaceColor', %s, 'LineWidth', 1.6, 'MarkerSize', 6);\n"
            % (k + 1, var, LS[city], MK[k], CN[k], mfc))


def ref_line(y):
    return "h(6) = plot(el, %s, '--', 'Color', C.std, 'LineWidth', 1.3);\n" % mv(y)


def fig_plos():
    b = ""
    for k, (tag, *_rest) in enumerate(SER):
        b += "y%d = %s;\n" % (k + 1, mv(o["plos|" + tag]))
    for k in range(5):
        b += line(k, "y%d" % (k + 1))
    b += ref_line(o["ref_plos_dense"])
    write("tc01_plos", "LOS probability vs elevation, Paris and New York",
          "Mean over 8 azimuths per region group. Trees do not change the LOS flag, so Paris equals the no-tree scene.",
          b, "LOS probability [%]", "ylim([0 102]);\n", "southeast")


def fig_mean(idx, key, st, ylab, ref, title):
    b = ""; vals = []
    for k, (tag, *_rest) in enumerate(SER):
        y = o["%s|%s|%s" % (key, st, tag)].astype(float).copy()
        lsp = key[3:]
        y[o["n_%s|%s|%s" % (lsp, st, tag)] < P.N_MIN] = np.nan
        b += "y%d = %s;\n" % (k + 1, mv(y)); vals.append(y)
    for k in range(5):
        b += line(k, "y%d" % (k + 1))
    if ref is not None:
        b += ref_line(ref)
    else:
        b += "h(6) = plot(NaN, NaN, '--', 'Color', C.std, 'LineWidth', 1.3);   % 38.811 has no LOS clutter loss\n"
    name = "tc%02d_%s_%s" % (idx, title, st.lower())
    allv = np.concatenate([np.ravel(v) for v in vals] + ([np.ravel(ref)] if ref is not None else []))
    allv = allv[np.isfinite(allv)]; pad = 0.05 * (allv.max() - allv.min())
    yl = "ylim([%.4g %.4g]);\n" % (allv.min() - pad, allv.max() + pad)
    write(name, "%s, %s, vs elevation, Paris and New York" % (ylab, st),
          "Mean over positions of 8 azimuths per region group; points with fewer than %d samples are omitted." % P.N_MIN,
          b, ylab, yl)


def fig_dc(idx, lab, nm, st, refkey):
    b = ""; top = 0; ys = []
    for k, (tag, *_rest) in enumerate(SER):
        v, src = P.dc_series(lab, st, tag)
        y, lo, hi = v[:, 0], v[:, 1], v[:, 2]
        ok = np.isfinite(y); bad = P.unreliable(v); good = ok & ~bad
        if ok.any():                                     # 轴上限包含全部估计值与可靠点的 CI 上限,不截断
            top = max(top, np.nanmax(y[ok]))
        if good.any():
            top = max(top, np.nanmax(hi[good]))
        ys.append((y, lo, hi, ok, good, bad, src != tag))
    r = o[refkey][0 if st == "LOS" else 1]
    top = max(top, r) * 1.05
    note = []
    for k, (y, lo, hi, ok, good, bad, fb) in enumerate(ys):
        b += "g%d = %s;   %% all estimates (joined)\n" % (k + 1, mv(np.where(ok, y, np.nan)))
        b += "u%d = %s;   %% unreliable (16-block CI upper > 3x estimate, or nugget-sensitive): open marker, no CI band\n" % (k + 1, mv(np.where(bad, y, np.nan)))
        b += "lo%d = %s; hi%d = %s;\n" % (k + 1, mv(np.where(good, lo, np.nan)), k + 1, mv(np.where(good, hi, np.nan)))
        if fb:
            note.append(LEG[k])
    for k in range(5):
        b += "band(el, lo%d, hi%d, C.%s);\n" % (k + 1, k + 1, CN[k])
    for k in range(5):
        b += line(k, "g%d" % (k + 1))
        b += ("plot(el, u%d, '%s', 'Color', C.%s, 'MarkerFaceColor', 'w', 'LineStyle', 'none', 'MarkerSize', 6, "
              "'HandleVisibility', 'off');\n" % (k + 1, MK[k], CN[k]))
    b += "h(6) = plot([5 95], [%g %g], '--', 'Color', C.std, 'LineWidth', 1.3);\n" % (r, r)
    desc = ("Effective 1/e correlation distance pooled over 8 azimuths, shaded 95%% block-bootstrap CI (16 blocks per region). "
            "Not estimated below %d positions. 16 blocks per pooled group. Open markers (unreliable, no band): CI upper bound > 3x the estimate, "
            "or the estimate changes by more than half when the nugget is fixed at 0, 0.2 or 0.4." % P.N_MIN_DC)
    if note:
        desc += "\n%  " + ", ".join(note) + ": computed on the scene without trees (S2)."
    name = "tc%02d_dcorr_%s_%s" % (idx, nm.lower(), st.lower())
    write(name, "Correlation distance of %s, %s, vs elevation, Paris and New York" % (nm, st), desc, b,
          "Correlation distance [m]", "ylim([0 %.3g]);\n" % top, fn=BAND_FN)


def main():
    colors()
    fig_plos()
    i = 2
    for st in ("LOS", "NLOS"):
        for key, ylab, ref, t in (("mu_lgDS", "lgDS [log_{10}(s)]", "ref_lgDS_mu_%s", "lgds"),
                                  ("mu_lgASA", "lgASA [log_{10}(deg)]", "ref_lgASA_mu_%s", "lgasa"),
                                  ("mu_lgZSA", "lgZSA [log_{10}(deg)]", "ref_lgZSA_mu_%s", "lgzsa"),
                                  ("mu_CL", "Clutter loss [dB]", None, "cl"),
                                  ("sd_CL", "Shadow fading \\sigma [dB]", "ref_sf_%s", "sf")):
            if ref is None:
                rv = o["ref_cl_nlos"] if st == "NLOS" else np.zeros(len(el))   # 38.811: no clutter loss in LOS (as fig17)
            else:
                rv = o[ref % (st.lower() if key == "sd_CL" else st)]
            fig_mean(i, key, st, ylab, rv, t); i += 1
    for st in ("LOS", "NLOS"):
        for lab, nm, rk in (("CL", "SF", "ref_dc_sf"), ("lgDS", "DS", "ref_dc_ds"),
                            ("lgASA", "ASA", "ref_dc_asa"), ("lgZSA", "ZSA", "ref_dc_zsa")):
            fig_dc(i, lab, nm, st, rk); i += 1


if __name__ == "__main__":
    main()

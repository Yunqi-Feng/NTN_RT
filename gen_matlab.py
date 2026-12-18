# -*- coding: utf-8 -*-
"""把结果导出成**自包含**的 MATLAB 画图脚本(一脚本一图,单 axes)

约定(按要求):
  * 用 MATLAB 原生字体与默认文本解释器,不设 FontName,也不改
    Interpreter。因此标签一律写成默认 'tex' 能识别的形式
    (\\theta、_{corr}、^\\circ),不用 $...$ 也不用 \\mathrm。
  * 不使用 subplot / tiledlayout,每个脚本输出一张独立的图。
  * 多条曲线靠**颜色 + 线型 + 标记**区分。
  * 数据以字面量写入,脚本可单独拷走运行,不依赖数据文件。

每个 .m 的头部记录画的是什么、RT 数据由哪个 Python 脚本产生、
数值由哪个分析脚本计算,与 provenance.md 一致。

用法:python gen_matlab.py [输出目录]
"""
import os
import sys
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from analyze_elev_sweep import LSPS                           # noqa
import ref_38811 as R                                         # noqa

SW = r"E:\SionnaProjects\results\elev_sweep"
AC = r"E:\SionnaProjects\results\axis_c"
B2 = r"E:\SionnaProjects\results\axis_b2"
B1 = r"E:\SionnaProjects\results\axis_b"
HZ = r"E:\SionnaProjects\results\horizon"
PD = r"E:\SionnaProjects\results\path_dump"
HZ2 = r"E:\SionnaProjects\results\horizon_s2"
CACHE = r"E:\SionnaProjects\results\figures\_cache.npz"
# 正式扫描(S2 + 树冠后处理,8 方位,10–90°)的出图数据,由 formal_figdata.py 生成。
# fig09、fig12–21、fig26、fig27 读它;其余图仍读 CACHE(S0 场景的轴 B / 轴 C 结果)。
FIGDATA = r"E:\SionnaProjects\results\formal\figdata.npz"
F = None
RT_F = "run_formal_sweep.py (scene S2, tree post-process; 8 azimuths, 3000 pedestrian positions)"
ANA_F = "analyze_formal_sweep.py -> formal_figdata.py"
OUT = (sys.argv[1] if len(sys.argv) > 1 else
       r"E:\OneDrive - UGent\my papers\NTN_EuCAP_2027\scripts")
AZS = [21.0, 66.0, 111.0, 156.0, 201.0, 246.0, 291.0, 336.0, -154.0]
ELC = [10.0, 30.0, 50.0, 70.0]
BANDS = [(10, 25), (25, 40), (40, 55), (55, 70), (70, 81)]
BC = [17.5, 32.5, 47.5, 62.5, 75.5]
STREET = (66.0, 156.0)
PCT = chr(37)


def is_along(az):
    d = min(min(abs((az - s) % 180.0), 180.0 - abs((az - s) % 180.0))
            for s in STREET)
    return d < 25


def mv(a, fmt="%.6g"):
    a = np.atleast_1d(np.asarray(a, float))
    return "[" + " ".join("NaN" if not np.isfinite(v) else fmt % v
                          for v in a) + "]"


def mm(A, fmt="%.6g"):
    A = np.atleast_2d(np.asarray(A, float))
    return "[" + "; ".join(
        " ".join("NaN" if not np.isfinite(v) else fmt % v for v in row)
        for row in A) + "]"


def band(fs, key, lo, hi, agg=np.nanmedian):
    v = []
    for fn in fs:
        d = np.load(fn, allow_pickle=True)
        el = np.asarray(d["elev"], float)
        k = (el >= lo) & (el < hi)
        if k.any():
            v.append(np.asarray(d[key], float)[k])
    return agg(np.concatenate(v)) if v else np.nan


HEAD = """%% @@TITLE@@
%
%  @@DESC@@
%
%  Data provenance
%    RT simulation : @@RT@@
%    Analysis      : @@ANA@@
%
%  Self-contained: the arrays below are literals, no data files are needed.
%  MATLAB default font and default text interpreter are used.
%
%  NTN EuCAP 2027 -- Paris dense urban, 2 GHz, Sionna RT 2.1.0

clear; close all;
ntn_colors;
figure;
"""

TAIL = """
grid on; box on;
set(gcf, 'Color', 'w');
exportgraphics(gcf, '@@NAME@@.pdf', 'ContentType', 'vector');
exportgraphics(gcf, '@@NAME@@.png', 'Resolution', 300);
"""


def sub(t, **kw):
    for k, v in kw.items():
        t = t.replace("@@" + k + "@@", v)
    return t


def write(name, title, desc, rt, ana, body):
    txt = (sub(HEAD, TITLE=title, DESC=desc, RT=rt, ANA=ana) + body
           + sub(TAIL, NAME=name))
    with open(os.path.join(OUT, name + ".m"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("  " + name + ".m")


def colors():
    s = """%% ntn_colors.m -- shared palette only
%  No font, interpreter or size settings: MATLAB defaults are used
%  throughout. Call at the top of every figure script so that a given
%  large-scale parameter keeps the same colour across figures.

C = struct();
C.CL    = [0.75 0.22 0.17];   % clutter loss / shadow fading
C.lgDS  = [0.16 0.50 0.73];   % delay spread
C.lgASA = [0.15 0.68 0.38];   % azimuth spread of arrival
C.lgZSA = [0.56 0.27 0.68];   % zenith spread of arrival
C.XPR   = [0.83 0.33 0.00];   % cross-polarisation ratio
C.along = [0.75 0.22 0.17];   % along-street azimuths
C.diag  = [0.16 0.50 0.73];   % diagonal azimuths
C.std   = [0.00 0.00 0.00];   % TR 38.811 reference
C.grey  = [0.50 0.50 0.50];
"""
    with open(os.path.join(OUT, "ntn_colors.m"), "w", encoding="utf-8") as f:
        f.write(s)
    print("  ntn_colors.m")


STY = ["'o-'", "'s--'", "'^-.'", "'d:'", "'v-'", "'p--'"]
CLR = ["C.CL", "C.lgDS", "C.lgASA", "C.lgZSA", "C.XPR", "C.grey"]


def series(n, var="M", x="el"):
    return "\n".join(
        "plot(" + x + ", " + var + "(" + str(i + 1) + ",:), " + STY[i % 6]
        + ", 'Color', " + CLR[i % 6] + ", 'MarkerFaceColor','w', "
        "'LineWidth',1.5, 'MarkerSize',6); hold on;" for i in range(n))


# ====================================================================
def g_pass(C):
    fs = sorted(glob.glob(os.path.join(B2, "b2_ue*_coarse.npz")))
    d = np.load(fs[0], allow_pickle=True)
    el = np.asarray(d["elev"], float)
    dth = np.abs(np.asarray(d["dtheta_dt"], float))
    sl = np.asarray(d["slant_m"], float) / 1e3
    t = np.concatenate([[0], np.cumsum(np.diff(el) / dth[1:])])
    write("fig01_pass_elevation", "Figure 1 -- Elevation along the pass",
          "Elevation against time for the near-zenith LEO pass.",
          "run_axis_b_v2.py", "leo_orbit.py",
          "\nt  = " + mv(t) + ";\nel = " + mv(el) + ";\n\n"
          "plot(t, el, '-', 'Color', C.std, 'LineWidth', 1.6);\n"
          "xlabel('Time from 10\\circ elevation [s]');\n"
          "ylabel('Elevation [deg]');\n")
    write("fig02_pass_rate", "Figure 2 -- Satellite angular rate",
          "Angular rate against elevation; it grows by a factor of 4.8 "
          "across the pass, which is what shortens the stationary time.",
          "run_axis_b_v2.py", "leo_orbit.py",
          "\nel  = " + mv(el) + ";\ndth = " + mv(dth) + ";\n\n"
          "plot(el, dth, '-', 'Color', C.std, 'LineWidth', 1.6);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('Angular rate d\\theta/dt [deg/s]');\n")
    write("fig03_pass_slant", "Figure 3 -- Slant range",
          "Slant range against elevation.",
          "run_axis_b_v2.py", "leo_orbit.py",
          "\nel    = " + mv(el) + ";\nslant = " + mv(sl) + ";\n\n"
          "plot(el, slant, '-', 'Color', C.std, 'LineWidth', 1.6);\n"
          "xlabel('Elevation [deg]');\nylabel('Slant range [km]');\n")


def g_doppler(C):
    fs = sorted(glob.glob(os.path.join(B2, "b2_ue*_coarse.npz")))
    sh = [band(fs, "fd_los_hz", *x) / 1e3 for x in BANDS]
    rt = [band(fs, "dfd_dt_hz_s", *x) for x in BANDS]
    sp = [band(fs, "fd_spread_hz", *x) for x in BANDS]
    su = [band(fs, "fd_spread_uncorr_hz", *x) for x in BANDS]
    w9 = [band(fs, "fd_w99_hz", *x) for x in BANDS]
    write("fig04_doppler_shift", "Figure 4 -- Doppler shift",
          "LOS Doppler shift against elevation.",
          "run_axis_b_v2.py", "analyze_axis_b_v2.py",
          "\nel    = " + mv(BC) + ";\nshift = " + mv(sh) + ";\n\n"
          "plot(el, shift, 'o-', 'Color', C.std, 'MarkerFaceColor','w', "
          "'LineWidth',1.6, 'MarkerSize',7);\n"
          "xlabel('Elevation [deg]');\nylabel('Doppler shift [kHz]');\n")
    write("fig05_doppler_rate", "Figure 5 -- Doppler rate",
          "Rate of change of the Doppler shift against elevation.",
          "run_axis_b_v2.py", "analyze_axis_b_v2.py",
          "\nel   = " + mv(BC) + ";\nrate = " + mv(rt) + ";\n\n"
          "plot(el, rate, 's-', 'Color', C.CL, 'MarkerFaceColor','w', "
          "'LineWidth',1.6, 'MarkerSize',7);\n"
          "xlabel('Elevation [deg]');\nylabel('Doppler rate [Hz/s]');\n")
    write("fig06_doppler_spread", "Figure 6 -- Doppler spread",
          "RMS Doppler spread and 99 percent spectral width. The dash-dot "
          "curve is the control computed without the proxy-range angular "
          "rescaling; the ratio of about 36 verifies the correction.",
          "run_axis_b_v2.py", "analyze_axis_b_v2.py",
          "\nel     = " + mv(BC) + ";\nspread = " + mv(sp)
          + ";\nw99    = " + mv(w9) + ";\nuncorr = " + mv(su) + ";\n\n"
          "semilogy(el, spread, 'o-',  'Color', C.lgDS,  "
          "'MarkerFaceColor','w', 'LineWidth',1.6,'MarkerSize',7); hold on;\n"
          "semilogy(el, w99,    's--', 'Color', C.lgASA, "
          "'MarkerFaceColor','w', 'LineWidth',1.6,'MarkerSize',7);\n"
          "semilogy(el, uncorr, '^-.', 'Color', C.grey,  "
          "'MarkerFaceColor','w', 'LineWidth',1.4,'MarkerSize',7);\n"
          "xlabel('Elevation [deg]');\nylabel('Doppler spread [Hz]');\n"
          "legend('RMS spread, corrected', '99" + PCT + " spectral width', "
          "'RMS without proxy-range rescaling', 'Location','east');\n")


def g_stationary(C):
    from analyze_stationary_time import acf_1e
    fs = sorted(glob.glob(os.path.join(B2, "b2_ue*_coarse.npz")))
    keys = [("cl_db", False), ("ds_ns", True), ("asa_deg", True),
            ("zsa_deg", True), ("fd_spread_hz", True)]
    rate = [band(fs, "dtheta_dt", *x,
                 agg=lambda a: np.nanmedian(np.abs(a))) for x in BANDS]
    D, T = [], []
    for key, lg in keys:
        dd, tt = [], []
        for (lo, hi), r in zip(BANDS, rate):
            v = []
            for fn in fs:
                d = np.load(fn, allow_pickle=True)
                el = np.asarray(d["elev"], float)
                k = (el >= lo) & (el < hi)
                if k.sum() < 25:
                    continue
                x = np.asarray(d[key], float)[k]
                if lg:
                    x = np.log10(np.maximum(x, 1e-6))
                c = acf_1e(el[k], x)
                if np.isfinite(c):
                    v.append(c)
            dd.append(np.median(v) if v else np.nan)
            tt.append(dd[-1] / r if v else np.nan)
        D.append(dd)
        T.append(tt)
    leg = ("legend('SF','lgDS','lgASA','lgZSA','Doppler spread', "
           "'Location','@@LOC@@');\n")
    write("fig07_angular_decorrelation",
          "Figure 7 -- Angular decorrelation distance",
          "The 1/e crossing of the autocorrelation of each large-scale "
          "parameter in the elevation variable. It is nearly invariant "
          "across the pass.", "run_axis_b_v2.py", "analyze_axis_b_v2.py",
          "\nel = " + mv(BC) + ";\n"
          "% rows: SF, lgDS, lgASA, lgZSA, Doppler spread\n"
          "M  = " + mm(D) + ";\n\n" + series(5) + "\nylim([0 2]);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('\\Delta\\theta_{corr} [deg]');\n"
          + leg.replace("@@LOC@@", "southeast"))
    write("fig08_stationary_time", "Figure 8 -- Stationary time",
          "Stationary time, the angular decorrelation distance divided by "
          "the satellite angular rate. The reduction across the pass is "
          "produced by the angular rate, not by a change in the channel.",
          "run_axis_b_v2.py", "analyze_axis_b_v2.py",
          "\nel = " + mv(BC) + ";\n"
          "% rows: SF, lgDS, lgASA, lgZSA, Doppler spread\n"
          "M  = " + mm(T) + ";\n\n" + series(5) + "\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('Stationary time T_{stat} [s]');\n"
          + leg.replace("@@LOC@@", "northeast"))


def g_los(C):
    # 2026-12-01 起读 S2 场景、正式扫描点集(R1+R2)的几何地平线曲面(horizon_s2.py)
    f = np.load(os.path.join(HZ2, "los_surface.npz"))
    el = np.asarray(f["elev"], float)
    az = np.asarray(f["azim"], float)
    P = np.asarray(f["P"], float)
    k = max(1, int(round(5.0 / (az[1] - az[0]))))
    write("fig10_los_surface", "Figure 10 -- LOS probability surface",
          "LOS probability as a joint function of elevation and satellite "
          "azimuth, pedestrian positions in regions R1+R2, geometric horizon "
          "method on the final scene (building heights and LiDAR roofs), "
          "0.5 degree azimuth bins. Dotted lines mark the two dominant street "
          "directions and their opposites.",
          "horizon profile from the S2 scene meshes, validated point by point "
          "against run_formal_sweep.py", "horizon_s2.py",
          "\nel = " + mv(el) + ";\naz = " + mv(az[::k])
          + ";\n% rows: elevation, columns: azimuth\nP  = "
          + mm(P[:, ::k], "%.4g") + ";\n\n"
          "[AZ, EL] = meshgrid(az, el);\n"
          "contourf(AZ, EL, P, 0:5:100, 'LineColor','none'); hold on;\n"
          "[c, h] = contour(AZ, EL, P, [10 30 50 70 90], 'w', "
          "'LineWidth',0.9);\n"
          "clabel(c, h, 'Color','w', 'LabelSpacing',400);\n"
          "for s = [66 156 246 336]\n"
          "    plot([s s], [min(el) max(el)], ':', 'Color','w', "
          "'LineWidth',1.2);\n"
          "end\n"
          "colormap(parula); cb = colorbar;\n"
          "cb.Label.String = 'LOS probability [" + PCT + "]';\n"
          "clim([0 100]); xlim([0 360]); xticks(0:60:360);\n"
          "xlabel('Satellite azimuth [deg, scene frame]');\n"
          "ylabel('Elevation [deg]');\n")


def g_kappa(C):
    # 2026-12-01 起读正式扫描(S2,R1+R2 行人点,8 方位)的 LOS 指示场,见 formal_figdata.py
    M = np.asarray(F["kappa"], float)
    AZK = np.asarray(F["kappa_az"], float)
    al = np.asarray(F["kappa_along"], float)
    th = np.linspace(8, 80, 100)
    write("fig11_kappa", "Figure 11 -- LOS-state persistence distance",
          "Measured correlation distance of the binary LOS indicator field, "
          "pedestrian positions in regions R1+R2 (carriageways excluded), 8 "
          "satellite azimuths, against the tangent law. The tangent law "
          "predicts growth by a factor of 15.6 from 10 to 70 degrees; the "
          "measured azimuth mean grows by a factor of about 1.4. The value "
          "depends on the position population: with carriageway positions "
          "included (earlier point set) it was 24 to 42 m.", RT_F, ANA_F,
          "\nel    = " + mv(F["el8"]) + ";\naz    = " + mv(AZK)
          + ";\nalong = logical(" + mv(al) + ");\nK     = " + mm(M)
          + ";\nthFit = " + mv(th) + ";\nkappa = 28 * tand(thFit);\n\n"
          "hA = []; hD = [];\n"
          "for k = 1:numel(az)\n"
          "    if along(k)\n"
          "        hA = plot(el, K(k,:), '-', 'Color', C.along, "
          "'LineWidth',0.9);\n"
          "    else\n"
          "        hD = plot(el, K(k,:), '--', 'Color', C.diag, "
          "'LineWidth',0.9);\n"
          "    end\n    hold on;\nend\n"
          "hM = plot(el, mean(K,1,'omitnan'), 'o-', 'Color', C.std, "
          "'LineWidth',2.0, 'MarkerFaceColor',C.std, 'MarkerSize',7);\n"
          "hK = plot(thFit, kappa, '-.', 'Color', C.std, 'LineWidth',1.8);\n"
          "xlim([5 82]); ylim([0 110]);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('LOS-state correlation distance [m]');\n"
          "legend([hM hK hA hD], 'RT, 8-azimuth mean', "
          "'\\kappa(\\theta) = \\kappa_0 tan\\theta,  \\kappa_0 = 28 m', "
          "'along-street azimuths', 'diagonal azimuths', "
          "'Location','northwest');\n")


def g_dcorr(C):
    labs = ["CL", "lgDS", "lgASA", "lgZSA"]
    A = np.array([C["d8_%s|NLOS" % l] for l in labs])
    B = np.array([[np.nanmean([C["c_dc_%s_%+04.0f_%02.0f" % (l, az, el)]
                               for az in AZS]) for el in ELC] for l in labs])
    labs2 = ["SF", "lgDS", "lgASA", "lgZSA"]
    ref = [R.DCORR["NLOS"][k] for k in ("SF", "DS", "ASA", "ZSA")]
    # ★ 纵轴改线性,且 38.811 的横线进图例。NLOS 下 SF/ASA/ZSA 都是
    #   50 m,三条线完全重合,所以图例标签必须**带数值**,否则读者看到
    #   三个条目却只有一条可见的线。
    cur = "\n".join(
        "h%d = plot(el, M(%d,:), %s, 'Color', %s, 'MarkerFaceColor','w', "
        "'LineWidth',1.6, 'MarkerSize',7); hold on;"
        % (i + 1, i + 1, STY[i], CLR[i]) for i in range(4))
    rline = "\n".join(
        "r%d = plot([min(el) max(el)], [ref(%d) ref(%d)], ':', "
        "'Color', %s, 'LineWidth',1.4);"
        % (i + 1, i + 1, i + 1, CLR[i]) for i in range(4))
    leg = ("legend([h1 h2 h3 h4 r1 r2 r3 r4], "
           + ", ".join("'" + x + "'" for x in labs2) + ", "
           + ", ".join("'%s, 38.811 = %g m'" % (labs2[i], ref[i])
                       for i in range(4))
           + ", 'NumColumns', 2, 'Location','northoutside');\n")
    for nm, els, M, ttl, desc in (
            ("fig12_dcorr_single_azimuth", C["els8"], A,
             "Figure 12 -- Correlation distance, single azimuth",
             "Eight elevations at one diagonal azimuth, NLOS state. Dotted "
             "lines are the TR 38.811 constants."),
            ("fig13_dcorr_azimuth_mean", np.array(ELC), B,
             "Figure 13 -- Correlation distance, azimuth mean",
             "Mean over nine azimuths. The 70 degree point uses the LOS "
             "state because the NLOS sample there fails the reliability "
             "gate.")):
        top = 5.0 * np.ceil(1.30 * max(np.nanmax(M), max(ref)) / 5.0)
        write(nm, ttl, desc, "run_elev_sweep.py / run_axis_c.py",
              "analyze_elev_sweep.py",
              "\nel  = " + mv(els) + ";\n"
              "% rows: SF, lgDS, lgASA, lgZSA\nM   = " + mm(M)
              + ";\nref = " + mv(ref) + ";   % TR 38.811 NLOS, "
              "Table 6.7.2-2a\n\n" + cur + "\n" + rline + "\n"
              "ylim([0 " + ("%g" % top) + "]);\n"
              "xlabel('Elevation [deg]');\nylabel('d_{corr} [m]');\n"
              + leg)


def g_lsp(C):
    els8 = C["els8"]
    items = [("lgDS", "lgDS_mu", "\\mu_{lgDS}", "fig14_lsp_lgds",
              "Figure 14 -- Delay spread"),
             ("lgASA", "lgASA_mu", "\\mu_{lgASA}", "fig15_lsp_lgasa",
              "Figure 15 -- Azimuth spread of arrival"),
             ("lgZSA", "lgZSA_mu", "\\mu_{lgZSA}", "fig16_lsp_lgzsa",
              "Figure 16 -- Zenith spread of arrival"),
             ("CL", "CL_mu", "Clutter loss [dB]", "fig17_lsp_cl",
              "Figure 17 -- Clutter loss"),
             ("SFsd", "SF_sd", "\\sigma_{SF} [dB]", "fig18_lsp_sfsd",
              "Figure 18 -- Shadow fading standard deviation"),
             ("XPR", "XPR_mu", "XPR [dB]", "fig19_lsp_xpr",
              "Figure 19 -- Cross-polarisation ratio")]
    for k, rk, lb, nm, ttl in items:
        rn = np.asarray(R.NLOS.get(rk, np.full(9, np.nan)), float)
        rl = np.asarray(R.LOS.get(rk, np.full(9, np.nan)), float)
        write(nm, ttl,
              "Measured value against TR 38.811 Tables 6.7.2-1a and 2a, in "
              "both propagation states.",
              "run_elev_sweep.py", "lsp_table_sweep.py",
              "\nel    = " + mv(els8) + ";\nelStd = " + mv(R.ELEV)
              + ";\nrtN   = " + mv(C["d8_mu_%s|NLOS" % k])
              + ";\nrtL   = " + mv(C["d8_mu_%s|LOS" % k])
              + ";\nstdN  = " + mv(rn) + ";\nstdL  = " + mv(rl) + ";\n\n"
              "plot(el, rtN, 'o-', 'Color', C.lgDS, 'MarkerFaceColor','w', "
              "'LineWidth',1.6,'MarkerSize',7); hold on;\n"
              "plot(el, rtL, 's--', 'Color', C.CL, 'MarkerFaceColor','w', "
              "'LineWidth',1.6,'MarkerSize',7);\n"
              "plot(elStd, stdN, '^-.', 'Color', C.lgDS, 'LineWidth',1.3, "
              "'MarkerSize',6);\n"
              "plot(elStd, stdL, 'v:', 'Color', C.CL, 'LineWidth',1.3, "
              "'MarkerSize',6);\n"
              "xlabel('Elevation [deg]');\nylabel('" + lb + "');\n"
              "legend('RT, NLOS','RT, LOS','TR 38.811, NLOS',"
              "'TR 38.811, LOS', 'Location','best');\n")


def g_mech(C):
    els8 = C["els8"]
    M = np.array([C["d8_sh_mech_" + k] for k in
                  ("specular", "diffuse", "diffraction", "refraction")])
    write("fig20_mechanism", "Figure 20 -- Propagation mechanisms",
          "Power share of each interaction mechanism in the NLOS state. "
          "Shares can exceed 100 percent because one path may involve more "
          "than one mechanism.", "run_elev_sweep.py", "fast_solver.lsp()",
          "\nel   = " + mv(els8) + ";\n"
          "% rows: specular, diffuse, diffraction, refraction\n"
          "M    = " + mm(M) + ";\nlosf = " + mv(C["d8_losfrac"]) + ";\n\n"
          + series(4) + "\n"
          "plot(el, losf, '-', 'Color', C.grey, 'LineWidth',1.4);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('Power share [" + PCT + "]');\n"
          "legend('specular','diffuse','diffraction','refraction',"
          "'LOS position fraction', 'Location','best');\n")
    # ★ asphalt 不画:修复前的 fast_solver 把 INVALID_SHAPE 夹到 object 38
    #   (asphalt),存盘的 mat_asphalt ≈ 99% 是错的(真值约 5%),无法事后
    #   修正。其余材质不受影响。见 fast_solver.py 文件头 BUG 说明。
    mats = [k for k in C.files if k.startswith("d8_sh_mat_")
            and k != "d8_sh_mat_asphalt" and np.nanmax(C[k]) >= 0.5]
    T = np.array([C[k] for k in mats])
    nm = [k.replace("d8_sh_mat_", "").replace("_", " ") for k in mats]
    write("fig21_material", "Figure 21 -- Scatterer materials",
          "Power share by scatterer material in the NLOS state.",
          "run_elev_sweep.py", "fast_solver.lsp()",
          "\nel = " + mv(els8) + ";\nM  = " + mm(T) + ";\n\n"
          + series(len(nm)) + "\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('Power share [" + PCT + "]');\n"
          "legend(" + ", ".join("'" + x + "'" for x in nm)
          + ", 'Location','best');\n")


def g_cluster(C):
    fs = sorted(glob.glob(os.path.join(B2, "b2_ue*_coarse.npz")))
    ns = [band(fs, "n_cluster_strong", *x, agg=np.nanmean) for x in BANDS]
    nb = [band(fs, "n_birth", *x, agg=np.nanmean) for x in BANDS]
    nd = [band(fs, "n_death", *x, agg=np.nanmean) for x in BANDS]
    life, cen = [], [15.0, 45.0, 75.0]
    for tag in ("fine15", "fine45", "fine75"):
        ff = sorted(glob.glob(os.path.join(B2, "b2_ue*_" + tag + ".npz")))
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
    write("fig22_cluster_count", "Figure 22 -- Number of clusters",
          "Number of significant clusters, those carrying at least one "
          "percent of the power, against the values tabulated in TR 38.811.",
          "run_axis_b_v2.py", "analyze_axis_b_v2.py / cluster_tracking.py",
          "\nel = " + mv(BC) + ";\nn  = " + mv(ns) + ";\n\n"
          "plot(el, n, 'o-', 'Color', C.std, 'MarkerFaceColor',C.std, "
          "'LineWidth',1.8, 'MarkerSize',7); hold on;\n"
          "plot([min(el) max(el)], [4 4], '--', 'Color', C.CL, "
          "'LineWidth',1.4);\n"
          "plot([min(el) max(el)], [3 3], ':', 'Color', C.lgDS, "
          "'LineWidth',1.4);\n"
          "xlabel('Elevation [deg]');\nylabel('Number of clusters');\n"
          "legend('RT, significant clusters','TR 38.811, N = 4 (NLOS)',"
          "'TR 38.811, N = 3 (LOS)', 'Location','northeast');\n")
    write("fig23_cluster_birthdeath",
          "Figure 23 -- Cluster birth and death rate",
          "Birth and death events per 0.25 degree of elevation.",
          "run_axis_b_v2.py", "analyze_axis_b_v2.py",
          "\nel = " + mv(BC) + ";\nnb = " + mv(nb) + ";\nnd = " + mv(nd)
          + ";\n\n"
          "semilogy(el, nb, 'o-', 'Color', C.lgASA, 'MarkerFaceColor','w', "
          "'LineWidth',1.6,'MarkerSize',7); hold on;\n"
          "semilogy(el, nd, 's--', 'Color', C.CL, 'MarkerFaceColor','w', "
          "'LineWidth',1.6,'MarkerSize',7);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('Events per 0.25 deg');\n"
          "legend('births','deaths', 'Location','northeast');\n")
    write("fig24_cluster_lifetime", "Figure 24 -- Cluster lifetime",
          "Mean lifetime of the significant clusters, obtained from the "
          "fine-sampled windows by Little's law, which is insensitive to "
          "censoring.", "run_axis_b_v2.py", "analyze_axis_b_v2.py",
          "\nel   = " + mv(cen) + ";\nlife = " + mv(life) + ";\n\n"
          "plot(el, life, 'o-', 'Color', C.lgZSA, 'MarkerFaceColor','w', "
          "'LineWidth',1.8, 'MarkerSize',8);\nylim([0 3]);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('Cluster lifetime [s]');\n")


def g_pol(C):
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
                k = (el >= lo) & (el < hi) & (los if st == "LOS" else ~los)
                if not k.any():
                    continue
                G = np.asarray(d["grid_2x2"])[k].astype(np.complex128)
                e = np.einsum("...ij,j->...i", G, F_TX)
                p1 = np.abs(e[..., 0]) ** 2
                p2 = np.abs(e[..., 1]) ** 2
                tot = np.maximum(p1 + p2, 1e-300)
                a = (p1 - p2) / (2 * tot)
                b = np.real(e[..., 0] * np.conj(e[..., 1])) / tot
                acc.append(np.hypot(a, b).ravel())
            rr[st].append(np.nanmedian(np.concatenate(acc))
                          if acc else np.nan)
    wN = [-10 * np.log10(max(0.5 - r, 1e-12)) for r in rr["NLOS"]]
    bN = [-10 * np.log10(0.5 + r) for r in rr["NLOS"]]
    wL = [-10 * np.log10(max(0.5 - r, 1e-12)) for r in rr["LOS"]]
    bL = [-10 * np.log10(0.5 + r) for r in rr["LOS"]]
    write("fig25_cp_lp_mismatch",
          "Figure 25 -- Circular to linear polarisation mismatch",
          "Best and worst handset attitude. The median over a uniformly "
          "distributed attitude is exactly 3.01 dB for any channel, so the "
          "fixed allowance of TR 38.811 is correct as a median but omits "
          "the spread. Computed from axis-B v1 data, for which edge "
          "diffraction was disabled.",
          "run_axis_b.py (v1)", "analyze_cp_lp_mismatch.py",
          "\nel = " + mv(BC) + ";\nwN = " + mv(wN) + ";  bN = " + mv(bN)
          + ";\nwL = " + mv(wL) + ";  bL = " + mv(bL) + ";\n\n"
          "plot(el, wN, 'o-',  'Color', C.CL, 'MarkerFaceColor','w', "
          "'LineWidth',1.6,'MarkerSize',7); hold on;\n"
          "plot(el, bN, 'o--', 'Color', C.CL, 'LineWidth',1.2,"
          "'MarkerSize',5);\n"
          "plot(el, wL, 's-',  'Color', C.lgDS, 'MarkerFaceColor','w', "
          "'LineWidth',1.6,'MarkerSize',7);\n"
          "plot(el, bL, 's--', 'Color', C.lgDS, 'LineWidth',1.2,"
          "'MarkerSize',5);\n"
          "plot([min(el) max(el)], [3.01 3.01], '-.', 'Color', C.std, "
          "'LineWidth',1.6);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('CP to LP mismatch loss [dB]');\n"
          "legend('NLOS, worst attitude','NLOS, best attitude',"
          "'LOS, worst attitude','LOS, best attitude',"
          "'TR 38.811 fixed 3 dB (= median)', 'Location','best');\n")


def g_azimuth(C):
    labs = ["CL", "lgDS", "lgASA", "lgZSA"]
    Rt = []
    for l in labs:
        row = []
        for el in ELC:
            a = [C["c_dc_%s_%+04.0f_%02.0f" % (l, az, el)]
                 for az in AZS if is_along(az)]
            d = [C["c_dc_%s_%+04.0f_%02.0f" % (l, az, el)]
                 for az in AZS if not is_along(az)]
            a = [x for x in a if np.isfinite(x)]
            d = [x for x in d if np.isfinite(x)]
            row.append(np.mean(a) / np.mean(d) if a and d else np.nan)
        Rt.append(row)
    write("fig26_azimuth_ratio", "Figure 26 -- Azimuth dependence",
          "Ratio of the correlation distance obtained at along-street "
          "azimuths to that at diagonal azimuths. The four parameters "
          "respond coherently only near 30 degrees.",
          "run_axis_c.py", "analyze_axis_c.py",
          "\nel = " + mv(ELC) + ";\n"
          "% rows: SF, lgDS, lgASA, lgZSA\nM  = " + mm(Rt) + ";\n\n"
          + series(4) + "\n"
          "plot([min(el) max(el)], [1 1], '-', 'Color', C.grey, "
          "'LineWidth',1.2);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('d_{corr} ratio, along-street / diagonal');\n"
          "legend('SF','lgDS','lgASA','lgZSA','equal ratio', "
          "'Location','northeast');\n")


def g_algo(C):
    """三种聚类算法在同一份路径表上的簇数 —— 本节的核心是**负面结果**

    38.901/38.811 是生成式的,不规定如何从数据里识别簇。于是 N 不是
    一个经验上良定义的量:同一份路径表,三种文献通行算法给出相差
    数倍的答案,连仰角趋势的方向都不一致。
    """
    f = np.load(os.path.join(PD, "algo_summary.npz"))
    el = np.asarray(f["elev"], float)
    nw = np.asarray(f["nwin"], float)
    bc = [0.5 * (lo + hi) for lo, hi in BANDS]
    keys = [("leader", "leader"), ("dbscan", "DBSCAN"),
            ("kpm", "KPowerMeans")]

    def band_mean(v, m):
        out = []
        for lo, hi in BANDS:
            k = m & (el >= lo) & (el < hi) & np.isfinite(v)
            out.append(v[k].mean() if k.any() else np.nan)
        return out

    ok = nw >= 500.0
    M = np.array([band_mean(np.asarray(f[k], float), ok) for k, _ in keys])
    lead_all = band_mean(np.asarray(f["leader"], float),
                         np.ones(len(el), bool))
    cur = "\n".join(
        "h%d = plot(el, M(%d,:), %s, 'Color', %s, 'MarkerFaceColor','w', "
        "'LineWidth',1.7, 'MarkerSize',7);"
        % (i + 1, i + 1, STY[i], CLR[i]) for i in range(3))
    write("fig28_cluster_algorithms",
          "Figure 28 -- Cluster number against identification algorithm",
          "Mean number of significant clusters from three identification "
          "algorithms applied to the same ray-traced path lists, over the "
          "405 snapshots in which the 40 dB window retains more than 500 "
          "paths. The grey curve is the leader count over all snapshots, "
          "including those in which the window leaves too few paths to "
          "cluster; its decay tracks the rise in LOS probability rather "
          "than a change in cluster structure.",
          "dump_paths_b.py (5 UEs, 1405 snapshots)",
          "compare_clustering.py / run_clustering_batch.py",
          "\nel = " + mv(bc) + ";\n"
          "% rows: leader, DBSCAN, KPowerMeans  (window >= 500 paths)\n"
          "M  = " + mm(M) + ";\n"
          "leadAll = " + mv(lead_all) + ";   % leader, all snapshots\n\n"
          + cur + "\nhold on;\n"
          "hA = plot(el, leadAll, '-', 'Color', C.grey, 'LineWidth',1.3);\n"
          "hN = plot([10 80], [4 4], '--', 'Color', C.std, "
          "'LineWidth',1.6);\n"
          "plot([10 80], [3 3], ':', 'Color', C.std, 'LineWidth',1.3, "
          "'HandleVisibility','off');\n"
          "xlim([10 80]); ylim([0 20]);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('Number of significant clusters');\n"
          "legend([h1 h2 h3 hA hN], 'leader', 'DBSCAN', 'KPowerMeans', "
          "'leader, all snapshots', 'TR 38.811, N = 4 (NLOS)', "
          "'NumColumns', 2, 'Location','northoutside');\n")


def g_dcorr_los(C):
    """LOS 态的 d_corr —— 现有图集唯一缺的一张

    ★ 这里把第一条曲线标成 SF 而不是 CL。进入 ACF 的是 cl_db 去掉
      平面趋势后的**残差**,按 38.811 自己的分解 PL_b = FSPL+SF+CL
      (CL 对给定仰角是确定量),那就是 shadow fading;而且用来对比的
      虚线 37 m 正是标准给 SF 的相关距离 —— 标准不给 CL 相关距离。
      fig12/fig13 仍写作 CL,两者应统一,见回复里的说明。
    """
    labs = ["CL", "lgDS", "lgASA", "lgZSA"]
    nm = ["SF", "lgDS", "lgASA", "lgZSA"]
    M = np.array([C["d8_%s|LOS" % l] for l in labs])
    ref = [R.DCORR["LOS"][k] for k in ("SF", "DS", "ASA", "ZSA")]
    els = np.asarray(C["els8"], float)
    cur = "\n".join(
        "h%d = plot(el, M(%d,:), %s, 'Color', %s, 'MarkerFaceColor','w', "
        "'LineWidth',1.6, 'MarkerSize',7);"
        % (i + 1, i + 1, STY[i], CLR[i]) for i in range(4))
    rl = "\n".join(
        "r%d = plot([15 85], [ref(%d) ref(%d)], ':', 'Color', %s, "
        "'LineWidth',1.4);" % (i + 1, i + 1, i + 1, CLR[i])
        for i in range(4))
    top = 5.0 * np.ceil(1.30 * max(np.nanmax(M), max(ref)) / 5.0)
    write("fig27_dcorr_los",
          "Figure 27 -- Correlation distance, LOS state",
          "Correlation distance of the four large-scale parameters in the "
          "LOS state, single azimuth. Dotted lines are the TR 38.811 LOS "
          "constants. The 10 degree point is absent because only 6.9 "
          "percent of the positions are LOS there, too few for the "
          "estimator's reliability gate. The shaded band marks where the "
          "estimator recovers less than 80 percent of the true value, so "
          "the delay-spread points above 50 degrees are lower bounds.",
          "run_elev_sweep.py", "analyze_elev_sweep.py",
          "\nel  = " + mv(els) + ";\n"
          "% rows: SF, lgDS, lgASA, lgZSA\nM   = " + mm(M)
          + ";\nref = " + mv(ref) + ";   % TR 38.811 LOS, Table 6.7.2-1a\n\n"
          "hb = patch([15 85 85 15], [25 25 " + ("%g %g" % (top, top))
          + "], C.grey, 'FaceAlpha',0.10, 'EdgeColor','none');\nhold on;\n"
          + cur + "\n" + rl + "\n"
          "xlim([15 85]); ylim([0 " + ("%g" % top) + "]);\n"
          "xlabel('Elevation [deg]');\nylabel('d_{corr} [m]');\n"
          "legend([h1 h2 h3 h4 r1 r2 r3 r4 hb], "
          + ", ".join("'" + x + "'" for x in nm) + ", "
          + ", ".join("'%s, 38.811 = %g m'" % (nm[i], ref[i])
                      for i in range(4))
          + ", 'estimator recovery < 0.8', "
          "'NumColumns', 2, 'Location','northoutside');\n")



# ==================================================================== 正式扫描
def _errbar(x, y, lo, hi, sty, clr):
    return ("errorbar(%s, %s, %s - %s, %s - %s, %s, 'Color', %s, "
            "'MarkerFaceColor','w', 'LineWidth',1.6, 'MarkerSize',7, 'CapSize',4); hold on;"
            % (x, y, y, lo, hi, y, sty, clr))


def g_los_formal(C):
    el = F["el9"]
    write("fig09_los_probability", "Figure 9 -- LOS probability",
          "LOS probability of pedestrian positions (carriageways excluded), "
          "regions R1+R2, mean over 8 satellite azimuths with the azimuth range "
          "shaded and 95 percent block-bootstrap intervals. Region R3 (open, "
          "tree-lined) is shown separately. At 90 degrees only one azimuth is "
          "simulated.", RT_F, ANA_F,
          "\nel    = " + mv(el) + ";\npMean = " + mv(F["plos_mean"])
          + ";\npLo   = " + mv(F["plos_lo"]) + ";\npHi   = " + mv(F["plos_hi"])
          + ";\npMin  = " + mv(F["plos_min"]) + ";\npMax  = " + mv(F["plos_max"])
          + ";\npR3   = " + mv(F["plos_r3"])
          + ";\nelStd = " + mv(R.ELEV) + ";\npStd  = "
          + mv(R.LOS_PROB["dense_urban"]) + ";\n\n"
          "h1 = fill([el fliplr(el)], [pMin fliplr(pMax)], C.lgDS, "
          "'FaceAlpha',0.15, 'EdgeColor','none'); hold on;\n"
          "h2 = " + _errbar("el", "pMean", "pLo", "pHi", "'o-'", "C.lgDS") + "\n"
          "h3 = plot(el, pR3, 's--', 'Color', C.lgASA, 'MarkerFaceColor','w', "
          "'LineWidth',1.4, 'MarkerSize',6);\n"
          "h4 = plot(elStd, pStd, '^-.', 'Color', C.std, 'LineWidth',1.6, "
          "'MarkerFaceColor','w', 'MarkerSize',7);\n"
          "xlim([5 92]); ylim([0 100]);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('LOS probability [" + PCT + "]');\n"
          "legend([h1 h2 h3 h4], 'R1+R2, azimuth range', "
          "'R1+R2, 8-azimuth mean', 'R3', 'TR 38.811 Table 6.6.1-1', "
          "'Location','northwest');\n")


def _dc_fig(name, title, desc, el, M, LO, HI, ref, state, band=False, res=None):
    nm = ["SF", "lgDS", "lgASA", "lgZSA"]
    cur = "\n".join(
        "h%d = errorbar(el, M(%d,:), M(%d,:) - LO(%d,:), HI(%d,:) - M(%d,:), %s, "
        "'Color', %s, 'MarkerFaceColor','w', 'LineWidth',1.6, 'MarkerSize',7, "
        "'CapSize',4); hold on;" % ((i + 1,) * 6 + (STY[i], CLR[i])) for i in range(4))
    rl = "\n".join(
        "r%d = plot([min(el)-3 max(el)+3], [ref(%d) ref(%d)], ':', 'Color', %s, "
        "'LineWidth',1.4);" % (i + 1, i + 1, i + 1, CLR[i]) for i in range(4))
    top = 5.0 * np.ceil(1.15 * max(np.nanmax(np.where(np.isfinite(HI), HI, M)), max(ref)) / 5.0)
    pre, leg_b = "", ""
    if res:
        pre = ("hb = patch([min(el)-3 max(el)+3 max(el)+3 min(el)-3], [0 0 %g %g], C.grey, "
               "'FaceAlpha',0.15, 'EdgeColor','none'); hold on;\n" % (res, res))
        leg_b = ", 'below grid resolution (%.1f m)'" % res
    elif band:
        pre = ("hb = patch([min(el)-3 max(el)+3 max(el)+3 min(el)-3], [25 25 %g %g], C.grey, "
               "'FaceAlpha',0.10, 'EdgeColor','none'); hold on;\n" % (top, top))
        leg_b = ", 'estimator recovery < 0.8'"
    write(name, title, desc, RT_F, ANA_F,
          "\nel  = " + mv(el) + ";\n"
          "% rows: SF, lgDS, lgASA, lgZSA; LO/HI = 95" + PCT + " block-bootstrap interval\n"
          "M   = " + mm(M) + ";\nLO  = " + mm(LO) + ";\nHI  = " + mm(HI)
          + ";\nref = " + mv(ref) + ";   % TR 38.811 " + state + "\n\n"
          + pre + cur + "\n" + rl + "\n"
          "xlim([min(el)-3 max(el)+3]); ylim([0 " + ("%g" % top) + "]);\n"
          "xlabel('Elevation [deg]');\nylabel('d_{corr} [m]');\n"
          "legend([h1 h2 h3 h4 r1 r2 r3 r4" + (" hb" if (band or res) else "") + "], "
          + ", ".join("'" + x + "'" for x in nm) + ", "
          + ", ".join("'%s, 38.811 = %g m'" % (nm[i], ref[i]) for i in range(4))
          + leg_b + ", 'NumColumns', 2, 'Location','northoutside');\n")


def g_dcorr_formal(C):
    labs = ["CL", "lgDS", "lgASA", "lgZSA"]
    el8 = F["el8"]
    res = float(F["dc_res"])
    refN = [R.DCORR["NLOS"][k] for k in ("SF", "DS", "ASA", "ZSA")]
    refL = [R.DCORR["LOS"][k] for k in ("SF", "DS", "ASA", "ZSA")]
    est = ("Each value is the effective 1/e distance d(1+ln(1-f)) of an exponential-plus-nugget "
           "model fitted to the expected autocorrelation of the estimator (same points, per-region "
           "plane detrending and 2 m lag bins), which removes the detrending, bin-centre and nugget "
           "biases of a raw 1/e crossing. Values inside the grey band are below the first usable "
           "lag (%.1f m) and are plotted as 0. The nugget f is shown in Figure 30. " % res)
    S = np.array([F["dc206_NLOS|%s" % l][:8] for l in labs])
    _dc_fig("fig12_dcorr_single_azimuth",
            "Figure 12 -- Correlation distance, single azimuth",
            "NLOS state, one satellite azimuth (206 degrees in the scene frame, "
            "the azimuth of the earlier single-azimuth results), regions R1+R2. " + est +
            "Missing points fail the reliability gate or have fewer "
            "than 400 NLOS positions. Dotted lines are the TR 38.811 constants.",
            el8, S, S, S, refN, "NLOS, Table 6.7.2-2a", res=res)
    M = np.array([F["dc_NLOS|S2|%s" % l][:8] for l in labs])
    LO = np.array([F["dc_NLOS|S2|%s_lo" % l][:8] for l in labs])
    HI = np.array([F["dc_NLOS|S2|%s_hi" % l][:8] for l in labs])
    _dc_fig("fig13_dcorr_azimuth_mean",
            "Figure 13 -- Correlation distance, NLOS, 8 azimuths pooled",
            "NLOS state, autocorrelation pooled over 8 satellite azimuths "
            "(each azimuth detrended and normalised separately), regions R1+R2, "
            "with 95 percent block-bootstrap intervals. " + est + "At 80 degrees too few "
            "positions are NLOS. Dotted lines are the TR 38.811 constants.",
            el8, M, LO, HI, refN, "NLOS, Table 6.7.2-2a", res=res)
    el9 = F["el9"]
    M = np.array([F["dc_LOS|S2|%s" % l] for l in labs])
    LO = np.array([F["dc_LOS|S2|%s_lo" % l] for l in labs])
    HI = np.array([F["dc_LOS|S2|%s_hi" % l] for l in labs])
    _dc_fig("fig27_dcorr_los",
            "Figure 27 -- Correlation distance, LOS state",
            "LOS state, autocorrelation pooled over 8 satellite azimuths, regions "
            "R1+R2, with 95 percent block-bootstrap intervals; 90 degrees is a "
            "single azimuth. " + est + "Dotted lines are the TR 38.811 LOS constants.",
            el9, M, LO, HI, refL, "LOS, Table 6.7.2-1a", res=res)
    # 块金 f
    nm = ["SF", "lgDS", "lgASA", "lgZSA"]
    for st, elx, tag in (("NLOS", el8, "a"), ("LOS", el9, "b")):
        n = len(elx)
        M = np.array([F["nug_%s|%s" % (st, l)][:n] for l in labs])
        LO = np.array([F["nug_%s|%s_lo" % (st, l)][:n] for l in labs])
        HI = np.array([F["nug_%s|%s_hi" % (st, l)][:n] for l in labs])
        cur = "\n".join(
            "h%d = errorbar(el, M(%d,:), M(%d,:) - LO(%d,:), HI(%d,:) - M(%d,:), %s, "
            "'Color', %s, 'MarkerFaceColor','w', 'LineWidth',1.6, 'MarkerSize',7, "
            "'CapSize',4); hold on;" % ((i + 1,) * 6 + (STY[i], CLR[i])) for i in range(4))
        write("fig30%s_dcorr_nugget_%s" % (tag, st.lower()),
              "Figure 30%s -- Nugget share of the correlation fit, %s" % (tag, st),
              "Share f of the LSP variance that decorrelates within the first usable lag (%.1f m), "
              "from the same exponential-plus-nugget fit as Figures 13 and 27, %s state, R1+R2, "
              "8 azimuths pooled, 95 percent block-bootstrap intervals. Ray-tracing seed noise "
              "accounts for at most about 0.02 (NLOS) and 0.09 (LOS CL) of it; the rest is "
              "spatial structure shorter than the point grid. Above f = 0.63 the effective 1/e "
              "distance falls below the grid resolution." % (res, st),
              RT_F, ANA_F,
              "\nel = " + mv(elx) + ";\n% rows: SF, lgDS, lgASA, lgZSA\n"
              "M  = " + mm(M) + ";\nLO = " + mm(LO) + ";\nHI = " + mm(HI) + ";\n\n"
              + cur + "\n"
              "plot([min(el)-3 max(el)+3], [1-exp(-1) 1-exp(-1)], 'k--', 'LineWidth',1.0);\n"
              "xlim([min(el)-3 max(el)+3]); ylim([0 1]);\n"
              "xlabel('Elevation [deg]');\nylabel('Nugget share f');\n"
              "legend([h1 h2 h3 h4], " + ", ".join("'" + x + "'" for x in nm)
              + ", 'Location','northoutside', 'NumColumns', 4);\n")


def g_lsp_formal(C):
    el9 = F["el9"]
    items = [("lgDS", "lgDS_mu", "\\mu_{lgDS}", "fig14_lsp_lgds",
              "Figure 14 -- Delay spread"),
             ("lgASA", "lgASA_mu", "\\mu_{lgASA}", "fig15_lsp_lgasa",
              "Figure 15 -- Azimuth spread of arrival"),
             ("lgZSA", "lgZSA_mu", "\\mu_{lgZSA}", "fig16_lsp_lgzsa",
              "Figure 16 -- Zenith spread of arrival"),
             ("CL", "CL_mu", "Clutter loss [dB]", "fig17_lsp_cl",
              "Figure 17 -- Clutter loss"),
             ("SFsd", "SF_sd", "\\sigma_{SF} [dB]", "fig18_lsp_sfsd",
              "Figure 18 -- Shadow fading standard deviation"),
             ("XPR", "XPR_mu", "XPR [dB]", "fig19_lsp_xpr",
              "Figure 19 -- Cross-polarisation ratio")]
    for k, rk, lb, nm, ttl in items:
        rn = np.asarray(R.NLOS.get(rk, np.full(9, np.nan)), float)
        rl = np.asarray(R.LOS.get(rk, np.full(9, np.nan)), float)
        write(nm, ttl,
              "Mean over pedestrian positions in regions R1+R2 and 8 satellite "
              "azimuths (bare scene S2), against TR 38.811 Tables 6.7.2-1a and "
              "2a, in both propagation states. No NLOS positions exist at 90 "
              "degrees." + (" Clutter loss is the single-polarisation "
              "equivalent: the dual-polarised power sum counts both co-polar "
              "ports, so 10log10(2) = 3.01 dB is added back. The remaining "
              "negative LOS value is the incoherent multipath excess (ground "
              "reflection and scattering) over free space."
              if k == "CL" else ""), RT_F, ANA_F,
              "\nel    = " + mv(el9) + ";\nelStd = " + mv(R.ELEV)
              + ";\nrtN   = " + mv(F["mu_%s|NLOS|S2" % k])
              + ";\nrtL   = " + mv(F["mu_%s|LOS|S2" % k])
              + ";\nstdN  = " + mv(rn) + ";\nstdL  = " + mv(rl) + ";\n\n"
              "plot(el, rtN, 'o-', 'Color', C.lgDS, 'MarkerFaceColor','w', "
              "'LineWidth',1.6,'MarkerSize',7); hold on;\n"
              "plot(el, rtL, 's--', 'Color', C.CL, 'MarkerFaceColor','w', "
              "'LineWidth',1.6,'MarkerSize',7);\n"
              "plot(elStd, stdN, '^-.', 'Color', C.lgDS, 'LineWidth',1.3, "
              "'MarkerSize',6);\n"
              "plot(elStd, stdL, 'v:', 'Color', C.CL, 'LineWidth',1.3, "
              "'MarkerSize',6);\n"
              "xlabel('Elevation [deg]');\nylabel('" + lb + "');\n"
              "legend('RT, NLOS','RT, LOS','TR 38.811, NLOS',"
              "'TR 38.811, LOS', 'Location','best');\n")


def g_mech_formal(C):
    el8 = F["el8"]
    M = np.array([F["sh_mech_" + k] for k in
                  ("specular", "diffuse", "diffraction", "refraction")])
    write("fig20_mechanism", "Figure 20 -- Propagation mechanisms",
          "Power share of each interaction mechanism in the NLOS state, all "
          "three regions, 8 satellite azimuths pooled. Shares can exceed 100 "
          "percent because one path may involve more than one mechanism.",
          RT_F, ANA_F,
          "\nel   = " + mv(el8) + ";\n"
          "% rows: specular, diffuse, diffraction, refraction\n"
          "M    = " + mm(M) + ";\nel9  = " + mv(F["el9"]) + ";\nlosf = "
          + mv(F["losfrac"]) + ";\n\n" + series(4) + "\n"
          "plot(el9, losf, '-', 'Color', C.grey, 'LineWidth',1.4);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('Power share [" + PCT + "]');\n"
          "legend('specular','diffuse','diffraction','refraction',"
          "'LOS position fraction', 'Location','best');\n")
    mats = [k for k in F.files if k.startswith("sh_mat_") and np.nanmax(F[k]) >= 0.5]
    T = np.array([F[k] for k in mats])
    nm = [k.replace("sh_mat_", "").replace("_", " ") for k in mats]
    write("fig21_material", "Figure 21 -- Scatterer materials",
          "Power share by scatterer material in the NLOS state, all three "
          "regions, 8 satellite azimuths pooled. Asphalt is included again: the "
          "material lookup was corrected before this sweep.", RT_F, ANA_F,
          "\nel = " + mv(el8) + ";\nM  = " + mm(T) + ";\n\n"
          + series(len(nm)) + "\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('Power share [" + PCT + "]');\n"
          "legend(" + ", ".join("'" + x + "'" for x in nm)
          + ", 'Location','best');\n")


def g_azimuth_formal(C):
    labs = ["CL", "lgDS", "lgASA", "lgZSA"]
    M = np.array([F["dir_NLOS|%s" % l] for l in labs])
    LO = np.array([F["dir_NLOS|%s_lo" % l] for l in labs])
    HI = np.array([F["dir_NLOS|%s_hi" % l] for l in labs])
    syn = F["dirsyn_az"]
    cur = "\n".join(
        "h%d = errorbar(el + %g, M(%d,:), M(%d,:) - LO(%d,:), HI(%d,:) - M(%d,:), %s, "
        "'Color', %s, 'MarkerFaceColor','w', 'LineWidth',1.6, 'MarkerSize',7, "
        "'CapSize',4); hold on;" % (i + 1, (i - 1.5) * 0.8, i + 1, i + 1, i + 1, i + 1, i + 1,
                                    STY[i], CLR[i]) for i in range(4))
    write("fig26_azimuth_ratio", "Figure 26 -- Anisotropy relative to the satellite azimuth",
          "Ratio of the correlation distance along the satellite azimuth to "
          "that perpendicular to it (pair sectors of +/-30 degrees), NLOS "
          "state, regions R1+R2, 8 azimuths pooled, with 95 percent "
          "block-bootstrap intervals. Points are offset slightly in elevation "
          "for legibility. A synthetic field with a true 3:1 ratio along the "
          "azimuth is recovered as %.2f, so the sector estimator compresses "
          "the ratio; only the direction and whether the interval includes 1 "
          "are interpreted. Above 60 degrees too few positions are NLOS."
          % syn[0], RT_F, ANA_F,
          "\nel = " + mv(F["el8"]) + ";\n"
          "% rows: SF, lgDS, lgASA, lgZSA\nM  = " + mm(M) + ";\nLO = " + mm(LO)
          + ";\nHI = " + mm(HI) + ";\n\n" + cur + "\n"
          "plot([5 85], [1 1], '-', 'Color', C.grey, 'LineWidth',1.2);\n"
          "xlim([5 85]);\n"
          "xlabel('Elevation [deg]');\n"
          "ylabel('d_{corr} along / across satellite azimuth');\n"
          "legend([h1 h2 h3 h4], 'SF','lgDS','lgASA','lgZSA', "
          "'Location','northeast');\n")


def g_kfactor(C):
    """路径级 K:双极化功率和与 RHCP 共极化(都是 8 方位、同点集),对 38.811"""
    el9 = F["el9"]
    body = ("\nel    = " + mv(el9) + ";\nelStd = " + mv(R.ELEV) + ";\n"
            "% path-level K [dB], LOS positions, R1+R2: mean, standard deviation, 95% CI of the mean\n"
            "kD   = " + mv(F["kf_dual_mean"], "%.2f") + ";  % 2x2 power sum, 8 azimuths\n"
            "kDsd = " + mv(F["kf_dual_sd"], "%.2f") + ";\n"
            "kDlo = " + mv(F["kf_dual_lo"], "%.2f") + ";\nkDhi = " + mv(F["kf_dual_hi"], "%.2f") + ";\n"
            "kR   = " + mv(F["kf_rr_mean"], "%.2f") + ";  % RHCP co-polar, 8 azimuths\n"
            "kRsd = " + mv(F["kf_rr_sd"], "%.2f") + ";\n"
            "kRlo = " + mv(F["kf_rr_lo"], "%.2f") + ";\nkRhi = " + mv(F["kf_rr_hi"], "%.2f") + ";\n"
            "kS   = " + mv(R.LOS["K_mu"]) + ";  % TR 38.811 Table 6.7.2-1a, dense urban LOS, S band\n"
            "kSsd = " + mv(R.LOS["K_sd"]) + ";\n\n"
            "fill([el fliplr(el)], [kD-kDsd fliplr(kD+kDsd)], C.CL, 'FaceAlpha',0.12, "
            "'EdgeColor','none'); hold on;\n"
            "fill([el fliplr(el)], [kR-kRsd fliplr(kR+kRsd)], C.lgDS, 'FaceAlpha',0.12, "
            "'EdgeColor','none');\n"
            "h1 = errorbar(el, kD, kD-kDlo, kDhi-kD, 'o-', 'Color', C.CL, 'MarkerFaceColor','w', "
            "'LineWidth',1.6, 'MarkerSize',7, 'CapSize',4);\n"
            "h2 = errorbar(el+0.8, kR, kR-kRlo, kRhi-kR, 's--', 'Color', C.lgDS, 'MarkerFaceColor','w', "
            "'LineWidth',1.6, 'MarkerSize',7, 'CapSize',4);\n"
            "h3 = errorbar(elStd-0.8, kS, kSsd, '^-.', 'Color', C.std, 'LineWidth',1.3, "
            "'MarkerSize',6, 'CapSize',4);\n"
            "xlim([5 95]);\n"
            "xlabel('Elevation [deg]');\nylabel('Ricean K-factor [dB]');\n"
            "legend([h1 h2 h3], 'RT, dual-polarised power sum', 'RT, RHCP co-polar', "
            "'TR 38.811 \\mu_K \\pm \\sigma_K', 'Location','southeast');\n")
    write("fig29_kfactor", "Figure 29 -- Path-level Ricean K-factor",
          "K = power of the direct path over the power of all other paths, LOS "
          "positions in regions R1+R2 (bare scene S2), the definition of TR "
          "38.901 eqs. (7.5-7)-(7.5-8). Lines are means with 95 percent "
          "block-bootstrap intervals of the mean; shaded bands are +/- one "
          "standard deviation over positions. The dual-polarised power sum "
          "(all four port combinations) counts the ground reflection fully. "
          "The RHCP co-polar value (RHCP at both ends) is computed at the same "
          "positions and azimuths (single-element solve, 2e6 rays per source); "
          "the ground reflection reverses handedness at steep incidence, which "
          "RHCP rejects. Both curves pool 8 satellite azimuths; 90 degrees has "
          "azimuth 206 degrees only.", RT_F,
          "analyze_k_factor_formal.py, run_rr_azimuths.py, analyze_rr_azimuths.py -> formal_figdata.py",
          body)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    # 只清掉本脚本生成的 fig*.m;log2linear.m 等手写脚本保留
    for f in glob.glob(os.path.join(OUT, "fig*.m")):
        os.remove(f)
    C = np.load(CACHE, allow_pickle=True)
    F = np.load(FIGDATA)
    print("写入 " + OUT)
    colors()
    for f in (g_pass, g_doppler, g_stationary, g_los, g_los_formal, g_kappa,
              g_dcorr_formal, g_lsp_formal, g_mech_formal, g_cluster, g_pol,
              g_azimuth_formal, g_algo, g_kfactor):
        try:
            f(C)
        except Exception as e:
            print("  x " + f.__name__ + " : " + type(e).__name__ + ": "
                  + str(e))
    print("完成")

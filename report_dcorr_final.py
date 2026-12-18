# -*- coding: utf-8 -*-
"""d_corr 的最终数值:方位平均 + 偏差修正

★ 偏差修正现在才有意义:双尺度假设已被对照实验否定(单尺度 8.5 m 的
  合成场复现了实测的两个"标度" 2.19+65.9 vs 2.14+65.6),场是单尺度的,
  所以存在唯一的真值可修正。

回收曲线(validate_span.py,400x400 m / 1500 点的真实巴黎坐标):
    真值  7   10   20   30   40   50   70  m
    回收 1.05 0.93 0.92 0.85 0.75 0.71 0.59
反解 measured -> true 用单调插值。7 m 以下无 400x400 的标定,
标 "<7 需短程标定"。


【项目索引】
  所属    6. 相关距离(最终数值:方位平均 + 回收率偏差修正)
  论文    相关距离表格的最终数值
  输入    results/elev_sweep/dcorr_el*.npz(-154°);results/axis_c/c_az*_el*.npz(其余方位)
  输出    只打印
  依赖    analyze_elev_sweep(one, LSPS)、ref_38811
  运行    python report_dcorr_final.py
  注意    回收曲线来自 validate_span.py;超出标定范围(< 7 m 或很长)的值只标注、不修正
  状态    已完成
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from analyze_elev_sweep import one, LSPS                     # noqa
import ref_38811 as R                                        # noqa

AC = r"E:\SionnaProjects\results\axis_c"
SW = r"E:\SionnaProjects\results\elev_sweep"
AZS = [21.0, 66.0, 111.0, 156.0, 201.0, 246.0, 291.0, 336.0, -154.0]
T_CAL = np.array([7., 10., 20., 30., 40., 50., 70.])
F_CAL = np.array([1.05, 0.93, 0.92, 0.85, 0.75, 0.71, 0.59])
M_CAL = T_CAL * F_CAL                       # 该真值下的期望读数


def debias(m):
    """由读数反推真值(单调插值);超出标定范围时标注"""
    if not np.isfinite(m):
        return np.nan, ""
    if m < M_CAL[0]:
        return np.nan, "<7 需短程标定"
    if m > M_CAL[-1]:
        return np.nan, ">41 超标定范围"
    return float(np.interp(m, M_CAL, T_CAL)), ""


def load(az, el):
    """读某 (方位, 仰角) 的点集与 LSP:-154° 取自仰角扫描,其余取自轴 C"""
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


MAP = dict(CL="SF", lgDS="DS", lgASA="ASA", lgZSA="ZSA")
# ★ 状态按仰角选:70° 时 NLOS 只剩约 480 点,必然触发可信性闸门,
#   那一档改用 LOS 态(LOS 点约 1520)。50° 两态点数相当,仍用 NLOS。
ST = {10.0: "NLOS", 30.0: "NLOS", 50.0: "NLOS", 70.0: "LOS"}
for el in (10.0, 30.0, 50.0, 70.0):
    print("\n" + "=" * 96)
    print("仰角 %.0f°  %s  —— 9 个方位" % (el, ST[el]))
    print("=" * 96)
    print("%-8s %10s %16s %12s %14s %10s"
          % ("LSP", "方位平均", "方位范围", "回收比", "**修正后真值**",
             "38.811"))
    for key, lab, lg in LSPS:
        if lab == "XPR":
            continue
        v = []
        for az in AZS:
            d = load(az, el)
            if d is None:
                continue
            x = np.asarray(d[key], float)
            if lg:
                x = np.log10(np.maximum(x, 1e-3))
            los = np.asarray(d["mech_los"]) > 1e-9
            s = (los if ST[el] == "LOS" else ~los) & np.isfinite(x)
            if s.sum() < 400:
                continue
            dc = one(np.c_[d["px"], d["py"]][s],
                     np.asarray(d["region"], int)[s], x[s])[0]
            if np.isfinite(dc):
                v.append(dc)
        if not v:
            continue
        m = float(np.mean(v))
        t, note = debias(m)
        ref = R.DCORR[ST[el]].get(MAP[lab])
        print("%-8s %10.1f %16s %12s %14s %10s"
              % (lab, m, "%.1f – %.1f (n=%d)" % (min(v), max(v), len(v)),
                 "%.2f" % (m / t) if np.isfinite(t) else "—",
                 "%.1f m" % t if np.isfinite(t) else note,
                 "%d" % ref if ref else "—"))
print("""
注:
  * "方位平均"是 9 个方位各自 d_corr 的算术平均,非合并数据重估
  * 回收比 = 读数/真值,由合成场标定曲线反解得到
  * 7 m 以下与 41 m 以上超出 400x400 几何的标定范围,不给修正值
""")

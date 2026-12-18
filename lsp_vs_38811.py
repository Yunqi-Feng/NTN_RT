# -*- coding: utf-8 -*-
"""把仿真出的 LSP 整理成 3GPP TR 38.811 表格的参数化格式

标准的约定:
    lgDS  = log10(DS / 1 s)      -> 我们的 DS 是 ns,需 -9
    lgASA = log10(ASA / 1 deg)
    lgZSA = log10(ZSA / 1 deg)
    SF    直接以 dB 给 sigma(均值按定义为 0)
    K     dB
    XPR   dB
    CL    NLOS 的杂波损耗,dB
每个量给 **mu 与 sigma**,按仰角 10..90 分档,LOS / NLOS 分开。

数据来自轴 B(15 个 UE 位置 x 281 个仰角快照)。
"""
import os
import sys
import glob
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
B = r"E:\SionnaProjects\results\axis_b"
INDOOR = {(480, -620), (270, 800), (-260, 800)}
BANDS = [(10, 15), (15, 25), (25, 35), (35, 45), (45, 55),
         (55, 65), (65, 75), (75, 81)]
LAB = [12.5, 20, 30, 40, 50, 60, 70, 80]


def k_vv_db(F):
    p = np.abs(F[:, 0, 0]) ** 2
    g = p.mean()
    if g <= 0:
        return np.nan
    gam = p.var() / g ** 2
    if gam >= 1:
        return -30.0
    s = np.sqrt(1 - gam)
    return 10 * np.log10(max(s / (1 - s), 1e-6)) if s < 1 else 30.0


el_all, los_all = [], []
col = {k: [] for k in ("lgDS", "lgASA", "lgZSA", "XPR", "CL", "K", "SFraw")}
for fn in sorted(glob.glob(os.path.join(B, "axis_b_ue_*.npz"))):
    d = np.load(fn, allow_pickle=True)
    if "mech_los" not in d.files:
        continue
    ue = tuple(int(v) for v in np.round(d["ue"][:2]))
    if ue in INDOOR:
        continue
    el_all.append(d["elev"])
    los_all.append(np.asarray(d["mech_los"]) > 1e-9)
    col["lgDS"].append(np.log10(np.maximum(d["ds_ns"], 1e-3)) - 9.0)
    col["lgASA"].append(np.log10(np.maximum(d["asa_deg"], 1e-3)))
    col["lgZSA"].append(np.log10(np.maximum(d["zsa_deg"], 1e-3)))
    col["XPR"].append(np.asarray(d["xpr_db"], float))
    col["CL"].append(np.asarray(d["cl_db"], float))
    col["K"].append(np.array([k_vv_db(F) for F in d["grid_2x2"]]))
    col["SFraw"].append(np.asarray(d["cl_db"], float))

el = np.concatenate(el_all)
los = np.concatenate(los_all)
X = {k: np.concatenate(v) for k, v in col.items()}

# SF = CL 相对该仰角档均值的残差(标准里 SF 均值定义为 0)
X["SF"] = np.full_like(X["CL"], np.nan)
for lo, hi in BANDS:
    for st in (True, False):
        m = (el >= lo) & (el < hi) & (los == st) & np.isfinite(X["CL"])
        if m.sum() > 20:
            X["SF"][m] = X["CL"][m] - X["CL"][m].mean()

ORDER = [("lgDS", "lgDS = log10(DS/1s)"), ("lgASA", "lgASA"),
         ("lgZSA", "lgZSA"), ("K", "K [dB] (VV)"),
         ("SF", "SF [dB]"), ("XPR", "XPR [dB]"), ("CL", "CL [dB]")]

for st, nm in ((False, "NLOS"), (True, "LOS")):
    print("\n" + "=" * 104)
    print("巴黎密集城区,2 GHz,%s —— 仿真出的 LSP(mu / sigma)" % nm)
    print("=" * 104)
    hdr = "%-22s" % "仰角 ->"
    for l in LAB:
        hdr += "%12s" % ("%.0f°" % l)
    print(hdr)
    for key, lab in ORDER:
        for stat in ("mu", "sd"):
            line = "%-22s" % (lab if stat == "mu" else "")
            for (lo, hi) in BANDS:
                m = (el >= lo) & (el < hi) & (los == st) & np.isfinite(X[key])
                if m.sum() < 20:
                    line += "%12s" % "—"
                else:
                    v = X[key][m]
                    line += "%12.2f" % (v.mean() if stat == "mu" else v.std())
            print(line + ("   mu" if stat == "mu" else "   sigma"))
    n = [(((el >= lo) & (el < hi) & (los == st)).sum()) for lo, hi in BANDS]
    print("%-22s" % "样本数" + "".join("%12d" % x for x in n))

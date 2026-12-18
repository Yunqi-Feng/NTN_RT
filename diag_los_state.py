# -*- coding: utf-8 -*-
"""LOS 状态场自身的相关距离 —— 一个独立的、38.901 单列的参数

动机:实测 ALL 态的 d_corr 远大于 LOS/NLOS 各自的值(20° 时 CL 的
30.1 vs 12.7/8.4),说明 LOS/NLOS 的空间图样本身有长程相关,
它污染了未条件化的 LSP 相关距离。

38.901 §7.6.3.3 把 LOS/NLOS 状态的空间一致性单列,对 UMi 给 50 m。
38.811 沿用但未给 NTN 的值。mech_los 是二值场,直接算其 ACF 即可。

注意:二值场的 1/e 判据与高斯场一样适用于**相关系数**,
但其 ACF 不是指数形 —— 所以同时报指数拟合与 1/e 穿越。
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from analyze_elev_sweep import one                      # noqa  同一估计器

SW = r"E:\SionnaProjects\results\elev_sweep"
files = sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el"))
print("%-7s %9s %11s %16s %11s %10s"
      % ("仰角", "LOS 占比", "LOS 点数", "状态场 d_corr(CI)", "拟合dc/a",
         "38.901 UMi"))
for fn in files:
    f = np.load(os.path.join(SW, fn))
    el = float(f["elev"])
    P = np.c_[f["px"], f["py"]]
    reg = np.asarray(f["region"], int)
    b = (np.asarray(f["mech_los"]) > 1e-9).astype(float)
    if b.std() < 1e-6:
        print("%-7.0f %9.1f%% %11d  状态全同,无法估计" % (el, 100 * b.mean(),
                                                           int(b.sum())))
        continue
    dc, lo, hi, fdc, fa, acf = one(P, reg, b)
    print("%-7.0f %9.1f%% %11d %16s %11s %10s"
          % (el, 100 * b.mean(), int(b.sum()),
             "%.1f (%.1f-%.1f)" % (dc, lo, hi),
             "%.1f/%.2f" % (fdc, fa) if np.isfinite(fdc) else "—", "50"))
print("""
判读:若状态场的 d_corr 明显大于条件化后各 LSP 的 d_corr,
则未条件化的 LSP 相关距离主要由状态图样驱动 —— 这解释了
ALL 态为何系统性地长于 LOS/NLOS 各自的值。""")

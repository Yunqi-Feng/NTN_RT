# -*- coding: utf-8 -*-
"""决定性检验:轴 A 测到的 d_corr ~ 1 m 是真实去相关,还是蒙特卡洛噪声?

Sionna 的漫散射用随机采样,每次求解抽到的散射体集合不同。若该随机性
在 LSP 上造成的抖动 σ_MC 与**相邻位置之间**的差异 σ_space 同量级,
那 ACF 在 lag>0 处就被一层空间白噪声压低,d_corr 被系统性低估 ——
这正是 lag-0 噪声占比 58-83% 的可能来源。

做法:
  A. 同一位置、**换种子**重复求解 -> σ_MC
  B. 相邻位置(间隔 0.5 m)、**同种子** -> σ_space(0.5 m)
判据:
  σ_MC << σ_space  -> d_corr 可信
  σ_MC ~ σ_space   -> d_corr 被噪声主导,必须增大 samples_per_src
                      或对多次实现取平均后再提 LSP
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snapshot_pipeline import Snapshotter      # noqa

sys.stdout.reconfigure(encoding="utf-8")
SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
AZ = -154.0
KEYS = [("cl_db", "CL dB", 1.0), ("ds_ns", "DS ns", 1.0),
        ("asa_deg", "ASA °", 1.0), ("xpr_db", "XPR dB", 1.0)]
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
UES = [(-380.0, -600.0), (600.0, 260.0), (-270.0, -200.0)]

for nsamp in (2_000_000, 8_000_000):
    print("\n" + "=" * 92)
    print("samples_per_src = %.0e" % nsamp)
    print("=" * 92)
    S = Snapshotter(SCENE, samples=nsamp)
    for el in (25.0, 60.0):
        print("\n仰角 %.0f°" % el)
        print("%-14s %-9s %10s %10s %10s %12s"
              % ("UE", "量", "σ_MC", "σ_空间0.5m", "σ_空间2m", "σMC/σ空间0.5"))
        for ux, uy in UES:
            # A. 同位置换种子
            mc = {k: [] for k, _, _ in KEYS}
            for sd in SEEDS:
                S.cfg["seed"] = sd
                d = S.solve([ux, uy, 1.5], el, AZ)
                g = S.aggregate(d, el, AZ, [ux, uy, 1.5])
                for k, _, _ in KEYS:
                    mc[k].append(float(g[k]))
            # B. 相邻位置,固定种子
            S.cfg["seed"] = 42
            sp05, sp20 = {k: [] for k, _, _ in KEYS}, {k: [] for k, _, _ in KEYS}
            for j in range(8):
                for off, box in ((0.5, sp05), (2.0, sp20)):
                    p = [ux + j * off, uy, 1.5]
                    d = S.solve(p, el, AZ)
                    g = S.aggregate(d, el, AZ, p)
                    for k, _, _ in KEYS:
                        box[k].append(float(g[k]))
            for k, lab, _ in KEYS:
                a = np.std(mc[k])
                # 空间侧用**相邻差分**的标准差/sqrt(2),去掉大尺度趋势
                b = np.std(np.diff(sp05[k])) / np.sqrt(2)
                c = np.std(np.diff(sp20[k])) / np.sqrt(2)
                print("%-14s %-9s %10.3f %10.3f %10.3f %12.2f"
                      % ("(%.0f,%.0f)" % (ux, uy) if k == KEYS[0][0] else "",
                         lab, a, b, c, a / b if b > 0 else np.nan))
    del S

print("""
判读:
  σMC/σ空间0.5m 接近或超过 1  -> lag>0 的 ACF 被 MC 噪声压低,
                                 d_corr 是**下界**,不可直接引用
  明显小于 1(< 0.3)         -> d_corr 可信
""")

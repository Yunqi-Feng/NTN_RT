# -*- coding: utf-8 -*-
"""CL 比 38.811 低 14-17 dB:有多少是"无提取门限"造成的?

我们的 CL = -10log10(所有路径功率之和) - FSPL,不设门限。
38.811 的 CL 来自实测,受接收机动态范围限制(通常 25-30 dB),
弱径收不到。去掉弱径会减少总功率、提高 CL —— 方向正好吻合。

用存盘的 PDP(128 bin,0-1500 ns,bin 内是绝对功率)直接重算:
    CL(DR) = -10log10( sum_{bin: P_bin > P_max * 10^(-DR/10)} P_bin ) - FSPL
⚠️ 这是 **bin 级**门限(bin 宽 11.7 ns),是逐路径门限的近似;
   一个 bin 里有很多条路径,所以它低估了逐路径门限的效果。


【项目索引】
  所属    5. LSP 与 38.811 对比(CL 偏低的原因排查之二:提取门限)
  论文    不出图;CL 差异讨论
  输入    results/elev_sweep/dcorr_el*.npz(用其中存的 PDP 做 bin 级门限)
  输出    只打印
  依赖    ref_38811
  运行    python diag_cl_threshold.py
  状态    已完成
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import ref_38811 as R                                    # noqa

SW = r"E:\SionnaProjects\results\elev_sweep"
C0 = 299792458.0
FSPL = 20 * np.log10(4 * np.pi * 20e3 * 2e9 / C0)
DRS = [20.0, 25.0, 30.0, 40.0, None]

files = sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el"))
print("FSPL(代理 20 km, 2 GHz) = %.2f dB" % FSPL)
print("\n%-7s %-10s" % ("仰角", "动态范围")
      + "%10s %10s %10s %10s" % ("CL dB", "38.811", "差", "保留功率%"))
for fn in files:
    f = np.load(os.path.join(SW, fn))
    el = float(f["elev"])
    pdp = np.asarray(f["pdp"], float)
    los = np.asarray(f["mech_los"]) > 1e-9
    sel = ~los
    ref = R.at("NLOS", "CL_mu", el)
    tot = pdp[sel].sum(1)
    ok = tot > 0
    for dr in DRS:
        q = pdp[sel].copy()
        if dr is not None:
            mx = q.max(1, keepdims=True)
            q = np.where(q >= mx * 10 ** (-dr / 10), q, 0.0)
        s = q.sum(1)
        g = ok & (s > 0)
        cl = -10 * np.log10(s[g]) - FSPL
        keep = 100 * np.mean(s[g] / tot[g])
        print("%-7.0f %-10s %10.2f %10.2f %10.2f %10.1f"
              % (el, "无门限" if dr is None else "%.0f dB" % dr,
                 cl.mean(), ref, cl.mean() - ref, keep))
    print("  " + "-" * 60)
print("""
判读:若 25-30 dB 门限把 CL 抬高 10 dB 以上,则 14-17 dB 的差距
主要是**口径差异**(我们算全部功率、标准受动态范围限制),
而不是"场景缺少近场杂波"。两者的后续处理完全不同。""")

# -*- coding: utf-8 -*-
"""CL 差 14-17 dB:有多少来自"NLOS 群体定义不同"?

已排除:提取门限(20 dB 动态范围保留 96.9-97.6% 功率,CL 只动 0.1 dB)。

剩下的口径问题:两边的 NLOS 不是同一批位置。
  10° 时标准 LOS 概率 28.2% -> 它的 NLOS 覆盖最差的 71.8% 位置
  我们 LOS 占比 6.9%        -> 我们的 NLOS 覆盖 93.1%
多出的约 21% 是标准会判成 LOS 的准通视位置,CL 低,把均值拉下来。

做法:取我们**全部**位置的 CL 分布,按标准的 NLOS 比例取最差那一段
(即 CL 最高的 1-P_LOS 分位),再与标准的 CL 比。
这样两边覆盖的"位置严重程度"对齐了。


【项目索引】
  所属    5. LSP 与 38.811 对比(CL 偏低的原因排查之一:NLOS 群体定义)
  论文    不出图;CL 差异讨论
  输入    results/elev_sweep/dcorr_el*.npz
  输出    只打印
  依赖    ref_38811
  运行    python diag_cl_population.py
  状态    已完成;CL 绝对值仍不可报,只报趋势(见 paper_draft_notes.md)
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import ref_38811 as R                                    # noqa

SW = r"E:\SionnaProjects\results\elev_sweep"
files = sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el"))
print("%-6s %8s %8s %10s %10s %12s %10s %9s"
      % ("仰角", "标准LOS%", "RT LOS%", "RT NLOS均值", "群体对齐后",
         "标准 CL", "原差", "对齐后差"))
for fn in files:
    f = np.load(os.path.join(SW, fn))
    el = float(f["elev"])
    cl = np.asarray(f["cl_db"], float)
    los = np.asarray(f["mech_los"]) > 1e-9
    i = int(np.argmin(np.abs(R.ELEV - el)))
    plos = float(R.LOS_PROB["dense_urban"][i]) / 100.0
    ref = float(R.CL_DB["NLOS"][i])
    raw = cl[~los].mean()
    # 按标准的 NLOS 比例取最差那一段(CL 最高的 1-plos 分位)
    thr = np.quantile(cl, plos)
    aligned = cl[cl >= thr].mean()
    print("%-6.0f %7.1f%% %7.1f%% %10.2f %10.2f %12.2f %10.2f %9.2f"
          % (el, 100 * plos, 100 * los.mean(), raw, aligned, ref,
             raw - ref, aligned - ref))
print("""
注:"群体对齐"只是把位置的严重程度对齐,不改变物理。
若对齐后差距仍有 10 dB 以上,则确实是场景缺少近场杂波
(本场景只有建筑外壳 + 地面材质,树冠是按**地面材质**
 vegetation_ground 建的,没有体散射;车辆、阳台、雨棚、
 街道家具全部缺失)。""")

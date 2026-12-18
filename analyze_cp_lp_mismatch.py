# -*- coding: utf-8 -*-
"""CP -> LP 极化失配的**分布** —— 方案 §8bis.3 ②,gap #3

38.811 在链路预算层对 S 波段手持机固定扣 3 dB 失配。方案预判:
NLOS 时功率主要来自漫散射、漫散射改变极化态,该分布"大概率不以
3 dB 为中心"。

★ 解析结果先行(这一步不需要扫 psi):
  卫星发 RHCP:  f_tx = (1/sqrt2)[1, j]^T
  到达 UE 的场: e = H f_tx          (H 为存盘的 2x2)
  UE 线极化姿态 psi: f_rx = [cos psi, sin psi]^T
  失配系数 m(psi) = |f_rx^T e|^2 / |e|^2
                  = 1/2 + A cos(2psi) + B sin(2psi)
      A = (|e1|^2 - |e2|^2) / (2|e|^2),  B = Re(e1 conj(e2)) / |e|^2
  于是 **对 psi 均匀平均恒为 1/2,即恰好 3.01 dB,与 H 无关**。
  变化的只是**离散度**,完全由 r = sqrt(A^2+B^2) 刻画:
      r = 0   -> 纯圆极化,任意姿态都恰好 3 dB(零离散)
      r = 1/2 -> 纯线极化,最好 0 dB、最坏 -inf
  r 正是到达场的**线偏振度**。失配损耗范围 = [-10lg(1/2+r), -10lg(1/2-r)]。

所以 38.811 的 3 dB 作为**均值是严格正确的**(姿态均匀假设下);
缺的是分布 —— 这才是本节能补的东西。

⚠️ 数据来自轴 B v1,**绕射未开**(v1 的 mech_diffraction 实测为 0)。
   绕射在 NLOS 下占 7.6-23% 功率且会改变极化态,所以 NLOS 的分布
   有待用带绕射的数据复核(需重跑轴 B 并加 --grid)。


【项目索引】
  所属    8. 极化(RHCP 卫星 -> 线极化终端的失配分布)
  论文    fig25_cp_lp_mismatch(make_figures.py 用同一批 v1 数据另画)
  输入    results/axis_b/axis_b_ue_*.npz(轴 B v1,含 225 点微网格的 2 x 2 场)
  输出    只打印
  依赖    无项目内依赖
  运行    python analyze_cp_lp_mismatch.py
  注意    v1 没开 edge_diffraction;NLOS 部分待用 run_axis_b_v2.py --grid 的数据复核(待办)
  状态    LOS 部分可用,NLOS 部分待复核
"""
import os
import sys
import glob
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
B1 = r"E:\SionnaProjects\results\axis_b"
BANDS = [(10, 25), (25, 40), (40, 55), (55, 70), (70, 81)]
F_TX = np.array([1.0, 1j]) / np.sqrt(2.0)        # RHCP


def lin_pol_degree(G):
    """G: [..., 2, 2] -> r(线偏振度) 与 |e|^2"""
    e = np.einsum("...ij,j->...i", G.astype(np.complex128), F_TX)
    p1 = np.abs(e[..., 0]) ** 2
    p2 = np.abs(e[..., 1]) ** 2
    tot = p1 + p2
    ok = tot > 0
    A = np.where(ok, (p1 - p2) / (2 * np.maximum(tot, 1e-300)), np.nan)
    B = np.where(ok, np.real(e[..., 0] * np.conj(e[..., 1]))
                 / np.maximum(tot, 1e-300), np.nan)
    return np.sqrt(A * A + B * B), tot


files = sorted(glob.glob(os.path.join(B1, "axis_b_ue_*.npz")))
print("轴 B v1:%d 个 UE x 341 快照 x 225 微网格点" % len(files))
print("\n%-10s %-6s %10s %10s %10s %10s %10s %10s"
      % ("仰角档", "状态", "样本", "r 中位",
         "最好 dB", "中位 dB", "最坏 dB", "最坏95% dB"))
for lo, hi in BANDS:
    for st in ("LOS", "NLOS"):
        R = []
        for fn in files:
            d = np.load(fn, allow_pickle=True)
            el = np.asarray(d["elev"], float)
            los = np.asarray(d["mech_los"], float) > 1e-9
            m = (el >= lo) & (el < hi) & (los if st == "LOS" else ~los)
            if not m.any():
                continue
            r, tot = lin_pol_degree(np.asarray(d["grid_2x2"])[m])
            R.append(r[np.isfinite(r)].ravel())
        if not R:
            continue
        r = np.concatenate(R)
        if len(r) < 500:
            continue
        rm = float(np.median(r))
        # 失配损耗 [dB]:最好 / 最坏 / 对 psi 均匀的中位
        best = -10 * np.log10(0.5 + rm)
        worst = -10 * np.log10(max(0.5 - rm, 1e-12))
        # m(psi) 的中位数:1/2 + r*cos(u),u 均匀 -> 中位恰为 1/2
        med = -10 * np.log10(0.5)
        r95 = float(np.percentile(r, 95))
        w95 = -10 * np.log10(max(0.5 - r95, 1e-12))
        print("%-10s %-6s %10d %10.3f %10.2f %10.2f %10.2f %10.2f"
              % ("%d-%d°" % (lo, hi), st, len(r), rm, best, med, worst, w95))
print("""
判读:
  * "中位 dB" 恒为 3.01 —— 这是解析结果,姿态均匀下与 H 无关,
    所以 38.811 的 3 dB 作为**均值/中位**是严格正确的
  * r 中位越大,姿态带来的离散越大。r -> 0 表示到达场仍近似圆极化
  * "最坏 95%" 是 r 的 95 分位对应的最坏姿态损耗,
    这是链路预算真正该关心的尾部
""")

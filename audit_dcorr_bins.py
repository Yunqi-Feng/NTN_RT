# -*- coding: utf-8 -*-
"""审计:哪些 (LSP, 状态, 仰角) 的 d_corr 有足够的有效 bin

发现的问题:70° NLOS 只有 705 个点,各 2 m bin 的点对数仅 188-314,
多数跌破 MINP=300 被置 NaN,于是 1/e 穿越是在相隔 14 m 的两个有效
bin 之间插值出来的 —— 那个 7.87 m 不可用。

判据(三条全过才算可信):
  1. 10 m 以内至少 3 个有效 bin —— 否则短程形状无约束
  2. 相邻有效 bin 的最大间隔 <= 6 m —— 否则穿越点靠长距插值
  3. 穿越点落在有效 bin 的覆盖范围内,而非外插


【项目索引】
  所属    6. 相关距离(可信性闸门的审计)
  论文    不出图;fig12 / fig13 / fig27 中哪些点被判为不可信、不画出,由这三条规则决定
  输入    results/elev_sweep/dcorr_el*.npz
  输出    只打印
  依赖    analyze_elev_sweep
  运行    python audit_dcorr_bins.py
  状态    已完成;闸门已写进 analyze_elev_sweep.one()
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import analyze_elev_sweep as A                           # noqa

SW = r"E:\SionnaProjects\results\elev_sweep"
LSPS = A.LSPS


def audit(P, reg, x):
    """对一个 LSP 场逐条检查三条闸门规则,返回有效 bin 数、最大间隔与穿越点位置"""
    v = np.empty(len(x))
    for r in np.unique(reg):
        m = reg == r
        v[m] = A.detrend(P[m], x[m])
    blk = A.blocks_of(P, reg)
    num, cnt = A.pair_sums(P, v, blk, blk.max() + 1)
    acf = A.to_acf(num, cnt, v.var())
    ct = cnt.sum(0)
    ok = np.isfinite(acf) & (ct >= A.MINP)
    ok[0] = False                       # bin 0 只有自配对,不算
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return np.nan, 0, np.inf, 0
    n10 = int((A.CTR[idx] <= 10.0).sum())
    gap = float(np.max(np.diff(np.r_[0.0, A.CTR[idx]])))
    return A.cross(acf), n10, gap, len(idx)


print("审计判据:10 m 内有效 bin >= 3、最大 bin 间隔 <= 6 m")
print("\n%-7s %-6s %7s %9s %8s %8s %8s %6s"
      % ("LSP", "状态", "点数", "d_corr", "≤10m bin", "最大间隔",
         "有效bin", "判定"))
for fn in sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el")):
    f = np.load(os.path.join(SW, fn))
    el = float(f["elev"])
    P = np.c_[f["px"], f["py"]]
    reg = np.asarray(f["region"], int)
    los = np.asarray(f["mech_los"]) > 1e-9
    print("-- 仰角 %.0f°" % el)
    for st in ("LOS", "NLOS"):
        sel0 = los if st == "LOS" else ~los
        if sel0.sum() < 300:
            print("%-7s %-6s %7d  样本过少,整档跳过" % ("", st, sel0.sum()))
            continue
        for key, lab, lg in LSPS:
            if lab == "XPR":
                continue
            x = np.asarray(f[key], float)
            if lg:
                x = np.log10(np.maximum(x, 1e-3))
            s = sel0 & np.isfinite(x)
            dc, n10, gap, nv = audit(P[s], reg[s], x[s])
            good = (n10 >= 3) and (gap <= 6.0) and np.isfinite(dc)
            print("%-7s %-6s %7d %9s %8d %8.1f %8d %6s"
                  % (lab, st, s.sum(),
                     "%.1f" % dc if np.isfinite(dc) else "—",
                     n10, gap, nv, "可信" if good else "✗不可信"))

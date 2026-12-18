# -*- coding: utf-8 -*-
"""簇内扩展 vs 38.811 的 cluster DS / ASA / ZSA

38.811 Table 6.7.2-1a/2a(dense urban S 波段)给:
    cluster DS  = 3.9 ns
    cluster ASA = 11° (LOS) / 15° (NLOS)
    cluster ZSA = 7°

⚠️ **循环论证风险**:cluster_tracking.py 正是用这三个值作归一化尺度,
   归并半径 r_assign = 2.5。所以簇内扩展的上界被算法约束在约
   2.5 x 尺度。判读规则:
     * 实测落在 2.0-2.5 倍尺度附近 -> 由算法决定,无信息量
     * 实测明显低于该上界 -> 簇本身比归并半径紧,数值是信息
   本脚本同时report实测值与"算法上界"的比值,让读者自己判断。


【项目索引】
  所属    5. LSP 与 38.811 对比(簇内扩展 c_DS / c_ASA / c_ZSA)
  论文    簇参数对比(38.811 给 c_DS 3.9 ns,c_ASA 11°/15°,c_ZSA 7°)
  输入    results/axis_b2/b2_ue*_coarse.npz(轴 B v2 在线聚类得到的簇参数)
  输出    只打印
  依赖    无项目内依赖
  运行    python analyze_cluster_params.py
  注意    簇内扩展的上界由聚类算法的归并半径决定,见上文判读规则;
          簇数本身对聚类算法敏感,见 compare_clustering.py
  状态    已完成
"""
import os
import sys
import glob
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
B2 = r"E:\SionnaProjects\results\axis_b2"
REF = dict(DS=3.9, ASA_LOS=11.0, ASA_NLOS=15.0, ZSA=7.0)
R_ASSIGN = 2.5
BANDS = [(10, 25), (25, 40), (40, 55), (55, 70), (70, 81)]
P_STRONG = 0.01

files = sorted(glob.glob(os.path.join(B2, "b2_ue*_coarse.npz")))
if not files:
    print("没有轴 B v2 的 coarse 数据")
    sys.exit(0)
D = [np.load(f, allow_pickle=True) for f in files]
print("轴 B v2:%d 个 UE x %d 快照" % (len(D), len(D[0]["elev"])))
print("聚类归一化尺度 = 38.811 的簇内扩展,归并半径 %.1f" % R_ASSIGN)
print("\n%-10s %-6s %11s %11s %11s %11s %11s %11s"
      % ("仰角档", "状态", "簇内DS ns", "标准/上界",
         "簇内ASA °", "标准/上界", "簇内ZSA °", "标准/上界"))
for lo, hi in BANDS:
    for st in ("LOS", "NLOS"):
        ds, asa, zsa, n = [], [], [], 0
        for d in D:
            el = np.asarray(d["elev"], float)
            los = np.asarray(d["mech_los"], float) > 1e-9
            m = (el >= lo) & (el < hi) & (los if st == "LOS" else ~los)
            if not m.any():
                continue
            cp = np.asarray(d["cl_params"], float)[m]      # [k, 128, 7]
            pf = cp[:, :, 3]
            sel = np.isfinite(pf) & (pf >= P_STRONG)       # 只看显著簇
            ds.append(cp[:, :, 4][sel])
            asa.append(cp[:, :, 5][sel])
            zsa.append(cp[:, :, 6][sel])
            n += int(sel.sum())
        if n < 50:
            continue
        ds = np.concatenate(ds); asa = np.concatenate(asa)
        zsa = np.concatenate(zsa)
        ra = REF["ASA_LOS"] if st == "LOS" else REF["ASA_NLOS"]
        print("%-10s %-6s %11.2f %11s %11.2f %11s %11.2f %11s"
              % ("%d-%d°" % (lo, hi), st,
                 np.nanmedian(ds),
                 "%.1f / %.1f" % (REF["DS"], R_ASSIGN * REF["DS"]),
                 np.nanmedian(asa), "%.0f / %.1f" % (ra, R_ASSIGN * ra),
                 np.nanmedian(zsa),
                 "%.0f / %.1f" % (REF["ZSA"], R_ASSIGN * REF["ZSA"])))
print("\n★ LOS 态上一表的中位数为 0,是因为显著簇中过半是**单径簇**"
      "(LOS 直射径本身,簇内扩展按定义为零)。")
print("%-10s %-6s %10s %12s %12s %12s"
      % ("仰角档", "状态", "单径簇%", "多径簇 DS", "多径簇 ASA",
         "多径簇 ZSA"))
for lo, hi in BANDS:
    for st in ("LOS", "NLOS"):
        ds, asa, zsa, n1, n = [], [], [], 0, 0
        for d in D:
            el = np.asarray(d["elev"], float)
            los = np.asarray(d["mech_los"], float) > 1e-9
            m = (el >= lo) & (el < hi) & (los if st == "LOS" else ~los)
            if not m.any():
                continue
            cp = np.asarray(d["cl_params"], float)[m]
            pf = cp[:, :, 3]
            sel = np.isfinite(pf) & (pf >= P_STRONG)
            dv = cp[:, :, 4][sel]
            single = dv <= 1e-9          # 单径簇:簇内 DS 恰为 0
            n1 += int(single.sum())
            n += int(sel.sum())
            ds.append(dv[~single])
            asa.append(cp[:, :, 5][sel][~single])
            zsa.append(cp[:, :, 6][sel][~single])
        if n < 50:
            continue
        dsc = np.concatenate(ds)
        if len(dsc) < 20:
            print("%-10s %-6s %9.0f%% %12s"
                  % ("%d-%d°" % (lo, hi), st, 100 * n1 / n,
                     "多径簇仅 %d 个" % len(dsc)))
            continue
        print("%-10s %-6s %9.0f%% %12.2f %12.2f %12.2f"
              % ("%d-%d°" % (lo, hi), st, 100 * n1 / n, np.nanmedian(dsc),
                 np.nanmedian(np.concatenate(asa)),
                 np.nanmedian(np.concatenate(zsa))))

print("\n%-10s %-6s %11s %11s %11s   (实测 / 算法上界)"
      % ("仰角档", "状态", "DS 占上界", "ASA 占上界", "ZSA 占上界"))
for lo, hi in BANDS:
    for st in ("LOS", "NLOS"):
        ds, asa, zsa, n = [], [], [], 0
        for d in D:
            el = np.asarray(d["elev"], float)
            los = np.asarray(d["mech_los"], float) > 1e-9
            m = (el >= lo) & (el < hi) & (los if st == "LOS" else ~los)
            if not m.any():
                continue
            cp = np.asarray(d["cl_params"], float)[m]
            pf = cp[:, :, 3]
            sel = np.isfinite(pf) & (pf >= P_STRONG)
            ds.append(cp[:, :, 4][sel]); asa.append(cp[:, :, 5][sel])
            zsa.append(cp[:, :, 6][sel]); n += int(sel.sum())
        if n < 50:
            continue
        ra = REF["ASA_LOS"] if st == "LOS" else REF["ASA_NLOS"]
        print("%-10s %-6s %10.0f%% %10.0f%% %10.0f%%"
              % ("%d-%d°" % (lo, hi), st,
                 100 * np.nanmedian(np.concatenate(ds))
                 / (R_ASSIGN * REF["DS"]),
                 100 * np.nanmedian(np.concatenate(asa)) / (R_ASSIGN * ra),
                 100 * np.nanmedian(np.concatenate(zsa))
                 / (R_ASSIGN * REF["ZSA"])))
print("""
判读:占上界比例若普遍 < 50%,说明簇比归并半径紧得多,实测值有信息;
若接近 100%,则是算法在决定,不能当作对标准的检验。""")

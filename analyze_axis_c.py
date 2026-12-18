# -*- coding: utf-8 -*-
"""轴 C 分析:方位依赖 —— LOS 概率、d_corr、以及"方位无关"是否成立

场景是规则矩形路网,主导街道走向 66° 与 156°(diag_street_orient.py)。
方位取 21/66/111/156°:66 与 156 沿街,21 与 111 为对角。
第 5 个方位 -154°(≡26°)从现有仰角扫描**按坐标取同一批点**白送。

三个问题:
  1. LOS 概率的方位依赖有多大 —— 最可能改结论的一项。若沿街方位的
     LOS 占比显著高于对角,则此前"10° 时 RT 比标准低 4.11 倍"需要
     改成方位平均值。
  2. d_corr 是否方位无关 —— 若五个方位落在彼此 bootstrap CI 内,
     则仰角依赖结论(DS 平、ZSA U 形、CL 单调)方位无关。
  3. 仰角趋势的**形状**是否方位不变 —— 逐方位核对单调性/U 形。

★ "方位无关"必须有置信区间,不能靠眼看几个数接近。做法:把方位当作
  bootstrap 的外层块(区域 x 象限 = 8 块,再按方位重采样),给出
  跨方位散布与块内散布的比值。


【项目索引】
  所属    4. LOS 概率与方位依赖(轴 C 的分析)
  论文    方位依赖一节;fig26_azimuth_ratio 的数据由 make_figures.py 另算
  输入    results/axis_c/c_az*_el*.npz;results/elev_sweep/dcorr_el*.npz(-154° 参照)
  输出    只打印
  依赖    analyze_elev_sweep(d_corr 估计与可信性闸门)、ref_38811
  运行    python analyze_axis_c.py
  状态    已完成
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import ref_38811 as R                                       # noqa
from analyze_elev_sweep import one, LSPS                     # noqa

AC = r"E:\SionnaProjects\results\axis_c"
SW = r"E:\SionnaProjects\results\elev_sweep"
ELEVS = [10.0, 30.0, 50.0, 70.0]
STREET = (66.0, 156.0)


def kind(az):
    """方位相对主导街道走向的性质(街道峡谷 180° 对称)"""
    d = min(min(abs((az - s) % 180.0), 180.0 - abs((az - s) % 180.0))
            for s in STREET)
    return "沿街" if d < 25 else ("对角" if d > 35 else "斜交"), d


def load_c(az, el):
    """读轴 C 某 (方位, 仰角) 的结果;文件不存在返回 None"""
    fn = os.path.join(AC, "c_az%03.0f_el%02.0f.npz" % (az % 360, el))
    return np.load(fn) if os.path.exists(fn) else None


def load_free(el, ref_xy):
    """从现有 -154° 扫描里按**坐标**取出与轴 C 相同的点"""
    fn = os.path.join(SW, "dcorr_el%02.0f.npz" % el)
    if not os.path.exists(fn):
        return None
    f = np.load(fn)
    key = {(round(x, 3), round(y, 3)): i
           for i, (x, y) in enumerate(zip(f["px"], f["py"]))}
    idx = [key.get((round(x, 3), round(y, 3))) for x, y in ref_xy]
    if any(i is None for i in idx):
        return None
    idx = np.array(idx)
    return {k: (np.asarray(f[k])[idx] if np.asarray(f[k]).shape[:1]
                == f["px"].shape else f[k]) for k in f.files}


# 先拿到轴 C 的点序(任一已完成文件即可)
ref = None
for el in ELEVS:
    for az in (21.0, 66.0, 111.0, 156.0):
        d = load_c(az, el)
        if d is not None:
            ref = np.c_[d["px"], d["py"]]
            break
    if ref is not None:
        break
if ref is None:
    print("轴 C 还没有任何输出")
    sys.exit(0)

# 10/30° 有 9 个方位(含白送的 -154°);50/70° 只有 5 个
AZS = [21.0, 66.0, 111.0, 156.0, 201.0, 246.0, 291.0, 336.0, -154.0]
DATA = {}
for az in AZS:
    for el in ELEVS:
        d = load_c(az, el) if az > -100 else load_free(el, ref)
        if d is not None:
            DATA[(az, el)] = d

print("已有组合 %d / %d" % (len(DATA), len(AZS) * len(ELEVS)))
print("方位性质(主导街道走向 %.0f° 与 %.0f°):" % STREET)
for az in AZS:
    k, dd = kind(az)
    print("  %7.0f°  距最近街道走向 %4.0f°  %s" % (az, dd, k))

# ---------------- 1) LOS 概率 ----------------
print("\n" + "=" * 96)
print("1) LOS 概率的方位依赖")
print("=" * 96)
print("%-9s %-6s" % ("方位", "性质")
      + "".join("%10s" % ("%.0f°" % e) for e in ELEVS))
for az in AZS:
    row = []
    for el in ELEVS:
        d = DATA.get((az, el))
        row.append(100 * float((np.asarray(d["mech_los"]) > 1e-9).mean())
                   if d is not None else np.nan)
    print("%-9.0f %-6s" % (az, kind(az)[0])
          + "".join("%9.1f%%" % v if np.isfinite(v) else "%10s" % "—"
                    for v in row))
row = []
for el in ELEVS:
    v = [100 * float((np.asarray(DATA[(a, el)]["mech_los"]) > 1e-9).mean())
         for a in AZS if (a, el) in DATA]
    row.append((np.mean(v), np.min(v), np.max(v)) if v else None)
print("%-9s %-6s" % ("方位平均", "")
      + "".join("%9.1f%%" % r[0] if r else "%10s" % "—" for r in row))
print("%-9s %-6s" % ("  极差", "")
      + "".join("%9.1f%%" % (r[2] - r[1]) if r else "%10s" % "—"
                for r in row))
print("%-9s %-6s" % ("38.811", "")
      + "".join("%9.1f%%" % R.LOS_PROB["dense_urban"][
          int(np.argmin(np.abs(R.ELEV - e)))] for e in ELEVS))
print("%-9s %-6s" % ("标准/平均", "")
      + "".join("%9.2fx" % (R.LOS_PROB["dense_urban"][
          int(np.argmin(np.abs(R.ELEV - e)))] / r[0]) if r and r[0] > 0
          else "%10s" % "—" for e, r in zip(ELEVS, row)))

# ---------------- 2) d_corr 的方位依赖 ----------------
print("\n" + "=" * 96)
print("2) d_corr [m] 的方位依赖")
print("=" * 96)
print("""  ★ 状态按仰角选:低仰角用 NLOS、高仰角用 LOS。原因是可信性闸门 ——
     2000 点在 70° 时 NLOS 只剩约 480 个,各 2 m bin 的点对数跌破
     MINP,1/e 穿越变成跨十几米的插值(实测 70° NLOS 给出 21.4 m,
     而同方位完整 3000 点给 7.9 m,两者都不可用)。
     analyze_elev_sweep.one() 已内置闸门,不可信的格子返回 NaN。""")
ST_BY_EL = {10.0: "NLOS", 30.0: "NLOS", 50.0: "LOS", 70.0: "LOS"}
for key, lab, lg in LSPS:
    if lab == "XPR":
        continue
    print("\n  %s" % lab)
    print("  %-9s %-6s" % ("方位", "性质")
          + "".join("%16s" % ("%.0f° %s" % (e, ST_BY_EL[e]))
                    for e in ELEVS))
    per_el = {e: [] for e in ELEVS}
    for az in AZS:
        line = "  %-9.0f %-6s" % (az, kind(az)[0])
        for el in ELEVS:
            d = DATA.get((az, el))
            if d is None:
                line += "%16s" % "—"
                continue
            x = np.asarray(d[key], float)
            if lg:
                x = np.log10(np.maximum(x, 1e-3))
            _los = np.asarray(d["mech_los"]) > 1e-9
            sel = (_los if ST_BY_EL[el] == "LOS" else ~_los)                 & np.isfinite(x)
            if sel.sum() < 400:
                line += "%16s" % ("样本%d" % sel.sum())
                continue
            P = np.c_[d["px"], d["py"]][sel]
            reg = np.asarray(d["region"], int)[sel]
            dc, lo, hi, _, _, _ = one(P, reg, x[sel])
            per_el[el].append(dc)
            line += "%16s" % ("%.1f (%.0f-%.0f)" % (dc, lo, hi))
        print(line)
    # 跨方位散布 vs 块内 CI 宽度
    line = "  %-16s" % "跨方位 极差/中位"
    for el in ELEVS:
        v = [x for x in per_el[el] if np.isfinite(x)]
        line += "%16s" % ("%.0f%%" % (100 * (max(v) - min(v))
                                      / np.median(v)) if len(v) > 1
                          else "—")
    print(line)

print("""
判读:
  * 若"跨方位 极差/中位"小于各自 bootstrap CI 的相对宽度,
    则方位依赖不显著 -> 仰角依赖结论方位无关。
  * 若沿街方位的 LOS 概率显著高于对角,则此前报的"10° 低 4.11 倍"
    需改为方位平均值;而 26° 恰是近对角方位,原值是偏悲观的一端。""")

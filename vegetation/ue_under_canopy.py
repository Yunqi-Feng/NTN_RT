# -*- coding: utf-8 -*-
"""哪些 UE 落在树冠下
树位置:map_10.osm 的 natural=tree 节点(7471 棵)。冠幅 OSM 没有记录,
所以冠半径 R 作为假设扫一组值,而不是当成已知量。
A. 俯视:UE 水平位置在某棵树的冠半径内
B. 沿卫星方向:UE->卫星的射线穿过树冠球(方位 -154 度,与仰角主扫一致)

树冠模型(B 部分):球形,球心高 0.65 x 树高,半径 R;树高无标签时取
有标签者的中位数。射线与球相交的判据:球心到射线的垂距 < R 且球心在
UE 前方;穿过的弦长 = 2 sqrt(R^2 - 垂距^2),多棵树累加。

注意:B 部分不管建筑遮挡,统计的是所有 UE 的射线;"对建筑为 LOS 的
射线里有多少穿过树冠"见 foliage_preassess.py。这里用的是 OSM 树,后来
官方清单下载后,foliage_preassess.py 改用了官方数据。

2026-11 的结论:两个现有测量区只有 4-5 棵/公顷,俯视在树冠下的 UE 只占 1-6%。

【项目索引】
  所属    10. 植被(哪些 UE 受树影响)
  论文    不出图;支撑 "现有测量区植被影响很小" 的说明
  输入    osm/osm/map_10.osm(树节点)
          xml/Paris1/meshes/map_10_osm_buildings-roof.ply(自检:树不应在楼内)
          results/elev_sweep/dcorr_el30.npz(仰角扫描的 3000 个 UE:px, py, region)
          results/axis_b2/b2_ue*_coarse.npz(轴 B 过境 UE 的位置)
  输出    results/vegetation/ue_canopy.npz
            px, py, region     UE 坐标与所属区域
            d_nearest_tree     每个 UE 到最近树的水平距离 [m]
            tree_x/y/h         树的场景坐标与(补全后的)高度
            R{3,4,5}_el{仰角}  每个 UE 沿卫星方向穿过树冠的总弦长 [m]
  依赖    run_elev_sweep.read_ply
  运行    python vegetation/ue_under_canopy.py
  状态    2026-11 从临时目录移入项目,代码未改动
"""
import glob, os, re, sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "E:/SionnaProjects")
from run_elev_sweep import read_ply

LAT0 = 0.5 * (48.85466003417969 + 48.87255859375)
LON0 = 0.5 * (2.309959888458252 + 2.3377699851989746)
MD = 6378137.0 * np.pi / 180.0
CL = np.cos(np.radians(LAT0))

root = ET.parse("E:/SionnaProjects/osm/osm/map_10.osm").getroot()
T, Hh, Cc = [], [], []
for n in root.iter("node"):
    t = {x.get("k"): x.get("v") for x in n.findall("tag")}
    if t.get("natural") != "tree":
        continue
    T.append(((float(n.get("lon")) - LON0) * MD * CL, (float(n.get("lat")) - LAT0) * MD))
    m = re.match(r"\s*([0-9.]+)", t.get("height", "")); Hh.append(float(m.group(1)) if m else np.nan)
    m = re.match(r"\s*([0-9.]+)", t.get("circumference", "")); Cc.append(float(m.group(1)) if m else np.nan)
T, Hh, Cc = np.array(T), np.array(Hh), np.array(Cc)
print("树 %d 棵;场景坐标范围 x %.0f..%.0f, y %.0f..%.0f" % (len(T), T[:,0].min(), T[:,0].max(), T[:,1].min(), T[:,1].max()))
h = Hh[np.isfinite(Hh) & (Hh > 0)]; c = Cc[np.isfinite(Cc) & (Cc > 0)]
print("有高度标签的 %d 棵:中位 %.0f m,10-90%% %.0f-%.0f m" % (len(h), np.median(h), np.percentile(h,10), np.percentile(h,90)))
print("有胸围标签的 %d 棵:中位 %.2f(单位按标签原值),10-90%% %.2f-%.2f" % (len(c), np.median(c), np.percentile(c,10), np.percentile(c,90)))

# 投影自检:树干不应落在建筑内
V, F = read_ply("E:/SionnaProjects/xml/Paris1/meshes/map_10_osm_buildings-roof.ply")
TR = V[np.array([f[:3] for f in F if len(f) >= 3])][:, :, :2]
tt = cKDTree(TR.mean(1))
def inside(p):
    """点 p(xy)是否落在某个屋顶三角形的投影内(重心坐标法)"""
    for j in tt.query_ball_point(p, 60.0):
        a, b, cc = TR[j]; v0, v1, v2 = cc - a, b - a, p - a
        d00, d01, d11, d20, d21 = v0@v0, v0@v1, v1@v1, v2@v0, v2@v1
        den = d00*d11 - d01*d01
        if abs(den) < 1e-12: continue
        u = (d11*d20 - d01*d21)/den; v = (d00*d21 - d01*d20)/den
        if u >= 0 and v >= 0 and u + v <= 1: return True
    return False
ins = np.array([inside(p) for p in T])
print("[自检] 落在建筑屋顶投影内的树:%d 棵(%.1f%%),应当很小" % (ins.sum(), 100*ins.mean()))

d = np.load("E:/SionnaProjects/results/elev_sweep/dcorr_el30.npz")
UE = np.c_[d["px"], d["py"]]; reg = np.asarray(d["region"], int)
PB = []
for fn in sorted(glob.glob("E:/SionnaProjects/results/axis_b2/b2_ue*_coarse.npz")):
    PB.append(np.load(fn)["ue"][:2])
PB = np.array(PB)
tree = cKDTree(T)
print("\n测量区内的树:", " ".join("区%d %d 棵(%.0f 棵/公顷)" % (r, np.sum((np.abs(T[:,0]-UE[reg==r,0].mean())<200)&(np.abs(T[:,1]-UE[reg==r,1].mean())<200)),
      np.sum((np.abs(T[:,0]-UE[reg==r,0].mean())<200)&(np.abs(T[:,1]-UE[reg==r,1].mean())<200))/16.0) for r in (0,1)))

print("\nA. 俯视:UE 在冠半径 R 以内的比例")
print("%-8s %10s %8s %8s %12s" % ("R [m]", "全部3000", "区0", "区1", "过境15个UE"))
dn, _ = tree.query(UE); db, _ = tree.query(PB)
for R in (2.0, 3.0, 4.0, 5.0, 6.0):
    print("%-8.0f %9.1f%% %7.1f%% %7.1f%% %9d 个" % (R, 100*np.mean(dn<=R), 100*np.mean(dn[reg==0]<=R), 100*np.mean(dn[reg==1]<=R), int(np.sum(db<=R))))
print("UE 到最近一棵树的距离:中位 %.1f m,25-75%% %.1f-%.1f m" % (np.median(dn), np.percentile(dn,25), np.percentile(dn,75)))

print("\nB. 沿卫星方向(方位 -154 度):射线穿过树冠的 UE 比例 / 穿过者的弦长中位 [m]")
print("   树冠取球,球心高 = 0.65 x 树高,半径 R;树高无标签时取有标签者的中位 %.0f m" % np.median(h))
HT = np.where(np.isfinite(Hh) & (Hh > 0), Hh, np.median(h))
ELS = [10, 20, 30, 40, 50, 60, 70, 80]
az = np.radians(-154.0)
out = {}
for R in (3.0, 4.0, 5.0):
    row = []
    for el in ELS:
        e = np.radians(el); dv = np.array([np.cos(e)*np.cos(az), np.cos(e)*np.sin(az), np.sin(e)])   # 指向卫星的单位向量
        # 只需检查水平距离 rmax 以内的树:再远的树,射线到达时已高于最高树冠
        rmax = (0.65*HT.max() + R) / np.tan(e) + R + 1.0
        L = np.zeros(len(UE))
        for i, p in enumerate(UE):
            jj = tree.query_ball_point(p, rmax)
            if not jj: continue
            cz = 0.65 * HT[jj]                    # 树冠球心高度
            w = np.c_[T[jj] - p, cz - 1.5]        # UE(高 1.5 m)指向球心的向量
            tpar = w @ dv                         # 球心在射线方向上的投影长度
            perp2 = (w * w).sum(1) - tpar**2      # 球心到射线的垂距平方
            ok = (tpar > 0) & (perp2 < R*R)       # 球心在前方且射线穿过球
            if ok.any(): L[i] = np.sum(2*np.sqrt(R*R - perp2[ok]))
        row.append((100*np.mean(L > 0), np.median(L[L > 0]) if (L > 0).any() else 0.0))
        out["R%d_el%d" % (R, el)] = L
    print("   R=%.0f m  " % R + "  ".join("%2d°: %4.1f%%/%4.1f" % (el, a, b) for el, (a, b) in zip(ELS, row)))
np.savez_compressed("E:/SionnaProjects/results/vegetation/ue_canopy.npz", px=UE[:,0], py=UE[:,1], region=reg,
                    d_nearest_tree=dn, tree_x=T[:,0], tree_y=T[:,1], tree_h=HT, **out)
print("\n已存 E:/SionnaProjects/results/vegetation/ue_canopy.npz")

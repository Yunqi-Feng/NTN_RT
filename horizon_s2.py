# -*- coding: utf-8 -*-
"""S2 场景(BD TOPO 楼高 + LiDAR 屋顶)上的几何地平线 LOS:正式扫描点集、720 个方位

目的
  1. 用正式扫描的 73 个射线追踪格子(8 方位 × 10–80° + 90°,S2)逐点校验几何判据。
     horizon_los.py 当初是在 S0 网格和轴 C 上校验的(中位一致 99.6%),换了场景要重新验证。
  2. 算 0.5° 间隔 720 个方位的 P_LOS(θ, φ),看 8 个方位的平均和 720 个方位的平均差多少,
     也就是正式扫描的方位抽样误差。
  3. 输出稠密曲面,替代 fig10(原来是 S0 网格、轴 C 点集)。

做法与 horizon_los.py 完全相同(同一个 horizon() 和 los_from_horizon()),只换遮挡网格:
  S2 XML 里的 bdtopo_walls、bdtopo_roofs、bdtopo_roofs_lidar 三个建筑网格。地面类网格
  (道路、植被面、水面、Plane)都在 z ≈ 0,不遮挡 10° 以上的卫星,不读。树冠在正式扫描里
  是后处理衰减,不改变 LOS 判定,这里也不考虑。
  UE 高 1.5 m,与 run_formal_sweep.py 相同;点集为验证点集每区前 1000 点。

【项目索引】
  所属    4. LOS 概率(纯几何引擎,S2 场景)
  论文    fig10_los_surface(经 formal_figdata.py -> gen_matlab.py)
  输入    xml/Paris1_bdtopo_s2/meshes/bdtopo_{walls,roofs,roofs_lidar}.ply、
          results/formal/S2_s42_az*_el*.npz(校验参照与点集)
  输出    results/horizon_s2/horizon.npz(每点每方位 bin 的地平线仰角)、
          results/horizon_s2/los_surface.npz(R1+R2 与 R3 的 P_LOS(θ, φ))、
          results/horizon_s2/report.txt
  依赖    horizon_los(horizon、los_from_horizon、N_AZ)、run_elev_sweep.read_ply、analyze_formal_sweep
  运行    python horizon_s2.py            # 算地平线(CPU,约 10–30 min)+ 校验 + 曲面
          python horizon_s2.py --reuse    # 已有 horizon.npz 时只做校验与曲面
  状态    在用
"""
import os
import sys
import time
import argparse
import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_elev_sweep import read_ply                            # noqa
import horizon_los as H0                                       # noqa
import analyze_formal_sweep as A                               # noqa

ROOT = r"E:\SionnaProjects"
MESH = os.path.join(ROOT, "xml", "Paris1_bdtopo_s2", "meshes")
PLYS = ["bdtopo_walls.ply", "bdtopo_roofs.ply", "bdtopo_roofs_lidar.ply"]
OUT = os.path.join(ROOT, "results", "horizon_s2")
EL9 = [10, 20, 30, 40, 50, 60, 70, 80, 90]


def edges():
    """S2 三个建筑网格的三角棱边(格式同 horizon_los.roof_edges)"""
    Aa, Bb = [], []
    for nm in PLYS:
        V, F = read_ply(os.path.join(MESH, nm))
        T = V[np.array([f[:3] for f in F if len(f) >= 3])]
        Aa.append(np.concatenate([T[:, 0], T[:, 1], T[:, 2]]))
        Bb.append(np.concatenate([T[:, 1], T[:, 2], T[:, 0]]))
    Aa = np.vstack(Aa); Bb = np.vstack(Bb)
    return Aa, Bb, 0.5 * (Aa[:, :2] + Bb[:, :2])


def compute():
    f = A.load("S2", 42, A.AZ_REF, 10)
    UE = np.c_[f["px"], f["py"], np.full(len(f["px"]), H0.UE_Z)]
    a, b, mid = edges()
    print("棱边 %d 条;UE %d 个;方位 bin %d" % (len(a), len(UE), H0.N_AZ), flush=True)
    tree = cKDTree(mid)
    Hm = np.zeros((len(UE), H0.N_AZ), np.float32)
    t0 = time.time()
    for i0 in range(0, len(UE), 100):
        Hm[i0:i0 + 100] = H0.horizon(UE[i0:i0 + 100], a, b, tree)
        el = time.time() - t0
        print("  %4d/%d  %.1f min(剩约 %.1f min)" % (i0 + 100, len(UE), el / 60,
                                                    el / (i0 + 100) * (len(UE) - i0 - 100) / 60), flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "horizon.npz"), px=UE[:, 0], py=UE[:, 1],
                        region=f["region"], H=Hm, n_az=H0.N_AZ, ue_z=H0.UE_Z,
                        r_max=H0.R_MAX, plys=np.array(PLYS))
    return Hm


def report(Hm):
    lines = []

    def pr(s=""):
        print(s, flush=True)
        lines.append(s)

    Hm = np.asarray(Hm, float)
    f0 = A.load("S2", 42, A.AZ_REF, 10)
    reg = f0["region"]
    g12, g3 = np.isin(reg, (0, 1)), reg == 2

    pr("S2 几何地平线 LOS(bdtopo_walls + roofs + roofs_lidar),正式扫描点集 3000 点,720 方位 bin")
    pr("\n1. 与射线追踪逐点比对(正式扫描 S2 种子 42 的 mech_los)")
    pr("%-6s %-5s %9s %9s %9s %10s %10s" % ("方位", "仰角", "RT LOS%", "几何 LOS%", "一致%",
                                             "RT是几何否", "几何是RT否"))
    agr = []
    for el in EL9:
        for az in ([A.AZ_REF] if el == 90 else A.AZIMS):
            f = A.load("S2", 42, az, el)
            rt = A.los_of(f)
            g = H0.los_from_horizon(Hm, el, az)
            same = 100 * np.mean(rt == g)
            agr.append(same)
            pr("%-6d %-5d %8.2f%% %8.2f%% %8.2f%% %10d %10d"
               % (az, el, 100 * rt.mean(), 100 * g.mean(), same, int(np.sum(rt & ~g)), int(np.sum(g & ~rt))))
    agr = np.array(agr)
    pr("\n逐点一致率:中位 %.2f%%,均值 %.2f%%,最低 %.2f%%(%d 个格子)"
       % (np.median(agr), agr.mean(), agr.min(), len(agr)))

    # 曲面
    els = np.arange(1.0, 90.01, 1.0)
    azs = np.arange(0.0, 360.0, 360.0 / H0.N_AZ)
    P12 = np.zeros((len(els), H0.N_AZ), np.float32)
    P3 = np.zeros_like(P12)
    for j in range(H0.N_AZ):
        P12[:, j] = 100 * np.mean(els[:, None] > Hm[None, g12, j], axis=1)
        P3[:, j] = 100 * np.mean(els[:, None] > Hm[None, g3, j], axis=1)
    np.savez_compressed(os.path.join(OUT, "los_surface.npz"), elev=els, azim=azs, P=P12, P_r3=P3)

    pr("\n2. 方位抽样:8 个方位的平均 vs 720 个方位的平均(R1+R2,P_LOS [%])")
    pr("   几何法两列用同一个判据,差值只反映方位抽样;RT 列是正式扫描的 8 方位平均")
    pr("%-6s %10s %10s %8s %10s %12s %12s" % ("仰角", "几何 720", "几何 8", "差", "RT 8",
                                              "720 方位最小", "720 方位最大"))
    for el in EL9[:-1]:
        i = int(np.argmin(np.abs(els - el)))
        g8 = np.mean([100 * H0.los_from_horizon(Hm[g12], el, az).mean() for az in A.AZIMS])
        rt8 = np.mean([100 * A.los_of(A.load("S2", 42, az, el))[g12].mean() for az in A.AZIMS])
        pr("%-6d %9.1f%% %9.1f%% %+7.1f %9.1f%% %11.1f%% %11.1f%%"
           % (el, P12[i].mean(), g8, g8 - P12[i].mean(), rt8, P12[i].min(), P12[i].max()))
    pr("\n   R3 同样比较:")
    for el in EL9[:-1]:
        i = int(np.argmin(np.abs(els - el)))
        g8 = np.mean([100 * H0.los_from_horizon(Hm[g3], el, az).mean() for az in A.AZIMS])
        pr("%-6d 720 %5.1f%%   8 %5.1f%%   差 %+5.1f" % (el, P3[i].mean(), g8, g8 - P3[i].mean()))
    fn = os.path.join(OUT, "report.txt")
    open(fn, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n已写入", fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    if a.reuse:
        Hm = np.load(os.path.join(OUT, "horizon.npz"))["H"]
    else:
        Hm = compute()
    report(Hm)

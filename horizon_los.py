# -*- coding: utf-8 -*-
"""地平线仰角剖面 -> 任意 (仰角, 方位) 的 LOS 概率,不需要射线追踪

动机:LOS 概率是纯几何量(直射线是否被建筑挡住),而完整路径求解
(找全部反射/绕射/漫散射径)比它贵几个数量级。轴 C 只有 4 个仰角,
是因为那批点数(2000/配置)是 d_corr 的要求,LOS 概率只是副产品。

做法:对每个 UE 位置与每个方位 bin,求建筑轮廓的最大仰角
    theta_h(x, phi) = max over silhouette points  atan( (z - z_ue) / r )
算一次之后,**任意仰角都是免费的**:
    P_LOS(theta, phi) = #{ x : theta > theta_h(x, phi) } / N

轮廓采样:只取屋顶三角的顶点会漏掉斜跨方位 bin 的棱边,所以沿每条
棱边按 EDGE_STEP 加密采样。这一点必须靠与 RT 的逐点比对来验证,
而不是靠断言 —— 之前 diag_sky_asym.py 用"±5° 扇区内的屋顶重心"
这种粗近似,给出的遮挡比例与 RT 同向但量级不符。

用法:
    python horizon_los.py --validate     # 与 32 个 RT 配置逐点比对
    python horizon_los.py --surface      # 输出稠密 (theta, phi) 曲面


【项目索引】
  所属    4. LOS 概率(纯几何引擎)
  论文    fig09_los_probability、fig10_los_surface;"几何判据与 RT 逐点一致 99.6%" 的依据
  输入    xml/Paris1/meshes/*buildings*.ply(全部建筑网格的棱边)
          results/axis_c/c_az*_el*.npz 与 results/elev_sweep/dcorr_el*.npz(--validate 时作 RT 参照)
  输出    results/horizon/horizon.npz      每个 UE、每个方位 bin 的地平线仰角 H
          results/horizon/los_surface.npz  稠密的 P_LOS(仰角, 方位) 曲面
  依赖    ref_38811(参考曲线)、run_elev_sweep(read_ply, MESH)
  被调用  scene_audit/height_sens.py、bdtopo_compare.py、city_plos.py,
          vegetation/foliage_preassess.py 都 import roof_edges / horizon
  运行    python horizon_los.py --validate ;  python horizon_los.py --surface
  参数    UE 高 1.5 m;只看 400 m 内的棱边(R_MAX);方位 720 个 bin(0.5°)
  状态    在用
"""
import os
import sys
import glob
import argparse
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from run_elev_sweep import read_ply, MESH                     # noqa

AC = r"E:\SionnaProjects\results\axis_c"
SW = r"E:\SionnaProjects\results\elev_sweep"
OUT = r"E:\SionnaProjects\results\horizon"
UE_Z = 1.5
R_MAX = 400.0          # 30 m 的楼在 10° 仰角下遮挡到 170 m,400 m 有余量
EDGE_STEP = 2.0        # 棱边采样间距 [m]
N_AZ = 720             # 方位 bin 数(0.5°)
AZS = [21.0, 66.0, 111.0, 156.0, 201.0, 246.0, 291.0, 336.0, -154.0]
ELC = [10.0, 30.0, 50.0, 70.0]


def roof_edges():
    """全部建筑网格的三角棱边(端点 3D)

    ★ 必须遍历 **所有** buildings-* 网格,不能只用 buildings-roof。
      Blosm 按材质标签把建筑拆成了 17 个按颜色命名的子网格
      (buildings-grey、-beige、-ffe0a0 …,高度到 26.5 m),
      它们在 RT 里照常遮挡。只用 buildings-roof 时,70° 处几何
      少判约 3% 的遮挡,分歧点的地平线仰角中位 58° 对卫星 70°
      —— 差 12°,不是边界误差,而是整栋楼缺失。
      ★★ 必须**包含** buildings-wall。曾以"墙顶边与屋顶轮廓重合
      (水平距离中位 0.00 m)"为由排除它,这是错的:实测 18.4% 的
      墙顶点与最近屋顶点高度差 > 1 m,即屋顶层并未覆盖全部墙顶。
      对 12 个分歧点做精确射线-三角求交(Moller-Trumbore),
      **全部 12 个都被 buildings-wall 挡住**,命中距离 1.6-16.2 m。

    取三角的三条棱边即可:沿固定方位射线穿过平面三角时仰角单调变化,
    极值必在边界上,所以棱边的 max 等于三角内部的 max。
    """
    A, B = [], []
    for fn in sorted(glob.glob(os.path.join(MESH, "*buildings*.ply"))):
        V, F = read_ply(fn)
        idx = [f[:3] for f in F if len(f) >= 3]
        if not idx:
            continue
        T = V[np.array(idx)]
        A.append(np.concatenate([T[:, 0], T[:, 1], T[:, 2]]))
        B.append(np.concatenate([T[:, 1], T[:, 2], T[:, 0]]))
    A = np.vstack(A); B = np.vstack(B)
    return A, B, 0.5 * (A[:, :2] + B[:, :2])


def horizon(UE, A, B, tree, n_az=N_AZ, r_max=R_MAX, d_az=0.25):
    """[n_ue, n_az] 的地平线仰角 [deg]

    ★ 必须按**方位**均匀采样棱边,不能按参数 t 均匀。
      对靠近 UE 的棱边,方位随 t 强烈非线性 —— 在最近点附近方位变化最快,
      而那里恰是仰角最高处。按 t 均匀会在关键区域留下远大于 d_az 的缺口,
      实测表现为地平线沿 bin 呈梳状交替(72.6 / 57.0 / 72.7 / 57.0 …),
      奇数 bin 被整体漏掉,于是高仰角系统性少判遮挡。

      对给定方位 phi,直接解棱边与该方位射线的交点:
          p(t) = a + t (b - a),  要求 p 平行于 d(phi)
          t = -cross(a, d) / cross(b - a, d),  r = p . d,  theta = atan(z/r)
      这是精确解,采样密度由 d_az 直接控制。
    """
    H = np.zeros((len(UE), n_az))
    step = 360.0 / n_az
    for i in range(len(UE)):
        idx = tree.query_ball_point(UE[i, :2], r=r_max)
        if not idx:
            continue
        idx = np.asarray(idx)
        a = A[idx] - np.r_[UE[i, :2], UE_Z]
        b = B[idx] - np.r_[UE[i, :2], UE_Z]
        pa = np.degrees(np.arctan2(a[:, 1], a[:, 0]))
        pb = np.degrees(np.arctan2(b[:, 1], b[:, 0]))
        dphi = (pb - pa + 180.0) % 360.0 - 180.0      # 带符号的最短跨角
        n = np.maximum(2, np.ceil(np.abs(dphi) / d_az).astype(np.int64) + 1)
        n = np.minimum(n, 4000)
        tot = int(n.sum())
        rep = np.repeat(np.arange(len(n)), n)
        off = np.concatenate([[0], np.cumsum(n)[:-1]])
        u = (np.arange(tot) - np.repeat(off, n)) / np.repeat(n - 1.0, n)
        phi = np.radians(np.repeat(pa, n) + u * np.repeat(dphi, n))
        dx, dy = np.cos(phi), np.sin(phi)
        ax, ay = a[rep, 0], a[rep, 1]
        ex, ey = b[rep, 0] - ax, b[rep, 1] - ay
        den = ex * dy - ey * dx
        ok = np.abs(den) > 1e-12
        t = np.zeros(tot)
        t[ok] = -(ax[ok] * dy[ok] - ay[ok] * dx[ok]) / den[ok]
        t = np.clip(t, 0.0, 1.0)
        px = ax + t * ex
        py = ay + t * ey
        pz = a[rep, 2] + t * (b[rep, 2] - a[rep, 2])
        r = px * dx + py * dy                          # 沿该方位的径向距离
        good = ok & (r > 0.3) & (pz > 0)
        if not good.any():
            continue
        th = np.degrees(np.arctan2(pz[good], r[good]))
        bn = np.minimum((np.degrees(phi[good]) % 360.0 / step
                         ).astype(np.int64), n_az - 1)
        np.maximum.at(H[i], bn, th)
    return H


def los_from_horizon(H, el_deg, az_deg, n_az=N_AZ):
    """给定仰角与方位,返回每个 UE 的 LOS 判定"""
    step = 360.0 / n_az
    b = int((az_deg % 360.0) / step) % n_az
    return el_deg > H[:, b]


# ------------------------------------------------------------------
def cmd_validate():
    """--validate:算轴 C 点集的地平线,与 RT 给出的 LOS 状态逐点比对,并存 horizon.npz"""
    ref = np.load(os.path.join(AC, "c_az021_el10.npz"))
    UE = np.c_[ref["px"], ref["py"], np.full(len(ref["px"]), UE_Z)]
    print("载入全部建筑网格的棱边…", flush=True)
    A, B, mid = roof_edges()
    print("  棱边 %d 条" % len(A))
    tree = cKDTree(mid)
    print("地平线剖面 %d UE x %d 方位 bin(角度自适应细分)…"
          % (len(UE), N_AZ), flush=True)
    H = horizon(UE, A, B, tree)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "horizon.npz"),
                        px=UE[:, 0], py=UE[:, 1], H=H.astype(np.float32),
                        n_az=N_AZ, ue_z=UE_Z, r_max=R_MAX,
                        d_az=0.25)
    print("  已存 horizon.npz\n")
    print("%-8s %-7s %10s %10s %12s %12s %10s"
          % ("方位", "仰角", "RT LOS%", "几何 LOS%", "逐点一致%",
             "RT是几何否", "几何是RT否"))
    agr = []
    for az in AZS:
        for el in ELC:
            fn = os.path.join(AC, "c_az%03.0f_el%02.0f.npz" % (az % 360, el))
            if not os.path.exists(fn):
                continue
            d = np.load(fn)
            rt = np.asarray(d["mech_los"]) > 1e-9
            g = los_from_horizon(H, el, az)
            same = 100.0 * np.mean(rt == g)
            agr.append(same)
            print("%-8.0f %-7.0f %9.2f%% %9.2f%% %11.2f%% %11d %10d"
                  % (az, el, 100 * rt.mean(), 100 * g.mean(), same,
                     int(np.sum(rt & ~g)), int(np.sum(g & ~rt))))
    print("\n逐点一致率:中位 %.2f%%,最低 %.2f%%"
          % (np.median(agr), np.min(agr)))
    print("""判据:一致率 > 99% 则几何判据可替代 RT,用来加密仰角与方位。
低于 99% 时要看偏向:"RT是几何否"多说明几何高估遮挡(轮廓采样过密
或把不挡的面算进来);"几何是RT否"多说明漏采样(棱边间隙)。""")


def cmd_surface():
    """--surface:由 horizon.npz 生成稠密 P_LOS(仰角, 方位) 曲面,存 los_surface.npz"""
    f = np.load(os.path.join(OUT, "horizon.npz"))
    H = np.asarray(f["H"], float)
    n_az = int(f["n_az"])
    els = np.arange(1.0, 90.01, 1.0)
    azs = np.arange(0.0, 360.0, 360.0 / n_az)
    P = np.zeros((len(els), n_az))
    for j in range(n_az):
        P[:, j] = 100.0 * np.mean(els[:, None] > H[None, :, j], axis=1)
    np.savez_compressed(os.path.join(OUT, "los_surface.npz"),
                        elev=els, azim=azs, P=P.astype(np.float32))
    print("曲面 %d 仰角 x %d 方位 已存 los_surface.npz" % (len(els), n_az))
    print("\n方位平均的 P_LOS(θ) 与 38.811:")
    import ref_38811 as R
    print("%-8s %12s %12s %12s %12s"
          % ("仰角", "方位平均", "方位最小", "方位最大", "38.811"))
    for e in R.ELEV:
        i = int(np.argmin(np.abs(els - e)))
        r = R.LOS_PROB["dense_urban"][int(np.argmin(np.abs(R.ELEV - e)))]
        print("%-8.0f %11.1f%% %11.1f%% %11.1f%% %11.1f%%"
              % (e, P[i].mean(), P[i].min(), P[i].max(), r))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--surface", action="store_true")
    a = ap.parse_args()
    if a.validate or not a.surface:
        cmd_validate()
    if a.surface:
        cmd_surface()

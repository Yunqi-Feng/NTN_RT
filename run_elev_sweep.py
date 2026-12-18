# -*- coding: utf-8 -*-
"""仰角扫描 10°-80°:LSP 相关距离的仰角依赖(课题破口 #1)

38.811 的相关距离表在 9 个仰角(10-90°)上**全部恒定**,零仰角依赖。
本扫描就是去打这一条。

布点(全部经合成场验证,validate_subsample.py / validate_span.py):
  * 2 个独立区域,400x400 m,母网格 2 m,**随机抽稀**到 1500 点/区域
  * 随机抽稀不损失精度:距离分箱 ACF 不要求规则网格,抽到 25% 后
    2-4 m 的点对数仍有 1800+(门限 300),真值 7/10 m 回收 1.05/0.93x
  * 跨度从 200 加到 400 m 是把抽稀省下的算力买精度:
    真值 20 m 回收 0.71 -> 0.93,30 m 0.60 -> 0.80
  * 400x400 内**含** 200x200,可用内圈子集自检 400 m 跨度上 LSP 场
    是否还平稳
  * 离场景边界余量 150 m 足够:超过 150 m 的散射体只贡献 0.003% 功率
    (中位数,实测自 axis_a 的 PDP)

samples 与 edge_diffraction 的定档(bench_clean.py / test_fast_solver.py 实测):
  * **耗时与 samples 几乎无关**:25° 下 250k->2M(路径数差 8 倍)只慢 9%,
    固定开销约 0.25 s 占绝对主导。既然降 samples 省不到时间,就用 2e6,
    也就不需要再为 LSP 均值另跑一条高 samples 的小样本扫描。
  * **edge_diffraction 必须开**:只设 diffraction=True 给出精确的零绕射
    功率(实测 mech_diffraction = 0.0000);两个开关都开后绕射占 6.1-6.4%
    功率、CL 低 2.2 dB。代价只有 1.07-1.27 倍时间。
  * LSP 在 5e5 已收敛(edge=True 下 CL 11.77 vs 11.73、DS 43.2 vs 45.2),
    2e6 是余量而非必需。

低仰角的场景尺寸够不够:10° 时一栋 20 m 的奥斯曼式建筑遮挡到 113 m 外,
即遮挡由 ~113 m 内的近邻决定,在 400 m 区域内;要让 500 m 外的建筑参与
遮挡需其高度 > 88 m,巴黎几乎没有。所以 ±950 m 的场景对 10° 仍然成立。

方位角固定 -154°(与已有 25°/60° 数据一致)。方位依赖是轴 C,另算。


【项目索引】
  所属    5. LSP 与 38.811 对比;6. 相关距离(两者共用的主扫描)
  论文    fig09 LOS 概率、fig12 / fig27 相关距离、fig14-19 LSP 均值与 σ_SF、
          fig20-21 机制与材质占比(均经 make_figures.py / gen_matlab.py)
  输入    xml/Paris1/Paris1_sionna.xml;meshes/ 下的屋顶与墙面 PLY(布点用)
  输出    results/elev_sweep/dcorr_el{仰角}.npz(扫描 A,全部点)
          results/elev_sweep/mean_el{仰角}.npz(扫描 B,子样本,可选)
          每个文件:px、py、region 与 FastSolver.lsp() 的全部标量(cl_db、ds_ns、
          asa_deg、zsa_deg、xpr_db、mech_*、mat_*、n_full)以及 PDP、APS
  依赖    fast_solver.FastSolver
  被调用  read_ply / build_points / MESH 被 horizon_los.py、run_axis_c.py、
          diag_street_orient.py、scene_audit/ 与 vegetation/ 下多个脚本导入
  运行    python run_elev_sweep.py [--scan a|b|both] [--elevs ...]
  规模    2 个 400 x 400 m 区域 x 1500 点 x 8 个仰角(10-80°)= 24,000 次求解
  注意    mat_asphalt 字段受 fast_solver 的材质查表 bug 影响,不可用
  状态    已完成(扫描 A)
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import time
import argparse
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_solver import FastSolver                      # noqa

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
MESH = r"E:\SionnaProjects\xml\Paris1\meshes"
OUT = r"E:\SionnaProjects\results\elev_sweep"
AZ, FREQ, PROXY = -154.0, 2e9, 20.0
HALF, STEP = 200.0, 2.0
CENTERS = [(-380.0, -600.0), (600.0, 260.0)]
ELEVS = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
N_PER_REGION = 1500
SEED_PTS = 2024


def read_ply(path):
    """读二进制小端 PLY,返回 (顶点 [N, 3] float, 面列表);面块为 1 字节顶点数 + int32 索引"""
    raw = open(path, "rb").read()
    k = raw.find(b"end_header\n")
    h = raw[:k].decode("ascii", "ignore").splitlines()
    nv = int([l for l in h if l.startswith("element vertex")][0].split()[-1])
    nf = [l for l in h if l.startswith("element face")]
    nf = int(nf[0].split()[-1]) if nf else 0
    npr = len([l for l in h if l.startswith("property float")])
    off = k + 11
    V = np.frombuffer(raw[off:off + nv * npr * 4],
                      dtype="<f4").reshape(nv, npr)[:, :3].astype(float)
    buf = raw[off + nv * npr * 4:]
    F, p = [], 0
    for _ in range(nf):
        c = buf[p]; p += 1
        F.append(np.frombuffer(buf[p:p + 4 * c], dtype="<i4")); p += 4 * c
    return V, F


def build_points(verbose=True):
    """在两个区域(CENTERS)内用 2 m 母网格取室外点(不在楼内、离墙 >= 2 m),每区随机抽 1500 个;返回 (点 [N, 2], 区域编号 [N])。随机种子固定,可复现"""
    RV, RF = read_ply(os.path.join(MESH, "map_10_osm_buildings-roof.ply"))
    TRI = RV[np.array([f[:3] for f in RF if len(f) >= 3])][:, :, :2]
    TT = cKDTree(TRI.mean(1))
    WV, _ = read_ply(os.path.join(MESH, "map_10_osm_buildings-wall.ply"))
    WT = cKDTree(WV[WV[:, 2] < 1.0][:, :2])

    def indoors(p):
        idx = TT.query_ball_point(p, r=60.0)
        if not idx:
            return False
        t = TRI[idx]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        v0, v1, v2 = c - a, b - a, p - a
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        ok = np.abs(den) > 1e-12
        u = np.zeros(len(t)); v = np.zeros(len(t))
        u[ok] = (d11[ok] * d20[ok] - d01[ok] * d21[ok]) / den[ok]
        v[ok] = (d00[ok] * d21[ok] - d01[ok] * d20[ok]) / den[ok]
        return bool(np.any(ok & (u >= -1e-9) & (v >= -1e-9)
                           & (u + v <= 1 + 1e-9)))

    rng = np.random.default_rng(SEED_PTS)
    PTS, REG = [], []
    for ri, (cx, cy) in enumerate(CENTERS):
        g = np.arange(-HALF, HALF + 1e-9, STEP)
        X, Y = np.meshgrid(g, g)
        P = np.column_stack([X.ravel() + cx, Y.ravel() + cy])
        P = P[(np.abs(P[:, 0]) <= 950) & (np.abs(P[:, 1]) <= 950)]
        P = P[WT.query(P)[0] >= 2.0]
        P = P[[not indoors(p) for p in P]]
        n0 = len(P)
        if n0 > N_PER_REGION:
            P = P[rng.permutation(n0)[:N_PER_REGION]]
        PTS.append(P); REG.append(np.full(len(P), ri))
        if verbose:
            print("  区域 %d 中心 (%.0f, %.0f): 母网格 %d 室外点 -> 抽稀到 %d"
                  % (ri, cx, cy, n0, len(P)), flush=True)
    return np.vstack(PTS), np.concatenate(REG)


def run(tag, pts, reg, elevs, samples, edge, n_sub=None):
    """对全部点逐仰角求解并落盘 {tag}_el{仰角}.npz;n_sub 不为空时每区只取一个子样本(扫描 B)"""
    os.makedirs(OUT, exist_ok=True)
    if n_sub is not None:
        rng = np.random.default_rng(99)
        keep = np.concatenate([np.flatnonzero(reg == r)[
            rng.permutation((reg == r).sum())[:n_sub // len(CENTERS)]]
            for r in np.unique(reg)])
        keep.sort()
        pts, reg = pts[keep], reg[keep]
    print("%s:%d 点 x %d 仰角 = %d 次求解  (samples=%.1e, edge=%s)"
          % (tag, len(pts), len(elevs), len(pts) * len(elevs), samples, edge),
          flush=True)
    S = FastSolver(SCENE, freq_hz=FREQ, proxy_km=PROXY, samples=samples,
                   edge_diffraction=edge)
    for el in elevs:
        fn = os.path.join(OUT, "%s_el%02.0f.npz" % (tag, el))
        if os.path.exists(fn):
            print("  %s 已存在,跳过" % os.path.basename(fn), flush=True)
            continue
        rows, pdps, apss = [], [], []
        t0 = time.perf_counter()
        for i, (x, y) in enumerate(pts):
            d = S.solve([x, y, 1.5], el, AZ)
            g, pd, ap = S.lsp(d)
            rows.append(g); pdps.append(pd); apss.append(ap)
            if (i + 1) % 250 == 0:
                e = time.perf_counter() - t0
                print("    el %.0f  %5d/%d  %.1f min(剩约 %.1f min)"
                      % (el, i + 1, len(pts), e / 60,
                         e / (i + 1) * (len(pts) - i - 1) / 60), flush=True)
        ks = sorted({k for r in rows for k in r})
        out = {k: np.array([float(r.get(k, 0.0)) for r in rows]) for k in ks}
        np.savez_compressed(fn, px=pts[:, 0], py=pts[:, 1], region=reg,
                            elev=el, azim=AZ, step=STEP, half=HALF,
                            samples=samples, edge=int(edge),
                            pdp=np.stack(pdps), aps=np.stack(apss), **out)
        print("  已保存 %s (%d 点, %.1f min)"
              % (os.path.basename(fn), len(pts),
                 (time.perf_counter() - t0) / 60), flush=True)
    del S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", choices=["a", "b", "both"], default="a")
    ap.add_argument("--elevs", type=float, nargs="*", default=None)
    ap.add_argument("--samples-a", type=float, default=2e6)
    ap.add_argument("--samples-b", type=float, default=2e6)
    ap.add_argument("--n-b", type=int, default=300)
    ap.add_argument("--no-edge", action="store_true")
    a = ap.parse_args()
    els = a.elevs if a.elevs else ELEVS
    edge = not a.no_edge
    print("载入几何与布点…", flush=True)
    PTS, REG = build_points()
    print("合计 %d 点" % len(PTS), flush=True)
    if a.scan in ("a", "both"):
        run("dcorr", PTS, REG, els, int(a.samples_a), edge)
    if a.scan in ("b", "both"):
        run("mean", PTS, REG, els, int(a.samples_b), edge, n_sub=a.n_b)
    print("完成")

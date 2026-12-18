# -*- coding: utf-8 -*-
"""轴 A 二维版:200x200 m 区域 x 2,Δd = 2 m,距离分箱 ACF

为什么重做:
  1D 的 60 m 轨迹 + 逐轨迹去趋势,合成场验证显示真值 10 m 只能回收
  2.51 m(0.25x)。改成二维区域 + 全区域平面去趋势 + 距离分箱后,
  同样的合成场验证给出 0.95-1.04x(真值 7-10 m)。

选型依据(validate_geometry_2d.py,先验证几何再投算力):
    配置            室外点   真值7m   真值10m
    60 m 轨迹         969    —       0.25x
    100x100 @1.0    3904    0.92x   0.75x
    200x200 @1.0   18427    1.11x   1.03x
    200x200 @1.5    8166    0.99x   0.99x
    200x200 @2.0    4650    1.04x   0.95x   <- 选这个,跑两个区域
    300x300 @2.0   11555    1.07x   1.00x
跨度是决定因素,网格粗细几乎不影响长程回收。两个区域优于一个大区域,
因为 bootstrap 需要独立块。

不算微网格:本轮只要路径表类 LSP(CL/DS/ASA/ZSA/XPR)。
K 和 SF 继续用现有 0.5 m 轨迹数据(它们的 d_corr 本来就短,不缺跨度)。


【项目索引】
  所属    6. 相关距离(轴 A 二维版:固定卫星方向,UE 铺满 200 x 200 m)
  论文    方法验证阶段的数据;正式的相关距离用仰角扫描的 400 x 400 m 区域
          (run_elev_sweep.py),本轮数据主要用于诊断(去趋势、双尺度、LOS 保持距离)
  输入    xml/Paris1/Paris1_sionna.xml;meshes/ 下的屋顶与墙面 PLY(布点)
  输出    results/axis_a2d/axis_a2d_el{仰角}.npz(仰角 25° 与 60°,2 m 全网格)
  依赖    snapshot_pipeline.Snapshotter
  被调用  axis_a2d_el25.npz 被 diag_detrend_window.py、diag_window_synth.py、
          analyze_los_runlength.py、bench_fast.py、bench_clean.py、recheck_edge_cl.py 读取
  运行    python run_axis_a_2d.py
  状态    已完成
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snapshot_pipeline import Snapshotter      # noqa

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
MESH = r"E:\SionnaProjects\xml\Paris1\meshes"
OUT = r"E:\SionnaProjects\results\axis_a2d"
AZ, FREQ, PROXY = -154.0, 2e9, 20.0
HALF, STEP = 100.0, 2.0
CENTERS = [(-380.0, -600.0), (600.0, 260.0)]
ELEVS = [25.0, 60.0]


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


print("载入几何…", flush=True)
RV, RF = read_ply(os.path.join(MESH, "map_10_osm_buildings-roof.ply"))
TRI = RV[np.array([f[:3] for f in RF if len(f) >= 3])][:, :, :2]
TT = cKDTree(TRI.mean(1))
WV, _ = read_ply(os.path.join(MESH, "map_10_osm_buildings-wall.ply"))
WT = cKDTree(WV[WV[:, 2] < 1.0][:, :2])


def indoors(p):
    """点 p(xy)是否落在任一屋顶三角形的水平投影内(重心坐标法;只查 60 m 内的三角形)"""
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
    return bool(np.any(ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)))


PTS, REG = [], []
for ri, (cx, cy) in enumerate(CENTERS):
    g = np.arange(-HALF, HALF + 1e-9, STEP)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel() + cx, Y.ravel() + cy])
    P = P[np.abs(P[:, 0]) <= 950]
    P = P[np.abs(P[:, 1]) <= 950]
    P = P[WT.query(P)[0] >= 2.0]
    P = P[[not indoors(p) for p in P]]
    PTS.append(P); REG.append(np.full(len(P), ri))
    print("  区域 %d 中心 (%.0f, %.0f): %d 个室外点" % (ri, cx, cy, len(P)))
PTS = np.vstack(PTS); REG = np.concatenate(REG)
print("合计 %d 点 x %d 仰角 = %d 次求解" % (len(PTS), len(ELEVS),
                                            len(PTS) * len(ELEVS)))

os.makedirs(OUT, exist_ok=True)
S = Snapshotter(SCENE, freq_hz=FREQ, proxy_km=PROXY)
C0 = 299792458.0
FSPL = 20 * np.log10(4 * np.pi * PROXY * 1e3 * FREQ / C0)


def cs(ang, w):
    """圆角度扩展 sqrt(-2 ln|Σ w e^{jφ}|) [度];w 为功率权重"""
    r = np.abs(np.sum(w * np.exp(1j * np.radians(ang))))
    return float(np.degrees(np.sqrt(-2.0 * np.log(max(r, 1e-12)))))


for el in ELEVS:
    fn = os.path.join(OUT, "axis_a2d_el%02.0f.npz" % el)
    if os.path.exists(fn):
        print("%s 已存在,跳过" % os.path.basename(fn))
        continue
    rec = {k: np.empty(len(PTS)) for k in
           ("cl_db", "ds_ns", "asa_deg", "zsa_deg", "xpr_db", "mech_los",
            "n_full")}
    t0 = time.perf_counter()
    for i, (x, y) in enumerate(PTS):
        ue = [float(x), float(y), 1.5]
        d = S.solve(ue, el, AZ)            # 不调 aggregate,省掉微网格
        P = d["P"]; w = P / P.sum()
        tn = d["tau"] * 1e9
        ex = tn - tn.min()
        rec["cl_db"][i] = -10 * np.log10(P.sum()) - FSPL
        rec["ds_ns"][i] = np.sqrt(np.sum(w * (ex - np.sum(w * ex)) ** 2))
        rec["asa_deg"][i] = cs(d["phi_t"], w)
        rec["zsa_deg"][i] = cs(d["theta_t"], w)
        A = d["A"]
        co = np.abs(A[0, 0]) ** 2 + np.abs(A[1, 1]) ** 2
        cr = np.abs(A[0, 1]) ** 2 + np.abs(A[1, 0]) ** 2
        rec["xpr_db"][i] = 10 * np.log10(co.sum() / max(cr.sum(), 1e-30))
        rec["mech_los"][i] = P[(d["inter"] == 0).all(axis=0)].sum() / P.sum()
        rec["n_full"][i] = d["n_full"]
        if (i + 1) % 500 == 0:
            e = time.perf_counter() - t0
            print("  el %.0f  %5d/%d  %.1f min(剩约 %.1f min)"
                  % (el, i + 1, len(PTS), e / 60,
                     e / (i + 1) * (len(PTS) - i - 1) / 60), flush=True)
    np.savez_compressed(fn, px=PTS[:, 0], py=PTS[:, 1], region=REG,
                        elev=el, azim=AZ, step=STEP, half=HALF, **rec)
    print("已保存 %s (%d 点, %.1f min)"
          % (os.path.basename(fn), len(PTS), (time.perf_counter() - t0) / 60))
print("完成")

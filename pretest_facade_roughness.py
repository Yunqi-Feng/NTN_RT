# -*- coding: utf-8 -*-
"""立面粗糙度敏感性:glint 与 d_corr 有多依赖"完美平面"假设?

背景:本场景的立面是 Blosm 挤出的**完美平面**。实测结论
    * glint 在 < 0.01° 仰角内开关,单条路径可携带 93% 功率
    * 水平相关距离只有约 1 m,走 0.5 m 杂波损耗变 4-8 dB
两者都源自镜面条件的极端几何敏感性。真实奥斯曼建筑有阳台、檐口、
窗洞,立面也并非严格共面 —— 镜面分量会被打散。所以上面两个结论的
**方向**可信,**数值**依赖这个理想化假设。本脚本界定依赖有多强。

两个机制必须分开测,因为它们的作用不同:
  A. 散射系数 S  —— 把镜面功率转为漫散射,但**保留镜面方向**
  B. 几何起伏    —— **破坏镜面条件本身**,S 模拟不了
B 的实现:给立面顶点加水平高斯抖动 sigma。墙面竖直,故水平位移里
沿法向的分量(约 sigma/sqrt(2))产生起伏,沿墙面的分量无影响。
sigma=0.1/0.3 m 对应 10 m 宽墙板约 0.6°/1.7° 的倾斜,与真实立面的
不平整度和阳台尺度同量级。

指标:
  sigma_space(0.5 m)  相邻半米处 CL 的抖动 —— 直接反映空间锐度
  d_corr              沿轨迹的 1/e 相关距离
  glint 事件率        仰角扫描中突变的次数
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import shutil
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snapshot_pipeline import Snapshotter      # noqa

sys.stdout.reconfigure(encoding="utf-8")
SRC_DIR = r"E:\SionnaProjects\xml\Paris1"
WORK = r"E:\SionnaProjects\xml\_rough"
AZ = -154.0
EL_TRACK = 25.0
TRACK_N, TRACK_D = 241, 0.5           # 120 m,0.5 m 步长
                                      # (加长以补偿室外过滤的损耗)
ELS = np.arange(10.0, 40.01, 0.5)     # glint 事件率只扫低仰角段(事件最密)
UES = [(-380.0, -600.0), (600.0, 260.0)]
TOL = dict(cl=3.0, lgds=0.3, asa=10.0)

# ★ 轨迹必须过滤室内点。首版漏了这步,实测两条轨迹上 58-76% 的点落在
#   建筑内 —— 室内点靠穿墙传播,对立面抖动的响应与室外点完全不同,
#   连配置之间的相对比较都会被污染。
#   复用 run_axis_a.py 里的室内判定(屋顶三角形的水平投影)。
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "run_axis_a.py"), encoding="utf-8").read()
_head = _src.split("# ---------------- 生成轨迹")[0]
_head = _head.split("# ---------------- 室内判定 ----------------")[1]
_head = _head.replace("from snapshot_pipeline import Snapshotter", "")
MESH = os.path.join(SRC_DIR, "meshes")      # 被截掉的常量与 import,补回来
from scipy.spatial import cKDTree           # noqa: E402
exec(_head)


def outdoor_track(ux, uy, n=None, step=None):
    """沿 +x 取点,只保留室外且离墙 >= 2 m 的,返回 (坐标, lag)"""
    n = n or TRACK_N
    step = step or TRACK_D
    pts, lag = [], []
    for j in range(n):
        q = np.array([ux + j * step, uy])
        if wall_tree.query(q)[0] < 2.0 or indoors(q):
            continue
        pts.append(q)
        lag.append(j * step)
    return np.array(pts), np.array(lag)


# ------------------------------------------------------------
def jitter_wall(sigma, out_dir, seed=7):
    """复制场景并给立面顶点加水平高斯抖动"""
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    shutil.copytree(SRC_DIR, out_dir)
    if sigma <= 0:
        return os.path.join(out_dir, "Paris1_sionna.xml")
    p = os.path.join(out_dir, "meshes", "map_10_osm_buildings-wall.ply")
    raw = bytearray(open(p, "rb").read())
    k = raw.find(b"end_header\n")
    hdr = raw[:k].decode("ascii", "ignore").splitlines()
    nv = int([l for l in hdr if l.startswith("element vertex")][0].split()[-1])
    npr = len([l for l in hdr if l.startswith("property float")])
    off = k + 11
    V = np.frombuffer(bytes(raw[off:off + nv * npr * 4]),
                      dtype="<f4").reshape(nv, npr).copy()
    rng = np.random.default_rng(seed)
    V[:, :2] += rng.normal(0.0, sigma, (nv, 2)).astype(np.float32)
    raw[off:off + nv * npr * 4] = V.astype("<f4").tobytes()
    open(p, "wb").write(bytes(raw))
    return os.path.join(out_dir, "Paris1_sionna.xml")


def measure(scene_path, s_coef):
    S = Snapshotter(scene_path, samples=2_000_000)
    if s_coef is not None:
        for o in S.scene.objects.values():
            o.radio_material.scattering_coefficient = s_coef

    out = {}
    # --- 空间锐度与 d_corr ---
    sig, dcs = [], []
    for ux, uy in UES:
        cl = []
        for j in range(TRACK_N):
            p = [ux + j * TRACK_D, uy, 1.5]
            d = S.solve(p, EL_TRACK, AZ)
            g = S.aggregate(d, EL_TRACK, AZ, p)
            cl.append(float(g["cl_db"]))
        cl = np.array(cl)
        sig.append(np.std(np.diff(cl)) / np.sqrt(2))
        v = cl - np.polyval(np.polyfit(np.arange(len(cl)) * TRACK_D, cl, 1),
                            np.arange(len(cl)) * TRACK_D)
        var = v.var()
        acf = np.array([np.mean(v[:len(v) - m] * v[m:]) / var
                        for m in range(40)])
        th = 1 / np.e
        dc = np.nan
        for m in range(1, 40):
            if acf[m] < th <= acf[m - 1]:
                dc = (m - 1 + (acf[m - 1] - th) / (acf[m - 1] - acf[m])) \
                    * TRACK_D
                break
        dcs.append(dc)
    out["sigma_space"] = float(np.mean(sig))
    out["d_corr"] = float(np.nanmean(dcs))

    # --- glint 事件率 ---
    rates, jumps = [], []
    for ux, uy in UES:
        F = []
        for el in ELS:
            d = S.solve([ux, uy, 1.5], el, AZ)
            g = S.aggregate(d, el, AZ, [ux, uy, 1.5])
            F.append([float(g["cl_db"]),
                      np.log10(max(float(g["ds_ns"]), 1e-3)),
                      float(g["asa_deg"])])
        F = np.array(F)
        dF = np.diff(F, axis=0)
        hit = np.maximum.reduce([np.abs(dF[:, 0]) / TOL["cl"],
                                 np.abs(dF[:, 1]) / TOL["lgds"],
                                 np.abs(dF[:, 2]) / TOL["asa"]]) > 1.0
        rates.append(10 * hit.sum() / (ELS[-1] - ELS[0]))
        jumps.append(np.abs(dF[hit, 0]).max() if hit.any() else 0.0)
    out["glint_rate"] = float(np.mean(rates))
    out["max_jump"] = float(np.mean(jumps))
    del S
    return out


# ------------------------------------------------------------
CONFIGS = [
    ("基准:完美平面, S=0.3", 0.0, None),
    ("几何抖动 sigma=0.1 m", 0.1, None),
    ("几何抖动 sigma=0.3 m", 0.3, None),
    ("平面 + S=0.1", 0.0, 0.1),
    ("平面 + S=0.5", 0.0, 0.5),
]

TRACKS = [outdoor_track(ux, uy) for ux, uy in UES]
for (_ux, _uy), (_pts, _lag) in zip(UES, TRACKS):
    print("轨迹 (%.0f,%.0f): %d / %d 点为室外有效点"
          % (_ux, _uy, len(_pts), TRACK_N))

print("=" * 92)
print("立面粗糙度敏感性   仰角轨迹 %.0f°,%d 点 x %.1f m;"
      "事件率扫 %.0f-%.0f°" % (EL_TRACK, TRACK_N, TRACK_D, ELS[0], ELS[-1]))
print("=" * 92)
print("%-24s %14s %12s %14s %12s"
      % ("配置", "σ_空间0.5m dB", "d_corr m", "事件率/10°", "最大ΔCL dB"))
base = None
for name, sig, sc in CONFIGS:
    path = jitter_wall(sig, os.path.join(WORK, "s%03d" % int(sig * 100)))
    r = measure(path, sc)
    if base is None:
        base = r
    print("%-24s %14.2f %12.2f %14.2f %12.1f"
          % (name, r["sigma_space"], r["d_corr"], r["glint_rate"],
             r["max_jump"]))

print("""
判读:
  若几何抖动让 d_corr 明显变大、事件率明显下降 -> "完美平面"确实夸大了
     空间锐度,论文里的数值要按抖动后的结果报,并声明抖动量的依据
  若几乎不变 -> 锐度来自街道峡谷的整体几何而非立面微观形貌,
     原数值可直接引用,理想化假设不构成威胁
""")

# -*- coding: utf-8 -*-
"""轴 A:固定卫星几何,扫 UE 水平位移

方案 §4.2 的设计:
    微网格 a = 2 m,15x15 = 225 点
    宏间距 Δd = 2 m(= a,不重叠)
    三个方向 x 各 3 条平行轨迹 x L = 200 m

⚠️ 方案没处理的问题:**直线轨迹会穿过建筑**,垂直街方向尤其明显。
   UE 必须在室外。本脚本用屋顶网格做"点在三角形内"判定:
   UE 若落在某个屋顶三角形的水平投影内,即判为室内,剔除。
   被剔除的点留作缺口(ACF 按 lag 配对时跳过),不破坏 lag 结构。

轨迹方向以**该起点处的街道走向**为基准(由墙脚点 PCA 估):
    0°   = 沿街
    90°  = 垂直街
    45°  = 斜向
这样"沿街/垂直街"在每条轨迹上都有一致的物理含义。

用法:
    python run_axis_a.py            # 全部仰角
    python run_axis_a.py 25         # 只跑 25°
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
OUT = r"E:\SionnaProjects\results\axis_a"
FREQ, PROXY_KM = 2e9, 20.0
AZIM = -154.0                     # 与轴 B 同一方位角,便于对照
ELEVS = [25.0, 60.0]              # 一个多数 NLOS、一个多数 LOS
# ★ Δd 从 2 m 降到 0.5 m,L 从 200 m 缩到 60 m。
#   首轮用 Δd=2 m(方案的建议值,为避免微网格重叠)跑出来 d_corr 只有
#   2-4 m —— 与采样步长同量级,**根本没分辨出来**:1/e 穿越只有 1-2 个
#   lag 点,指数拟合在 2.2 m 到 185 m 之间乱跳。
#   方案"解法 1"本来就说了:DS/ASA/ZSA/CL 单点即有定义,Δd 不受微网格
#   约束;只有 K/SF/XPR 必须 Δd >= a。本轮先把前者测准。
#   L=60 m 仍是 d_corr(约 3 m)的 20 倍,足够。
D_D = 0.5                         # 宏间距
L_TRACK = 60.0
REL_DIRS = [0.0, 45.0, 90.0]      # 相对街道走向
N_PARALLEL = 3
PARALLEL_OFF = 6.0                # 平行轨迹间距(m)
MIN_CLEAR = 2.0                   # 距建筑墙脚至少这么远


# ---------------- 室内判定 ----------------
def read_ply(path):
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


print("载入屋顶网格做室内判定…", flush=True)
RV, RF = read_ply(os.path.join(MESH, "map_10_osm_buildings-roof.ply"))
tri = np.array([f[:3] for f in RF if len(f) >= 3])
T = RV[tri][:, :, :2]                               # [ntri, 3, 2]
cen = T.mean(1)
tri_tree = cKDTree(cen)
print("  屋顶三角形 %d 个" % len(T))

WV, _ = read_ply(os.path.join(MESH, "map_10_osm_buildings-wall.ply"))
foot = WV[WV[:, 2] < 1.0][:, :2]
wall_tree = cKDTree(foot)


def indoors(p):
    """UE 是否在某个屋顶的水平投影之下"""
    idx = tri_tree.query_ball_point(p, r=60.0)
    if not idx:
        return False
    t = T[idx]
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


def street_dir(p):
    idx = wall_tree.query_ball_point(p, r=40.0)
    if len(idx) < 30:
        return None
    q = foot[idx] - foot[idx].mean(0)
    _, w = np.linalg.eigh(q.T @ q)
    return float(np.degrees(np.arctan2(w[1, -1], w[0, -1])))


# ---------------- 生成轨迹 ----------------
ANCHORS = []
for line in open(r"E:\SionnaProjects\ue_positions.txt", encoding="utf-8"):
    if line.startswith("#") or not line.strip():
        continue
    x, y, _ = line.split()
    ANCHORS.append((float(x), float(y)))
ANCHORS = ANCHORS[:3]                 # 前三个锚点,各长出 3x3 条轨迹

tracks = []
for ai, anc in enumerate(ANCHORS):
    sd = street_dir(np.array(anc))
    if sd is None:
        continue
    for rel in REL_DIRS:
        th = np.radians(sd + rel)
        u = np.array([np.cos(th), np.sin(th)])
        n = np.array([-u[1], u[0]])
        for j in range(N_PARALLEL):
            o = (j - (N_PARALLEL - 1) / 2) * PARALLEL_OFF
            s = np.array(anc) + n * o - u * (L_TRACK / 2)
            pts, lag = [], []
            for k in range(int(L_TRACK / D_D) + 1):
                p = s + u * (k * D_D)
                if abs(p[0]) > 950 or abs(p[1]) > 950:
                    continue
                if wall_tree.query(p)[0] < MIN_CLEAR or indoors(p):
                    continue
                pts.append(p); lag.append(k * D_D)
            if len(pts) >= 40:
                tracks.append(dict(anchor=ai, rel=rel, par=j,
                                   pts=np.array(pts), lag=np.array(lag),
                                   street=sd))

tot = sum(len(t["pts"]) for t in tracks)
print("\n生成 %d 条轨迹,%d 个室外宏位置(每条 %d 点理论上限)"
      % (len(tracks), tot, int(L_TRACK / D_D) + 1))
for rel in REL_DIRS:
    sub = [t for t in tracks if t["rel"] == rel]
    n = sum(len(t["pts"]) for t in sub)
    print("  相对街道 %3.0f°: %d 条,%4d 点,平均保留率 %.0f%%"
          % (rel, len(sub), n, 100 * n / max(len(sub) * 101, 1)))
print("  总求解次数 %d x %d 仰角 = %d" % (tot, len(ELEVS), tot * len(ELEVS)))

# ---------------- 跑 ----------------
os.makedirs(OUT, exist_ok=True)
elevs = [float(sys.argv[1])] if len(sys.argv) > 1 else ELEVS
S = Snapshotter(SCENE, freq_hz=FREQ, proxy_km=PROXY_KM)

for el in elevs:
    fn = os.path.join(OUT, "axis_a_dd05_el%02.0f.npz" % el)
    if os.path.exists(fn):
        print("\n%s 已存在,跳过" % os.path.basename(fn))
        continue
    print("\n" + "#" * 78)
    print("仰角 %.0f°,方位 %.0f°" % (el, AZIM))
    print("#" * 78, flush=True)
    rows, meta, t0 = [], [], time.perf_counter()
    done = 0
    for ti, t in enumerate(tracks):
        for p, lg in zip(t["pts"], t["lag"]):
            ue = [float(p[0]), float(p[1]), 1.5]
            d = S.solve(ue, el, AZIM)
            g = S.aggregate(d, el, AZIM, ue)
            rows.append(g)
            meta.append((ti, t["anchor"], t["rel"], t["par"], lg,
                         p[0], p[1]))
            done += 1
            if done % 100 == 0:
                e = time.perf_counter() - t0
                print("  %4d/%d  %.1f min  (剩约 %.1f min)"
                      % (done, tot, e / 60, e / done * (tot - done) / 60),
                      flush=True)
    ka = [k for k, v in rows[0].items() if isinstance(v, np.ndarray)]
    # 取**并集**并用 get 兜底 —— 不同快照的键集合可能不同
    ks = sorted({k for r in rows for k, v in r.items()
                 if isinstance(v, (np.floating, np.integer, int, float))})
    out = {k: np.stack([r[k] for r in rows]) for k in ka}
    out.update({k: np.array([float(r.get(k, 0.0)) for r in rows])
                for k in ks})
    m = np.array(meta)
    out.update(track_id=m[:, 0], anchor=m[:, 1], rel_dir=m[:, 2],
               parallel=m[:, 3], lag_m=m[:, 4], px=m[:, 5], py=m[:, 6],
               d_d=D_D, azim=AZIM)
    np.savez_compressed(fn, **out)
    print("已保存 %s (%.1f MB, %d 点, %.1f min)"
          % (fn, os.path.getsize(fn) / 1e6, len(rows),
             (time.perf_counter() - t0) / 60))

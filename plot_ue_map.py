# -*- coding: utf-8 -*-
"""巴黎场景俯视图:建筑足迹 + 所有仿真 UE 位置

(a) 全景:屋顶三角形投影成建筑足迹,叠加
        轴 B 的 15 个有效 UE(编号)、3 个被剔除的室内点、
        轴 A 的 17 条轨迹(969 个室外宏位置)、卫星方位
(b) 局部放大:一个锚点处三个方向的轨迹,以及 2 m 微网格的尺度

★ 这里画的轴 A 是**早期一维轨迹版**(results/axis_a/),不是后来论文用的
  二维网格版(run_axis_a_2d.py)和仰角扫描的两个 400 x 400 m 区域。
  若要画论文里的测量区,需要改读 results/elev_sweep/ 或 results/axis_a2d/。

【项目索引】
  所属    1. 场景构建(示意图)
  论文    早期版本的场景俯视图;当前测量区未画入
  输入    xml/Paris1/meshes/ 下的屋顶、水体、道路 PLY
          results/axis_b/axis_b_ue_*.npz(轴 B 的 UE 位置)
          results/axis_a/axis_a_dd05_el60.npz(轴 A 一维轨迹)
  输出    results/ue_map.png
  依赖    matplotlib(无项目内依赖)
  运行    python plot_ue_map.py
  状态    已完成,但内容过时(见上)
"""
import os
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

sys.stdout.reconfigure(encoding="utf-8")
MESH = r"E:\SionnaProjects\xml\Paris1\meshes"
B_DIR = r"E:\SionnaProjects\results\axis_b"
A_DIR = r"E:\SionnaProjects\results\axis_a"
OUT = r"E:\SionnaProjects\results"
SAT_AZ = -154.0
INDOOR = [(480, -620), (270, 800), (-260, 800)]


def read_ply(path):
    """读二进制小端 PLY,返回 (顶点 [N, 3], 面列表)(假设顶点属性全是 float32)"""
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


def tri2d(name):
    """返回网格全部三角形的 xy 投影 [N, 3, 2] 与每个三角形的平均高度"""
    V, F = read_ply(os.path.join(MESH, name))
    idx = np.array([f[:3] for f in F if len(f) >= 3])
    return V[idx][:, :, :2], V[idx][:, :, 2].mean(1)


print("载入几何…")
ROOF, ZR = tri2d("map_10_osm_buildings-roof.ply")
WATER, _ = tri2d("map_10_osm_water.ply")
ROADS = []
for f in glob.glob(os.path.join(MESH, "map_10_osm_roads_*.ply")):
    try:
        t, _ = tri2d(os.path.basename(f))
        ROADS.append(t)
    except Exception:
        pass
ROADS = np.concatenate(ROADS) if ROADS else np.zeros((0, 3, 2))
print("  屋顶三角形 %d,水体 %d,道路 %d" % (len(ROOF), len(WATER), len(ROADS)))

# ---- UE 位置 ----
ueB = []
for fn in sorted(glob.glob(os.path.join(B_DIR, "axis_b_ue_*.npz"))):
    d = np.load(fn, allow_pickle=True)
    ueB.append(tuple(float(v) for v in d["ue"][:2]))
ueB = np.array(ueB)
A = np.load(os.path.join(A_DIR, "axis_a_dd05_el60.npz"), allow_pickle=True)
ax_pts = np.column_stack([A["px"], A["py"]])
ax_tid = A["track_id"]
ax_rel = A["rel_dir"]
print("  轴 B %d 个 UE,轴 A %d 个宏位置(%d 条轨迹)"
      % (len(ueB), len(ax_pts), len(np.unique(ax_tid))))


def draw_base(ax, lim):
    """底图:水体(浅蓝)、道路(浅灰)、建筑足迹(深灰),并设置坐标范围"""
    ax.add_collection(PolyCollection(WATER, facecolors="#bcd4e8",
                                     edgecolors="none", zorder=1))
    if len(ROADS):
        ax.add_collection(PolyCollection(ROADS, facecolors="#e4e4e4",
                                         edgecolors="none", zorder=2))
    ax.add_collection(PolyCollection(ROOF, facecolors="#9a9a9a",
                                     edgecolors="none", alpha=.85, zorder=3))
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal")
    ax.set_xlabel("Scene East x (m)"); ax.set_ylabel("Scene North y (m)")
    ax.grid(alpha=.25, zorder=0)


fig = plt.figure(figsize=(15.5, 7.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])

# ---------------- (a) 全景 ----------------
ax = fig.add_subplot(gs[0])
draw_base(ax, ((-1150, 1150), (-1150, 1150)))

COL = {0.0: "#1f77b4", 45.0: "#ff7f0e", 90.0: "#2ca02c"}
NAME = {0.0: "along street", 45.0: "45$^\\circ$", 90.0: "across street"}
for r, c in COL.items():
    m = ax_rel == r
    ax.scatter(ax_pts[m, 0], ax_pts[m, 1], s=1.6, c=c, zorder=5,
               label="Axis A track, %s (%d pts)" % (NAME[r], m.sum()))

ax.scatter(ueB[:, 0], ueB[:, 1], s=90, marker="o", facecolor="#d62728",
           edgecolor="k", linewidth=.8, zorder=7,
           label="Axis B UE, valid (%d)" % len(ueB))
for i, (x, y) in enumerate(ueB, 1):
    ax.annotate(str(i), (x, y), (6, 6), textcoords="offset points",
                fontsize=7.5, zorder=8,
                bbox=dict(fc="w", ec="none", alpha=.7, pad=.6))
ind = np.array(INDOOR, float)
ax.scatter(ind[:, 0], ind[:, 1], s=130, marker="X", c="k", zorder=7,
           label="rejected: indoors (%d)" % len(ind))

# 卫星方位箭头(场景坐标系,+x=东,逆时针)
th = np.radians(SAT_AZ)
ax.annotate("", xy=(950 * np.cos(th), 950 * np.sin(th)), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#8c564b"),
            zorder=9)
ax.text(950 * np.cos(th) * .62, 950 * np.sin(th) * .62,
        "satellite azimuth\n%.0f$^\\circ$ (scene frame)" % SAT_AZ,
        color="#8c564b", fontsize=9, ha="center",
        bbox=dict(fc="w", ec="#8c564b", alpha=.85))
ax.add_patch(plt.Rectangle((-1000, -1000), 2000, 2000, fill=False,
                           ec="k", ls="--", lw=.9, zorder=6))
ax.text(-990, 1015, "OSM extent 2.0 x 2.0 km", fontsize=8)
ax.set_title("(a) Paris scene, 48.864$^\\circ$N 2.324$^\\circ$E — "
             "all simulated UE positions")
ax.legend(loc="lower left", fontsize=7.5, framealpha=.9)

# ---------------- (b) 放大 ----------------
cx, cy = ueB[np.argmin(np.hypot(ueB[:, 0] + 380, ueB[:, 1] + 600))]
ax2 = fig.add_subplot(gs[1])
draw_base(ax2, ((cx - 90, cx + 90), (cy - 90, cy + 90)))
for r, c in COL.items():
    m = ax_rel == r
    ax2.scatter(ax_pts[m, 0], ax_pts[m, 1], s=14, c=c, zorder=5,
                label="Axis A, %s" % NAME[r])
ax2.scatter([cx], [cy], s=170, marker="o", facecolor="#d62728",
            edgecolor="k", zorder=7, label="Axis B UE")
# 2 m 微网格示意
g = np.linspace(-1, 1, 15)
gx, gy = np.meshgrid(g, g)
ax2.scatter(cx + gx.ravel() + 40, cy + gy.ravel() + 45, s=1.4, c="k",
            zorder=7)
ax2.add_patch(plt.Rectangle((cx + 39, cy + 44), 2, 2, fill=False, ec="k",
                            lw=1.1, zorder=8))
ax2.annotate("micro-grid\n15x15 pts in 2 m",
             (cx + 40, cy + 46), (cx + 46, cy + 62), fontsize=8,
             arrowprops=dict(arrowstyle="->", lw=.9),
             bbox=dict(fc="w", ec="k", alpha=.9))
ax2.set_title("(b) Zoom on UE at (%.0f, %.0f): three track directions "
              "and the micro-grid scale" % (cx, cy))
ax2.legend(loc="lower left", fontsize=8, framealpha=.9)

fig.tight_layout()
p = os.path.join(OUT, "ue_map.png")
fig.savefig(p, dpi=135)
print("saved", p)

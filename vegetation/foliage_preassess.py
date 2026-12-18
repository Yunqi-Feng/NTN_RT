# -*- coding: utf-8 -*-
"""植被预评估(纯几何,不跑射线追踪)
问题:对建筑是 LOS 的 (UE, 方向) 里,有多少射线穿过树冠?
树:巴黎官方清单(逐棵有高度)。树冠模型是**假设**:球形,
半径 R = clip(0.25 x 树高, 1.5, 6) m,球心在 0.65 x 树高。另给 R x 1.5 的敏感度。

步骤:
  1. 在全场景 50 m 步长的网格上滑动 400 x 400 m 窗口,找行道树最多、且
     建筑占地比不低于现有两区较小者 90% 的位置,作为"树密区"候选
  2. 现有两区 + 新选树密区,各随机取 600 个室外 UE(离墙脚 ≥ 2 m、不在楼内)
  3. 用 horizon_los 求每个 (UE, 方位) 的建筑地平线,得到对建筑 LOS 的射线
  4. 对这些 LOS 射线,用射线-球相交判断是否穿过树冠,并累加弦长

只回答"有多少射线会碰到树",不给损耗。把弦长换成 dB 需要 ITU-R P.833
的比衰减和季节(有叶 / 无叶)假设,尚未做。

2026-11 的结论:
  * 现有两区:对建筑 LOS 的射线中只有约 1-12% 穿过树冠,树不是现有结果的主要问题
  * 树密区 (-200, +500):25 棵/公顷;10° 时 35.9% 的 LOS 射线穿过树冠
    (冠幅 x1.5 时 46%);而且 10° 的建筑 LOS 概率达 43%,现有两区只有 7-9%
    => 测量区的选取对结论的影响,可能比植被本身更大

【项目索引】
  所属    10. 植被(低成本预评估,决定是否值得把树放进 RT)
  论文    不出图;支撑测量区代表性的讨论
  输入    trees/les_arbres_paris1.json(fetch_trees.py)
          xml/Paris1/meshes/map_10_osm_buildings-roof.ply / -wall.ply
  输出    results/vegetation/foliage_preassess.npz
            els            仰角
            dense_center   新选树密区的中心 (x, y)
            {区名}_{冠幅倍数}  [8 仰角 x 3] 列:建筑 LOS 比例 %、
                           其中穿过树冠的比例 %、穿过者的弦长中位 m
  依赖    run_elev_sweep.read_ply;horizon_los.roof_edges / horizon
  运行    python vegetation/foliage_preassess.py      约 10-20 分钟
  状态    2026-11 从临时目录移入项目,代码未改动
"""
import glob, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "E:/SionnaProjects")
from run_elev_sweep import read_ply
from horizon_los import roof_edges, horizon

LAT0 = 0.5 * (48.85466003417969 + 48.87255859375)
LON0 = 0.5 * (2.309959888458252 + 2.3377699851989746)
MD = 6378137.0 * np.pi / 180.0
CL = np.cos(np.radians(LAT0))
MESH = "E:/SionnaProjects/xml/Paris1/meshes"
ELS = np.array([10, 20, 30, 40, 50, 60, 70, 80], float)
NAZ, NUE = 360, 600
rng = np.random.default_rng(5)

D = json.load(open("E:/SionnaProjects/trees/les_arbres_paris1.json", encoding="utf-8"))
TX = np.array([[(x["geo_point_2d"]["lon"] - LON0) * MD * CL, (x["geo_point_2d"]["lat"] - LAT0) * MD] for x in D])
TH = np.array([float(x["hauteurenm"]) for x in D])
ALN = np.array([x.get("domanialite") == "Alignement" for x in D])   # 行道树
TR0 = np.clip(0.25 * TH, 1.5, 6.0)      # 假设的冠半径 [m]
print("树 %d 棵(行道树 %d),假设冠半径中位 %.1f m" % (len(TX), ALN.sum(), np.median(TR0)))

# 屋顶(占地比与室内判定)、墙脚
V, F = read_ply(os.path.join(MESH, "map_10_osm_buildings-roof.ply"))
T3 = V[np.array([f[:3] for f in F if len(f) >= 3])]
n = np.cross(T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0]); nn = np.linalg.norm(n, axis=1)
up = np.abs(n[:, 2]) / np.maximum(nn, 1e-12) > 0.95
TRI = T3[up][:, :, :2]; TA = 0.5 * nn[up]; TC = TRI.mean(1); tt = cKDTree(TC)
WV, _ = read_ply(os.path.join(MESH, "map_10_osm_buildings-wall.ply"))
WT = cKDTree(WV[WV[:, 2] < 1.0][:, :2])     # 墙脚顶点,用于让 UE 离墙至少 2 m
def inside(p):
    """点 p(xy)是否落在某个屋顶三角形的投影内(重心坐标法)"""
    for j in tt.query_ball_point(p, 60.0):
        a, b, c = TRI[j]; v0, v1, v2 = c - a, b - a, p - a
        d00, d01, d11, d20, d21 = v0@v0, v0@v1, v1@v1, v2@v0, v2@v1
        den = d00*d11 - d01*d01
        if abs(den) < 1e-12: continue
        u = (d11*d20 - d01*d21)/den; v = (d00*d21 - d01*d20)/den
        if u >= 0 and v >= 0 and u + v <= 1: return True
    return False
def built(cx, cy):
    """以 (cx, cy) 为中心的 400 x 400 m 窗口内的建筑占地比(屋顶面积 / 16 万 m2)"""
    m = (np.abs(TC[:, 0] - cx) < 200) & (np.abs(TC[:, 1] - cy) < 200)
    return TA[m].sum() / 160000.0
def ntree(cx, cy, mask=None):
    """同一窗口内的树数;mask 可限定为行道树"""
    m = (np.abs(TX[:, 0] - cx) < 200) & (np.abs(TX[:, 1] - cy) < 200)
    return int((m if mask is None else m & mask).sum())

# ---- 选树密的建成区:行道树最多,且建筑占地比不低于现有两区的较小者
ref = {"区0(现有)": (-382.0, -595.0), "区1(现有)": (602.0, 263.0)}
bmin = min(built(*c) for c in ref.values())
cand = []
for cx in np.arange(-650, 651, 50.0):
    for cy in np.arange(-650, 651, 50.0):
        b = built(cx, cy)
        if b >= 0.9 * bmin:
            cand.append((ntree(cx, cy, ALN), cx, cy, b))
cand.sort(reverse=True)
print("\n候选(400x400 m 窗,行道树数 / 中心 / 建筑占地比),前 5:")
for k in cand[:5]: print("   %4d 棵  (%+.0f, %+.0f)  占地比 %.2f" % k)
best = cand[0]
REG = dict(ref); REG["树密区(新选)"] = (best[1], best[2])

A0, B0, mid = roof_edges(); etree = cKDTree(mid)
# 方位取各 bin 的中心(与 horizon(n_az=NAZ) 的分箱对齐)
az = np.radians(np.arange(NAZ) * 360.0 / NAZ + 180.0 / NAZ)
el = np.radians(ELS)
# 全部 (仰角, 方位) 组合的单位方向向量,按 [仰角, 方位] 展平
DIR = np.stack([np.outer(np.cos(el), np.cos(az)), np.outer(np.cos(el), np.sin(az)),
                np.outer(np.sin(el), np.ones(NAZ))], -1).reshape(-1, 3)      # [8*NAZ,3]
ttree = cKDTree(TX)

def sample(cx, cy):
    """在 400 x 400 m 窗口内随机取 NUE 个室外 UE(离墙脚 ≥ 2 m,且不在楼内)"""
    out = []
    while len(out) < NUE:
        P = np.c_[rng.uniform(cx - 200, cx + 200, 3 * NUE), rng.uniform(cy - 200, cy + 200, 3 * NUE)]
        P = P[WT.query(P)[0] >= 2.0]
        for p in P:
            if not inside(p):
                out.append(p)
                if len(out) >= NUE: break
    return np.array(out)

def run(UE, scale):
    """返回 los [N_ue, 8, NAZ](对建筑是否 LOS)与 chord(穿过树冠的总弦长 [m])

    scale 是冠半径的放大倍数。射线-球相交与 ue_under_canopy.py 相同,
    只是一次对全部方向向量化计算。
    """
    R = TR0 * scale; CZ = 0.65 * TH
    rmax = (CZ.max() + R.max()) / np.tan(el[0]) + R.max() + 1.0
    H = horizon(np.c_[UE, np.full(len(UE), 1.5)], A0, B0, etree, n_az=NAZ)   # [nue, NAZ]
    los = (ELS[None, :, None] > H[:, None, :])                                # [nue, 8, NAZ]
    chord = np.zeros((len(UE), len(ELS) * NAZ))
    for i, p in enumerate(UE):
        jj = ttree.query_ball_point(p, rmax)
        if not jj: continue
        jj = np.asarray(jj)
        w = np.c_[TX[jj] - p, CZ[jj] - 1.5]
        tp = w @ DIR.T
        perp2 = (w * w).sum(1)[:, None] - tp ** 2
        ok = (tp > 0) & (perp2 < (R[jj] ** 2)[:, None])
        chord[i] = np.where(ok, 2 * np.sqrt(np.maximum((R[jj] ** 2)[:, None] - perp2, 0)), 0).sum(0)
    return los, chord.reshape(len(UE), len(ELS), NAZ)

print("\n每区 %d 个室外 UE x %d 方位 x 8 仰角" % (NUE, NAZ))
RES = {}
for name, (cx, cy) in REG.items():
    t0 = time.perf_counter()
    UE = sample(cx, cy)
    dn = ttree.query(UE)[0]; near = TR0[ttree.query(UE)[1]]
    print("\n== %s  中心 (%+.0f, %+.0f):树 %d 棵(%.0f 棵/公顷,行道树 %d),建筑占地比 %.2f,UE 俯视在树冠下 %.1f%%"
          % (name, cx, cy, ntree(cx, cy), ntree(cx, cy) / 16.0, ntree(cx, cy, ALN), built(cx, cy), 100 * np.mean(dn <= near)))
    for scale in (1.0, 1.5):
        los, ch = run(UE, scale)
        pl = 100 * los.mean((0, 2))
        fol = np.array([100 * np.mean(ch[:, k][los[:, k]] > 0) if los[:, k].any() else np.nan for k in range(len(ELS))])
        med = np.array([np.median(ch[:, k][los[:, k] & (ch[:, k] > 0)]) if (los[:, k] & (ch[:, k] > 0)).any() else np.nan for k in range(len(ELS))])
        if scale == 1.0:
            print("   %-34s" % "仰角" + "".join("%7.0f°" % e for e in ELS))
            print("   %-34s" % "对建筑为 LOS 的比例 [%]" + "".join("%8.1f" % v for v in pl))
        tag = "基准冠幅" if scale == 1.0 else "冠幅 x1.5"
        print("   %-34s" % ("LOS 中穿过树冠的比例 [%%] (%s)" % tag) + "".join("%8.1f" % v for v in fol))
        print("   %-34s" % ("   穿过者的弦长中位 [m] (%s)" % tag) + "".join("%8.1f" % v for v in med))
        RES["%s|%.1f" % (name, scale)] = np.c_[pl, fol, med]
    print("   用时 %.0f s" % (time.perf_counter() - t0), flush=True)
os.makedirs("E:/SionnaProjects/results/vegetation", exist_ok=True)
np.savez_compressed("E:/SionnaProjects/results/vegetation/foliage_preassess.npz", els=ELS,
                    dense_center=np.array(REG["树密区(新选)"]), **{k.replace("|", "_"): v for k, v in RES.items()})

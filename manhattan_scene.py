# -*- coding: utf-8 -*-
"""曼哈顿下城场景:直接从 OSM 拉伸建筑,并按楼赋立面材质(不经 Blosm)

为什么不用 Blosm:Blosm 按颜色把建筑合并成几个网格,丢掉每栋楼的身份,没法按楼赋材质;
它也不处理 building:part 的 min_height(悬挑、塔楼坐在裙楼上)。几何工具沿用 bdtopo_buildings.py。

几何(全部为假设或简化,报告时要写明):
  - 建筑:building:part 优先。building 轮廓里若含有 part(part 代表点落在轮廓内),轮廓本身不生成
    (Simple 3D Buildings 约定)。每块从 min_height 拉伸到 height,平顶(roof:shape 忽略)。
  - 高度:height > building:levels × 3.2 m(min_height 同理用 building:min_level)> 默认 9 m。
    height ≤ 0 或 location=underground 的块不生成。
  - 墙:沿边每 ≤ 1 m 一段,在外侧 0.25 m 取探测点,减去所有覆盖该点的其他块的 [min_height, height]
    区间,只生成剩下的部分 → 相邻楼 / 上下叠放的块之间不出现重合的双层墙。
  - 底面:min_height > 0 的块加底面(朝下),若正下方有别的块顶面与之相距 < 0.2 m 则不加。
  - 道路:highway 中线按等级给宽度,逐段生成矩形 + 节点处八边形,材质 asphalt,抬升 0.09 m。
    隧道、building_passage、layer < 0、bridge 不生成(桥的高程未知)。
  - 植被地被:landuse=grass/flowerbed、leisure=park/garden/playground/pitch/dog_park 多边形,
    vegetation_ground,抬升 0.06 m;代表点落在楼内的(屋顶花园)丢掉。行道树(natural=tree 点)不建。
  - 水面:本范围内只有纪念池 / 喷泉等小水体,不建。地面:3 km × 3 km 平面,medium_dry_ground。

立面材质(每块独立判定,来源记录在 results/manhattan_scene/parts.npz):
  优先级 FISP(DOB 立面检查申报,最新周期)> LPC(地标委员会建筑库 mat_prim)> OSM building:material
  > 高度规则(所属楼最高块 ≥ 100 m → glass,否则 concrete)。都按 BIN 关联;part 没有 BIN 时
  继承 type=building 关系或包含它的 building 轮廓的 BIN。
  FISP 一栋楼可能列多种材质:若该块自己的 OSM 材质在 FISP 列表对应的候选里,用块自己的。
  映射表见 FISP_RULES / LPC_MAP / OSM_MAP(都是假设:FISP 的 MASONRY 不分砖与石,一律算 brick;
  天然石 / 铸石 / 混凝土 / 抹灰都算 ITU concrete;铸铁楼只有临街正立面是铸铁:临街墙算 metal,侧墙 / 后墙算 brick,
  开关 CAST_IRON / STREET_D)。
  屋顶统一 concrete(OSM roof:material 绝大多数也是 concrete)。

【项目索引】
  所属    1. 场景构建与核查(纽约曼哈顿下城)
  输入    osm/osm/map_3.osm(Overpass 2026-09-25;map_2 / map_4 与之相同)
          nyc_data/facade_records.json(FISP + LPC 按 BIN 的查询缓存;不存在时在线查询并写入)
  输出    xml/Manhattan/Manhattan_sionna.xml、xml/Manhattan/meshes/*.ply
          results/manhattan_scene/parts.npz(逐块:高度、min_height、材质、来源、BIN)、build_log.txt
  依赖    numpy、scipy、matplotlib(不需要 sionna)
  运行    D:/Anaconda/envs/sionna/python.exe -I manhattan_scene.py [map_3.osm Manhattan]
          map_11(Blosm 2026-12-08 下载,SoHo / 唐人街一带 2 × 2 km):... map_11.osm Manhattan_map11
  状态    2026-12-07 新建;2026-12-08 加命令行参数、FISP/LPC 增量缓存
"""
import json
import math
import os
import sys
import time
import collections
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, r"E:\SionnaProjects")
import bdtopo_buildings as BB          # noqa: E402  几何工具(清环、耳切、桥接、带洞包含测试、PLY 写)

sys.stdout.reconfigure(encoding="utf-8")
ROOT = r"E:\SionnaProjects"
# 用法:manhattan_scene.py [osm 文件名] [场景名];默认 map_3.osm → Manhattan
# 可选:--nomat(不查 FISP/LPC,BIN 材质一律按规则,只为遮挡用的大范围几何);--origin=lat,lon(指定原点,
# 让大范围场景和 map_11 场景坐标一致;默认取 <bounds> 中心);--default=brick(规则默认立面改用 brick)
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in sys.argv[1:] if a.startswith("--")}
OSM_NAME = ARGS[0] if len(ARGS) > 0 else "map_3.osm"
SCENE = ARGS[1] if len(ARGS) > 1 else "Manhattan"
OSM = os.path.join(ROOT, "osm", "osm", OSM_NAME)
CACHE = os.path.join(ROOT, "nyc_data", "facade_records.json")
OUT_DIR = os.path.join(ROOT, "xml", SCENE)
OUT_XML = os.path.join(OUT_DIR, "%s_sionna.xml" % SCENE)
RES_DIR = os.path.join(ROOT, "results", "manhattan_scene" + ("" if SCENE == "Manhattan" else "_" + SCENE))

LEVEL_H = 3.2
DEFAULT_H = 9.0
TALL_GLASS = 100.0
# --default=brick:无记录楼的规则默认立面材质(默认 concrete)。2026-12-10 材质敏感性检查用,只换默认,不动有记录的楼
DEFAULT_MAT = FLAGS.get("--default", "concrete")
assert DEFAULT_MAT in ("concrete", "brick", "glass", "metal"), DEFAULT_MAT
CAST_IRON = "castiron"     # 铸铁楼:临街墙 → metal,其余墙(侧墙、后墙)→ brick(2026-12-07 用户确认)
STREET_D = 15.0            # 墙段中点外侧 STREET_D m 内有车行道中线 → 算临街
STREET_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
             "secondary_link", "tertiary", "tertiary_link", "residential", "unclassified", "living_street",
             "service", "pedestrian"}
WALL_PIECE, PROBE, MIN_WALL = 1.0, 0.25, 0.05
Z_LIFT = {"vegetation_ground": 0.06, "asphalt": 0.09}
PLANE_HALF = 1500.0
ROAD_W = {"motorway": 12, "motorway_link": 7, "trunk": 12, "trunk_link": 7, "primary": 10,
          "primary_link": 7, "secondary": 9, "secondary_link": 6, "tertiary": 8, "tertiary_link": 6,
          "residential": 7, "unclassified": 7, "living_street": 5, "service": 4, "pedestrian": 5,
          "footway": 2, "cycleway": 2, "steps": 2, "path": 2, "track": 3}
VEG = {("landuse", "grass"), ("landuse", "flowerbed"), ("leisure", "park"), ("leisure", "garden"),
       ("leisure", "playground"), ("leisure", "pitch"), ("leisure", "dog_park")}

# 材质(ITU 类型, 厚度 m)。S = 0.3、XPD = 0.1 与巴黎一致。厚度:砌体类沿用巴黎 0.5 m;
# 玻璃幕墙取 0.03 m(双层中空玻璃的玻璃总厚量级);金属 0.01 m(导体,厚度无关紧要)。
MATS = {"ground": ("medium_dry_ground", 2.0), "vegetation_ground": ("medium_dry_ground", 2.0),
        "asphalt": ("asphalt_concrete", 2.0), "roof": ("concrete", 0.2),
        "wall_concrete": ("concrete", 0.5), "wall_brick": ("brick", 0.5),
        "wall_glass": ("glass", 0.03), "wall_metal": ("metal", 0.01)}
WALL_CLASSES = ["concrete", "brick", "glass", "metal"]

LPC_MAP = {"brick": "brick", "masonry": "brick", "terra cotta": "brick", "flemish-bond brick": "brick",
           "cast iron": CAST_IRON, "iron": CAST_IRON, "metal": "metal", "glass": "glass",
           "stone": "concrete", "marble": "concrete", "granite": "concrete", "brownstone": "concrete",
           "limestone": "concrete", "sandstone": "concrete", "concrete": "concrete", "stucco": "concrete",
           "cast stone": "concrete"}
OSM_MAP = {"glass": "glass", "brick": "brick", "metal": "metal", "steel": "metal",
           "stone": "concrete", "granite": "concrete", "marble": "concrete", "concrete": "concrete",
           "plaster": "concrete", "sandstone": "concrete", "limestone": "concrete"}


def fisp_class(mats, types):
    """FISP 多选材质 → (ITU 类别, 候选集合);无法判定返回 (None, ∅)"""
    M = {m.strip().upper() for m in (mats or "").split(";") if m.strip() and m.strip().upper() != "NONE"}
    W = {t.strip().upper() for t in (types or "").split(";") if t.strip()}
    cand = set()
    if M & {"MASONRY", "TERRA COTTA"}:
        cand.add("brick")
    if M & {"NATURAL STONE", "CAST STONE", "CONCRETE", "STUCCO/EIFS", "GFRC"}:
        cand.add("concrete")
    if M & {"CAST IRON"}:
        cand.add(CAST_IRON)
    if M & {"METAL", "SHEET METAL"}:
        cand.add("metal")
    if "GLASS" in M:
        cand.add("glass")
    if "CURTAIN WALL" in W or ("GLASS" in M and M <= {"GLASS", "METAL", "SHEET METAL", "OTHER"}):
        return "glass", cand | {"glass"}
    for c in ("brick", "concrete", CAST_IRON, "metal", "glass"):
        if c in cand:
            return c, cand
    return None, set()


def num(s):
    try:
        return float(str(s).strip().split()[0].replace("m", "").replace(",", "."))
    except Exception:
        return None


# ================================================================ OSM 读取
def read_osm(path):
    root = ET.parse(path).getroot()
    b = root.find("bounds")
    lat0 = 0.5 * (float(b.get("minlat")) + float(b.get("maxlat")))
    lon0 = 0.5 * (float(b.get("minlon")) + float(b.get("maxlon")))
    if "--origin" in FLAGS:
        lat0, lon0 = map(float, FLAGS["--origin"].split(","))
    nodes = {n.get("id"): (float(n.get("lon")), float(n.get("lat"))) for n in root.iter("node")}
    ways, rels = {}, {}
    for w in root.iter("way"):
        ways[w.get("id")] = ([nd.get("ref") for nd in w.iter("nd")],
                             {t.get("k"): t.get("v") for t in w.iter("tag")})
    for r in root.iter("relation"):
        rels[r.get("id")] = ([(m.get("type"), m.get("ref"), m.get("role")) for m in r.iter("member")],
                             {t.get("k"): t.get("v") for t in r.iter("tag")})
    return lat0, lon0, nodes, ways, rels, b


def assemble(way_ids, ways):
    """把若干 way 首尾相接拼成闭合环(节点 id 列表);拼不上的丢掉"""
    segs = [list(ways[w][0]) for w in way_ids if w in ways and len(ways[w][0]) >= 2]
    rings = []
    while segs:
        cur = segs.pop(0)
        changed = True
        while cur[0] != cur[-1] and changed:
            changed = False
            for i, s in enumerate(segs):
                if s[0] == cur[-1]:
                    cur += s[1:]
                elif s[-1] == cur[-1]:
                    cur += s[::-1][1:]
                elif s[-1] == cur[0]:
                    cur = s[:-1] + cur
                elif s[0] == cur[0]:
                    cur = s[::-1][:-1] + cur
                else:
                    continue
                segs.pop(i); changed = True
                break
        if cur[0] == cur[-1] and len(cur) >= 4:
            rings.append(cur)
    return rings


# ================================================================ FISP / LPC
def bin1(v):
    """OSM 的 nycdoitt:bin 偶有 "1002412;1002413"(一个轮廓跨两栋楼):取第一个 7 位数字 BIN"""
    if not v:
        return None
    for tok in str(v).replace(",", ";").split(";"):
        tok = tok.strip()
        if tok.isdigit() and len(tok) == 7:
            return tok
    return None


def fetch_records(bins):
    """增量缓存:只查缓存里 queried 列表没有的 BIN(2026-12-08 起;旧缓存无 queried,则全部重查一次)"""
    old = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else dict(fisp={}, lpc={})
    done = set(old.get("queried", []))
    todo = sorted(b for b in set(bins) - done if b and b.isdigit())
    if not todo:
        return old

    def q(ds, sel, where):
        url = "https://data.cityofnewyork.us/resource/%s.json?" % ds + urllib.parse.urlencode(
            {"$select": sel, "$where": where, "$limit": 50000})
        for k in range(10):
            try:
                return json.load(urllib.request.urlopen(url, timeout=90))
            except Exception as e:
                err = e; time.sleep(10 * (k + 1))
        raise RuntimeError("NYC Open Data 查询失败: %s" % err)

    fisp, lpc = dict(old["fisp"]), dict(old["lpc"])
    print("FISP / LPC:缓存已查 %d 个 BIN,新查 %d 个" % (len(done), len(todo)), flush=True)
    bins = todo
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)

    def save(qd):        # 每批写一次缓存,中断(503)后重跑从断点继续
        rec = dict(fetched=time.strftime("%Y-%m-%d %H:%M"),
                   source="NYC Open Data xubg-57si (FISP), gpmc-yuvp (LPC)",
                   fisp=fisp, lpc=lpc, queried=sorted(qd))
        json.dump(rec, open(CACHE + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        os.replace(CACHE + ".tmp", CACHE)
        return rec

    qd = set(done)
    for i in range(0, len(bins), 50):
        w = "bin in(%s)" % ",".join("'%s'" % b for b in bins[i:i + 50])
        for r in q("xubg-57si", "bin,cycle,exterior_wall_type_s_,exterior_wall_material_s_", w):
            c = int(r.get("cycle") or 0)
            if r["bin"] not in fisp or c >= fisp[r["bin"]]["cycle"]:
                fisp[r["bin"]] = dict(cycle=c, type=r.get("exterior_wall_type_s_"),
                                      mat=r.get("exterior_wall_material_s_"))
        for r in q("gpmc-yuvp", "bin,mat_prim,mat_sec", w):
            lpc[r["bin"]] = dict(prim=r.get("mat_prim"), sec=r.get("mat_sec"))
        qd |= set(bins[i:i + 50])
        save(qd)
        if (i // 50) % 10 == 9:
            print("  已查 %d / %d" % (i + 50, len(bins)), flush=True)
    return save(qd)


# ================================================================ 道路条带
def road_mesh(lines, z):
    V, T = [], []
    for P, w in lines:
        hw = 0.5 * w
        for a, b in zip(P[:-1], P[1:]):
            d = b - a
            L = np.linalg.norm(d)
            if L < 1e-3:
                continue
            n = np.array([-d[1], d[0]]) / L * hw
            k = len(V)
            V += [a - n, b - n, b + n, a + n]
            T += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
        for c in P:                                    # 节点处八边形补缝
            k = len(V)
            V.append(c)
            ang = np.arange(8) * np.pi / 4
            V += list(c + hw * np.c_[np.cos(ang), np.sin(ang)])
            T += [[k, k + 1 + i, k + 1 + (i + 1) % 8] for i in range(8)]
    V = np.asarray(V, float)
    return np.c_[V, np.full(len(V), z)], np.asarray(T, int)


def main():
    t0 = time.time()
    log = []

    def pr(s=""):
        print(s, flush=True); log.append(s)

    os.makedirs(os.path.join(OUT_DIR, "meshes"), exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    lat0, lon0, nodes, ways, rels, bnd = read_osm(OSM)
    MD = 6378137.0 * np.pi / 180.0
    CLat = np.cos(np.radians(lat0))

    def xy(ids):
        ll = np.array([nodes[i] for i in ids if i in nodes])
        return np.c_[(ll[:, 0] - lon0) * MD * CLat, (ll[:, 1] - lat0) * MD]

    pr("OSM %s:原点 lat %.6f lon %.6f;范围 %.0f × %.0f m" % (
        os.path.basename(OSM), lat0, lon0,
        (float(bnd.get("maxlon")) - float(bnd.get("minlon"))) * MD * CLat,
        (float(bnd.get("maxlat")) - float(bnd.get("minlat"))) * MD))

    # ------------------------------------------------ 1. 收集建筑块(way 与 multipolygon)
    def rings_of(kind, oid):
        if kind == "way":
            ids = ways[oid][0]
            return ([ids], []) if len(ids) >= 4 and ids[0] == ids[-1] else ([], [])
        mem = rels[oid][0]
        return (assemble([r for t, r, ro in mem if t == "way" and ro in ("outer", "")], ways),
                assemble([r for t, r, ro in mem if t == "way" and ro == "inner"], ways))

    cand = []
    for oid, (_, t) in ways.items():
        if "building" in t or "building:part" in t:
            cand.append(("way", oid, t))
    for oid, (_, t) in rels.items():
        if t.get("type") == "multipolygon" and ("building" in t or "building:part" in t):
            cand.append(("relation", oid, t))
    # type=building 关系:part / outline 的 BIN 继承
    rel_bin = {}
    for oid, (mem, t) in rels.items():
        if t.get("type") == "building":
            bn = bin1(t.get("nycdoitt:bin"))
            if bn is None:
                for ty, r, ro in mem:
                    if ro == "outline":
                        src = ways.get(r, (None, {}))[1] if ty == "way" else rels.get(r, (None, {}))[1]
                        bn = bin1(src.get("nycdoitt:bin")) or bn
            if bn:
                for ty, r, ro in mem:
                    rel_bin[(ty, r)] = bn

    P = []
    n_skip = collections.Counter()
    for kind, oid, t in cand:
        if t.get("location") == "underground" or t.get("building") == "roof" and "building:part" not in t:
            n_skip["underground/roof-only"] += 1
            continue
        if t.get("building") == "construction" or t.get("building:part") == "construction":
            # 在建:OSM 的 height 常是设计高度(例:2 WTC building=construction、height 373.7、opening_date 2031),
            # 现场实际高度未知 → 不建(假设;2026-12-08 起)
            n_skip["在建 construction"] += 1
            continue
        outs, ins = rings_of(kind, oid)
        if not outs:
            n_skip["无闭合环"] += 1
            continue
        h = num(t.get("height"))
        if h is None and num(t.get("building:levels")) is not None:
            h = LEVEL_H * num(t["building:levels"]) + (num(t.get("roof:levels")) or 0) * LEVEL_H
        hsrc = "height" if num(t.get("height")) is not None else ("levels" if h is not None else "default")
        if h is None:
            h = DEFAULT_H
        hmin = num(t.get("min_height"))
        if hmin is None and num(t.get("building:min_level")) is not None:
            hmin = LEVEL_H * num(t["building:min_level"])
        hmin = max(hmin or 0.0, 0.0)
        if h <= hmin + 0.1:
            n_skip["高度 ≤ min_height"] += 1
            continue
        holes = []
        for R in ins:
            H = BB.clean_ring(xy(R))
            if H is not None:
                holes.append(H if BB.signed_area(H) < 0 else H[::-1])
        for R in outs:
            O = BB.clean_ring(xy(R))
            if O is None:
                n_skip["退化环"] += 1
                continue
            O = O if BB.signed_area(O) > 0 else O[::-1]
            path = BB.Path(O)
            hh = [H for H in holes if path.contains_point(H.mean(0))]
            P.append(dict(kind=kind, id=oid, is_part="building:part" in t, outer=O, holes=hh, h=h, hmin=hmin,
                          hsrc=hsrc, bin=bin1(t.get("nycdoitt:bin")) or rel_bin.get((kind, oid)),
                          osm_mat=(t.get("building:material") or t.get("building:facade:material") or "").lower(),
                          tags=t))
    pr("建筑候选:%d 个块(part %d,building 轮廓 %d);跳过 %s"
       % (len(P), sum(p["is_part"] for p in P), sum(not p["is_part"] for p in P), dict(n_skip)))

    # ------------------------------------------------ 2. 三角剖分 + 代表点
    for p in P:
        a_ref = BB.signed_area(p["outer"]) + sum(BB.signed_area(H) for H in p["holes"])
        p["path"] = BB.ring_path([p["outer"]] + p["holes"])
        Q = BB.bridge_holes(p["outer"], p["holes"]) if p["holes"] else p["outer"]
        T = BB.earclip(Q) if Q is not None else None
        if T is None or abs(BB.tri_area(Q, T).sum() - a_ref) > 0.005 * a_ref + 0.05:
            Q, T = BB.fallback_tri(p["outer"], p["holes"], p["path"])
        p["Q"], p["T"], p["area"] = Q, T, a_ref
        ta = BB.tri_area(Q, T)
        p["rep"] = Q[T[int(np.argmax(ta))]].mean(0)

    # building 轮廓内若有 part 的代表点 → 轮廓不生成(S3DB 约定),但把 BIN 传给没有 BIN 的 part
    parts = [p for p in P if p["is_part"]]
    rep = np.array([p["rep"] for p in parts]) if parts else np.zeros((0, 2))
    keep = []
    n_outline_drop = 0
    for p in P:
        if p["is_part"]:
            keep.append(p); continue
        inside = np.flatnonzero(p["path"].contains_points(rep)) if len(rep) else []
        for i in inside:
            if not parts[i]["bin"] and p["bin"]:
                parts[i]["bin"] = p["bin"]
        if len(inside):
            n_outline_drop += 1
        else:
            keep.append(p)
    P = keep
    # 仍无 BIN 的块:继承包含其代表点的任一 building 轮廓(含被丢掉的)—— 上面已处理;剩下的记 None
    pr("含 part 的 building 轮廓不生成:%d 个;最终块数 %d;有 BIN 的块 %d"
       % (n_outline_drop, len(P), sum(bool(p["bin"]) for p in P)))

    # ------------------------------------------------ 3. 材质
    rec = (dict(fisp={}, lpc={}, fetched="未查询(--nomat)") if "--nomat" in FLAGS
           else fetch_records({p["bin"] for p in P if p["bin"]}))
    pr("FISP / LPC 记录:%d / %d 栋(缓存 %s,%s)" % (len(rec["fisp"]), len(rec["lpc"]),
                                                    os.path.relpath(CACHE, ROOT), rec["fetched"]))
    hmax_bin = collections.defaultdict(float)
    for p in P:
        if p["bin"]:
            hmax_bin[p["bin"]] = max(hmax_bin[p["bin"]], p["h"])
    for p in P:
        own = OSM_MAP.get(p["osm_mat"])
        mat, src = None, None
        f = rec["fisp"].get(p["bin"]) if p["bin"] else None
        if f:
            c, cset = fisp_class(f["mat"], f["type"])
            if c:
                mat, src = (own, "FISP+OSM块") if own in cset else (c, "FISP")
        if mat is None and p["bin"] in rec["lpc"]:
            c = LPC_MAP.get((rec["lpc"][p["bin"]]["prim"] or "").strip().lower())
            if c:
                mat, src = c, "LPC"
        if mat is None and own:
            mat, src = own, "OSM"
        if mat is None:
            hb = hmax_bin[p["bin"]] if p["bin"] else p["h"]
            mat, src = ("glass", "规则≥100m") if hb >= TALL_GLASS else (DEFAULT_MAT, "规则默认")
        p["mat"], p["msrc"] = mat, src

    # ------------------------------------------------ 3b. 道路(墙的临街判定要用)
    lines, street = [], []
    n_road_skip = 0
    for oid, (ids, t) in ways.items():
        hw = t.get("highway")
        if hw not in ROAD_W or t.get("area") == "yes":
            continue
        if t.get("tunnel") in ("yes", "building_passage", "covered") or (num(t.get("layer")) or 0) < 0 \
                or t.get("bridge") not in (None, "no") or t.get("covered") == "yes":
            n_road_skip += 1
            continue
        Q = xy(ids)
        if len(Q) >= 2:
            lines.append((Q, float(num(t.get("width")) or ROAD_W[hw])))
            if hw in STREET_HW:
                street.append(Q)
    AV, AT = road_mesh(lines, Z_LIFT["asphalt"])
    pr("道路:%d 条中线 → %d 个三角形(隧道 / 地下 / 桥 / 有顶跳过 %d 条)" % (len(lines), len(AT), n_road_skip))
    SP = []
    for Q in street:
        for a, b in zip(Q[:-1], Q[1:]):
            n = max(1, int(math.ceil(np.linalg.norm(b - a))))
            SP += list(a + (b - a) * (np.arange(n) / n)[:, None])
    STREE = cKDTree(np.array(SP))

    # ------------------------------------------------ 4. 墙(减去邻块区间)
    bbox = np.array([[p["outer"][:, 0].min(), p["outer"][:, 1].min(), p["outer"][:, 0].max(), p["outer"][:, 1].max()]
                     for p in P])
    cen = 0.5 * (bbox[:, :2] + bbox[:, 2:])
    rad = 0.5 * np.linalg.norm(bbox[:, 2:] - bbox[:, :2], axis=1)

    def inside_any(X):
        tree = cKDTree(X)
        hit = [[] for _ in range(len(X))]
        for k, (c, r) in enumerate(zip(cen, rad)):
            ii = tree.query_ball_point(c, r + 1e-6)
            if ii:
                ii = np.asarray(ii)
                for i in ii[P[k]["path"].contains_points(X[ii])]:
                    hit[i].append(k)
        return hit

    seg = []
    for k, p in enumerate(P):
        for R in [p["outer"]] + p["holes"]:
            for a, b in zip(R, np.roll(R, -1, axis=0)):
                L = float(np.linalg.norm(b - a))
                n = max(1, int(math.ceil(L / WALL_PIECE)))
                d = (b - a) / L
                nrm = np.array([d[1], -d[0]])
                for i in range(n):
                    seg.append((k, a + (b - a) * i / n, a + (b - a) * (i + 1) / n, nrm))
    own = np.array([s[0] for s in seg])
    p0 = np.array([s[1] for s in seg]); p1 = np.array([s[2] for s in seg]); nr = np.array([s[3] for s in seg])
    hit = inside_any(0.5 * (p0 + p1) + PROBE * nr)

    def free_intervals(k, others):
        lo, hi = P[k]["hmin"], P[k]["h"]
        iv = sorted((P[j]["hmin"], P[j]["h"]) for j in others if j != k)
        out, z = [], lo
        for a, b in iv:
            if b <= z or a >= hi:
                continue
            if a > z:
                out.append((z, min(a, hi)))
            z = max(z, b)
            if z >= hi:
                break
        if z < hi:
            out.append((z, hi))
        return tuple((round(a, 3), round(b, 3)) for a, b in out if b - a > MIN_WALL)

    ivs = [free_intervals(own[i], hit[i]) for i in range(len(seg))]
    WV = {c: [] for c in WALL_CLASSES}
    WT = {c: [] for c in WALL_CLASSES}
    L_tot = collections.Counter()
    n_ci = collections.Counter()
    i = 0
    while i < len(seg):
        j = i
        while (j + 1 < len(seg) and own[j + 1] == own[i] and np.allclose(p0[j + 1], p1[j])
               and np.allclose(nr[j + 1], nr[i]) and ivs[j + 1] == ivs[i]):
            j += 1
        c = P[own[i]]["mat"]
        a, b = p0[i], p1[j]
        if c == CAST_IRON:
            m = 0.5 * (a + b)
            q = STREE.query_ball_point(m, STREET_D)
            front = bool(q) and bool(np.any((STREE.data[q] - m) @ nr[i] > 1.0))
            c = "metal" if front else "brick"
            n_ci[c] += np.linalg.norm(b - a) * sum(z1 - z0 for z0, z1 in ivs[i])
        for z0, z1 in ivs[i]:
            V, T = WV[c], WT[c]
            n0 = len(V)
            V += [[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]]
            T += [[n0, n0 + 1, n0 + 2], [n0, n0 + 2, n0 + 3]]
            L_tot[c] += np.linalg.norm(b - a) * (z1 - z0)
        i = j + 1
    tot = sum(L_tot.values())
    pr("墙面积(生成部分)%.2f km²:" % (tot / 1e6) + ",".join(
        "%s %.0f%%" % (c, 100 * L_tot[c] / tot) for c in WALL_CLASSES))
    pr("铸铁楼的墙:临街 → metal %.0f m²,侧墙 / 后墙 → brick %.0f m²" % (n_ci["metal"], n_ci["brick"]))

    # ------------------------------------------------ 5. 屋顶 + 底面
    RV, RT = [], []
    nv = 0
    reps = np.array([p["rep"] for p in P])
    rep_hit = inside_any(reps)
    n_bottom = 0
    for k, p in enumerate(P):
        RV.append(np.c_[p["Q"], np.full(len(p["Q"]), p["h"])]); RT.append(p["T"] + nv); nv += len(p["Q"])
        if p["hmin"] > 0.05:
            below = [j for j in rep_hit[k] if j != k and abs(P[j]["h"] - p["hmin"]) < 0.2]
            if not below:
                RV.append(np.c_[p["Q"], np.full(len(p["Q"]), p["hmin"])]); RT.append(p["T"][:, ::-1] + nv)
                nv += len(p["Q"]); n_bottom += 1
    RV, RT = np.vstack(RV), np.vstack(RT)

    # ------------------------------------------------ 6. 植被

    GV, GT = [], []
    nv = 0
    n_roofgarden = 0
    for oid, (ids, t) in ways.items():
        if not any((k, t.get(k)) in VEG for k in ("landuse", "leisure")) or len(ids) < 4 or ids[0] != ids[-1]:
            continue
        O = BB.clean_ring(xy(ids))
        if O is None:
            continue
        O = O if BB.signed_area(O) > 0 else O[::-1]
        T = BB.earclip(O)
        if T is None:
            continue
        r = O[T[int(np.argmax(BB.tri_area(O, T)))]].mean(0)
        if inside_any(r[None])[0]:
            n_roofgarden += 1
            continue
        GV.append(np.c_[O, np.full(len(O), Z_LIFT["vegetation_ground"])]); GT.append(T + nv); nv += len(O)
    GV, GT = np.vstack(GV), np.vstack(GT)
    pr("植被地被:%d 个三角形(代表点在楼内、视为屋顶花园丢掉 %d 个)" % (len(GT), n_roofgarden))

    # ------------------------------------------------ 7. 写网格与 XML
    md = os.path.join(OUT_DIR, "meshes")
    shapes = []
    for c in WALL_CLASSES:
        if WT[c]:
            BB.write_ply(os.path.join(md, "walls_%s.ply" % c), np.array(WV[c]), np.array(WT[c]))
            shapes.append(("walls_%s" % c, "wall_%s" % c))
    BB.write_ply(os.path.join(md, "roofs.ply"), RV, RT); shapes.append(("roofs", "roof"))
    BB.write_ply(os.path.join(md, "roads.ply"), AV, AT); shapes.append(("roads", "asphalt"))
    BB.write_ply(os.path.join(md, "vegetation.ply"), GV, GT); shapes.append(("vegetation", "vegetation_ground"))
    L = PLANE_HALF
    BB.write_ply(os.path.join(md, "ground.ply"), [[-L, -L, 0], [L, -L, 0], [L, L, 0], [-L, L, 0]],
                 [[0, 1, 2], [0, 2, 3]]); shapes.append(("ground", "ground"))

    root = ET.Element("scene", {"version": "2.1.0"})
    used = {m for _, m in shapes}
    for mid, (ity, th) in MATS.items():
        if mid not in used:
            continue
        b = ET.SubElement(root, "bsdf", {"type": "itu-radio-material", "id": mid, "name": mid})
        ET.SubElement(b, "string", {"name": "type", "value": ity})
        ET.SubElement(b, "float", {"name": "scattering_coefficient", "value": "0.3"})
        ET.SubElement(b, "float", {"name": "xpd_coefficient", "value": "0.1"})
        ET.SubElement(b, "float", {"name": "thickness", "value": str(th)})
    for name, mid in shapes:
        s = ET.SubElement(root, "shape", {"type": "ply", "id": "shp_" + name, "name": "shp_" + name})   # 不能与材质重名;Sionna 会去掉 "mesh-" 前缀,所以不用它
        ET.SubElement(s, "string", {"name": "filename", "value": "meshes/%s.ply" % name})
        ET.SubElement(s, "boolean", {"name": "face_normals", "value": "true"})
        ET.SubElement(s, "ref", {"id": mid, "name": "bsdf"})
    tree = ET.ElementTree(root)
    ET.indent(tree, "\t")
    tree.write(OUT_XML, encoding="utf-8")

    # ------------------------------------------------ 8. 统计与输出
    H = np.array([p["h"] for p in P]); A = np.array([p["area"] for p in P])
    pr("块高度:中位 %.1f m,p90 %.1f m,最高 %.1f m;高度来源 %s"
       % (np.median(H), np.percentile(H, 90), H.max(), dict(collections.Counter(p["hsrc"] for p in P))))
    pr("材质来源(块数):%s" % dict(collections.Counter(p["msrc"] for p in P)))
    pr("材质(块数):%s" % dict(collections.Counter(p["mat"] for p in P)))
    pr("底面:%d 个块加了底面" % n_bottom)
    pr("三角形:墙 %s,屋顶+底面 %d,道路 %d,植被 %d" % (
        {c: len(WT[c]) for c in WALL_CLASSES}, len(RT), len(AT), len(GT)))
    top = sorted(range(len(P)), key=lambda k: -P[k]["h"])[:12]
    pr("最高 12 块:")
    for k in top:
        p = P[k]
        pr("  %s/%s  h %.0f m  min %.0f  足迹 %.0f m²  BIN %s  材质 %s(%s)  name %s"
           % (p["kind"], p["id"], p["h"], p["hmin"], p["area"], p["bin"], p["mat"], p["msrc"],
              p["tags"].get("name", "")))
    np.savez(os.path.join(RES_DIR, "parts.npz"), osm_kind=np.array([p["kind"] for p in P]),
             osm_id=np.array([p["id"] for p in P]), h=H, hmin=np.array([p["hmin"] for p in P]), area=A,
             rep=reps, bin=np.array([str(p["bin"]) for p in P]), mat=np.array([p["mat"] for p in P]),
             msrc=np.array([p["msrc"] for p in P]), hsrc=np.array([p["hsrc"] for p in P]),
             origin=np.array([lat0, lon0]))
    pr("场景:%s;用时 %.0f s" % (OUT_XML, time.time() - t0))
    open(os.path.join(RES_DIR, "build_log.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""OSM 里有没有树和道路的位置与属性?(为植被损耗与交通模型摸底)

回答 "加 vegetation loss 和 traffic model 时,树和道路的具体位置知不知道":
  树    natural=tree 单株节点、tree_row 行道树线、面状植被(公园、草地等),
        以及树节点带了哪些属性(树种、高度、胸围、冠幅……)
  道路  按 highway 类型统计段数与总长,机动车道路的车道数、宽度、
        路边停车等标签覆盖率,以及红绿灯、公交站、停车场数量

2026-11 的结论:
  * OSM 有 7,471 个树节点,但几乎没有冠幅;后来改用官方清单(fetch_trees.py)
  * 道路几何齐全(机动车道路约 80.6 km),但路边停车只有约 7% 有标注,
    交通量 OSM 完全没有 => 车辆只能按假设密度摆放

【项目索引】
  所属    10. 植被(及交通建模的前期摸底)
  论文    不出图
  输入    osm/osm/map_10.osm
  输出    只打印
  依赖    无项目内依赖
  运行    python vegetation/osm_trees_roads.py
  状态    2026-11 从临时目录移入项目,代码未改动
"""
import sys, re
import xml.etree.ElementTree as ET
from collections import Counter
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
root = ET.parse("E:/SionnaProjects/osm/osm/map_10.osm").getroot()
nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node")}

# ---- 树
# tree_nodes 单株树节点数;ttag 这些节点上各属性标签的出现次数
tree_nodes, ttag = 0, Counter()
for n in root.iter("node"):
    t = {x.get("k"): x.get("v") for x in n.findall("tag")}
    if t.get("natural") == "tree":
        tree_nodes += 1
        for k in ("species", "genus", "height", "circumference", "diameter_crown", "leaf_type", "leaf_cycle", "start_date"):
            if k in t: ttag[k] += 1
# 线状(行道树线)与面状植被
rows, areas = 0, Counter()
for w in root.iter("way"):
    t = {x.get("k"): x.get("v") for x in w.findall("tag")}
    if t.get("natural") == "tree_row": rows += 1
    for k, v in (("natural", "wood"), ("landuse", "forest"), ("leisure", "park"), ("leisure", "garden"), ("landuse", "grass")):
        if t.get(k) == v: areas[k + "=" + v] += 1
print("树")
print("  natural=tree 单株节点: %d" % tree_nodes)
for k, c in ttag.most_common():
    print("     带 %-16s %5d (%.0f%%)" % (k, c, 100 * c / max(tree_nodes, 1)))
print("  natural=tree_row 行道树线: %d" % rows)
print("  面状植被:", dict(areas))

# ---- 道路
M = 6378137.0 * np.pi / 180.0          # 每度对应米数
def length(w):
    """一条 way 的折线长度 [m](局部平面近似)"""
    ll = [nodes[r.get("ref")] for r in w.findall("nd") if r.get("ref") in nodes]
    if len(ll) < 2: return 0.0
    ll = np.array(ll); c = np.cos(np.radians(ll[:, 0].mean()))
    d = np.diff(ll, axis=0)
    return float(np.sum(np.hypot(d[:, 0] * M, d[:, 1] * M * c)))
hw, L, tags = Counter(), Counter(), Counter()   # 各 highway 类型的段数、总长;机动车道路的标签计数
nveh, Lveh = 0, 0.0
# 算作机动车道路的 highway 类型(不含步行道、自行车道、台阶等)
VEH = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "service", "living_street",
       "primary_link", "secondary_link", "tertiary_link", "trunk_link"}
for w in root.iter("way"):
    t = {x.get("k"): x.get("v") for x in w.findall("tag")}
    h = t.get("highway")
    if not h: continue
    l = length(w); hw[h] += 1; L[h] += l
    if h in VEH:
        nveh += 1; Lveh += l
        for k in ("lanes", "width", "oneway", "maxspeed", "name", "surface", "parking:lane:both", "parking:both", "cycleway", "busway", "lanes:bus"):
            if k in t: tags[k] += 1
print("\n道路(highway=*)")
for h, c in hw.most_common(14):
    print("  %-16s %5d 段  %7.1f km" % (h, c, L[h] / 1e3))
print("  机动车道路合计 %d 段, %.1f km" % (nveh, Lveh / 1e3))
print("  机动车道路的标签覆盖率:")
for k, c in tags.most_common():
    print("     %-20s %5d (%.0f%%)" % (k, c, 100 * c / max(nveh, 1)))
# 点状交通设施
sig = sum(1 for n in root.iter("node") if any(x.get("k") == "highway" and x.get("v") == "traffic_signals" for x in n.findall("tag")))
bus = sum(1 for n in root.iter("node") if any(x.get("k") == "highway" and x.get("v") == "bus_stop" for x in n.findall("tag")))
park = sum(1 for e in list(root.iter("way")) + list(root.iter("node")) if any(x.get("k") == "amenity" and x.get("v") == "parking" for x in e.findall("tag")))
print("  红绿灯节点 %d, 公交站 %d, 停车场 %d" % (sig, bus, park))

# -*- coding: utf-8 -*-
"""只查元数据与计数,不下载数据本体

在决定是否下载巴黎官方树木清单之前,先确认:
  * 数据集有哪些字段(有无高度、胸围、冠幅)、许可、更新时间
  * 场景范围内、两个测量区(各 400 x 400 m)内各有多少棵,与 OSM 对比

两个测量区的范围与 run_elev_sweep.py 的区域 0、1 一致,写成相对场景
原点的米数,再换回经纬度查询。OSM 对照数(64、72)是同一窗口内的
OSM natural=tree 节点数,在代码里写死。

【项目索引】
  所属    10. 植被(下载前的探查)
  论文    不出图
  输入    网络:opendata.paris.fr 数据集 les-arbres 的元数据与 records 计数接口
  输出    只打印
  依赖    只用标准库与 numpy
  运行    python vegetation/tree_inventory_probe.py      需联网
  状态    2026-11 从临时目录移入项目,代码未改动
"""
import json, sys, urllib.parse, urllib.request
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
BASE = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/les-arbres"
# 场景原点 = OSM 导入范围中心(与 scene_audit/ 下各脚本一致)
LAT0 = 0.5 * (48.85466003417969 + 48.87255859375)
LON0 = 0.5 * (2.309959888458252 + 2.3377699851989746)
MD = 6378137.0 * np.pi / 180.0
CL = np.cos(np.radians(LAT0))
def get(u):
    """GET 一个 URL 并解析 JSON"""
    with urllib.request.urlopen(u, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))
m = get(BASE)          # 数据集元数据
print("数据集:", m.get("dataset_id"))
md = m.get("metas", {}).get("default", {})
print("标题:", md.get("title"), "| 许可:", md.get("license"), "| 更新:", md.get("modified"), "| 记录数:", md.get("records_count"))
print("字段:")
for f in m.get("fields", []):
    print("   %-28s %-12s %s" % (f.get("name"), f.get("type"), f.get("label")))
def count(lat1, lon1, lat2, lon2, extra=""):
    """范围内的记录数(limit=0 只返回 total_count,不返回记录)"""
    w = "in_bbox(geo_point_2d, %.6f, %.6f, %.6f, %.6f)" % (lat1, lon1, lat2, lon2)
    if extra: w += " and " + extra
    return get(BASE + "/records?" + urllib.parse.urlencode({"where": w, "limit": 0}))["total_count"]
def box(x0, x1, y0, y1):
    """场景坐标 [m] 的矩形 -> (lat_min, lon_min, lat_max, lon_max)"""
    return (LAT0 + y0 / MD, LON0 + x0 / (MD * CL), LAT0 + y1 / MD, LON0 + x1 / (MD * CL))
print()
sc = (48.85466, 2.30996, 48.87256, 2.33777)       # 整个场景
print("场景范围内:%d 棵(OSM 为 7471)" % count(*sc))
# 400 x 400 m = 16 公顷,所以 棵/公顷 = 棵数 / 16
for nm, b, osm in (("区0", box(-582, -182, -795, -395), 64), ("区1", box(402, 802, 63, 463), 72)):
    n = count(*b)
    print("%s 400x400 m:%d 棵 = %.0f 棵/公顷(OSM 为 %d)" % (nm, n, n / 16.0, osm))
print("\n示例记录:")
r = get(BASE + "/records?" + urllib.parse.urlencode({"where": "in_bbox(geo_point_2d, %.6f, %.6f, %.6f, %.6f)" % box(402, 802, 63, 463), "limit": 2}))
for x in r["results"]:
    print("  ", {k: v for k, v in x.items() if k not in ("geo_point_2d",)})

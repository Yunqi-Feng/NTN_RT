# -*- coding: utf-8 -*-
"""下载巴黎官方行道树 / 园林树清单(Paris1 场景范围内)并打印概况

数据:Paris Open Data 数据集 "les-arbres"(ODbL 许可),逐棵记录位置、
高度 hauteurenm [m]、胸围 circonferenceencm [cm]、类型 domanialite
(Alignement = 行道树,Jardin = 园林等)、生长阶段、树种。
**没有冠幅字段**,所以后续脚本里的树冠半径都是假设值。

服务:opendata.paris.fr Explore API v2.1 的 exports/json 端点,limit=-1
表示一次导出全部匹配记录;用 in_bbox 按 Paris1 的 OSM 导入范围筛选。

【项目索引】
  所属    10. 植被(取数据)
  论文    不出图;树的位置与高度来源
  输入    网络:https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/les-arbres
  输出    trees/les_arbres_paris1.json(2026-11 下载:6,389 棵,3.14 MB)
          ★ trees/ 目录需已存在,脚本不会创建
  依赖    只用标准库与 numpy
  运行    python vegetation/fetch_trees.py      需联网
  状态    2026-11 从临时目录移入项目,代码未改动;数据已在盘上,无需重下
"""
import json, os, sys, urllib.parse, urllib.request
from collections import Counter
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
OUT = "E:/SionnaProjects/trees/les_arbres_paris1.json"
# in_bbox(字段, lat_min, lon_min, lat_max, lon_max):与 fetch_bdtopo.py 同一范围
u = ("https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/les-arbres/exports/json?"
     + urllib.parse.urlencode({"where": "in_bbox(geo_point_2d, 48.85466, 2.30996, 48.87256, 2.33777)", "limit": -1}))
with urllib.request.urlopen(u, timeout=300) as r:
    raw = r.read()
open(OUT, "wb").write(raw)                 # 原样保存服务器返回的 JSON
D = json.loads(raw.decode("utf-8"))        # 一个列表,每个元素是一棵树的属性字典
print("已存 %s  %.2f MB,%d 棵" % (OUT, os.path.getsize(OUT) / 1e6, len(D)))
# 缺失值记为 0,统计时只看 > 0 的
h = np.array([x.get("hauteurenm") or 0 for x in D], float)
c = np.array([x.get("circonferenceencm") or 0 for x in D], float)
print("高度 > 0 的 %.0f%%:中位 %.0f m,10-90%% %.0f-%.0f m,最大 %.0f" % (100*np.mean(h>0), np.median(h[h>0]), np.percentile(h[h>0],10), np.percentile(h[h>0],90), h.max()))
print("胸围 > 0 的 %.0f%%:中位 %.0f cm,10-90%% %.0f-%.0f cm" % (100*np.mean(c>0), np.median(c[c>0]), np.percentile(c[c>0],10), np.percentile(c[c>0],90)))
print("类型 domanialite:", Counter(x.get("domanialite") for x in D).most_common(6))
print("生长阶段:", Counter(x.get("stadedeveloppement") for x in D).most_common(6))
print("树种前 6:", Counter(x.get("libellefrancais") for x in D).most_common(6))
print("高度 > 40 m 的(疑似录入错误):%d 棵" % int(np.sum(h > 40)))

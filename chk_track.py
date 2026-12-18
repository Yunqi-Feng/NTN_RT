# -*- coding: utf-8 -*-
"""检查粗糙度测试用的直线轨迹里有多少点在室内 —— 决定其绝对数值可不可信"""
import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
src = open("run_axis_a.py", encoding="utf-8").read()
head = src.split("# ---------------- 生成轨迹")[0]
head = head.replace("from snapshot_pipeline import Snapshotter", "")
head = head.replace("os.path.dirname(os.path.abspath(__file__))", "'.'")
exec(head)
for ux, uy in [(-380., -600.), (600., 260.)]:
    ni = nc = 0
    for j in range(101):
        p = np.array([ux + j * 0.5, uy])
        if indoors(p):
            ni += 1
        elif wall_tree.query(p)[0] < 2.0:
            nc += 1
    print("轨迹 (%.0f,%.0f)->+x 50 m:101 点中 室内 %d,离墙<2m %d,"
          "有效 %d (%.0f%%)" % (ux, uy, ni, nc, 101 - ni - nc,
                                100 * (101 - ni - nc) / 101))

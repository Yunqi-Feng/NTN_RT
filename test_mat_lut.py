# -*- coding: utf-8 -*-
"""回归检查:FastSolver 材质查表 vs 逐 object_id 精确比较

背景:2026-11-20 发现 lsp() 用 np.minimum(obj, len(lut)-1) 查表,把
INVALID_SHAPE(0xFFFFFFFF,"该深度无交互")夹到最大 object_id(Paris1
里是 38 = asphalt),mat_asphalt 被算成 ~99.9%。修复后用本脚本确认:
  1. 快照里确实含 INVALID_SHAPE(否则测试不到这个 bug);
  2. 旧写法在该快照上复现错误(证明测试有判别力);
  3. 新写法与精确比较的每种材质占比一致(check_mat_lut 内部断言)。
固定快照:UE (-380, -600, 1.5),仰角 30°,方位 -154°。
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from fast_solver import FastSolver                       # noqa

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
UE, EL, AZ = [-380.0, -600.0, 1.5], 30.0, -154.0
INVALID = np.uint32(0xFFFFFFFF)

S = FastSolver(SCENE, samples=2_000_000, clean_every=0)
d = S.solve(UE, EL, AZ)
P, obj = d["P"], d["obj"]
print("路径数 %d,obj dtype %s,深度 %d" % (d["n_full"], obj.dtype, obj.shape[0]))

n_inv = int((obj == INVALID).sum())
print("INVALID_SHAPE 位置数 %d / %d" % (n_inv, obj.size))
assert n_inv > 0, "快照里没有 INVALID_SHAPE,测不到这个 bug"

# 旧写法(仅用于证明测试能抓住它)
mi_old = S._lut[np.minimum(obj, len(S._lut) - 1)]
res = S.check_mat_lut(d)                     # 新写法 vs 精确,不一致会抛错

print("\n%-20s %10s %10s %10s" % ("材质", "旧查表", "新查表", "精确"))
n_diff_old = 0
for i, nm in enumerate(S.mats):
    m = (mi_old == i).any(axis=0)
    old = float(P[m].sum() / P.sum())
    new, ex = res[nm]
    n_diff_old += abs(old - ex) > 1e-12
    print("%-20s %9.2f%% %9.2f%% %9.2f%%" % (nm, 100 * old, 100 * new, 100 * ex))

assert n_diff_old > 0, "旧写法在本快照上没有出错,测试没有判别力"
print("\nOK:新查表与精确比较一致;旧查表有 %d 种材质出错" % n_diff_old)

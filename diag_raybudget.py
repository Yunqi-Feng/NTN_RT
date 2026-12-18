# -*- coding: utf-8 -*-
"""§6.4 / Test B 后半:d_corr 随射线预算怎么变

文档 §5 的判读:
  "Higher ray budgets stabilize LSPs and increase estimated distance
   -> Path-search incompleteness contributed to decorrelation"

之前只测了 LSP **点值**的收敛(bench_solver.py),没测它传导到 d_corr。
若 d_corr 随 samples_per_src 单调上升且未饱和,说明路径搜索不完整
在人为制造去相关;若已饱和,则可排除这条。

在轴 A 的全部 969 个位置上重跑 0.5e6 和 8e6(2e6 已有),仰角 25°。
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snapshot_pipeline import Snapshotter      # noqa

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
A_DIR = r"E:\SionnaProjects\results\axis_a"
EL, AZ = 25.0, -154.0
BUDGETS = [500_000, 8_000_000]

ref = np.load(os.path.join(A_DIR, "axis_a_dd05_el25.npz"), allow_pickle=True)
PX, PY = np.asarray(ref["px"], float), np.asarray(ref["py"], float)
print("位置 %d 个,仰角 %.0f°" % (len(PX), EL))

for ns in BUDGETS:
    fn = os.path.join(A_DIR, "axis_a_dd05_el25_s%03d.npz" % (ns // 100_000))
    if os.path.exists(fn):
        print("%s 已存在,跳过" % os.path.basename(fn))
        continue
    S = Snapshotter(SCENE, samples=ns)
    rows, t0 = [], time.perf_counter()
    for i, (x, y) in enumerate(zip(PX, PY)):
        ue = [float(x), float(y), 1.5]
        d = S.solve(ue, EL, AZ)
        rows.append(S.aggregate(d, EL, AZ, ue))
        if (i + 1) % 200 == 0:
            e = time.perf_counter() - t0
            print("  %4d/%d  %.1f min(剩约 %.1f min)"
                  % (i + 1, len(PX), e / 60, e / (i + 1) * (len(PX) - i - 1)
                     / 60), flush=True)
    ka = [k for k, v in rows[0].items() if isinstance(v, np.ndarray)]
    ks = sorted({k for r in rows for k, v in r.items()
                 if isinstance(v, (np.floating, np.integer, int, float))})
    out = {k: np.stack([r[k] for r in rows]) for k in ka}
    out.update({k: np.array([float(r.get(k, 0.0)) for r in rows])
                for k in ks})
    for k in ("track_id", "lag_m", "px", "py", "rel_dir"):
        out[k] = ref[k]
    out["samples_per_src"] = ns
    np.savez_compressed(fn, **out)
    print("已保存 %s (%.1f min)" % (os.path.basename(fn),
                                    (time.perf_counter() - t0) / 60))
    del S
print("完成")

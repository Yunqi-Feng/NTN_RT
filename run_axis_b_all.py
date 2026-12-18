# -*- coding: utf-8 -*-
"""批量跑轴 B:读 ue_positions.txt,逐个位置调用 run_axis_b

已有 npz 的位置自动跳过,所以中断后可直接重跑继续。
"""
import os
import sys
import time
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "ue_positions.txt")
OUT = os.path.join(HERE, "results", "axis_b")
PY = sys.executable
EL_LO, EL_HI = 10.0, 80.0

sys.stdout.reconfigure(encoding="utf-8")

pos = []
for line in open(LIST, encoding="utf-8"):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    x, y = line.split()[:2]
    pos.append((float(x), float(y)))

print("共 %d 个 UE 位置,仰角 %.0f-%.0f°" % (len(pos), EL_LO, EL_HI))
t_all = time.time()
for i, (x, y) in enumerate(pos, 1):
    fn = os.path.join(OUT, "axis_b_ue_%+05d_%+05d.npz" % (x, y))
    if os.path.exists(fn):
        print("[%2d/%d] (%+.0f, %+.0f) 已有结果,跳过" % (i, len(pos), x, y))
        continue
    print("\n" + "#" * 80)
    print("[%2d/%d] UE (%+.0f, %+.0f)   累计耗时 %.1f min"
          % (i, len(pos), x, y, (time.time() - t_all) / 60))
    print("#" * 80, flush=True)
    t0 = time.time()
    r = subprocess.run([PY, os.path.join(HERE, "run_axis_b.py"),
                        str(x), str(y), str(EL_LO), str(EL_HI)],
                       cwd=HERE)
    print(">>> 退出码 %d,用时 %.1f min" % (r.returncode,
                                           (time.time() - t0) / 60),
          flush=True)

print("\n全部完成,总耗时 %.1f min" % ((time.time() - t_all) / 60))

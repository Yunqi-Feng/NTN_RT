# -*- coding: utf-8 -*-
"""稳态时间:沿卫星过境轨迹的 LSP 去相关,换算成秒

NTN 的关键区别:UE 几乎静止,去相关由**卫星运动**驱动。
所以稳态时间 = 角度去相关距离(度) / 角速率(度/秒),
这正是轴 B 测的量(轴 A 测的是 UE 位移的空间相关距离,是另一个轴)。

数据:15 个 UE x 341 个快照,仰角 10-80°,存有 dtheta_dt。
⚠️ 轴 B 跑的时候 edge_diffraction 没开,而 NLOS 下绕射占 14-23% 功率,
   所以这里的数字需要重跑确认;本脚本先看量级与趋势是否合理。


【项目索引】
  所属    3. 稳态时间(早期版,基于轴 B v1)
  论文    不直接引用。正式的稳态时间图 fig08 由 gen_matlab.g_stationary 从 v2 数据
          (results/axis_b2/b2_ue*_coarse.npz)计算,但复用了本文件的 acf_1e()
  输入    results/axis_b/axis_b_ue_*.npz(v1,绕射未开)
  输出    只打印
  依赖    无项目内依赖
  运行    python analyze_stationary_time.py
  状态    数字已被 v2 取代;acf_1e() 仍被 gen_matlab.py 导入使用,不要删
"""
import os
import sys
import glob
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
B = r"E:\SionnaProjects\results\axis_b"
# 3 个室内 UE 早已移入 results/axis_b/_rejected_indoor/,
# 主目录里的 15 个全部室外,无需再过滤。
BANDS = [(10, 25), (25, 40), (40, 55), (55, 70), (70, 81)]
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True)]


def acf_1e(theta, x, nbin=40):
    """按 Δθ 分箱的 ACF -> 1/e 穿越(度)。先去掉一阶趋势。"""
    o = np.argsort(theta)
    th, v = theta[o], x[o]
    g = np.isfinite(v)
    th, v = th[g], v[g]
    if len(th) < 20:
        return np.nan
    v = v - np.polyval(np.polyfit(th, v, 1), th)
    step = np.median(np.diff(th))
    bins = np.arange(0, nbin * step + 1e-9, step)
    ctr = 0.5 * (bins[:-1] + bins[1:])
    num = np.zeros(len(ctr)); cnt = np.zeros(len(ctr))
    D = np.abs(th[:, None] - th[None, :])
    P = v[:, None] * v[None, :]
    idx = np.digitize(D.ravel(), bins) - 1
    ok = (idx >= 0) & (idx < len(ctr))
    np.add.at(num, idx[ok], P.ravel()[ok]); np.add.at(cnt, idx[ok], 1.0)
    with np.errstate(invalid="ignore"):
        a = (num / np.maximum(cnt, 1)) / v.var()
    a[cnt < 20] = np.nan
    t = 1 / np.e
    pc, pa = 0.0, 1.0
    for c, y in zip(ctr, a):
        if not np.isfinite(y):
            continue
        if y < t <= pa:
            return float(pc + (pa - t) / (pa - y) * (c - pc))
        pc, pa = c, y
    return np.nan


files = [f for f in sorted(glob.glob(os.path.join(B, "axis_b_ue_*.npz")))]
rows = {}
rate = {}
for fn in files:
    d = np.load(fn, allow_pickle=True)
    el = np.asarray(d["elev"], float)
    dth = np.abs(np.asarray(d["dtheta_dt"], float))
    los = np.asarray(d["mech_los"]) > 1e-9
    for lo, hi in BANDS:
        m = (el >= lo) & (el < hi)
        if m.sum() < 25:
            continue
        rate.setdefault((lo, hi), []).append(np.median(dth[m]))
        for key, lab, lg in LSPS:
            x = np.asarray(d[key], float)
            if lg:
                x = np.log10(np.maximum(x, 1e-3))
            dc = acf_1e(el[m], x[m])
            if np.isfinite(dc):
                rows.setdefault((lab, lo, hi), []).append(dc)

print("轴 B:%d 个室外 UE,仰角 10-80°,341 个快照/UE" % len(files))
print("\n卫星角速率 dθ/dt [度/秒](近天顶过境)")
print("%-12s" % "仰角档" + "".join("%12s" % ("%.0f-%.0f°" % b)
                                   for b in BANDS))
print("%-12s" % "中位" + "".join("%12.4f" % np.median(rate[b])
                                 for b in BANDS))
print("\n角度去相关距离 Δθ_corr [度] / 稳态时间 [秒]")
print("%-10s" % "LSP" + "".join("%18s" % ("%.0f-%.0f°" % b) for b in BANDS))
for _, lab, _ in LSPS:
    line = "%-10s" % lab
    for b in BANDS:
        k = (lab,) + b
        if k not in rows:
            line += "%18s" % "—"; continue
        dth = float(np.median(rows[k]))
        t = dth / float(np.median(rate[b]))
        line += "%18s" % ("%.2f° / %.1f s" % (dth, t))
    print(line)
print("""
判读:稳态时间 = Δθ_corr / (dθ/dt)。低仰角角速率小,同样的角度
去相关对应更长的时间;高仰角角速率大(近天顶最快),稳态时间最短。
这是 NTN 特有的 —— 地面模型里稳态时间由 UE 速度决定。""")

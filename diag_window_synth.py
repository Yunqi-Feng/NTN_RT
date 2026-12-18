# -*- coding: utf-8 -*-
"""判别实验:d_corr 随去趋势窗口增长,是估计器偏差还是多尺度场?

实测(CL, 25° NLOS):窗口 20->200 m,d_corr 1.34->4.47 m,双对数斜率 0.52。

混淆项:对**固定真值的单尺度场**,估计器偏差本身也会产生同样的增长
(60 m 轨迹在真值 10 m 处只回收 0.26x,400 m 区域回收 0.93x)。

判别:在**同一批真实坐标**上造已知单尺度的合成场,跑同样的窗口扫描。
  * 合成场也给 L^0.5 增长且不饱和  -> 观测到的增长全是估计器偏差,
                                     多尺度结论垮掉
  * 合成场在真值处饱和、实测继续涨 -> 实测场确有超出单尺度的结构
对照三个真值(2 / 8.5 / 30 m)覆盖短、中、长三种假设。


【项目索引】
  所属    6. 相关距离(诊断:窗口效应的合成场对照)
  论文    不出图
  输入    results/axis_a2d/axis_a2d_el25.npz(实测场与坐标)
  输出    只打印
  依赖    无项目内依赖
  运行    python diag_window_synth.py
  状态    已完成
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
F = r"E:\SionnaProjects\results\axis_a2d\axis_a2d_el25.npz"
STEP = 2.0
WINS = [20.0, 30.0, 44.0, 60.0, 100.0, 200.0]
NL, MINP = 40, 60
TRUE = [2.0, 8.5, 30.0]
N_REAL = 12
RNG = np.random.default_rng(7)


def along_row_dcorr(px, py, x, win, order=1):
    """与 diag_detrend_window.py 完全相同的流程"""
    num = np.zeros(NL); cnt = np.zeros(NL); pool = []
    for yv in np.unique(py):
        s = np.flatnonzero(py == yv)
        if len(s) < 8:
            continue
        o = np.argsort(px[s]); s = s[o]
        xs, vs = px[s], x[s]
        k = np.round((xs - xs.min()) / STEP).astype(int)
        nseg = 1 if win is None else max(1, int(np.ceil(
            (k.max() + 1) * STEP / win)))
        for ed in np.array_split(np.arange(k.max() + 1), nseg):
            m = np.isin(k, ed)
            if m.sum() < 8:
                continue
            kk, vv = k[m], vs[m]
            v = np.full(kk.max() - kk.min() + 1, np.nan)
            v[kk - kk.min()] = vv - np.polyval(
                np.polyfit(kk * STEP, vv, order), kk * STEP)
            pool.append(v[np.isfinite(v)])
            for j in range(min(NL, len(v))):
                a, b = v[:len(v) - j], v[j:]
                g = np.isfinite(a) & np.isfinite(b)
                num[j] += np.nansum(a[g] * b[g]); cnt[j] += g.sum()
    if not pool:
        return np.nan
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MINP] = np.nan
    th = 1 / np.e
    lag = np.arange(NL) * STEP
    for i in range(1, NL):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return lag[i - 1] + (acf[i - 1] - th) / (acf[i - 1] - acf[i]) * STEP
    return np.nan


f = np.load(F)
px = np.asarray(f["px"], float); py = np.asarray(f["py"], float)
los = np.asarray(f["mech_los"]) > 1e-9
sel = ~los & np.isfinite(np.asarray(f["cl_db"], float))
px, py = px[sel], py[sel]
P = np.c_[px, py]
print("坐标:axis_a2d el25 的 %d 个 NLOS 点(200x200 m x 2 区域,2 m 网格)"
      % len(P))
D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)

print("\n%-22s" % "场" + "".join("%9s" % ("%.0f m" % w) for w in WINS)
      + "%11s" % "双对数斜率")


def slope(ws, ds):
    """d_corr 随窗口长度变化的线性斜率(只用有限值)"""
    g = np.isfinite(ds)
    if g.sum() < 3:
        return np.nan
    return float(np.polyfit(np.log(np.array(ws)[g]),
                            np.log(np.array(ds)[g]), 1)[0])


# 实测
x = np.asarray(f["cl_db"], float)[sel]
row = [along_row_dcorr(px, py, x, w) for w in WINS]
print("%-22s" % "实测 CL" + "".join("%9.2f" % d for d in row)
      + "%11.2f" % slope(WINS, row))

# 合成单尺度场
for dc in TRUE:
    C = np.exp(-D / dc) + 1e-8 * np.eye(len(P))
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        print("%-22s cholesky 失败" % ("合成 单尺度 %.1f m" % dc))
        continue
    acc = []
    for _ in range(N_REAL):
        v = L @ RNG.standard_normal(len(P))
        acc.append([along_row_dcorr(px, py, v, w) for w in WINS])
    m = np.nanmean(np.array(acc), axis=0)
    print("%-22s" % ("合成 单尺度 %.1f m" % dc)
          + "".join("%9.2f" % d for d in m) + "%11.2f" % slope(WINS, m))

print("""
判读:
  * 合成单尺度场若在真值附近饱和(斜率 -> 0),而实测斜率保持 0.5,
    则实测场确有超出单尺度的结构
  * 若合成场也给 ~0.5 的斜率且不饱和,则增长全是估计器偏差,
    "多尺度"的证据只剩变差函数的 AIC 一条
""")

# -*- coding: utf-8 -*-
"""去趋势窗口长度如何决定测到的 d_corr —— 1D/2D 矛盾的根源

现象(同为 25°):
  * axis_a 轨迹数据(逐轨迹一阶去趋势,轨迹长 22-44 m):CL 的 ACF
    在 2.8 m 处精确归零,d_corr = 1.34 m
  * 200x200 m 区域(全区域平面去趋势):ACF 在 3 m 处仍有 0.678,
    d_corr = 8.52 m
两者差 6 倍,且不是噪声。

假设:在一条 L 米长的轨迹上做一阶拟合,会把尺度 ~L 的成分当作"趋势"
减掉。L = 22-44 m 时,8 m 的成分有相当一部分被吃掉。

检验:在 **同一批** 200x200 m 的 8032 点上,把网格行切成不同长度的
"伪轨迹",逐条一阶去趋势后算沿行 ACF。若 d_corr 随窗口长度单调上升
并在 L >> d_corr 时收敛到 8.5 m,则假设成立。


【项目索引】
  所属    6. 相关距离(诊断:去趋势窗口长度)
  论文    不出图;解释早期一维与二维结果的矛盾
  输入    results/axis_a2d/axis_a2d_el25.npz(未抽稀的 2 m 全网格)
  输出    只打印
  依赖    无项目内依赖
  运行    python diag_detrend_window.py
  状态    已完成;是估计器偏差还是多尺度场,由 diag_window_synth.py 判别
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
F = r"E:\SionnaProjects\results\axis_a2d\axis_a2d_el25.npz"
STEP = 2.0
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True)]
WINS = [20.0, 30.0, 44.0, 60.0, 100.0, 200.0, None]   # None = 不切,整行
NL, MINP = 40, 60


def along_row_dcorr(px, py, x, win, order=1):
    """把每一行(y 相同)切成长 win 的段,逐段一阶去趋势,算沿行 ACF"""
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
        edges = np.array_split(np.arange(k.max() + 1), nseg)
        for ed in edges:
            m = np.isin(k, ed)
            if m.sum() < 8:
                continue
            kk, vv = k[m], vs[m]
            v = np.full(kk.max() - kk.min() + 1, np.nan)
            fit = np.polyval(np.polyfit(kk * STEP, vv, order), kk * STEP)
            v[kk - kk.min()] = vv - fit
            pool.append(v[np.isfinite(v)])
            for j in range(min(NL, len(v))):
                a, b = v[:len(v) - j], v[j:]
                g = np.isfinite(a) & np.isfinite(b)
                num[j] += np.nansum(a[g] * b[g]); cnt[j] += g.sum()
    if not pool:
        return np.nan, None
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MINP] = np.nan
    th = 1 / np.e
    lag = np.arange(NL) * STEP
    for i in range(1, NL):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return (lag[i - 1] + (acf[i - 1] - th) / (acf[i - 1] - acf[i])
                    * STEP), acf
    return np.nan, acf


f = np.load(F)
px = np.asarray(f["px"], float); py = np.asarray(f["py"], float)
los = np.asarray(f["mech_los"]) > 1e-9
sel = ~los
print("数据:200x200 m x 2 区域,2 m 网格,25° NLOS %d 点" % sel.sum())
print("\n%-8s" % "去趋势窗口" + "".join("%9s" % ("%.0f m" % w if w else "整行")
                                        for w in WINS))
for key, lab, lg in LSPS:
    x = np.asarray(f[key], float)
    if lg:
        x = np.log10(np.maximum(x, 1e-3))
    s = sel & np.isfinite(x)
    row = []
    for w in WINS:
        d, _ = along_row_dcorr(px[s], py[s], x[s], w)
        row.append(d)
    print("%-8s" % lab + "".join("%9.2f" % d if np.isfinite(d) else "%9s" % "—"
                                 for d in row))

print("\nCL 的沿行 ACF 随窗口变化(前 8 个 lag):")
x = np.asarray(f["cl_db"], float)
s = sel & np.isfinite(x)
print("  %-10s" % "lag m" + "".join("%8.0f" % (j * STEP) for j in range(8)))
for w in WINS:
    d, acf = along_row_dcorr(px[s], py[s], x[s], w)
    print("  %-10s" % ("%.0f m" % w if w else "整行")
          + "".join("%8.3f" % acf[j] if np.isfinite(acf[j]) else "%8s" % "—"
                    for j in range(8)) + "   d_corr %.2f" % d)
print("""
判读:若 d_corr 随窗口单调上升并收敛,则 axis_a 的 1.34 m 与二维的
8.52 m **都不是错的** —— 它们是在不同去趋势尺度下测到的不同成分。
那么 LSP 场是多尺度的,38.811 的单指数空间一致性模型无法表示它。""")

# -*- coding: utf-8 -*-
"""二维 d_corr 对去趋势阶数 / 拟合窗 / 区域的稳健性

疑点:200x200 m 上只拿掉一阶平面,残余的高阶确定性趋势会伪装成长程相关,
把 d_corr 顶高。合成场验证用的是无趋势纯指数场,没覆盖这一条。

判读:
  * 若 d_corr 随去趋势阶数单调下降且不收敛 -> 结果被残余趋势主导,不可用
  * 若 1 阶与 2 阶接近(差 < 20%)-> 趋势已拿干净,8.5 m 是真信号
  * 同时报两个区域各自的 d_corr:若差异远大于 bootstrap CI,说明空间非均匀


【项目索引】
  所属    6. 相关距离(诊断:去趋势阶数、拟合窗、区域)
  论文    不出图;"一阶平面去趋势已足够" 的依据
  输入    results/axis_a2d/axis_a2d_el*.npz
  输出    只打印
  依赖    无项目内依赖
  运行    python diag_detrend_order.py
  状态    已完成
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A2 = r"E:\SionnaProjects\results\axis_a2d"
STEP, MAX_LAG, MINP = 2.0, 60.0, 300
BINS = np.arange(0.0, MAX_LAG + STEP, STEP)
CTR = 0.5 * (BINS[:-1] + BINS[1:])
NB = len(CTR)
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True)]


def design(P, order):
    """多项式去趋势的设计矩阵(坐标先去中心);order = 1 为平面,2 为二次曲面"""
    x = P[:, 0] - P[:, 0].mean(); y = P[:, 1] - P[:, 1].mean()
    cols = [np.ones(len(P))]
    if order >= 1:
        cols += [x, y]
    if order >= 2:
        cols += [x * x, y * y, x * y]
    if order >= 3:
        cols += [x ** 3, y ** 3, x * x * y, x * y * y]
    return np.column_stack(cols)


def dcorr(P, v, drop_self=False):
    """距离分箱 ACF 与 1/e 相关距离;drop_self 时剔除零距离点对"""
    num = np.zeros(NB); cnt = np.zeros(NB)
    for i in range(0, len(v), 1200):
        sl = slice(i, i + 1200)
        d = np.linalg.norm(P[sl, None, :] - P[None, :, :], axis=2)
        p = v[sl, None] * v[None, :]
        idx = np.digitize(d.ravel(), BINS) - 1
        ok = (idx >= 0) & (idx < NB)
        if drop_self:
            ok &= (d.ravel() > 1e-9)
        np.add.at(num, idx[ok], p.ravel()[ok]); np.add.at(cnt, idx[ok], 1.0)
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / v.var()
    acf[cnt < MINP] = np.nan
    th = 1 / np.e
    pc, pa = 0.0, 1.0
    out = np.nan
    for c, a in zip(CTR, acf):
        if not np.isfinite(a):
            continue
        if a < th <= pa:
            out = float(pc + (pa - th) / (pa - a) * (c - pc)); break
        pc, pa = c, a
    return out, acf


def prep(f, key, lg, sel, order, reg):
    """取出某 LSP(lg 时取 log10),按区域用 order 阶多项式去趋势"""
    x = np.asarray(f[key], float)
    if lg:
        x = np.log10(np.maximum(x, 1e-3))
    s = sel & np.isfinite(x)
    P = np.c_[f["px"][s], f["py"][s]]; rr = reg[s]
    v = np.empty(s.sum())
    for r in np.unique(rr):
        m = rr == r
        M = design(P[m], order)
        v[m] = x[s][m] - M @ np.linalg.lstsq(M, x[s][m], rcond=None)[0]
    return P, v, rr


for el, state in ((25.0, "NLOS"), (60.0, "LOS")):
    fn = os.path.join(A2, "axis_a2d_el%02.0f.npz" % el)
    if not os.path.exists(fn):
        print("\n[%.0f° 未完成]" % el); continue
    f = np.load(fn)
    reg = f["region"]
    los = np.asarray(f["mech_los"]) > 1e-9
    sel = los if state == "LOS" else ~los
    print("\n" + "=" * 92)
    print("仰角 %.0f°  %s  —— d_corr [m] 对去趋势阶数的稳健性" % (el, state))
    print("=" * 92)
    print("%-7s %9s %9s %9s %9s %11s %11s"
          % ("LSP", "0阶(仅均值)", "1阶平面", "2阶", "3阶",
             "区域0(1阶)", "区域1(1阶)"))
    for key, lab, lg in LSPS:
        row = []
        for o in (0, 1, 2, 3):
            P, v, rr = prep(f, key, lg, sel, o, reg)
            row.append(dcorr(P, v)[0])
        per = []
        for r in (0, 1):
            P, v, rr = prep(f, key, lg, sel & (reg == r), 1, reg)
            per.append(dcorr(P, v)[0])
        print("%-7s %9.2f %9.2f %9.2f %9.2f %11.2f %11.2f"
              % (lab, row[0], row[1], row[2], row[3], per[0], per[1]))

    # 去掉自配对 bin 的影响(step=2 m 时 bin0 只含 d=0)
    print("\n  含/不含自配对的首 bin 对照(CL,1阶):")
    P, v, rr = prep(f, "cl_db", False, sel, 1, reg)
    for ds, nm in ((False, "含自配对"), (True, "剔除自配对")):
        d, acf = dcorr(P, v, drop_self=ds)
        print("    %-10s d_corr %.2f m   ACF 前 6 bin %s"
              % (nm, d, " ".join("%.3f" % a if np.isfinite(a) else "—"
                                 for a in acf[:6])))

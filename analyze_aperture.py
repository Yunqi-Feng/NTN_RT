# -*- coding: utf-8 -*-
"""d_corr 对"定义 LSP 所用的局部平均孔径"的依赖

动机:我们的 LSP 是**单点**算的,没有空间平均,能分辨米级结构 ->
      d_corr ~ 1 m。而实测的 LSP 是在 10-40 λ 的窗口内局部平均得到的,
      那正好把米级结构低通滤掉。38.811/38.901 从未规定这个孔径。

做法:对沿轨迹的 LSP 序列做长度 W 的滑动平均(功率域平均,与实测一致),
      再重算 d_corr,看它随 W 怎么长。

★ 判读的关键:滑动平均**本身**就会制造相关性。对白噪声做宽度 W 的
  滑动平均,得到的 ACF 是三角形,1/e 处约 0.63W。所以必须把实测
  d_corr(W) 与这个"平凡预期"对比:
      d_corr(W) ≈ 0.63W   -> 平均窗之外没有真实长程结构
      d_corr(W) >> 0.63W  -> 存在被单点测量掩盖的长程结构
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
A = r"E:\SionnaProjects\results\axis_a"
D_D = 0.5
LAM = 0.15
WINDOWS = [0.0, 1.5, 3.0, 6.0, 12.0]      # m;对应 0 / 10 / 20 / 40 / 80 λ


def dcorr(v_by_track, order=1):
    nl = 120
    num = np.zeros(nl); cnt = np.zeros(nl); pool = []
    for k, x in v_by_track:
        if len(x) < 15:
            continue
        v = np.full(k.max() + 1, np.nan)
        v[k] = x - np.polyval(np.polyfit(k * D_D, x, order), k * D_D)
        pool.append(v[np.isfinite(v)])
        for j in range(min(nl, len(v))):
            a, b = v[:len(v) - j], v[j:]
            g = np.isfinite(a) & np.isfinite(b)
            num[j] += np.nansum(a[g] * b[g]); cnt[j] += g.sum()
    if not pool:
        return np.nan
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < 50] = np.nan
    th = 1 / np.e
    for i in range(1, nl):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return (i - 1 + (acf[i - 1] - th) / (acf[i - 1] - acf[i])) * D_D
    return np.nan


def smooth(k, x, W, power_domain):
    """沿**真实 lag** 做宽度 W 的滑动平均(缺口按实际间距处理)"""
    if W <= 0:
        return x
    out = np.empty_like(x)
    pos = k * D_D
    for i in range(len(x)):
        m = np.abs(pos - pos[i]) <= W / 2
        if power_domain:          # dB/log 量先回线性域再平均,与实测一致
            out[i] = 10 * np.log10(np.mean(10 ** (x[m] / 10)))
        else:
            out[i] = x[m].mean()
    return out


for el in (25.0, 60.0):
    d = np.load(os.path.join(A, "axis_a_dd05_el%02.0f.npz" % el),
                allow_pickle=True)
    los = np.asarray(d["mech_los"]) > 1e-9
    print("\n" + "=" * 92)
    print("仰角 %.0f°   d_corr [m] 随局部平均孔径 W 的变化" % el)
    print("=" * 92)
    hdr = "%-10s %6s" % ("LSP", "状态")
    for W in WINDOWS:
        hdr += "%11s" % ("W=%.1fm" % W if W else "单点")
    print(hdr + "%12s" % "38.811")
    for key, lab, lg, pw in (("cl_db", "CL", False, True),
                             ("ds_ns", "lgDS", True, False),
                             ("asa_deg", "lgASA", True, False)):
        for st, mm in (("NLOS", ~los), ("LOS", los)):
            if mm.sum() < 60:
                continue
            line = "%-10s %6s" % (lab, st)
            for W in WINDOWS:
                tr = []
                for t in np.unique(d["track_id"][mm]):
                    s = mm & (d["track_id"] == t)
                    if s.sum() < 15:
                        continue
                    x = d[key][s].astype(float)
                    if lg:
                        x = np.log10(np.maximum(x, 1e-3))
                    k = np.round(d["lag_m"][s] / D_D).astype(int)
                    tr.append((k, smooth(k, x, W, pw and not lg)))
                line += "%11.1f" % dcorr(tr)
            ref = {"CL": "37/50", "lgDS": "30/40", "lgASA": "15/50"}[lab]
            print(line + "%12s" % ref)
    print("  平凡预期(纯噪声经 W 滑动平均): " +
          "  ".join("W=%.1f->%.1f m" % (W, 0.63 * W) for W in WINDOWS[1:]))

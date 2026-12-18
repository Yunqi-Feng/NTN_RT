# -*- coding: utf-8 -*-
"""d_corr 随射线预算的变化(文档 §6.4 / Test B 后半)"""
import os
import sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
A = r"E:\SionnaProjects\results\axis_a"
D_D, NL, MINP = 0.5, 60, 40
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]
FILES = [("axis_a_dd05_el25_s005.npz", 0.5e6),
         ("axis_a_dd05_el25.npz", 2e6),
         ("axis_a_dd05_el25_s080.npz", 8e6)]


def dcorr(x, tid, lag, los, order=1):
    m0 = (~los) & np.isfinite(x)
    num = np.zeros(NL); cnt = np.zeros(NL); pool = []
    for t in np.unique(tid[m0]):
        s = m0 & (tid == t)
        if s.sum() < 15:
            continue
        k = np.round(lag[s] / D_D).astype(int)
        v = np.full(k.max() + 1, np.nan)
        v[k] = x[s] - np.polyval(np.polyfit(k * D_D, x[s], order), k * D_D)
        pool.append(v[np.isfinite(v)])
        for j in range(min(NL, len(v))):
            a, b = v[:len(v) - j], v[j:]
            g = np.isfinite(a) & np.isfinite(b)
            num[j] += np.nansum(a[g] * b[g]); cnt[j] += g.sum()
    if not pool:
        return np.nan, np.nan
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MINP] = np.nan
    th = 1 / np.e
    for i in range(1, NL):
        if np.isfinite(acf[i]) and acf[i] < th <= acf[i - 1]:
            return (i - 1 + (acf[i - 1] - th) / (acf[i - 1] - acf[i])) * D_D, \
                acf[1]
    return np.nan, acf[1]


print("=" * 92)
print("d_corr 随射线预算(仰角 25°,NLOS,969 个位置,其余设置不变)")
print("=" * 92)
print("%-10s %10s %10s %10s %10s %10s %12s"
      % ("samples", "路径数中位", "CL", "lgDS", "lgASA", "lgZSA", "ACF(0.5m) CL"))
for fn, ns in FILES:
    p = os.path.join(A, fn)
    if not os.path.exists(p):
        print("%-10s 缺文件 %s" % ("%.0e" % ns, fn))
        continue
    f = np.load(p, allow_pickle=True)
    tid, lag = f["track_id"], f["lag_m"]
    los = np.asarray(f["mech_los"]) > 1e-9
    row, a1 = [], np.nan
    for key, lab, lg in LSPS[:4]:
        x = f[key].astype(float)
        if lg:
            x = np.log10(np.maximum(x, 1e-3))
        v, aa = dcorr(x, tid, lag, los)
        row.append(v)
        if lab == "CL":
            a1 = aa
    print("%-10s %10d %10.2f %10.2f %10.2f %10.2f %12.3f"
          % ("%.0e" % ns, int(np.median(f["n_full"])), *row, a1))
print("""
判读(文档 §5):
  d_corr 随预算单调上升且未饱和 -> 路径搜索不完整在制造去相关
  d_corr 已饱和                -> 可排除这条
""")

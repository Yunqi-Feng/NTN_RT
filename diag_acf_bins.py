# -*- coding: utf-8 -*-
"""§6.1 零成本诊断:看**经验** ACF 在各物理 lag 上的实际取值与点对数

回答文档 §1 末尾的第一诊断问题:
    "Does the measured autocorrelation already fall to approximately 0.635
     at the first 0.5 m lag, or does it start higher and collapse later?"
并检验:
    * 拟合是不是被**第一个 bin** 单独带着走
    * 长 lag 的噪声尾巴有没有污染拟合
    * M1 (a=1) vs M2 (a 自由) —— 注意 nugget 模型要求 0 < a <= 1
"""
import os
import sys
import numpy as np
from scipy.optimize import curve_fit

sys.stdout.reconfigure(encoding="utf-8")
A = r"E:\SionnaProjects\results\axis_a"
D_D, NL, MINP = 0.5, 40, 30
SHOW = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True),
        ("asa_deg", "lgASA", True), ("zsa_deg", "lgZSA", True),
        ("xpr_db", "XPR", False)]


def m1(d, dc):
    return np.exp(-d / dc)


def m2(d, a, dc):
    return a * np.exp(-d / dc)


def acf_of(d, key, lg, state, order=1):
    x = d[key].astype(float)
    if lg:
        x = np.log10(np.maximum(x, 1e-3))
    m0 = (d["los"] if state == "LOS" else ~d["los"]) & np.isfinite(x)
    num = np.zeros(NL); cnt = np.zeros(NL); pool = []
    for t in np.unique(d["tid"][m0]):
        s = m0 & (d["tid"] == t)
        if s.sum() < 15:
            continue
        k = np.round(d["lag"][s] / D_D).astype(int)
        v = np.full(k.max() + 1, np.nan)
        v[k] = x[s] - np.polyval(np.polyfit(k * D_D, x[s], order), k * D_D)
        pool.append(v[np.isfinite(v)])
        for j in range(min(NL, len(v))):
            a, b = v[:len(v) - j], v[j:]
            g = np.isfinite(a) & np.isfinite(b)
            num[j] += np.nansum(a[g] * b[g]); cnt[j] += g.sum()
    if not pool:
        return None, None
    var = np.var(np.concatenate(pool))
    with np.errstate(invalid="ignore"):
        acf = (num / np.maximum(cnt, 1)) / var
    acf[cnt < MINP] = np.nan
    return acf, cnt


for el, st in ((25.0, "NLOS"), (60.0, "LOS")):
    f = np.load(os.path.join(A, "axis_a_dd05_el%02.0f.npz" % el),
                allow_pickle=True)
    d = dict(cl_db=f["cl_db"], ds_ns=f["ds_ns"], asa_deg=f["asa_deg"],
             zsa_deg=f["zsa_deg"], xpr_db=f["xpr_db"],
             los=np.asarray(f["mech_los"]) > 1e-9,
             tid=f["track_id"], lag=f["lag_m"])
    print("\n" + "=" * 104)
    print("仰角 %.0f°  %s  —— 经验 ACF 实测值(括号内为点对数)" % (el, st))
    print("=" * 104)
    hdr = "%-8s" % "LSP"
    for s in SHOW:
        hdr += "%16s" % ("lag %.1f m" % s)
    print(hdr)
    for key, lab, lg in LSPS:
        acf, cnt = acf_of(d, key, lg, st)
        if acf is None:
            continue
        line = "%-8s" % lab
        for s in SHOW:
            j = int(round(s / D_D))
            line += ("%16s" % "—") if (j >= NL or not np.isfinite(acf[j])) \
                else "%11.3f(%4d)" % (acf[j], cnt[j])
        print(line)
    # 理论参照
    for dc, nm in ((1.1, "理论 dc=1.1 m"), (7.0, "理论 dc=7 m"),
                   (10.0, "理论 dc=10 m")):
        print("%-8s" % nm + "".join("%16.3f" % np.exp(-s / dc) for s in SHOW))

    print("\n  M1 (a=1) vs M2 (a 自由) 拟合,lag 0.5-4 m:")
    print("  %-8s %10s %12s %10s %12s %10s"
          % ("LSP", "M1 dc", "M1 残差RMS", "M2 a", "M2 dc", "M2 残差RMS"))
    for key, lab, lg in LSPS:
        acf, cnt = acf_of(d, key, lg, st)
        if acf is None:
            continue
        lag = np.arange(NL) * D_D
        m = np.isfinite(acf) & (lag >= 0.5) & (lag <= 4.0)
        if m.sum() < 4:
            continue
        try:
            p1, _ = curve_fit(m1, lag[m], acf[m], p0=[1.2],
                              bounds=(0.05, 60))
            r1 = np.sqrt(np.mean((acf[m] - m1(lag[m], *p1)) ** 2))
            p2, _ = curve_fit(m2, lag[m], acf[m], p0=[0.9, 1.2],
                              bounds=([0.05, 0.05], [2.0, 60]))
            r2 = np.sqrt(np.mean((acf[m] - m2(lag[m], *p2)) ** 2))
            flag = "  <- a>1,与 nugget 相反" if p2[0] > 1.02 else ""
            print("  %-8s %10.2f %12.4f %10.3f %12.2f %10.4f%s"
                  % (lab, p1[0], r1, p2[0], p2[1], r2, flag))
        except Exception as e:
            print("  %-8s 拟合失败 %s" % (lab, type(e).__name__))

print("""
判读要点:
  * 第一个 lag(0.5 m)的实测值若接近 0.635,则与 dc=1.1 m 自洽;
    若接近 0.93-0.95,则与 dc=7-10 m 自洽
  * nugget 模型要求 0 < a <= 1。若拟合给出 a > 1,说明 ACF 在零点附近
    **比指数更平**,方向与 nugget 相反 —— 可排除提取噪声
""")

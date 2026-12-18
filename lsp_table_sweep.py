# -*- coding: utf-8 -*-
"""把仰角扫描的 LSP 整理成 TR 38.811 表格格式(mu / sigma,逐仰角)

替代 lsp_vs_38811.py 的数据源:
  * 旧:轴 B 的 15 个 UE x 281 个仰角快照,**且没开 edge_diffraction**
  * 新:每仰角 3000 个独立位置 x 8 个仰角,绕射开启
之前报的"lgDS/lgASA/lgZSA 与 38.811 相差 0.1-0.3(log10)"基于漏绕射
的数据,CL 一项受影响最大(实测开绕射后低 2.2 dB),需要重做。

标准约定:
    lgDS  = log10(DS / 1 s)   -> 我们的 DS 以 ns 计,需 -9
    lgASA = log10(ASA / 1 deg),lgZSA 同理
    SF    = CL 相对同仰角同状态均值的残差(标准定义 SF 均值为 0)
    CL    NLOS 杂波损耗 dB
⚠️ K 不在本表:它需要微网格,扫描为省时间没算。K 走 run_fine_k.py。
⚠️ 本表未施加任何路径提取门限;标准的实测值通常用 25-30 dB 动态范围,
   直接比 mu 会偏(实测门限敏感性:LSP 均值在不同门限下可变 15-33 倍)。


【项目索引】
  所属    5. LSP 与 38.811 对比(整理成 38.811 表格格式)
  论文    LSP 表格(mu / sigma,逐仰角,分 LOS / NLOS)
  输入    results/elev_sweep/dcorr_el*.npz
  输出    只打印
  依赖    无项目内依赖
  运行    python lsp_table_sweep.py
  状态    已完成
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
SW = r"E:\SionnaProjects\results\elev_sweep"
ORDER = [("lgDS", "lgDS = log10(DS/1s)"), ("lgASA", "lgASA"),
         ("lgZSA", "lgZSA"), ("SF", "SF [dB]"), ("XPR", "XPR [dB]"),
         ("CL", "CL [dB]")]

files = sorted(f for f in os.listdir(SW) if f.startswith("dcorr_el"))
els, D = [], {}
for fn in files:
    f = np.load(os.path.join(SW, fn))
    el = float(f["elev"]); els.append(el)
    los = np.asarray(f["mech_los"]) > 1e-9
    cl = np.asarray(f["cl_db"], float)
    d = dict(los=los, CL=cl,
             lgDS=np.log10(np.maximum(np.asarray(f["ds_ns"], float),
                                      1e-3)) - 9.0,
             lgASA=np.log10(np.maximum(np.asarray(f["asa_deg"], float), 1e-3)),
             lgZSA=np.log10(np.maximum(np.asarray(f["zsa_deg"], float), 1e-3)),
             XPR=np.asarray(f["xpr_db"], float))
    sf = np.full_like(cl, np.nan)
    for st in (True, False):
        m = (los == st) & np.isfinite(cl)
        if m.sum() > 20:
            sf[m] = cl[m] - cl[m].mean()
    d["SF"] = sf
    D[el] = d

for st, nm in ((False, "NLOS"), (True, "LOS")):
    print("\n" + "=" * 104)
    print("巴黎密集城区,2 GHz,方位 -154°,%s —— LSP 的 mu / sigma" % nm)
    print("=" * 104)
    print("%-22s" % "仰角 ->" + "".join("%10s" % ("%.0f°" % e) for e in els))
    for key, lab in ORDER:
        for stat in ("mu", "sd"):
            line = "%-22s" % (lab if stat == "mu" else "")
            for e in els:
                d = D[e]
                m = (d["los"] == st) & np.isfinite(d[key])
                line += ("%10s" % "—") if m.sum() < 20 else \
                    "%10.2f" % (d[key][m].mean() if stat == "mu"
                                else d[key][m].std())
            print(line + ("   mu" if stat == "mu" else "   sigma"))
    print("%-22s" % "样本数"
          + "".join("%10d" % ((D[e]["los"] == st).sum()) for e in els))
print("""
注:SF 的 sigma 才是可比量(mu 按定义为 0)。
    CL 的 mu 是绝对杂波损耗,可直接对 38.811 的 CL 表。
    K 不在此表,见 run_fine_k.py(需微网格)。""")

# -*- coding: utf-8 -*-
"""3GPP TR 38.811 V15.1.0 (2019-06) dense urban / S 波段 参考值(机读)

全部直接抄自 38811.pdf,带页码出处,避免手抄与记忆出错。
(此前我手抄互相关时混了 ASD 行与 ASA 行、LOS 列与 NLOS 列,
 并把 70/80/90° 的 LOS 概率记错,故改为集中一处、标注出处。)

出处:
  LOS 概率          Table 6.6.1-1,   p.48
  SF sigma 与 CL    Table 6.6.2-1,   p.49
  LOS  LSP 与互相关  Table 6.7.2-1a,  p.62
  NLOS LSP 与互相关  Table 6.7.2-2a,  p.64-65
  相关距离          同上两表末尾,    p.63 (LOS) / p.65 (NLOS)

★ 符号约定:标准的 SF 是**增益**(NOTE 2: positive SF means more received
  power than predicted by the path loss model),而我们的 CL 是**损耗** dB。
  故 SF ≈ -CL,凡涉及 SF 的互相关换算到 CL 约定时**取反**。
  见 cross() 的 as_cl 参数。
★ 标准规定 LOS 条件下 CL 可忽略、置 0(p.49)。
★ NLOS 的 K 相关行全为 N/A —— 这正是本课题的破口 #2。


【项目索引】
  所属    5. LSP 与 38.811 对比(参考值的唯一来源,工具模块)
  论文    所有与 38.811 的对比数字都从这里取
  输入    无数据文件(数值手抄自 38.811 V15.1.0 PDF,逐条带页码)
  输出    无;被其他脚本 import
  依赖    无
  被调用  compare_vs_38811.py、horizon_los.py、analyze_axis_c.py、report_dcorr_final.py、
          diag_cl_population.py、diag_cl_threshold.py 等
  注意    38.811 的 SF 是"增益"约定(NOTE 2),与 CL 相关的互相关要取反,见 cross()
  状态    在用
"""
import numpy as np

ELEV = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90], float)

# ---- Table 6.6.1-1 (p.48) LOS 概率 [%] ----
LOS_PROB = dict(dense_urban=np.array([28.2, 33.1, 39.8, 46.8, 53.7, 61.2,
                                      73.8, 82.0, 98.1]),
                urban=np.array([24.6, 38.6, 49.3, 61.3, 72.6, 80.5,
                                91.9, 96.8, 99.2]),
                suburban_rural=np.array([78.2, 86.9, 91.9, 92.9, 93.5, 94.0,
                                         94.9, 95.2, 99.8]))

# ---- Table 6.6.2-1 (p.49) dense urban, S 波段 ----
SF_SD = {"LOS": np.array([3.5, 3.4, 2.9, 3.0, 3.1, 2.7, 2.5, 2.3, 1.2]),
         "NLOS": np.array([15.5, 13.9, 12.4, 11.7, 10.6, 10.5, 10.1,
                           9.2, 9.2])}
CL_DB = {"LOS": np.zeros(9),          # 标准:LOS 下 CL 可忽略,置 0
         "NLOS": np.array([34.3, 30.9, 29.0, 27.7, 26.8, 26.2, 25.8,
                           25.5, 25.5])}

# ---- Table 6.7.2-1a (p.62) dense urban LOS, S 波段 ----
LOS = dict(
    lgDS_mu=np.array([-7.12, -7.28, -7.45, -7.73, -7.91, -8.14, -8.23,
                      -8.28, -8.36]),
    lgDS_sd=np.array([0.80, 0.67, 0.68, 0.66, 0.62, 0.51, 0.45, 0.31, 0.08]),
    lgASA_mu=np.array([0.94, 0.87, 0.92, 0.79, 0.72, 0.60, 0.55, 0.71, 0.81]),
    lgASA_sd=np.array([0.70, 0.66, 0.68, 0.64, 0.63, 0.54, 0.52, 0.53, 0.62]),
    lgZSA_mu=np.array([0.82, 0.50, 0.82, 1.23, 1.43, 1.56, 1.66, 1.73, 1.79]),
    lgZSA_sd=np.array([0.03, 0.09, 0.05, 0.03, 0.06, 0.05, 0.05, 0.02, 0.01]),
    K_mu=np.array([4.4, 9.0, 9.3, 7.9, 7.4, 7.0, 6.9, 6.5, 6.8]),
    K_sd=np.array([3.3, 6.6, 6.1, 4.0, 3.0, 2.6, 2.2, 2.1, 1.9]),
    XPR_mu=np.array([24.4, 23.6, 23.2, 22.6, 21.8, 20.5, 19.3, 17.4, 12.3]),
    XPR_sd=np.array([3.8, 4.7, 4.6, 4.9, 5.7, 6.9, 8.1, 10.3, 15.2]),
)
# ---- Table 6.7.2-2a (p.64-65) dense urban NLOS, S 波段 ----
NLOS = dict(
    lgDS_mu=np.array([-6.84, -6.81, -6.94, -7.14, -7.34, -7.53, -7.67,
                      -7.82, -7.84]),
    lgDS_sd=np.array([0.82, 0.61, 0.49, 0.49, 0.51, 0.47, 0.44, 0.42, 0.55]),
    lgASA_mu=np.array([1.00, 1.44, 1.54, 1.53, 1.48, 1.39, 1.42, 1.38, 1.23]),
    lgASA_sd=np.array([1.60, 0.87, 0.64, 0.56, 0.54, 0.68, 0.55, 0.60, 0.60]),
    lgZSA_mu=np.array([1.00, 0.94, 1.15, 1.35, 1.44, 1.56, 1.64, 1.70, 1.70]),
    lgZSA_sd=np.array([0.63, 0.65, 0.42, 0.28, 0.25, 0.16, 0.18, 0.09, 0.17]),
    K_mu=None, K_sd=None,                      # ★ 标准未给(破口 #2)
    XPR_mu=np.array([23.8, 21.9, 19.7, 18.1, 16.3, 14.0, 12.1, 8.7, 6.4]),
    XPR_sd=np.array([4.4, 6.3, 8.1, 9.3, 11.5, 13.3, 14.9, 17.0, 12.3]),
)
for _d, _st in ((LOS, "LOS"), (NLOS, "NLOS")):
    _d["SF_sd"] = SF_SD[_st]
    _d["CL_mu"] = CL_DB[_st]

# ---- 水平面相关距离 [m](两表末尾,逐仰角恒定)----
DCORR = {"LOS": dict(DS=30, ASD=18, ASA=15, SF=37, K=12, ZSA=15, ZSD=15),
         "NLOS": dict(DS=40, ASD=50, ASA=50, SF=50, K=None, ZSA=50, ZSD=50)}

# ---- 互相关(逐仰角恒定)。键按标准的写法 "X vs Y" ----
XCORR = {
    "LOS": {("ASD", "DS"): 0.4, ("ASA", "DS"): 0.8, ("ASA", "SF"): -0.5,
            ("ASD", "SF"): -0.5, ("DS", "SF"): -0.4, ("ASD", "ASA"): 0.0,
            ("ASD", "K"): 0.0, ("ASA", "K"): -0.2, ("DS", "K"): -0.4,
            ("SF", "K"): 0.0, ("ZSD", "SF"): 0.0, ("ZSA", "SF"): -0.8,
            ("ZSD", "K"): 0.0, ("ZSA", "K"): 0.0, ("ZSD", "DS"): -0.2,
            ("ZSA", "DS"): 0.0, ("ZSD", "ASD"): 0.5, ("ZSA", "ASD"): 0.0,
            ("ZSD", "ASA"): -0.3, ("ZSA", "ASA"): 0.4, ("ZSD", "ZSA"): 0.0},
    "NLOS": {("ASD", "DS"): 0.4, ("ASA", "DS"): 0.6, ("ASA", "SF"): 0.0,
             ("ASD", "SF"): -0.6, ("DS", "SF"): -0.4, ("ASD", "ASA"): 0.4,
             ("ASD", "K"): None, ("ASA", "K"): None, ("DS", "K"): None,
             ("SF", "K"): None, ("ZSD", "SF"): 0.0, ("ZSA", "SF"): -0.4,
             ("ZSD", "K"): None, ("ZSA", "K"): None, ("ZSD", "DS"): -0.5,
             ("ZSA", "DS"): 0.0, ("ZSD", "ASD"): 0.5, ("ZSA", "ASD"): -0.1,
             ("ZSD", "ASA"): 0.0, ("ZSA", "ASA"): 0.0, ("ZSD", "ZSA"): 0.0},
}


def at(state, key, el):
    """取某仰角的参考值(只在 10-90 的 9 个参考角上定义,按最近角取)"""
    d = LOS if state == "LOS" else NLOS
    v = d.get(key)
    if v is None:
        return None
    return float(v[int(np.argmin(np.abs(ELEV - el)))])


def cross(state, a, b, as_cl=True):
    """取互相关。as_cl=True 时把 SF 换算成 CL 约定(取反),
    因为标准的 SF 是增益、我们的 CL 是损耗。"""
    X = XCORR[state]
    v = X.get((a, b))
    if v is None:
        v = X.get((b, a))
    if v is None:
        return None
    if as_cl and ("SF" in (a, b)):
        v = -v
    return v


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print("38.811 dense urban S 波段 参考值自检")
    print("仰角          " + "".join("%8.0f" % e for e in ELEV))
    print("LOS 概率 %%     " + "".join("%8.1f" % v
                                      for v in LOS_PROB["dense_urban"]))
    for st in ("LOS", "NLOS"):
        d = LOS if st == "LOS" else NLOS
        print("-- %s" % st)
        for k in ("lgDS_mu", "lgASA_mu", "lgZSA_mu", "SF_sd", "CL_mu",
                  "XPR_mu", "K_mu"):
            v = d.get(k)
            print("  %-10s " % k + ("（标准未给）" if v is None
                                    else "".join("%8.2f" % x for x in v)))
        print("  相关距离 " + str(DCORR[st]))

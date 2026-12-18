# -*- coding: utf-8 -*-
"""相关距离的"期望 ACF 拟合"估计器(2026-12-05 起替代 1/e 穿越作为主结果)

为什么换:scene_audit/dcorr_estimator_bias.py 在真实点位上证明 1/e 穿越估计器有系统偏差:
  - 每区平面去趋势把长相关距离压短(真值 25 → 18 m,50 → 28 m);
  - 2 m 网格上 [2,4) m 箱的点对平均距离是 2.39 m,却按箱中心 3 m 计,短相关距离偏大约 20%;
  - LOS/NLOS 成片支撑(如 10° LOS)使长相关距离进一步压短;
  - 块金(短于 2 m 的无关变化)使 1/e 交点左移 d·ln(1−f)。
做法:模型 Σ = (1−f)·exp(−h/d) + f·δ(h)。对每个候选 d,在"同一组点、同一去趋势、同一分箱"上
  精确算出估计器的期望:去趋势矩阵 G = I − H(H 为每区 [1, x, y] 的投影),E[v vᵀ] = G Σ G;
  期望 ACF = Σ_方位 binsum(GΣG) / (trace(GΣG)/n) ÷ Σ_方位 点对数(与 analyze_formal_sweep.iso_sums
  的"每方位除以自身方差再相加"一致)。用实际点对距离,所以箱中心误差自动消失。
  然后对观测 ACF 做加权最小二乘(Cressie 权:点对数 / γ_model²,γ = 1 − ρ,下限 0.05),
  网格搜索 d(0.5–400 m,对数)与 f(0–0.8)。
  输出的 d 是指数模型参数(与 3GPP 的 d_corr 同一定义),f 是块金份额。
局限:假设指数形状与二阶平稳;d 接近 400 m 上限时记为"≥ 上限"(区域只有 400 m,不可辨识);
  bootstrap 时模板固定(用全体点对),是近似。

【项目索引】
  所属    相关距离方法学
  输入    由调用方传入点位、区号、掩码与观测 ACF
  输出    无(被 analyze_formal_sweep.py、scene_audit/dcorr_estimator_bias.py 调用)
  状态    2026-12-05 新建
"""
import numpy as np
import analyze_elev_sweep as E

DNODE = np.geomspace(0.5, 400.0, 40)     # 精确计算模板的节点
DFINE = np.geomspace(0.5, 400.0, 600)    # 拟合网格(对 log d 线性插值)
FGRID = np.linspace(0.0, 0.8, 81)
FIT_MAX = 100.0
GFLOOR = 0.05
_LD_N, _LD_F = np.log(DNODE), np.log(DFINE)


def template_az(P, reg, mask):
    """一个方位(一个掩码)的期望量:NR[节点, 箱]、TR[节点]、NI[箱]、TI、点对数 cnt[箱]、点数 n"""
    ii = np.flatnonzero(mask)
    nd, nb = len(DNODE), E.NB
    NR = np.zeros((nd, nb)); TR = np.zeros(nd); NI = np.zeros(nb); TI = 0.0; cnt = np.zeros(nb)
    for r in np.unique(reg[ii]):
        jj = ii[reg[ii] == r]
        Q = P[jj]
        D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
        b = np.digitize(D, E.BINS) - 1
        ok = (b >= 0) & (b < nb)
        bo = b[ok]
        M = np.c_[np.ones(len(Q)), Q]
        G = np.eye(len(Q)) - M @ np.linalg.pinv(M)
        NI += np.bincount(bo, G[ok], nb); TI += np.trace(G)
        cnt += np.bincount(bo, minlength=nb)
        for k, d in enumerate(DNODE):
            C = G @ (np.exp(-D / d) @ G)
            NR[k] += np.bincount(bo, C[ok], nb); TR[k] += np.trace(C)
    return dict(NR=NR, TR=TR, NI=NI, TI=TI, cnt=cnt, n=len(ii))


def _interp_d(A):
    """节点 → 细网格,沿 log d 线性插值;A 形状 (节点, ...)"""
    j = np.clip(np.searchsorted(_LD_N, _LD_F) - 1, 0, len(DNODE) - 2)
    t = ((_LD_F - _LD_N[j]) / (_LD_N[j + 1] - _LD_N[j])).reshape((-1,) + (1,) * (A.ndim - 1))
    return A[j] * (1 - t) + A[j + 1] * t


def model_acf(tmpls):
    """若干方位模板 → 期望 ACF[d 细网格, f 网格, 箱](合并:每方位除以自身期望方差后相加,再除以总点对数)"""
    num = 0.0
    cnt = 0.0
    fa = FGRID[None, :, None]
    for T in tmpls:
        NR = _interp_d(T["NR"])[:, None, :]              # (nd, 1, nb)
        TR = _interp_d(T["TR"])[:, None, None]
        num = num + ((1 - fa) * NR + fa * T["NI"][None, None, :]) / (((1 - fa) * TR + fa * T["TI"]) / T["n"])
        cnt = cnt + T["cnt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / np.maximum(cnt, 1)[None, None, :], cnt


def fit(acf, ct, model, minp=None):
    """加权最小二乘;返回 (d, f, 在上限)。acf/ct 为观测(箱),model 来自 model_acf。闸门同 gated()。"""
    minp = E.MINP if minp is None else minp
    ok = np.isfinite(acf) & (ct >= minp) & (E.CTR <= FIT_MAX)
    ok[0] = False
    i = np.flatnonzero(ok)
    if len(i) == 0 or (E.CTR[i] <= 10.0).sum() < 3 or np.max(np.diff(np.r_[0.0, E.CTR[i]])) > 6.0:
        return np.nan, np.nan, False
    Mo = model[:, :, i]
    g = np.maximum(1.0 - Mo, GFLOOR)
    sse = np.nansum(ct[i] / g ** 2 * (acf[i] - Mo) ** 2, axis=2)
    k, j = np.unravel_index(np.nanargmin(sse), sse.shape)
    return float(DFINE[k]), float(FGRID[j]), bool(k == len(DFINE) - 1)


RES = 2.4          # 最短有效滞后:[2,4) m 箱内点对的平均距离(2 m 网格)


def eff(d, f):
    """方案 1 的报告量:拟合模型 (1−f)exp(−h/d) 降到 1/e 的距离 d·(1+ln(1−f));
    f ≥ 1−1/e 时第一个非零滞后就已低于 1/e,返回 0(写作 "< RES")"""
    if not (np.isfinite(d) and np.isfinite(f)):
        return np.nan
    return 0.0 if f >= 1 - 1 / np.e else float(d * (1 + np.log(1 - f)))


def fmt_eff(x):
    if not np.isfinite(x):
        return "—"
    return "<%.1f" % RES if x < RES else "%.1f" % x


def fmt_d(d, top):
    if not np.isfinite(d):
        return "—"
    return "≥%.0f" % DFINE[-1] if top else "%.1f" % d

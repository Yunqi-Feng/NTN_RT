# -*- coding: utf-8 -*-
"""路径表 -> 簇 -> 跨快照跟踪 -> 生灭事件

为什么不能从现有数据做:aggregate() 只存聚合直方图(PDP 128 bin、
角度谱 36x18、Doppler 256 bin),**逐条路径从未落盘**,而簇的识别
与跟踪必须要逐路径的 (tau, phi, theta, P)。

★ 簇的定义直接挂在 38.811 自己的簇内扩展上(Table 6.7.2-1a/2a):
      cluster DS  = 3.9 ns
      cluster ASA = 11° (LOS) / 15° (NLOS)
      cluster ZSA = 7°
  用它们做归一化尺度,则"归一化距离 <= 1"就是"落在标准定义的同一个簇内"。
  这样我们数出的簇数可以**直接对标**标准给的 N = 3 (LOS) / 4 (NLOS)。

★ 聚类前施加动态范围窗(默认 40 dB)。这与"算 LSP 时不剪枝"的教训
  不冲突 —— 那条教训是针对 DS/K 的矩计算(远端弱径贡献极大);
  这里是识别簇结构,而真实测深仪的动态范围本来就有限,
  对弱径做窗是标准做法。LSP 仍由**全部**路径算,两者分开存。

算法(功率贪心凝聚,确定性、O(N*K)):
  1. 按功率降序
  2. 取最强的未分配径作为新簇种子
  3. 把归一化距离 <= 1 的未分配径并入
  4. 功率加权重算簇心,再做一次归属
  5. 直到累计功率达 PCOVER 或簇数达上限


【项目索引】
  所属    7. 簇数(本文的 leader 聚类 + 跨快照跟踪,工具模块)
  论文    簇数一节的聚类方法;fig22-24 的簇数、簇生灭、寿命
  输入    无数据文件;调用方传入一个快照的 (tau, phi, theta, P)
  输出    cluster_paths() 返回簇表 [N_cl, ...](第 4 列为功率占比);
          match_clusters() 返回跨快照的簇编号
  依赖    numpy
  被调用  run_axis_b_v2.py(在线聚类)、compare_clustering.py(与 DBSCAN / KPowerMeans 对比)
  参数    归一化坐标 = (tau / c_DS, Δφ / c_ASA, θ / c_ZSA),尺度取 38.811 的簇内扩展;
          R_ASSIGN 2.5、R_MERGE 1.5(归一化单位);40 dB 窗;覆盖 99% 功率或 128 个簇封顶;
          显著簇 = 功率占比 >= 1%
  注意    "全部簇" 在 10-25° 有 36.7% 的快照顶到 128 的上限,是删失值;只报显著簇。
          显著簇数对算法敏感:同一数据上 leader / DBSCAN / KPowerMeans 差约 146%
          (compare_clustering.py),所以簇数结果只作方法学讨论
  状态    在用
"""
import numpy as np

# 38.811 Table 6.7.2-1a / -2a 的簇内扩展
C_DS_NS = 3.9
C_ASA_DEG = {"LOS": 11.0, "NLOS": 15.0}
C_ZSA_DEG = 7.0
DR_DB = 40.0            # 聚类用的动态范围窗
PCOVER = 0.99           # 覆盖到总功率的这一比例就停
# 上限要足够宽,否则簇数变成封顶值而非实测值:10° 下 DS 约 330 ns,
# 按簇内 DS 3.9 ns 仅时延方向就能容纳约 85 个簇,原先的 30 被直接截断
# (实测输出"簇=30"连片出现,首帧"生 30"也是封顶造成的假象)。
MAX_CL = 128
# 跟踪只针对**显著簇**:跟踪全部弱簇会产生大量虚假生灭。
# 门限按簇功率占窗内总功率的比例,文献通行做法。
P_STRONG = 0.01
# ★ 归并半径必须大于 1。归一化尺度用的就是标准的簇内扩展,
#   所以一个簇的成员本身散布在 ~2-3 个归一化单位内;
#   半径取 1 会让每个簇碎成十几个(自检:造 3 个簇找回 19 个)。
#   取 2.5 覆盖约 2 sigma,再加一道簇心合并清理残余碎片。
R_ASSIGN = 2.5
R_MERGE = 1.5


def _nd(tau, phi, th, c, scales):
    """归一化距离(方位用环绕差)"""
    s_t, s_a, s_z = scales
    dphi = (phi - c[1] + 180.0) % 360.0 - 180.0
    return np.sqrt(((tau - c[0]) / s_t) ** 2 + (dphi / s_a) ** 2
                   + ((th - c[2]) / s_z) ** 2)


def _merge(A, scales, r_merge):
    """把簇心过近的簇合并(功率加权),直到不再有可合并对"""
    while len(A) > 1:
        best = None
        for i in range(len(A)):
            d = _nd(A[:, 0], A[:, 1], A[:, 2], A[i, :3], scales)
            d[i] = np.inf
            j = int(np.argmin(d))
            if d[j] <= r_merge and (best is None or d[j] < best[0]):
                best = (d[j], i, j)
        if best is None:
            break
        _, i, j = best
        wi, wj = A[i, 3], A[j, 3]
        w = wi + wj
        dphi = (A[j, 1] - A[i, 1] + 180.0) % 360.0 - 180.0
        new = np.array([(wi * A[i, 0] + wj * A[j, 0]) / w,
                        (A[i, 1] + wj / w * dphi + 180) % 360 - 180,
                        (wi * A[i, 2] + wj * A[j, 2]) / w, w,
                        max(A[i, 4], A[j, 4]), max(A[i, 5], A[j, 5]),
                        max(A[i, 6], A[j, 6])])
        A = np.delete(A, [i, j], axis=0)
        A = np.vstack([A, new])
    return A[np.argsort(-A[:, 3])]


def cluster_paths(tau_ns, phi_deg, theta_deg, P, state="NLOS",
                  dr_db=DR_DB, pcover=PCOVER, max_cl=MAX_CL,
                  r_assign=R_ASSIGN, r_merge=R_MERGE):
    """根据一帧中的路径参数做功率引导的贪心聚类。

    输入 tau_ns、phi_deg、theta_deg 和 P 是等长的一维数组，分别表示
    路径时延、方位角、天顶角和功率。state 选择 LOS/NLOS 对应的角度
    归一化尺度；其余参数控制动态范围裁剪、累计功率覆盖率、簇数上限，
    以及路径归属和簇心合并半径。

    先移除低于最强路径 dr_db dB 的路径，再按功率从高到低选未分配路径
    作种子。路径以归一化时延/角度距离归属到种子，重算功率加权簇心，
    并重复一次归属；达到 pcover 或 max_cl 后停止。最后合并距离小于
    r_merge 的簇心。

    返回按簇功率降序排列的 [n_cl, 7] 数组，每行依次为
    (tau_ns, phi_deg, theta_deg, P_frac, c_ds_ns, c_asa_deg, c_zsa_deg)。
    P_frac 是该簇功率占动态范围窗内总功率的比例，而非所有输入路径的
    总功率；后三列是簇内时延扩展、方位角扩展和天顶角扩展。"""
    scales = (C_DS_NS, C_ASA_DEG[state], C_ZSA_DEG)
    tot_all = P.sum()
    if tot_all <= 0 or len(P) == 0:
        return np.zeros((0, 7))
    keep = P >= P.max() * 10 ** (-dr_db / 10.0)
    t, p, z, w = tau_ns[keep], phi_deg[keep], theta_deg[keep], P[keep]
    t = t - t.min()                      # 用超量时延,与簇内 DS 同量纲
    tot = w.sum()
    order = np.argsort(-w)
    unass = np.ones(len(w), bool)
    out = []
    acc = 0.0
    for idx in order:
        if len(out) >= max_cl or acc >= pcover:
            break
        if not unass[idx]:
            continue
        c = np.array([t[idx], p[idx], z[idx]])
        for _ in range(2):               # 一次重心迭代
            d = _nd(t, p, z, c, scales)
            m = unass & (d <= r_assign)
            if not m.any():
                break
            ww = w[m] / w[m].sum()
            dphi = (p[m] - c[1] + 180.0) % 360.0 - 180.0
            c = np.array([float((ww * t[m]).sum()),
                          float((c[1] + (ww * dphi).sum() + 180) % 360 - 180),
                          float((ww * z[m]).sum())])
        d = _nd(t, p, z, c, scales)
        m = unass & (d <= r_assign)
        if not m.any():
            unass[idx] = False
            continue
        ww = w[m] / w[m].sum()
        dphi = (p[m] - c[1] + 180.0) % 360.0 - 180.0
        # 簇内扩展(与 LSP 同一套矩定义:时延用 RMS,角度用圆矩)
        cds = float(np.sqrt((ww * (t[m] - c[0]) ** 2).sum()))
        # ★ 必须夹到 <= 1:簇内只有一条径时浮点给出 1.0000000001,
        #   -2*log(ras) 变负,sqrt 产生 nan(实测触发 RuntimeWarning)。
        ras = min(float(np.abs((ww * np.exp(1j * np.radians(dphi))).sum())),
                  1.0)
        czs = float(np.sqrt((ww * (z[m] - c[2]) ** 2).sum()))
        pf = float(w[m].sum() / tot)
        out.append([c[0], c[1], c[2], pf, cds,
                    float(np.degrees(np.sqrt(-2 * np.log(max(ras, 1e-12))))),
                    czs])
        unass[m] = False
        acc += pf
    if not out:
        return np.zeros((0, 7))
    return _merge(np.array(out), scales, r_merge)


def match_clusters(prev, cur, prev_ids, next_id, state="NLOS", gate=2.0):
    """把 cur 的簇匹配到 prev 的轨道上。
    返回 (cur_ids, next_id, n_birth, n_death)

    匹配用同一套归一化距离,门限 gate(默认 2,即允许簇心移动两个簇宽)。
    贪心:按当前簇功率降序,各自取最近的未占用前簇。
    """
    scales = (C_DS_NS, C_ASA_DEG[state], C_ZSA_DEG)
    nc, npv = len(cur), len(prev)
    cur_ids = np.full(nc, -1, np.int64)
    if npv == 0:
        for i in range(nc):
            cur_ids[i] = next_id; next_id += 1
        return cur_ids, next_id, nc, 0
    used = np.zeros(npv, bool)
    for i in range(nc):                  # cur 已按功率降序
        d = _nd(prev[:, 0], prev[:, 1], prev[:, 2], cur[i, :3], scales)
        d = np.where(used, np.inf, d)
        j = int(np.argmin(d))
        if d[j] <= gate:
            cur_ids[i] = prev_ids[j]; used[j] = True
    birth = int((cur_ids < 0).sum())
    for i in range(nc):
        if cur_ids[i] < 0:
            cur_ids[i] = next_id; next_id += 1
    return cur_ids, next_id, birth, int((~used).sum())


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(0)
    # 自检:造 3 个已知簇,看能不能找回来
    truth = [(0.0, 10.0, 70.0, 0.6), (50.0, -80.0, 60.0, 0.3),
             (120.0, 150.0, 85.0, 0.1)]
    T, PH, Z, P = [], [], [], []
    for t0, p0, z0, pw in truth:
        n = 400
        T.append(t0 + rng.normal(0, 2.0, n))
        PH.append(p0 + rng.normal(0, 6.0, n))
        Z.append(z0 + rng.normal(0, 3.0, n))
        P.append(rng.exponential(pw / n, n))
    TT, PP, ZZ, WW = (np.concatenate(T), np.concatenate(PH),
                      np.concatenate(Z), np.concatenate(P))
    print("门限敏感性(簇数应稳定在 3):")
    print("  %8s %8s %8s" % ("r_assign", "r_merge", "簇数"))
    for ra in (1.0, 1.5, 2.0, 2.5, 3.0):
        for rm in (1.0, 1.5, 2.0):
            print("  %8.1f %8.1f %8d"
                  % (ra, rm, len(cluster_paths(TT, PP, ZZ, WW,
                                               r_assign=ra, r_merge=rm))))
    A = cluster_paths(TT, PP, ZZ, WW)
    print("\n自检(r_assign=%.1f, r_merge=%.1f):造了 3 个簇,找回 %d 个"
          % (R_ASSIGN, R_MERGE, len(A)))
    print("%8s %9s %9s %9s %9s %9s %9s"
          % ("tau", "phi", "theta", "P占比", "簇内DS", "簇内ASA", "簇内ZSA"))
    for r in A[:6]:
        print("%8.1f %9.1f %9.1f %9.3f %9.2f %9.2f %9.2f" % tuple(r))
    print("\n真值: " + "  ".join("tau=%.0f phi=%.0f P=%.1f" % (a, b, d)
                                 for a, b, _, d in truth))
    ids, nid, nb, nd = match_clusters(np.zeros((0, 7)), A, np.array([]), 0)
    print("首帧: %d 个新生簇, id=%s" % (nb, ids))
    A2 = A.copy(); A2[:, 0] += 1.0          # 簇心小幅移动
    ids2, nid, nb2, nd2 = match_clusters(A, A2, ids, nid)
    print("次帧(簇心移 1 ns): 新生 %d, 消亡 %d, id=%s" % (nb2, nd2, ids2))

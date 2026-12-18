# -*- coding: utf-8 -*-
"""相关距离的两项补充分析(只用现有验证数据,不跑 RT)

1. 各向异性:点对按连线方向分两个扇区 —— 沿卫星方位角轴(±30°)与垂直于它(±30°),
   各自估 d_corr。物理预期:低仰角时沿方位角更长(竖直结构按 1/tanθ 投影到地面),
   仰角升高后差异减小。
2. 块金(nugget):白噪声成分占方差的比例 f。两种估计:
   - f_seed:换种子的方差 / 去趋势后信号方差,只覆盖蒙特卡洛噪声;
   - 总块金:ACF 前 3 个有效 bin(3/5/7 m,自配对已排除)外推到 0。合成场验证显示
     只有长相关(dc >= 20 m)时可用;短相关时块金与衰减本身分不开(见 nug3)。
   早先试过全程拟合 a·exp(−d/s):去趋势让 ACF 形状变形,1 − a 系统偏低 0.1–0.3,弃用。

估计器与 analyze_elev_sweep.one() 相同:每区平面去趋势、2 m 分箱、点对 >= 300、
1/e 穿越、同样的可信性闸门、8 块(R3 单独时 4 块)bootstrap。
区别:方向扇区只用落在扇区里的点对;块金拟合排除自配对。

注意
  - 2 m 以下没有点对,a 是从 3 m 起的指数外推:块金与 < 2 m 的真实结构无法区分。
  - 扇区 ±30° 会把偏轴点对混进来,各向异性比被低估:合成场真比 3 时回收 1.9–2.4
    (单次实现可到 1.9–3.7),真比 1 时回收 0.9–1.1。所以只看方向和 CI 是否包含 1。

【项目索引】
  所属    6. 相关距离(补充分析)
  输入    results/validation/{S2_s42, S0_s42, S0_s43, S2scD4S02_s42, S2scD4S02_s43}_el*.npz
  输出    results/validation/dcorr_aniso_nugget.txt
  依赖    analyze_elev_sweep(detrend、blocks_of、cross 与常量)、validation(点集、AZ、ELEVS)
  运行    python dcorr_aniso_nugget.py synth     # 合成各向异性场 + 块金,验证回收
          python dcorr_aniso_nugget.py run       # 真实数据
"""
import os
import sys
import numpy as np
from scipy.optimize import curve_fit

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_elev_sweep as E
import validation as V

OUT = os.path.join(V.OUT, "dcorr_aniso_nugget.txt")
HALF = 30.0                                   # 扇区半宽 [deg]
AX = np.radians(V.AZ % 180.0)                 # 方位角轴(场景 ENU,东起逆时针),取 0..180
LSPS = [("cl_db", "CL", False), ("ds_ns", "lgDS", True), ("asa_deg", "lgASA", True),
        ("zsa_deg", "lgZSA", True), ("xpr_db", "XPR", False)]
GROUPS = (("R1+R2", (0, 1)), ("R3", (2,)))


def sums(P, v, blk, nblk, chunk=1000):
    """逐块累加 ACF 分子与点对数,分三类:全部(不含自配对)、沿轴扇区、垂直扇区"""
    num = np.zeros((3, nblk, E.NB)); cnt = np.zeros((3, nblk, E.NB))
    n = len(v)
    for i in range(0, n, chunk):
        sl = slice(i, min(i + chunk, n))
        dx = P[None, :, 0] - P[sl, None, 0]; dy = P[None, :, 1] - P[sl, None, 1]
        d = np.hypot(dx, dy)
        ang = np.mod(np.arctan2(dy, dx) - AX, np.pi)          # 0..π,相对方位角轴
        off = np.minimum(ang, np.pi - ang)                    # 与轴的夹角 0..π/2
        pr = v[sl, None] * v[None, :]
        idx = np.digitize(d, E.BINS) - 1
        bi = np.broadcast_to(blk[sl, None], d.shape)
        base = (idx >= 0) & (idx < E.NB) & (d > 0)
        for k, m in enumerate((base,
                               base & (off <= np.radians(HALF)),
                               base & (off >= np.radians(90 - HALF)))):
            np.add.at(num[k], (bi[m], idx[m]), pr[m])
            np.add.at(cnt[k], (bi[m], idx[m]), 1.0)
    return num, cnt


def acf_of(num, cnt, var):
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (num.sum(0) / np.maximum(cnt.sum(0), 1)) / var
    a[cnt.sum(0) < E.MINP] = np.nan
    return a


def gated_cross(acf, ct):
    """与 one() 相同的闸门;bin 0 在这里没有点对(自配对已排除),从 (0, 1) 起插值"""
    ok = np.isfinite(acf) & (ct >= E.MINP)
    i = np.flatnonzero(ok)
    if len(i) == 0 or (E.CTR[i] <= 10.0).sum() < 3 or np.max(np.diff(np.r_[0.0, E.CTR[i]])) > 6.0:
        return np.nan
    return E.cross(acf)


def nug3(acf, ct):
    """块金:前 3 个有效 bin(3、5、7 m)上 ln ACF 对距离线性外推到 0,返回 1 − a。
    合成场验证(synth 与对话记录 2026-11-27):真值 d >= 30 m 时误差约 ±0.1;
    d <= 10 m 时误差 ±0.2–0.8,不可用 —— 所以只在全向 dc >= 20 m 时报告。"""
    i = np.flatnonzero(np.isfinite(acf) & (ct >= E.MINP) & (acf > 0.05))[:3]
    if len(i) < 3:
        return np.nan
    c = np.polyfit(E.CTR[i], np.log(acf[i]), 1)
    return float(1 - np.exp(c[1]))


def analyse(P, reg, x, nboot=E.NBOOT, rng=None):
    """返回 dict:全向 dc / 拟合 a、s;沿轴、垂直的 dc 与 bootstrap CI;比值 CI"""
    rng = rng or np.random.default_rng(11)
    v = np.empty(len(x))
    for r in np.unique(reg):
        s = reg == r
        v[s] = E.detrend(P[s], x[s])
    blk = E.blocks_of(P, reg)
    nb = blk.max() + 1
    var = v.var()
    num, cnt = sums(P, v, blk, nb)
    res = {}
    for k, nm in enumerate(("all", "along", "perp")):
        acf = acf_of(num[k], cnt[k], var)
        res[nm] = gated_cross(acf, cnt[k].sum(0))
        if nm == "all":
            res["nug"] = nug3(acf, cnt[k].sum(0)) if res[nm] >= 20 else np.nan
    bs = []
    for _ in range(nboot):
        kk = rng.integers(0, nb, nb)
        al = E.cross(acf_of(num[1][kk], cnt[1][kk], var))
        pe = E.cross(acf_of(num[2][kk], cnt[2][kk], var))
        bs.append((al, pe))
    bs = np.array(bs)
    for j, nm in enumerate(("along", "perp")):
        b = bs[:, j][np.isfinite(bs[:, j])]
        res[nm + "_ci"] = (np.percentile(b, 2.5), np.percentile(b, 97.5)) if len(b) > 30 else (np.nan, np.nan)
    rt = bs[:, 0] / bs[:, 1]
    rt = rt[np.isfinite(rt)]
    res["ratio_ci"] = (np.percentile(rt, 2.5), np.percentile(rt, 97.5)) if len(rt) > 30 else (np.nan, np.nan)
    return res


# ---------------------------------------------------------------- 合成验证
def synth():
    """在真实点坐标上生成各向异性指数场 + 块金,看两项估计能否回收"""
    P, reg = V.load_points()
    rng = np.random.default_rng(5)
    u = np.array([np.cos(AX), np.sin(AX)]); w = np.array([-u[1], u[0]])
    cases = [(30, 10, 0.0), (30, 10, 0.2), (10, 10, 0.2), (15, 5, 0.1), (60, 20, 0.1)]
    print("合成场:沿轴 d_a、垂直 d_p、块金 f;每例 2 个实现,用 R1+R2(3000 点)")
    print("%5s %5s %4s | %7s %7s %6s | %6s %6s | %6s %6s" %
          ("d_a", "d_p", "f", "沿轴", "垂直", "比值", "1−a", "s", "全向dc", "真比"))
    sel = np.isin(reg, (0, 1))
    Ps, rs = P[sel], reg[sel]
    for da, dp, f in cases:
        for rep in range(2):
            x = np.empty(len(Ps))
            for r in np.unique(rs):
                m = rs == r
                Q = Ps[m]
                D = Q[:, None, :] - Q[None, :, :]
                h = np.sqrt((D @ u / da) ** 2 + (D @ w / dp) ** 2)
                L = np.linalg.cholesky(np.exp(-h) + 1e-8 * np.eye(len(Q)))
                x[m] = np.sqrt(1 - f) * (L @ rng.standard_normal(len(Q))) + np.sqrt(f) * rng.standard_normal(len(Q))
            res = analyse(Ps, rs, x, nboot=50)
            print("%5.0f %5.0f %4.1f | %7.1f %7.1f %6.2f | %6.2f %6.1f | %6.1f %6.2f" %
                  (da, dp, f, res["along"], res["perp"], res["along"] / res["perp"],
                   res["nug"], np.nan, res["all"], da / dp), flush=True)


# ---------------------------------------------------------------- 真实数据
def run():
    P, reg = V.load_points()
    lines = []
    pr = lambda s="": (print(s, flush=True), lines.append(s))
    pr("相关距离补充分析:各向异性(沿方位角轴 ±%.0f° vs 垂直 ±%.0f°)与块金" % (HALF, HALF))
    pr("方位角 %.0f°(场景 ENU),轴向 %.0f°;bootstrap 95%% CI;状态按 mech_los 判定" % (V.AZ, np.degrees(AX)))
    for el in V.ELEVS:
        F = {t: V._load(t, el) for t in ("S2_s42", "S0_s42", "S0_s43", "S2scD4S02_s42", "S2scD4S02_s43")}
        pr("\n" + "=" * 110)
        pr("仰角 %.0f°" % el)
        pr("=" * 110)
        for grp, rs in GROUPS:
            g = np.isin(reg, rs)
            for state in ("NLOS", "LOS"):
                pr("\n  %s %s" % (grp, state))
                pr("    %-6s | %-40s | %-27s | %s" % ("LSP", "S2_s42 沿轴 / 垂直 [m] (CI)  比值 CI",
                                                  "S0 种子42 / 43 比值", "全向dc  块金(dc>=20) | f_seed S0  D4S02"))
                for key, lab, lg in LSPS:
                    cells = []
                    # 各向异性:S2 主结果
                    f = F["S2_s42"]
                    los = np.asarray(f["mech_los"]) > 1e-9
                    st = g & (~los if state == "NLOS" else los)
                    x = V._val(f, key, lg)
                    s = st & np.isfinite(x)
                    if s.sum() < 400:
                        pr("    %-6s | 点数 %d < 400,跳过" % (lab, s.sum()))
                        continue
                    R = analyse(P[s], reg[s], x[s])
                    c1 = "%5.1f(%4.1f-%4.1f) / %5.1f(%4.1f-%4.1f) %4.2f-%4.2f" % (
                        R["along"], *R["along_ci"], R["perp"], *R["perp_ci"], *R["ratio_ci"])
                    # 种子对照:S0 两个种子的比值
                    rr = []
                    for t in ("S0_s42", "S0_s43"):
                        ft = F[t]
                        lt = np.asarray(ft["mech_los"]) > 1e-9
                        stt = g & (~lt if state == "NLOS" else lt)
                        xt = V._val(ft, key, lg)
                        sst = stt & np.isfinite(xt)
                        if sst.sum() < 400:
                            rr.append(np.nan); continue
                        rr.append(_ratio_only(P[sst], reg[sst], xt[sst]))
                    c2 = "%5.2f / %5.2f" % tuple(rr)
                    # 块金与换种子的蒙特卡洛占比
                    fs = []
                    for a_, b_ in (("S0_s42", "S0_s43"), ("S2scD4S02_s42", "S2scD4S02_s43")):
                        fs.append(_f_seed(F[a_], F[b_], g, state, key, lg, P, reg))
                    c3 = "%5.1f  %5.2f | %5.2f %5.2f" % (R["all"], R["nug"], *fs)
                    pr("    %-6s | %-40s | %-27s | %s" % (lab, c1, c2, c3))
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n已写入", OUT)


def _ratio_only(P, reg, x):
    v = np.empty(len(x))
    for r in np.unique(reg):
        s = reg == r
        v[s] = E.detrend(P[s], x[s])
    blk = E.blocks_of(P, reg)
    num, cnt = sums(P, v, blk, blk.max() + 1)
    al = gated_cross(acf_of(num[1], cnt[1], v.var()), cnt[1].sum(0))
    pe = gated_cross(acf_of(num[2], cnt[2], v.var()), cnt[2].sum(0))
    return al / pe


def _f_seed(fa, fb, g, state, key, lg, P, reg):
    """换种子噪声方差 / 去趋势后信号方差(两个种子状态一致的点)"""
    la, lb = np.asarray(fa["mech_los"]) > 1e-9, np.asarray(fb["mech_los"]) > 1e-9
    st = g & ((~la & ~lb) if state == "NLOS" else (la & lb))
    xa, xb = V._val(fa, key, lg), V._val(fb, key, lg)
    s = st & np.isfinite(xa) & np.isfinite(xb)
    if s.sum() < 400:
        return np.nan
    v = np.empty(s.sum())
    Ps, rs, xs = P[s], reg[s], xa[s]
    for r in np.unique(rs):
        m = rs == r
        v[m] = E.detrend(Ps[m], xs[m])
    return float(np.var(xa[s] - xb[s]) / 2 / v.var())


# ---------------------------------------------------------------- 轴 C:8 个方位角
# 数据:results/axis_c/c_az{021..336}_el{10,30,50,70}.npz,S0(OSM)场景,R1/R2 各 1000 点
# (随机抽,中位最近邻 4.5 m)。点比验证点集稀,2 m bin 的扇区点对常不足 300,
# 所以这里点对门限降到 MINP_C;synth_c 在同样的坐标与门限下验证回收。
# 除沿 / 垂直方位角外,还按两组主导街道走向(66°、156°,diag_street_orient.py)
# 分扇区,用来区分"各向异性跟着方位角走"还是"跟着街网走"。
AXC = os.path.join(os.path.dirname(V.OUT), "axis_c")
AZC = [21, 66, 111, 156, 201, 246, 291, 336]
STREETS = (66.0, 156.0)
MINP_C = 150


def sums_axes(P, v, blk, nblk, axes_deg, chunk=1000):
    """对每个轴角(度,场景 ENU)累加 ±HALF 扇区内点对的 ACF 分子与点对数(不含自配对)"""
    k = len(axes_deg)
    num = np.zeros((k, nblk, E.NB)); cnt = np.zeros((k, nblk, E.NB))
    n = len(v)
    for i in range(0, n, chunk):
        sl = slice(i, min(i + chunk, n))
        dx = P[None, :, 0] - P[sl, None, 0]; dy = P[None, :, 1] - P[sl, None, 1]
        d = np.hypot(dx, dy)
        th = np.arctan2(dy, dx)
        pr = v[sl, None] * v[None, :]
        idx = np.digitize(d, E.BINS) - 1
        bi = np.broadcast_to(blk[sl, None], d.shape)
        base = (idx >= 0) & (idx < E.NB) & (d > 0)
        for j, a in enumerate(axes_deg):
            ang = np.mod(th - np.radians(a), np.pi)
            m = base & (np.minimum(ang, np.pi - ang) <= np.radians(HALF))
            np.add.at(num[j], (bi[m], idx[m]), pr[m])
            np.add.at(cnt[j], (bi[m], idx[m]), 1.0)
    return num, cnt


def _acf(num, cnt, var, minp):
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (num.sum(0) / np.maximum(cnt.sum(0), 1)) / var
    a[cnt.sum(0) < minp] = np.nan
    return a


def _gate(acf, ct, minp):
    ok = np.isfinite(acf) & (ct >= minp)
    i = np.flatnonzero(ok)
    if len(i) == 0 or (E.CTR[i] <= 10.0).sum() < 3 or np.max(np.diff(np.r_[0.0, E.CTR[i]])) > 6.0:
        return np.nan
    return E.cross(acf)


def directional(P, reg, x, axes_deg, minp=MINP_C, nboot=300, rng=None):
    """各轴扇区 d_corr(带闸门)与 bootstrap 样本(同一组块重抽,保留轴间配对关系)"""
    rng = rng or np.random.default_rng(11)
    v = np.empty(len(x))
    for r in np.unique(reg):
        s = reg == r
        v[s] = E.detrend(P[s], x[s])
    blk = E.blocks_of(P, reg)
    nb = blk.max() + 1
    var = v.var()
    num, cnt = sums_axes(P, v, blk, nb, axes_deg)
    est = np.array([_gate(_acf(num[j], cnt[j], var, minp), cnt[j].sum(0), minp)
                    for j in range(len(axes_deg))])
    bs = np.full((nboot, len(axes_deg)), np.nan)
    for b in range(nboot):
        kk = rng.integers(0, nb, nb)
        for j in range(len(axes_deg)):
            bs[b, j] = E.cross(_acf(num[j][kk], cnt[j][kk], var, minp))
    return est, bs


def _ci(x):
    x = x[np.isfinite(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) > 30 else (np.nan, np.nan)


def synth_c():
    """轴 C 坐标 + MINP_C 下的回收:各向同性、沿方位角 3:1、沿街 3:1"""
    f = np.load(os.path.join(AXC, "c_az021_el10.npz"))
    P = np.c_[f["px"], f["py"]]; reg = np.asarray(f["region"], int)
    rng = np.random.default_rng(3)
    print("轴 C 坐标合成场(MINP=%d):比值 = 沿第一轴 / 沿第二轴" % MINP_C)
    for lab, ax_deg, da, dp in (("各向同性 20 m", 21.0, 20, 20), ("沿 21° 30:10", 21.0, 30, 10),
                                ("沿 66° 30:10", 66.0, 30, 10), ("沿 21° 12:4", 21.0, 12, 4)):
        u = np.array([np.cos(np.radians(ax_deg)), np.sin(np.radians(ax_deg))]); w = np.array([-u[1], u[0]])
        for rep in range(2):
            x = np.empty(len(P))
            for r in np.unique(reg):
                m = reg == r; Q = P[m]; D = Q[:, None, :] - Q[None, :, :]
                h = np.sqrt((D @ u / da) ** 2 + (D @ w / dp) ** 2)
                L = np.linalg.cholesky(np.exp(-h) + 1e-8 * np.eye(len(Q)))
                x[m] = L @ rng.standard_normal(len(Q))
            est, bs = directional(P, reg, x, [21.0, 111.0, 66.0, 156.0], nboot=100)
            r1 = bs[:, 0] / bs[:, 1]; r2 = bs[:, 2] / bs[:, 3]
            print("  %-14s 方位比 21/111 %5.2f (%4.2f-%4.2f)   街比 66/156 %5.2f (%4.2f-%4.2f)   d: %s"
                  % (lab, est[0] / est[1], *_ci(r1), est[2] / est[3], *_ci(r2),
                     " ".join("%.1f" % e for e in est)), flush=True)


def axisc():
    lines = []
    pr = lambda s="": (print(s, flush=True), lines.append(s))
    pr("轴 C(S0 场景,R1+R2 各 1000 点)方向相关距离:扇区 ±%.0f°,点对门限 %d,块 bootstrap 95%% CI" % (HALF, MINP_C))
    pr("方位比 = 沿方位角 / 垂直方位角(>1 即沿方位角更长);街比 = 沿 66° 街 / 沿 156° 街")
    pr("方位 66/156/246/336 沿街,21/111/201/291 对角;同一轴上的两方位(如 21 与 201)是从街道两端照射")
    summ = {}
    for el in (10, 30, 50, 70):
        pr("\n" + "=" * 110)
        pr("仰角 %d°" % el)
        pr("=" * 110)
        for state in ("NLOS", "LOS"):
            for key, lab, lg in LSPS:
                row = []
                for az in AZC:
                    fn = os.path.join(AXC, "c_az%03d_el%02d.npz" % (az, el))
                    f = np.load(fn)
                    P = np.c_[f["px"], f["py"]]; reg = np.asarray(f["region"], int)
                    los = np.asarray(f["mech_los"]) > 1e-9
                    x = V._val(f, key, lg)
                    s = (~los if state == "NLOS" else los) & np.isfinite(x)
                    if s.sum() < 400:
                        row.append(None); continue
                    est, bs = directional(P[s], reg[s], x[s], [az, az + 90.0, STREETS[0], STREETS[1]])
                    ra, rs_ = est[0] / est[1], est[2] / est[3]
                    ca, cs = _ci(bs[:, 0] / bs[:, 1]), _ci(bs[:, 2] / bs[:, 3])
                    row.append((az, s.sum(), est, ra, ca, rs_, cs))
                    summ.setdefault((el, state, lab), []).append((az, ra, ca, rs_, cs))
                if all(r is None for r in row):
                    continue
                pr("\n  %s %s" % (state, lab))
                for r in row:
                    if r is None:
                        continue
                    az, n, est, ra, ca, rs_, cs = r
                    fa = "★" if np.isfinite(ca[0]) and (ca[0] > 1 or ca[1] < 1) else " "
                    fs = "★" if np.isfinite(cs[0]) and (cs[0] > 1 or cs[1] < 1) else " "
                    pr("    方位 %3d°  n=%4d  沿/垂 %5.1f / %5.1f  方位比 %5.2f (%4.2f-%4.2f)%s   "
                       "66°/156° 街 %5.1f / %5.1f  街比 %5.2f (%4.2f-%4.2f)%s"
                       % (az, n, est[0], est[1], ra, *ca, fa, est[2], est[3], rs_, *cs, fs))
    pr("\n" + "=" * 110)
    pr("汇总:每格 8 个方位里,方位比 CI 显著 >1 / 显著 <1 的个数,方位比中位数;街比同样")
    pr("=" * 110)
    for (el, state, lab), rows in summ.items():
        ra = np.array([r[1] for r in rows]); rs_ = np.array([r[3] for r in rows])
        up = sum(1 for r in rows if np.isfinite(r[2][0]) and r[2][0] > 1)
        dn = sum(1 for r in rows if np.isfinite(r[2][1]) and r[2][1] < 1)
        su = sum(1 for r in rows if np.isfinite(r[4][0]) and r[4][0] > 1)
        sd = sum(1 for r in rows if np.isfinite(r[4][1]) and r[4][1] < 1)
        pr("  %2d° %-4s %-6s 方位数 %d | 方位比 中位 %5.2f  >1:%d <1:%d | 街比 中位 %5.2f  >1:%d <1:%d"
           % (el, state, lab, len(rows), np.nanmedian(ra), up, dn, np.nanmedian(rs_), su, sd))
    fn = os.path.join(V.OUT, "dcorr_aniso_axisc.txt")
    open(fn, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n已写入", fn)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"synth": synth, "run": run, "synth_c": synth_c, "axisc": axisc}[cmd]()

# -*- coding: utf-8 -*-
"""正式扫描(run_formal_sweep.py)的分析:P_LOS、LSP 对 38.811、相关距离(逐方位、方位合并、
方向性)、机制与材质占比、种子噪声。

自动识别磁盘上已齐全的仰角(8 个方位 × 3 个版本 + 206° 种子 43),所以第 1 阶段跑完后
可以先出 10/30/50/70°,第 2 阶段跑完后重跑即包含全部仰角。

约定
  - 点集:验证点集每区前 1000 点(R1、R2、R3),所有方位同一组点。
  - R1+R2 合并为主结果;R3(树密区)单独报告,不合成一个数。
  - LOS 状态:mech_los > 1e-9(几何 LOS;S3 的树冠只衰减,不改状态)。
  - lgDS 换成 log10(s)(与 38.811 同),lgASA/lgZSA 为 log10(deg)。
  - 38.811 的 LOS CL 规定为 0;CL 的 σ 与 38.811 的 SF σ 对比。
  - "方位间极差"是 8 个方位的均值的 max − min;"噪声"是 206° 上种子 42 与 43 的差,
    一次实现,只作量级参考;★ = 极差 > 2 × 噪声。

相关距离
  - 主估计器(2026-12-05 起,方案 1):dcorr_model.py 的期望 ACF 拟合,报告"有效 1/e 距离"
    d·(1+ln(1−f)) 与块金 f;f ≥ 0.63 时写作 "< 2.4 m"(低于网格分辨率)。同一组点、同一每区平面去趋势、
    同一 2 m 分箱上精确算出指数 + 块金模型下估计器的期望 ACF,再加权最小二乘拟合 d 与块金 f。
    输出的 d 是指数模型参数;去趋势压短、箱中心错位、成片支撑、块金四种偏差都在模型里抵消
    (合成验证见 scene_audit/dcorr_estimator_bias.py)。旧估计器(1/e 穿越)并列输出作对照,
    存为 dc_cross;它把真值 25 m 读成约 18 m、3 m 读成约 3.7 m。
  - 两者共用可信性闸门(10 m 内至少 3 个有效 bin、相邻有效 bin 间隔 <= 6 m、bin 0 不用)。
  - 方向性(第 6 节)仍用 1/e 穿越的比值,未换估计器。
  - 逐方位:点对门限 300(同 one())。
  - 方位合并:每个方位先在该状态的点上去趋势并按各自方差标准化,再把 8 个方位的
    ACF 分子与点对数相加。点对门限仍为 300。块 bootstrap(每区 4 象限块,8 个方位
    同一组块联合重抽)给 95% CI。
  - 方向性:点对按连线方向落在 ±30° 扇区(dcorr_aniso_nugget.HALF),沿各自卫星方位角 /
    垂直方位角,另加两组街道方向 66°/156°;8 个方位合并,门限 300。
    合成对照:同一点集上生成各向同性场与 3:1 场,按同样流程回收比值。扇区估计会
    低估真实比值(早先合成验证:真比 3 回收约 1.9–2.4),所以只看方向与 CI 是否含 1。
  - 输出:results/formal/analysis.txt,合并 ACF 存 results/formal/dcorr_pooled.npz(供 fig13)。

【项目索引】
  所属    5/6. 正式扫描分析(LSP、相关距离)
  输入    results/formal/{S2,S3M1,S3M2}_s{42,43}_az*_el*.npz
  输出    results/formal/analysis.txt、dcorr_pooled.npz(合并 ACF、逐方位值)、dcorr_dir.npz(方向性)
  依赖    analyze_elev_sweep(detrend、blocks_of、pair_sums、cross、BINS)、
          dcorr_aniso_nugget(sums_axes、HALF)、ref_38811
  运行    python analyze_formal_sweep.py            # 全部
          python analyze_formal_sweep.py --skip-dcorr   # 只出 P_LOS、LSP、机制、噪声,写 analysis_fast.txt
  状态    在用
"""
import os
import sys
import argparse
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_elev_sweep as E
import dcorr_model as DM
import dcorr_aniso_nugget as DA
import ref_38811 as R

ROOT = r"E:\SionnaProjects"
OUT = os.path.join(ROOT, "results", "formal")
AZIMS = [26, 71, 116, 161, 206, 251, 296, 341]
AZ_REF = 206
# 2026-12-18 方位加密:现有 8 个方位各 +22.5°(取整)= 16 个方位;AZ_SET = "16" 时用 16 个(默认 "8",旧输出不变)
AZIMS16 = sorted(AZIMS + [4, 49, 94, 139, 184, 229, 274, 319])
AZ_SET = "8"
STREET_AZ = (71, 161, 251, 341)          # 离主街走向 66°/156° 各差 5°
STREETS = (66.0, 156.0)
VARS = ["S2", "S3M1", "S3M2"]
GROUPS = (("R1+R2", (0, 1)), ("R3", (2,)))
# ★ CL 的单极化换算(2026-12-01)。fast_solver.lsp() 的 cl_db 把每条径 2x2 极化矩阵的四项功率
#   全加起来(两端都是 VH 双极化),两个同极化端口各收一份,等于单极化功率的 2 倍。
#   LOS 点上 cl_db − 10·lg(LOS 功率占比) 逐点恰为 −3.010 dB。38.811 的 CL 相当于单极化、
#   0 dBi 天线,所以和它比较时加 10·lg2。只改 CL 的均值;σ、d_corr(去趋势)、XPR 不变。
#   存盘的 npz 不改,仍是原定义。
CL_POL_DB = 10 * np.log10(2.0)
# (字段, 标签, 取对数, 偏移:对数量加在 log10 之后,线性量直接加)
LSPS = [("cl_db", "CL", False, CL_POL_DB), ("ds_ns", "lgDS", True, -9.0),
        ("asa_deg", "lgASA", True, 0.0), ("zsa_deg", "lgZSA", True, 0.0),
        ("xpr_db", "XPR", False, 0.0)]
REFKEY = {"CL": ("CL_mu", "SF_sd"), "lgDS": ("lgDS_mu", "lgDS_sd"),
          "lgASA": ("lgASA_mu", "lgASA_sd"), "lgZSA": ("lgZSA_mu", "lgZSA_sd"),
          "XPR": ("XPR_mu", "XPR_sd")}
DC_LSPS = [("cl_db", "CL", False, CL_POL_DB), ("ds_ns", "lgDS", True, -9.0),
           ("asa_deg", "lgASA", True, 0.0), ("zsa_deg", "lgZSA", True, 0.0)]
MECH = ["mech_los", "mech_specular", "mech_diffuse", "mech_diffraction", "mech_refraction"]
MAT = ["mat_asphalt", "mat_facade", "mat_ground", "mat_roof", "mat_vegetation_ground", "mat_water"]
KEYS = [k for k, *_ in LSPS] + MECH + MAT
CITY = "paris"
DIR_GROUPS = ("R1+R2",)              # 第 6 节方向性用的组
KX = []                              # 曼哈顿另存的 K 量


def configure(city):
    """--city manhattan:换输出目录、版本、分组、街道走向与材质列;巴黎保持原样"""
    global OUT, VARS, GROUPS, STREETS, MAT, KEYS, CITY, DIR_GROUPS, KX
    CITY = city
    if city == "manhattan":
        OUT = os.path.join(ROOT, "results", "manhattan_formal")
        VARS = ["MH"]
        GROUPS = (("LCZ1", (0,)), ("LCZ2a", (1,)), ("LCZ2b", (2,)), ("LCZ2a+b", (1, 2)))
        DIR_GROUPS = ("LCZ1", "LCZ2a+b")
        STREETS = (57.0, 146.0)        # scene_audit/manhattan_street_axes.py:LCZ1 146/58、LCZ2a 66/154、LCZ2b 57/144
        MAT = ["mat_asphalt", "mat_ground", "mat_roof", "mat_vegetation_ground", "mat_wall_brick",
               "mat_wall_concrete", "mat_wall_glass", "mat_wall_metal"]
        KX = ["k_dual", "k_rr", "k_rv", "n_los"]
        KEYS = [k for k, *_ in LSPS] + MECH + MAT + KX
NBOOT = 300
N_PER = 400          # 逐方位估计的最少点数(同验证集)
N_REG = 30           # 合并估计:每个方位里某区该状态的点少于此数就不用该区(去趋势需要足够点)

_cache = {}
REG_ALL = None


def fname(var, seed, az, el):
    return os.path.join(OUT, "%s_s%d_az%03.0f_el%02.0f.npz" % (var, seed, az, el))


def load(var, seed, az, el):
    k = (var, seed, az, el)
    if k not in _cache:
        f = np.load(fname(var, seed, az, el))
        _cache[k] = {n: (np.asarray(f[n], float) if n in f.files else np.full(len(f["px"]), np.nan))   # 缺字段(如某格无单直射径点,无 k_*)记 NaN
                     for n in KEYS + ["px", "py"]}
        _cache[k]["region"] = np.asarray(f["region"], int)
    return _cache[k]


def cells():
    return [(42, az) for az in AZIMS] + [(43, AZ_REF)]


def azims_at(el):
    if el == 90:
        return [AZ_REF]
    return AZIMS16 if AZ_SET == "16" else AZIMS


def elevs_full(var=None):
    """10–90° 每 5°,该版本在 azims_at(el) 的全部方位(种子 42)都有文件的仰角"""
    var = var or VARS[0]
    return [el for el in range(10, 91, 5)
            if all(os.path.exists(fname(var, 42, az, el)) for az in azims_at(el))]


def elevs_present():
    out = []
    for el in range(10, 91, 10):
        azs = [AZ_REF] if el == 90 else AZIMS
        need = [(v, 42, az) for v in VARS for az in azs]
        if el != 90:
            need += [(v, 43, AZ_REF) for v in VARS]
        if all(os.path.exists(fname(v, s, az, el)) for v, s, az in need):
            out.append(el)
    return out


def val(f, key, lg, off):
    x = f[key]
    return np.log10(np.maximum(x, 1e-3)) + off if lg else x + off


def los_of(f):
    return f["mech_los"] > 1e-9


def smask(f, sel, state, x):
    """该状态、该组、有限值的点;某区点数 < N_REG 时去掉该区"""
    s = sel & (los_of(f) if state == "LOS" else ~los_of(f)) & np.isfinite(x)
    for r in np.unique(REG_ALL[s]):
        m = s & (REG_ALL == r)
        if m.sum() < N_REG:
            s &= ~m
    return s


# ---------------------------------------------------------------- 相关距离核心
def gated(acf, ct, minp):
    """与 analyze_elev_sweep.one() 同一闸门;不过闸门返回 NaN"""
    ok = np.isfinite(acf) & (ct >= minp)
    ok[0] = False
    i = np.flatnonzero(ok)
    if len(i) == 0 or (E.CTR[i] <= 10.0).sum() < 3 or np.max(np.diff(np.r_[0.0, E.CTR[i]])) > 6.0:
        return np.nan
    return E.cross(acf)


def acf_from(num, cnt, minp):
    """num 已除以方差;num、cnt 形状 (块, bin)"""
    ct = cnt.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = num.sum(0) / np.maximum(ct, 1)
    a[ct < minp] = np.nan
    return a, ct


def iso_sums(P, reg, x, blk, nblk):
    """去趋势(每区),返回按方差标准化的 ACF 分子与点对数"""
    v = np.empty(len(x))
    for r in np.unique(reg):
        s = reg == r
        v[s] = E.detrend(P[s], x[s])
    num, cnt = E.pair_sums(P, v, blk, nblk)
    return num / v.var(), cnt


def dir_sums(P, reg, x, blk, nblk, axes):
    v = np.empty(len(x))
    for r in np.unique(reg):
        s = reg == r
        v[s] = E.detrend(P[s], x[s])
    num, cnt = DA.sums_axes(P, v, blk, nblk, axes)
    return num / v.var(), cnt


_TMPL = {}


def tmpl(P, REG, s):
    """dcorr_model 模板,按掩码缓存(同一仰角、状态下各 LSP、各场景版本的掩码几乎相同)"""
    k = s.tobytes()
    if k not in _TMPL:
        if len(_TMPL) > 64:
            _TMPL.clear()
        _TMPL[k] = DM.template_az(P, REG, s)
    return _TMPL[k]


def boot_blocks(gblk, rng):
    return rng.choice(gblk, len(gblk), replace=True)


def ci(b):
    b = np.asarray(b)
    b = b[np.isfinite(b)]
    return (np.percentile(b, 2.5), np.percentile(b, 97.5)) if len(b) > 30 else (np.nan, np.nan)


def fit_cell(acf, ct, NUM, CNT, model, gb, rng):
    """方案 1:dcorr_model 拟合 → 有效 1/e 距离、指数 d、块金 f,及旧 1/e 穿越;块 bootstrap 给各自 CI"""
    d, f, top = DM.fit(acf, ct, model)
    B = []
    for _ in range(NBOOT):
        kk = boot_blocks(gb, rng)
        a_, c_ = acf_from(NUM[kk], CNT[kk], E.MINP)
        d_, f_ = DM.fit(a_, c_, model)[:2] if np.isfinite(d) else (np.nan, np.nan)
        B.append((DM.eff(d_, f_), d_, f_, E.cross(a_)))
    B = np.array(B)
    return dict(eff=DM.eff(d, f), d=d, f=f, top=float(top), cross=gated(acf, ct, E.MINP),
                ci_eff=ci(B[:, 0]), ci_d=ci(B[:, 1]), ci_f=ci(B[:, 2]), ci_cross=ci(B[:, 3]))


def line_cell(r):
    return ("有效1/e %5s (%s–%s) | 指数 d %s (%s–%s) 块金 %s (%s–%s) | 旧 1/e %5s (%s–%s)"
            % (DM.fmt_eff(r["eff"]), fmt(r["ci_eff"][0]), fmt(r["ci_eff"][1]), DM.fmt_d(r["d"], r["top"]),
               fmt(r["ci_d"][0]), fmt(r["ci_d"][1]), fmt(r["f"], "%.2f"), fmt(r["ci_f"][0], "%.2f"),
               fmt(r["ci_f"][1], "%.2f"), fmt(r["cross"]), fmt(r["ci_cross"][0]), fmt(r["ci_cross"][1])))


def fmt(x, p="%.1f"):
    return p % x if np.isfinite(x) else "—"


# ---------------------------------------------------------------- 主体
def main(skip_dcorr=False):
    present = elevs_present()
    ELS = [e for e in present if e != 90]          # 90° 只有 206° 种子 42,单独成节
    HAS90 = 90 in present
    lines = []

    def pr(s=""):
        print(s, flush=True)
        lines.append(s)

    f0 = load(VARS[0], 42, AZ_REF, ELS[0])
    P = np.c_[f0["px"], f0["py"]]
    REG = f0["region"]
    global REG_ALL
    REG_ALL = REG
    for el in ELS:
        for s, az in cells():
            for v in VARS:
                f = load(v, s, az, el)
                assert np.allclose(np.c_[f["px"], f["py"]], P), "点集不一致 %s %d %d %d" % (v, s, az, el)
    BLK = E.blocks_of(P, REG)                      # R1 0-3、R2 4-7、R3 8-11
    NBLK = BLK.max() + 1
    rng = np.random.default_rng(11)
    gsel = {g: np.isin(REG, rs) for g, rs in GROUPS}
    gblk = {g: np.unique(BLK[gsel[g]]) for g, _ in GROUPS}
    pooled_store, per_store, dir_store = {}, {}, {}      # 存盘供出图(make_figures / gen_matlab)
    extra_store, perx_store, cell_store = {}, {}, {}     # 方案 1 全部拟合量、旧 1/e 穿越、方案 2 用的每格数据

    if CITY == "paris":
        pr("正式扫描分析:场景 S2(+ 树冠后处理 S3M1/S3M2),每区 1000 点,8 个方位 %s" % AZIMS)
    else:
        pr("曼哈顿正式扫描分析:xml/Manhattan_map11,透射关,无树;LCZ1 / LCZ2a / LCZ2b 每区 1000 点,8 个方位 %s" % AZIMS)
    pr("已齐全的仰角:%s%s;噪声对照:206° 种子 43" % (ELS, " + 90°(只跑 206°,见第 4b 节)" if HAS90 else ""))
    pr(("R1+R2 为主结果,R3(树密区)单独。" if CITY == "paris" else
        "分组:%s;沿街方位 %s(街道走向 %.0f°/%.0f°)。" % ([g for g, _ in GROUPS], STREET_AZ, *STREETS))
       + "lgDS 单位 log10(s)。")
    pr("CL 已换算为单极化等效(存盘 cl_db + %.2f dB,见 CL_POL_DB 注释)。" % CL_POL_DB)

    # ============================================================ 1. P_LOS
    pr("\n" + "=" * 110)
    pr("1. LOS 概率 [%](几何 LOS;三个版本相同)")
    pr("=" * 110)
    pr("   逐方位、方位平均(95% CI:块 bootstrap,块在 8 个方位间联合重抽)、方位间标准差、"
       "沿街 4 方位与对角 4 方位均值、种子噪声")
    plos_tab = {}
    for g, _ in GROUPS:
        pr("\n  %s" % g)
        pr("  仰角 " + "".join("%7d°" % a for a in AZIMS) + "    平均 (95% CI)        方位σ  沿街  对角   "
           "s43-s42  38.811 稠密城区/城区")
        for el in ELS:
            L = np.array([los_of(load(VARS[0], 42, az, el)) for az in AZIMS])      # (8, N)
            sel = gsel[g]
            per = 100 * L[:, sel].mean(1)
            bs = []
            for _ in range(1000):
                kk = boot_blocks(gblk[g], rng)
                idx = np.concatenate([np.flatnonzero(BLK == k) for k in kk])
                bs.append(100 * L[:, idx].mean())
            lo, hi = ci(bs)
            st = np.array([a in STREET_AZ for a in AZIMS])
            l43 = los_of(load(VARS[0], 43, AZ_REF, el))[sel]
            l42 = L[AZIMS.index(AZ_REF), sel]
            k = int(np.argmin(np.abs(R.ELEV - el)))
            plos_tab[(g, el)] = per
            pr("  %3d° " % el + "".join("%8.1f" % p for p in per)
               + "   %5.1f (%4.1f–%4.1f)   %5.1f %5.1f %5.1f   %+5.1f    %5.1f / %5.1f"
               % (per.mean(), lo, hi, per.std(ddof=1), per[st].mean(), per[~st].mean(),
                  100 * (l43.mean() - l42.mean()), R.LOS_PROB["dense_urban"][k], R.LOS_PROB["urban"][k]))
    for g in DIR_GROUPS:
        pr("\n  同一轴两端的方位(相差 180°)P_LOS 差 [pp],%s;括号为块 bootstrap 95%% CI(同一组点配对),★ = 不含 0:" % g)
        for el in ELS:
            L = np.array([los_of(load(VARS[0], 42, az, el)) for az in AZIMS]).astype(float)
            out = []
            for i in range(4):
                dl = L[i] - L[i + 4]
                d0 = 100 * dl[gsel[g]].mean()
                bs = []
                for _ in range(1000):
                    kk = boot_blocks(gblk[g], rng)
                    idx = np.concatenate([np.flatnonzero(BLK == k) for k in kk])
                    bs.append(100 * dl[idx].mean())
                lo, hi = ci(bs)
                out.append("%d/%d %+5.1f (%+5.1f,%+5.1f)%s" % (AZIMS[i], AZIMS[i + 4], d0, lo, hi,
                                                             "★" if lo > 0 or hi < 0 else " "))
            pr("  %3d°  " % el + "  ".join(out))

    # ============================================================ 2. LSP 对 38.811
    pr("\n" + "=" * 110)
    pr("2. LSP 均值 / 标准差,8 个方位合并(点 × 方位)")
    pr("=" * 110)
    pr("   列:" + "、".join(VARS) + " 的 均值/σ;38.811 dense urban 的 μ/σ(CL 的 σ 对 SF σ;LOS 的 CL 规定为 0);")
    pr("   " + VARS[0] + " 逐方位均值的极差;" + VARS[0] + " 的种子噪声 |Δ均值|(206°);★ = 极差 > 2 × 噪声")
    for g, _ in GROUPS:
        sel = gsel[g]
        for key, lab, lg, off in LSPS:
            mu_k, sd_k = REFKEY[lab]
            pr("\n  %s  %s" % (g, lab))
            pr("  仰角 状态   n(合并)   " + "".join("%9s 均值/σ   " % v_ for v_ in VARS) + " 38.811 μ/σ    "
               "方位极差   噪声")
            for el in ELS:
                for state in ("LOS", "NLOS"):
                    stats = []
                    for v in VARS:
                        xs, permeans = [], []
                        for az in AZIMS:
                            f = load(v, 42, az, el)
                            x = val(f, key, lg, off)
                            s = sel & (los_of(f) if state == "LOS" else ~los_of(f)) & np.isfinite(x)
                            xs.append(x[s])
                            permeans.append(x[s].mean() if s.sum() >= 30 else np.nan)
                        xa = np.concatenate(xs)
                        stats.append((len(xa), xa.mean() if len(xa) else np.nan,
                                      xa.std(ddof=1) if len(xa) > 1 else np.nan, np.array(permeans)))
                    f42, f43 = load(VARS[0], 42, AZ_REF, el), load(VARS[0], 43, AZ_REF, el)
                    m = []
                    for f in (f42, f43):
                        x = val(f, key, lg, off)
                        s = sel & (los_of(f) if state == "LOS" else ~los_of(f)) & np.isfinite(x)
                        m.append(x[s].mean() if s.sum() >= 30 else np.nan)
                    noise = abs(m[1] - m[0])
                    rngv = np.nanmax(stats[0][3]) - np.nanmin(stats[0][3]) if np.isfinite(stats[0][3]).sum() >= 2 else np.nan
                    k = int(np.argmin(np.abs(R.ELEV - el)))
                    ref = R.LOS if state == "LOS" else R.NLOS
                    rm = ref[mu_k][k] if ref.get(mu_k) is not None else np.nan
                    rs = ref[sd_k][k] if ref.get(sd_k) is not None else np.nan
                    pr("  %3d° %-5s %6d   " % (el, state, stats[0][0])
                       + "  ".join("%7.2f / %5.2f" % (s_[1], s_[2]) for s_ in stats)
                       + "   %6.2f / %5.2f   %6.2f   %6.3f %s" % (rm, rs, rngv, noise,
                                                                 "★" if np.isfinite(rngv) and rngv > 2 * noise else ""))

    # ============================================================ 3. 机制与材质
    pr("\n" + "=" * 110)
    pr("3. 机制与材质功率占比(" + VARS[0] + ",全部三区,8 个方位合并;每点为该点功率占比,再取平均)")
    pr("=" * 110)
    for state in ("NLOS", "LOS"):
        pr("\n  %s" % state)
        pr("  仰角   n     " + " ".join("%11s" % k.replace("mech_", "") for k in MECH) + " | "
           + " ".join("%10s" % k.replace("mat_", "")[:10] for k in MAT))
        for el in ELS:
            acc = {k: [] for k in MECH + MAT}
            for az in AZIMS:
                f = load(VARS[0], 42, az, el)
                s = los_of(f) if state == "LOS" else ~los_of(f)
                for k in MECH + MAT:
                    acc[k].append(f[k][s])
            n = sum(len(a) for a in acc[MECH[0]])
            pr("  %3d° %6d " % (el, n) + " ".join("%11.3f" % np.nanmean(np.concatenate(acc[k])) for k in MECH)
               + " | " + " ".join("%10.3f" % np.nanmean(np.concatenate(acc[k])) for k in MAT))
    pr("\n  NLOS mat_asphalt 逐方位均值(检查修复后的材质查表):")
    for el in ELS:
        pr("  %3d°  " % el + "  ".join("%3d° %.3f" % (az, np.nanmean(load(VARS[0], 42, az, el)["mat_asphalt"][~los_of(load(VARS[0], 42, az, el))]))
                                       for az in AZIMS))

    # ============================================================ 3b. K 因子(曼哈顿存盘里有)
    if KX:
        pr("\n" + "=" * 110)
        pr("3b. LOS 点的 K 因子 [dB](恰有一条直射径的点;8 个方位合并;中位 / 均值 / σ;括号为 206° 种子噪声 |Δ中位|)")
        pr("    K_dual:2x2 双极化总功率;K_RR:圆极化同旋;K_RV:圆极化到垂直线极化")
        pr("=" * 110)
        for g, _ in GROUPS:
            sel = gsel[g]
            pr("\n  %s" % g)
            pr("  仰角     n   " + "".join("%-30s" % k_ for k_ in ("K_dual", "K_RR", "K_RV")) + " 38.811 K μ/σ")
            for el in ELS:
                row, nn = [], 0
                for kk_ in ("k_dual", "k_rr", "k_rv"):
                    xs = []
                    for az in AZIMS:
                        f = load(VARS[0], 42, az, el)
                        s_ = sel & los_of(f) & (f["n_los"] == 1) & np.isfinite(f[kk_])
                        xs.append(f[kk_][s_])
                    xa = np.concatenate(xs)
                    nn = len(xa)
                    m2 = []
                    for sd in (42, 43):
                        f = load(VARS[0], sd, AZ_REF, el)
                        s_ = sel & los_of(f) & (f["n_los"] == 1) & np.isfinite(f[kk_])
                        m2.append(np.median(f[kk_][s_]) if s_.sum() >= 30 else np.nan)
                    row.append("%6.1f %6.1f %5.1f (±%4.2f)    " % (np.median(xa), xa.mean(), xa.std(ddof=1), abs(m2[1] - m2[0]))
                               if nn >= 30 else "%-30s" % "点数不足")
                k = int(np.argmin(np.abs(R.ELEV - el)))
                km, ks = R.LOS.get("K_mu"), R.LOS.get("K_sd")
                pr("  %3d° %6d   " % (el, nn) + "".join(row)
                   + ("%6.1f / %4.1f" % (km[k], ks[k]) if km is not None and ks is not None else "—"))
        pr("\n  LOS 判定为真但直射径数 ≠ 1 的点占比 [%](8 个方位平均,全部点):")
        for el in ELS:
            fr = []
            for az in AZIMS:
                f = load(VARS[0], 42, az, el)
                fr.append(np.mean(f["n_los"][los_of(f)] != 1) if los_of(f).any() else np.nan)
            pr("  %3d°  %.2f" % (el, 100 * np.nanmean(fr)))

    # ============================================================ 4. 种子噪声
    pr("\n" + "=" * 110)
    pr("4. 种子噪声(206°,种子 42 对 43," + VARS[0] + ")")
    pr("=" * 110)
    for el in ELS:
        a, b = load(VARS[0], 42, AZ_REF, el), load(VARS[0], 43, AZ_REF, el)
        la, lb = los_of(a), los_of(b)
        both = ~la & ~lb
        bl = la & lb
        s = "  %3d°  LOS 判定翻转 %.2f%%   逐点 |Δ| 中位 / p90(NLOS):" % (el, 100 * (la != lb).mean())
        for key, lab, lg, off in LSPS:
            d = np.abs(val(b, key, lg, off) - val(a, key, lg, off))[both]
            d = d[np.isfinite(d)]
            s += "  %s %.3f/%.3f" % (lab, np.median(d), np.percentile(d, 90))
        d = np.abs(b["cl_db"] - a["cl_db"])[bl]
        s += "   | LOS CL %.3f/%.3f" % (np.median(d), np.percentile(d, 90))
        pr(s)

    # ============================================================ 4b. 90°
    if HAS90:
        pr("\n" + "=" * 110)
        pr("4b. 90°(方位无意义,只有 206° 种子 42;没有种子噪声对照)")
        pr("=" * 110)
        k = int(np.argmin(np.abs(R.ELEV - 90)))
        fs = {v: load(v, 42, AZ_REF, 90) for v in VARS}
        f = fs[VARS[0]]
        assert np.allclose(np.c_[f["px"], f["py"]], P), "90° 点集不一致"
        for g, _ in GROUPS:
            pr("  %s  P_LOS %.1f%%(38.811 稠密城区 %.1f / 城区 %.1f)"
               % (g, 100 * los_of(f)[gsel[g]].mean(), R.LOS_PROB["dense_urban"][k], R.LOS_PROB["urban"][k]))
        for g, _ in GROUPS:
            sel = gsel[g]
            pr("\n  %s  LSP 均值/σ:%s;38.811 μ/σ" % (g, "、".join(VARS)))
            for key, lab, lg, off in LSPS:
                mu_k, sd_k = REFKEY[lab]
                for state in ("LOS", "NLOS"):
                    ref = R.LOS if state == "LOS" else R.NLOS
                    row = []
                    for v in VARS:
                        x = val(fs[v], key, lg, off)
                        s = sel & (los_of(fs[v]) if state == "LOS" else ~los_of(fs[v])) & np.isfinite(x)
                        row.append((s.sum(), x[s].mean() if s.sum() >= 30 else np.nan,
                                    x[s].std(ddof=1) if s.sum() >= 30 else np.nan))
                    rm = ref[mu_k][k] if ref.get(mu_k) is not None else np.nan
                    rs = ref[sd_k][k] if ref.get(sd_k) is not None else np.nan
                    pr("    %-5s %-4s n=%5d  " % (lab, state, row[0][0])
                       + "  ".join("%7.2f / %5.2f" % (m_, s_) for _, m_, s_ in row)
                       + "   %6.2f / %5.2f" % (rm, rs))
        if not skip_dcorr:
            pr("\n  相关距离 [m](单方位,同逐方位估计;点数 >= %d;块 bootstrap 95%% CI)" % N_PER)
            for g, _ in GROUPS:
                sel = gsel[g]
                for state in ("LOS", "NLOS"):
                    for v, (key, lab, lg, off) in [(VARS[0], c) for c in DC_LSPS] + [(v_, DC_LSPS[0]) for v_ in VARS[1:]]:
                        fv = fs[v]
                        x = val(fv, key, lg, off)
                        s = smask(fv, sel, state, x)
                        if s.sum() < N_PER:
                            pr("    %-5s %-4s %-4s %-5s 点数 %d < %d" % (g, state, v, lab, s.sum(), N_PER))
                            continue
                        num, cnt = iso_sums(P[s], REG[s], x[s], BLK[s], NBLK)
                        acf, ct = acf_from(num, cnt, E.MINP)
                        T = tmpl(P, REG, s)
                        rc = fit_cell(acf, ct, num, cnt, DM.model_acf([T])[0], gblk[g], rng)
                        key = (g, 90, state, v, lab)
                        pooled_store[key] = (acf, ct, rc["eff"]) + rc["ci_eff"]
                        extra_store[key] = rc
                        cell_store["|".join(map(str, key))] = dict(NUM=num, CNT=cnt, tl=[T], gb=gblk[g])
                        per_store[key] = [np.nan] * 4 + [rc["eff"]] + [np.nan] * 4
                        perx_store[key] = [np.nan] * 4 + [rc["cross"]] + [np.nan] * 4
                        pr("    %-5s %-4s %-4s %-5s n=%4d  %s  对数 %d"
                           % (g, state, v, lab, s.sum(), line_cell(rc), ct[1]))

    if skip_dcorr:
        _write(lines, fast=True)
        return

    # ============================================================ 5. 相关距离
    pr("\n" + "=" * 110)
    pr("5. 相关距离 d_corr [m]")
    pr("=" * 110)
    pr("   38.811 dense urban:LOS SF 37、DS 30、ASA 15;NLOS SF 50、DS 40、ASA 50(逐仰角恒定)")
    combos = [(VARS[0], k) for k in DC_LSPS] + [(v_, DC_LSPS[0]) for v_ in VARS[1:]]
    for g, _ in GROUPS:
        sel = gsel[g]
        pr("\n  ---- %s ----" % g)
        pr("  每行:逐方位估计(— = 点数 < 400 或未过闸门;合并时点数少的方位也计入),206° 种子 43;方位合并 1/e 距离 (95% CI),"
           "合并后 [2,4) m bin 的点对数")
        for el in ELS:
            for state in ("LOS", "NLOS"):
                for v, (key, lab, lg, off) in combos:
                    per, NUM, CNT = [], 0.0, 0.0
                    perx, tl = [], []
                    s43 = s43x = np.nan
                    for sd, az in cells():
                        f = load(v, sd, az, el)
                        x = val(f, key, lg, off)
                        s = smask(f, sel, state, x)
                        if s.sum() < N_REG:
                            if sd == 42:
                                per.append(np.nan); perx.append(np.nan)
                            continue
                        num, cnt = iso_sums(P[s], REG[s], x[s], BLK[s], NBLK)
                        acf, ct = acf_from(num, cnt, E.MINP)
                        T = tmpl(P, REG, s)
                        dcx = gated(acf, ct, E.MINP) if s.sum() >= N_PER else np.nan
                        dcm = DM.eff(*DM.fit(acf, ct, DM.model_acf([T])[0])[:2]) if s.sum() >= N_PER else np.nan
                        if sd == 42:
                            per.append(dcm); perx.append(dcx)
                            tl.append(T)
                            NUM = NUM + num
                            CNT = CNT + cnt
                        else:
                            s43, s43x = dcm, dcx
                    if np.ndim(NUM) == 0:
                        pr("  %3d° %-4s %-4s %-5s  点数不足" % (el, state, v, lab))
                        continue
                    acf, ct = acf_from(NUM, CNT, E.MINP)
                    rc = fit_cell(acf, ct, NUM, CNT, DM.model_acf(tl)[0], gblk[g], rng)
                    key = (g, el, state, v, lab)
                    pooled_store[key] = (acf, ct, rc["eff"]) + rc["ci_eff"]
                    extra_store[key] = rc
                    cell_store["|".join(map(str, key))] = dict(NUM=NUM, CNT=CNT, tl=tl, gb=gblk[g])
                    per_store[key] = per + [s43]
                    perx_store[key] = perx + [s43x]
                    pr("  %3d° %-4s %-4s %-5s " % (el, state, v, lab)
                       + " ".join("%5s" % DM.fmt_eff(d) for d in per) + "  | s43 %5s | 合并 %s  对数 %d"
                       % (DM.fmt_eff(s43), line_cell(rc), ct[1]))
    np.savez(os.path.join(OUT, "dcorr_pooled.npz"), ctr=E.CTR,
             keys=np.array(["|".join(map(str, k)) for k in pooled_store]),
             acf=np.array([v_[0] for v_ in pooled_store.values()]),
             cnt=np.array([v_[1] for v_ in pooled_store.values()]),
             dc=np.array([v_[2:] for v_ in pooled_store.values()]),
             per=np.array([per_store.get(k, [np.nan] * 9) for k in pooled_store]),
             per_cols=np.array(["%d" % a for a in AZIMS] + ["s43_%d" % AZ_REF]),
             estimator=np.array("方案 1:dc = dcorr_model 拟合的有效 1/e 距离 d(1+ln(1-f))(0 表示低于 RES);"
                                "d_exp = 指数参数,nugget = 块金 f;dc_cross = 旧 1/e 穿越"),
             res=DM.RES,
             d_exp=np.array([(extra_store[k]["d"],) + extra_store[k]["ci_d"] for k in pooled_store]),
             nugget=np.array([(extra_store[k]["f"],) + extra_store[k]["ci_f"] for k in pooled_store]),
             at_top=np.array([extra_store[k]["top"] for k in pooled_store]),
             dc_cross=np.array([(extra_store[k]["cross"],) + extra_store[k]["ci_cross"] for k in pooled_store]),
             per_cross=np.array([perx_store.get(k, [np.nan] * 9) for k in pooled_store]))
    import pickle                                   # 每格的块级 ACF 分子 / 点对数与模板,供方案 2(dcorr_two_scale.py)
    with open(os.path.join(OUT, "dcorr_cells.pkl"), "wb") as fo:
        pickle.dump(dict(cells=cell_store, ctr=E.CTR, bins=E.BINS, dnode=DM.DNODE, minp=E.MINP), fo)

    # ============================================================ 6. 方向性
    for G6 in DIR_GROUPS:
        sec6(G6, P, REG, BLK, NBLK, gsel, gblk, rng, ELS, combos, dir_store, pr)
    # est: 沿方位、垂直方位、沿街 1、沿街 2;ci_az / ci_st:方位比、街比的 95% CI
    np.savez(os.path.join(OUT, "dcorr_dir.npz"),
             keys=np.array(["|".join(k) for k in dir_store]),
             est=np.array([v_[0] for v_ in dir_store.values()]),
             ci_az=np.array([v_[1] for v_ in dir_store.values()]),
             ci_st=np.array([v_[2] for v_ in dir_store.values()]))
    _write(lines)


def sec6(G6, P, REG, BLK, NBLK, gsel, gblk, rng, ELS, combos, dir_store, pr):
    """方向相关距离,一个组;巴黎(组 R1+R2)的 dir_store 键与旧版相同"""
    tag = () if CITY == "paris" else (G6,)
    pr("\n" + "=" * 110)
    pr("6. 方向相关距离(%s,8 个方位合并,扇区 ±%.0f°,门限 %d)" % (G6, DA.HALF, E.MINP))
    pr("=" * 110)
    pr("   方位比 = 沿卫星方位角 / 垂直方位角;街比 = 沿 %.0f° 街 / 沿 %.0f° 街;括号为块 bootstrap 95%% CI;★ = CI 不含 1"
       % STREETS)
    sel = gsel[G6]
    regs = np.unique(REG[sel])

    def pooled_dir(xs_by_az, masks, azs=AZIMS):
        NUM = CNT = 0.0
        for az, x, s in zip(azs, xs_by_az, masks):
            num, cnt = dir_sums(P[s], REG[s], x[s], BLK[s], NBLK, [az, az + 90.0, STREETS[0], STREETS[1]])
            NUM = NUM + num
            CNT = CNT + cnt
        est = np.array([gated(*acf_from(NUM[j], CNT[j], E.MINP), E.MINP) for j in range(4)])
        bs = np.full((NBOOT, 4), np.nan)
        for b in range(NBOOT):
            kk = boot_blocks(gblk[G6], rng)
            for j in range(4):
                bs[b, j] = E.cross(acf_from(NUM[j][kk], CNT[j][kk], E.MINP)[0])
        return est, bs

    def dir_line(est, bs):
        ca, cs = ci(bs[:, 0] / bs[:, 1]), ci(bs[:, 2] / bs[:, 3])
        fa = "★" if np.isfinite(ca[0]) and (ca[0] > 1 or ca[1] < 1) else " "
        fs = "★" if np.isfinite(cs[0]) and (cs[0] > 1 or cs[1] < 1) else " "
        return ("沿/垂 %5s / %5s  方位比 %5s (%s–%s)%s   街1/街2 %5s / %5s  街比 %5s (%s–%s)%s"
                % (fmt(est[0]), fmt(est[1]), fmt(est[0] / est[1], "%.2f"), fmt(ca[0], "%.2f"), fmt(ca[1], "%.2f"), fa,
                   fmt(est[2]), fmt(est[3]), fmt(est[2] / est[3], "%.2f"), fmt(cs[0], "%.2f"), fmt(cs[1], "%.2f"), fs))

    pr("\n  合成对照(全部 %s 点,每个方位一次独立实现,同样流程):" % G6)
    PP = P[sel]
    for lab, mode in (("各向同性 20 m", "iso"), ("沿各自方位角 30:10", "az"), ("沿街 1 30:10", "st")):
        xs, ms = [], []
        for az in AZIMS:
            ax = {"iso": 0.0, "az": float(az), "st": STREETS[0]}[mode]
            da, dp = (20, 20) if mode == "iso" else (30, 10)
            u = np.array([np.cos(np.radians(ax)), np.sin(np.radians(ax))])
            w = np.array([-u[1], u[0]])
            x = np.full(len(P), np.nan)
            for r in regs:
                m = REG == r
                Q = P[m]
                D = Q[:, None, :] - Q[None, :, :]
                h = np.sqrt((D @ u / da) ** 2 + (D @ w / dp) ** 2)
                L = np.linalg.cholesky(np.exp(-h) + 1e-8 * np.eye(len(Q)))
                x[m] = L @ rng.standard_normal(len(Q))
            xs.append(x)
            ms.append(sel.copy())
        est, bs = pooled_dir(xs, ms)
        dir_store[tag + ("synth", mode)] = (est, ci(bs[:, 0] / bs[:, 1]), ci(bs[:, 2] / bs[:, 3]))
        pr("  %-18s %s" % (lab, dir_line(est, bs)))

    for el in ELS:
        pr("\n  仰角 %d°" % el)
        for state in ("LOS", "NLOS"):
            for v, (key, lab, lg, off) in [c for c in combos if c[0] == VARS[0]] + [(v_, DC_LSPS[0]) for v_ in VARS[1:2]]:
                xs, ms = [], []
                for az in AZIMS:
                    f = load(v, 42, az, el)
                    x = val(f, key, lg, off)
                    s = smask(f, sel, state, x)
                    xs.append(x)
                    ms.append(s)
                if not any(m.any() for m in ms):
                    pr("    %-4s %-4s %-5s 点数不足" % (state, v, lab))
                    continue
                keep = [i for i, m in enumerate(ms) if m.any()]        # 跳过点数不足的方位
                est, bs = pooled_dir([xs[i] for i in keep], [ms[i] for i in keep], [AZIMS[i] for i in keep])
                dir_store[tag + ("%d" % el, state, v, lab)] = (est, ci(bs[:, 0] / bs[:, 1]), ci(bs[:, 2] / bs[:, 3]))
                pr("    %-4s %-4s %-5s %s" % (state, v, lab, dir_line(est, bs)))


def _write(lines, fast=False):
    fn = os.path.join(OUT, "analysis_fast.txt" if fast else "analysis.txt")
    open(fn, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n已写入", fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-dcorr", action="store_true")
    ap.add_argument("--city", choices=["paris", "manhattan"], default="paris")
    a = ap.parse_args()
    configure(a.city)
    main(a.skip_dcorr)

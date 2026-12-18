# -*- coding: utf-8 -*-
"""把正式扫描(results/formal)整理成出图用的小数据文件 results/formal/figdata.npz

make_figures.py(Python 预览图)和 gen_matlab.py(论文 MATLAB 脚本)都只读这一个文件,
保证两边画的是同一组数。

内容(R1+R2 为主,R3 单列;仰角 el9 = 10..90,el8 = 10..80):
  plos_*        P_LOS [%]:8 方位平均、方位最小/最大、块 bootstrap 95% CI;R3 平均。
                90° 只有 206°,最小 = 最大 = 平均。
  mu_{k}|{st}|{var}   LSP 均值(CL 为单极化等效:存盘 cl_db + 3.01 dB,见 analyze_formal_sweep.CL_POL_DB)(8 方位合并,点 × 方位);k = lgDS lgASA lgZSA CL XPR SFsd
                      (SFsd = CL 的标准差);var = S2 S3M1 S3M2;R3 的 CL 另存 mu3_*
  sh_mech_* / sh_mat_*  NLOS 功率占比 [%](S2,三区全部,8 方位合并),只到 80°
  losfrac       LOS 位置比例 [%](三区全部)
  dc_{st}|{var}|{lab}   d_corr [m]:8 方位合并,及 _lo/_hi(块 bootstrap 95% CI)
                        来自 analyze_formal_sweep.py 写的 dcorr_pooled.npz;90° 为单方位。
                        2026-12-05 起 dc_ 为方案 1 的有效 1/e 距离(0 = 低于 dc_res),nug_ 为块金 f,dcx_ 为旧 1/e 穿越
  dc206_{st}|{lab}      206° 单方位、种子 42 的估计(替代旧 fig12 的 −154° 单方位)
  dir_{st}|{lab}        沿方位 / 垂直方位比,及 _lo/_hi;el8
  dirsyn_{mode}         合成对照的方位比(iso / az / st),及 CI

【项目索引】
  所属    7. 出图
  输入    results/formal/*.npz、dcorr_pooled.npz、dcorr_dir.npz(先跑 analyze_formal_sweep.py)
  输出    results/formal/figdata.npz
  依赖    analyze_formal_sweep(load、los_of、val 等)、analyze_elev_sweep.blocks_of
  运行    python formal_figdata.py
  状态    在用
"""
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_elev_sweep as E
import analyze_formal_sweep as A

OUT = os.path.join(A.OUT, "figdata.npz")
EL8 = [10, 20, 30, 40, 50, 60, 70, 80]
EL9 = EL8 + [90]
MU = [("ds_ns", "lgDS", True, -9.0), ("asa_deg", "lgASA", True, 0.0),
      ("zsa_deg", "lgZSA", True, 0.0), ("cl_db", "CL", False, A.CL_POL_DB),   # CL 单极化等效
      ("xpr_db", "XPR", False, 0.0)]


def files_at(var, el):
    """该仰角用到的 seed-42 文件:80° 及以下 8 个方位,90° 只有 206°"""
    azs = [A.AZ_REF] if el == 90 else A.AZIMS
    return [A.load(var, 42, az, el) for az in azs]


def main():
    f0 = A.load("S2", 42, A.AZ_REF, 10)
    P = np.c_[f0["px"], f0["py"]]
    REG = f0["region"]
    BLK = E.blocks_of(P, REG)
    g12 = np.isin(REG, (0, 1))
    g3 = REG == 2
    blk12 = np.unique(BLK[g12])
    rng = np.random.default_rng(11)
    out = dict(el8=np.array(EL8, float), el9=np.array(EL9, float))

    # ---- P_LOS
    pm, pmin, pmax, plo, phi, p3 = [], [], [], [], [], []
    for el in EL9:
        L = np.array([A.los_of(f) for f in files_at("S2", el)]).astype(float)
        per = 100 * L[:, g12].mean(1)
        pm.append(per.mean()); pmin.append(per.min()); pmax.append(per.max())
        bs = []
        for _ in range(1000):
            kk = rng.choice(blk12, len(blk12), replace=True)
            idx = np.concatenate([np.flatnonzero(BLK == k) for k in kk])
            bs.append(100 * L[:, idx].mean())
        plo.append(np.percentile(bs, 2.5)); phi.append(np.percentile(bs, 97.5))
        p3.append(100 * L[:, g3].mean())
    out.update(plos_mean=pm, plos_min=pmin, plos_max=pmax, plos_lo=plo, plos_hi=phi, plos_r3=p3)

    # ---- κ:LOS 指示场的 1/e 相关距离(同 make_figures.indicator_kappa,不去趋势),
    #      R1+R2,逐方位;行 = 方位(AZIMS 顺序),列 = el8。90° 全是 LOS,无定义。
    from make_figures import indicator_kappa
    K = np.full((len(A.AZIMS), len(EL8)), np.nan)
    for j, el in enumerate(EL8):
        for i, az in enumerate(A.AZIMS):
            b = A.los_of(A.load("S2", 42, az, el))[g12].astype(float)
            K[i, j] = indicator_kappa(P[g12], b)
    out["kappa"] = K
    out["kappa_az"] = np.array(A.AZIMS, float)
    out["kappa_along"] = np.array([a in A.STREET_AZ for a in A.AZIMS], float)

    # ---- LSP 均值、SF σ
    for var in A.VARS:
        for st in ("LOS", "NLOS"):
            acc = {lab: [] for _, lab, _, _ in MU}
            acc["SFsd"] = []
            acc3 = []
            for el in EL9:
                fs = files_at(var, el)
                for key, lab, lg, off in MU:
                    xs = []
                    for f in fs:
                        x = A.val(f, key, lg, off)
                        s = g12 & (A.los_of(f) if st == "LOS" else ~A.los_of(f)) & np.isfinite(x)
                        xs.append(x[s])
                    xa = np.concatenate(xs)
                    acc[lab].append(xa.mean() if len(xa) >= 30 else np.nan)
                    if lab == "CL":
                        acc["SFsd"].append(xa.std(ddof=1) if len(xa) >= 30 else np.nan)
                xs = []
                for f in fs:
                    s = g3 & (A.los_of(f) if st == "LOS" else ~A.los_of(f))
                    xs.append(f["cl_db"][s] + A.CL_POL_DB)
                xa = np.concatenate(xs)
                acc3.append(xa.mean() if len(xa) >= 30 else np.nan)
            for lab, v in acc.items():
                out["mu_%s|%s|%s" % (lab, st, var)] = v
            out["mu3_CL|%s|%s" % (st, var)] = acc3

    # ---- 机制 / 材质(NLOS,三区全部)与 LOS 位置比例
    for k in A.MECH + A.MAT:
        v = []
        for el in EL8:
            xs = [f[k][~A.los_of(f)] for f in files_at("S2", el)]
            v.append(100 * np.nanmean(np.concatenate(xs)))
        out["sh_" + k] = v
    out["losfrac"] = [100 * np.mean([A.los_of(f).mean() for f in files_at("S2", el)]) for el in EL9]

    # ---- d_corr(合并、206° 单方位)
    d = np.load(os.path.join(A.OUT, "dcorr_pooled.npz"))
    keys = [str(k) for k in d["keys"]]
    idx206 = A.AZIMS.index(A.AZ_REF)
    for var in A.VARS:
        for st in ("LOS", "NLOS"):
            for lab in ("CL", "lgDS", "lgASA", "lgZSA"):
                v, lo, hi, s2, nf, xc = [], [], [], [], [], []
                for el in EL9:
                    k = "R1+R2|%d|%s|%s|%s" % (el, st, var, lab)
                    if k in keys:
                        i = keys.index(k)
                        dc, l_, h_ = d["dc"][i]
                        v.append(dc); lo.append(l_); hi.append(h_)
                        s2.append(d["per"][i][idx206])
                        nf.append(d["nugget"][i]); xc.append(d["dc_cross"][i][0])
                    else:
                        v.append(np.nan); lo.append(np.nan); hi.append(np.nan); s2.append(np.nan)
                        nf.append([np.nan] * 3); xc.append(np.nan)
                if not np.isfinite(v).any():
                    continue
                out["dc_%s|%s|%s" % (st, var, lab)] = v
                out["dc_%s|%s|%s_lo" % (st, var, lab)] = lo
                out["dc_%s|%s|%s_hi" % (st, var, lab)] = hi
                if var == "S2":
                    out["dc206_%s|%s" % (st, lab)] = s2
                    nf = np.array(nf, float)
                    out["nug_%s|%s" % (st, lab)] = nf[:, 0]
                    out["nug_%s|%s_lo" % (st, lab)] = nf[:, 1]
                    out["nug_%s|%s_hi" % (st, lab)] = nf[:, 2]
                    out["dcx_%s|%s" % (st, lab)] = xc            # 旧 1/e 穿越,仅对照
    out["dc_res"] = float(d["res"])                           # 方案 1:dc_ 为有效 1/e 距离,0 = 低于此分辨率

    # ---- 方向性
    d = np.load(os.path.join(A.OUT, "dcorr_dir.npz"))
    keys = [str(k) for k in d["keys"]]
    for st in ("LOS", "NLOS"):
        for lab in ("CL", "lgDS", "lgASA", "lgZSA"):
            r, lo, hi = [], [], []
            for el in EL8:
                k = "%d|%s|S2|%s" % (el, st, lab)
                if k in keys:
                    i = keys.index(k)
                    est = d["est"][i]
                    r.append(est[0] / est[1]); lo.append(d["ci_az"][i][0]); hi.append(d["ci_az"][i][1])
                else:
                    r.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            out["dir_%s|%s" % (st, lab)] = r
            out["dir_%s|%s_lo" % (st, lab)] = lo
            out["dir_%s|%s_hi" % (st, lab)] = hi
    for mode in ("iso", "az", "st"):
        i = keys.index("synth|" + mode)
        est = d["est"][i]
        out["dirsyn_" + mode] = [est[0] / est[1], *d["ci_az"][i], est[2] / est[3], *d["ci_st"][i]]

    # ---- K 因子(路径级:直射径 / 其余径,LOS 点,R1+R2)
    # 双极化功率和:正式扫描 8 方位合并(analyze_k_factor_formal.py 的 k_factor.npz)
    kd = np.load(os.path.join(A.OUT, "k_factor.npz"))
    kv = {str(k): v for k, v in zip(kd["keys"], kd["val"])}
    for i, nm in enumerate(("mean", "lo", "hi", "sd")):
        out["kf_dual_" + nm] = [kv["R1+R2|S2|path|%d" % el][i] for el in EL9]
    # RHCP 共极化:8 方位(90° 只有 206°),2e6 射线,同点集(run_rr_azimuths.py → analyze_rr_azimuths.py)
    # 2026-12-02 起替换原 206° 单方位、2e5 射线的 kf_rr206_*(run_microgrid_exact.py 中心阵元)
    kr = np.load(os.path.join(A.ROOT, "results", "rr_az", "k_rr_az.npz"))
    kv = {str(k): v for k, v in zip(kr["keys"], kr["val"])}
    for i, nm in enumerate(("mean", "lo", "hi", "sd", "range")):
        out["kf_rr_" + nm] = [kv["kpath_RR|%d" % el][i] for el in EL9]
        out["kf_vv_" + nm] = [kv["kpath_VV|%d" % el][i] for el in EL9]

    np.savez(OUT, **{k: np.asarray(v, float) for k, v in out.items()})
    print("已写入", OUT, "(%d 项)" % len(out))
    for k in ("plos_mean", "mu_CL|NLOS|S2", "dc_NLOS|S2|CL", "dc_LOS|S2|CL", "dir_NLOS|S2|CL"):
        k2 = k.replace("|S2|CL", "|CL") if k.startswith("dir") else k
        print("  %-16s %s" % (k2, np.round(np.asarray(out[k2], float), 1)))


if __name__ == "__main__":
    main()

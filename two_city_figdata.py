# -*- coding: utf-8 -*-
"""
两城合成数据(2026-12-10):巴黎正式扫描(S2,无树;另带 S3M2 树冠后处理作对照)与曼哈顿正式扫描(MH,无树、关透射)
按 LCZ 组、仰角 10–90° 整理成同一套量,供两城对比图与表使用。

  组      巴黎 R1+R2(LCZ 2,R1 5/6、R2 6/6 指标在范围内)、巴黎 R3(≈ LCZ 5,4/6);
          曼哈顿 LCZ1、LCZ2a、LCZ2b(按 Table 3 选窗)
  定义    与 analyze_formal_sweep 相同:LOS = mech_los > 1e-9;CL 加 10·lg2 换成单极化等效;lgDS = log10(s);
          每个仰角 8 个方位(种子 42)合并,90° 只有 206°
  量      P_LOS(方位平均、方位最小 / 最大);CL、lgDS、lgASA、lgZSA 的均值与 σ(LOS / NLOS);NLOS 漫散射功率占比;
          d_corr(各城 dcorr_pooled.npz 的有效 1/e 与 95% CI);K(曼哈顿:n_los = 1 的点,中位与均值;
          巴黎:k_factor.npz 的双极化路径 K 均值,R1+R2 only;RHCP 来自 rr_az/k_rr_az.npz,定义见各自脚本)
  输出    results/two_city/figdata.npz、results/two_city/summary.txt
  依赖    analyze_formal_sweep(configure / load / los_of / val)、ref_38811
"""
import os
import sys

import numpy as np

ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8")
import analyze_formal_sweep as A                           # noqa: E402
import ref_38811 as R                                      # noqa: E402

OUT = os.path.join(ROOT, "results", "two_city")
EL9 = [10, 20, 30, 40, 50, 60, 70, 80, 90]
# (城市, 组名, 区号, LCZ 标签, 主版本)
GROUPS = [("paris", "R1+R2", (0, 1), "LCZ 2", "S2"), ("paris", "R3", (2,), "~LCZ 5", "S2"),
          ("manhattan", "LCZ1", (0,), "LCZ 1", "MH"), ("manhattan", "LCZ2a", (1,), "LCZ 2", "MH"),
          ("manhattan", "LCZ2b", (2,), "LCZ 2", "MH")]
LSP = [("cl_db", "CL", False, A.CL_POL_DB), ("ds_ns", "lgDS", True, -9.0),
       ("asa_deg", "lgASA", True, 0.0), ("zsa_deg", "lgZSA", True, 0.0)]


def files_at(var, el):
    azs = A.azims_at(el)
    return [A.load(var, 42, az, el) for az in azs]


def group_stats(city, gname, regs, var, out, els=None):
    els = els or EL9
    tag = "%s|%s|%s" % (city, gname, var)
    pm, pmin, pmax, dif = [], [], [], []
    acc = {(lab, st, s): [] for _, lab, _, _ in LSP for st in ("LOS", "NLOS") for s in ("mu", "sd", "n")}
    for el in els:
        fs = files_at(var, el)
        sel = np.isin(fs[0]["region"], regs)
        per = [100 * A.los_of(f)[sel].mean() for f in fs]
        pm.append(np.mean(per)); pmin.append(np.min(per)); pmax.append(np.max(per))
        dd = np.concatenate([f["mech_diffuse"][sel & ~A.los_of(f)] for f in fs])
        dif.append(np.nanmean(dd) if len(dd) >= 30 else np.nan)
        for key, lab, lg, off in LSP:
            for st in ("LOS", "NLOS"):
                xs = []
                for f in fs:
                    x = A.val(f, key, lg, off)
                    s = sel & (A.los_of(f) if st == "LOS" else ~A.los_of(f)) & np.isfinite(x)
                    xs.append(x[s])
                xa = np.concatenate(xs)
                ok = len(xa) >= 30
                acc[(lab, st, "mu")].append(xa.mean() if ok else np.nan)
                acc[(lab, st, "sd")].append(xa.std(ddof=1) if ok else np.nan)
                acc[(lab, st, "n")].append(len(xa))
    out["plos|" + tag] = pm
    out["plos_min|" + tag] = pmin
    out["plos_max|" + tag] = pmax
    out["diffuse_nlos|" + tag] = dif
    for (lab, st, s), v in acc.items():
        out["%s_%s|%s|%s" % (s, lab, st, tag)] = v
    if city == "manhattan":                                  # K:n_los == 1 的 LOS 点
        for k in ("k_dual", "k_rr"):
            med, mean = [], []
            for el in els:
                fs = files_at(var, el)
                sel = np.isin(fs[0]["region"], regs)
                xa = np.concatenate([f[k][sel & A.los_of(f) & (f["n_los"] == 1) & np.isfinite(f[k])] for f in fs])
                med.append(np.median(xa) if len(xa) >= 30 else np.nan)
                mean.append(xa.mean() if len(xa) >= 30 else np.nan)
            out["kmed_%s|%s" % (k, tag)] = med
            out["kmean_%s|%s" % (k, tag)] = mean


def dcorr(city, gname, var, out):
    d = np.load(os.path.join(A.OUT, "dcorr_pooled.npz"))
    keys = [str(k) for k in d["keys"]]
    for st in ("LOS", "NLOS"):
        for lab in ("CL", "lgDS", "lgASA", "lgZSA"):
            v = np.full((len(EL9), 3), np.nan)
            for j, el in enumerate(EL9):
                k = "%s|%d|%s|%s|%s" % (gname, el, st, var, lab)
                if k in keys:
                    v[j] = d["dc"][keys.index(k)]
            out["dc_%s|%s|%s|%s|%s" % (lab, st, city, gname, var)] = v


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {"el9": np.array(EL9, float)}
    for city in ("paris", "manhattan"):
        A.configure(city)
        A._cache.clear()
        for c, g, regs, lcz, var in GROUPS:
            if c != city:
                continue
            group_stats(city, g, regs, var, out)
            dcorr(city, g, var, out)
            if city == "paris":                             # 树冠对照(只 CL / P_LOS 不变)
                group_stats(city, g, regs, "S3M2", out)
                dcorr(city, g, "S3M2", out)
    # 巴黎 K(R1+R2):路径级双极化 K 均值(k_factor.npz)与 RHCP(rr_az)
    kd = np.load(os.path.join(ROOT, "results", "formal", "k_factor.npz"))
    kv = {str(k): v for k, v in zip(kd["keys"], kd["val"])}
    out["kmean_k_dual|paris|R1+R2|S2"] = [kv["R1+R2|S2|path|%d" % el][0] for el in EL9]
    kr = np.load(os.path.join(ROOT, "results", "rr_az", "k_rr_az.npz"))
    kv = {str(k): v for k, v in zip(kr["keys"], kr["val"])}
    out["kmean_k_rr|paris|R1+R2|S2"] = [kv["kpath_RR|%d" % el][0] for el in EL9]
    # 38.811 稠密城区
    out["ref_plos_dense"] = R.LOS_PROB["dense_urban"]
    out["ref_plos_urban"] = R.LOS_PROB["urban"]
    out["ref_plos_suburban"] = R.LOS_PROB["suburban_rural"]
    out["ref_cl_nlos"] = R.CL_DB["NLOS"]
    out["ref_sf_nlos"] = R.SF_SD["NLOS"]
    out["ref_sf_los"] = R.SF_SD["LOS"]
    for st, D in (("LOS", R.LOS), ("NLOS", R.NLOS)):
        for k in ("lgDS_mu", "lgASA_mu", "lgZSA_mu"):
            out["ref_%s_%s" % (k, st)] = D[k]
    out["ref_K"] = R.LOS["K_mu"]
    out["ref_dc_sf"] = np.array([R.DCORR["LOS"]["SF"], R.DCORR["NLOS"]["SF"]], float)
    out["ref_dc_ds"] = np.array([R.DCORR["LOS"]["DS"], R.DCORR["NLOS"]["DS"]], float)
    out["ref_dc_asa"] = np.array([R.DCORR["LOS"]["ASA"], R.DCORR["NLOS"]["ASA"]], float)
    out["ref_dc_zsa"] = np.array([R.DCORR["LOS"]["ZSA"], R.DCORR["NLOS"]["ZSA"]], float)
    np.savez(os.path.join(OUT, "figdata.npz"), **{k: np.asarray(v, float) for k, v in out.items()})
    summary(out)


def summary(o):
    L = []

    def pr(s=""):
        print(s); L.append(s)

    cols = [("paris", "R1+R2", "巴黎 R1+R2 (LCZ2)"), ("paris", "R3", "巴黎 R3 (~LCZ5)"),
            ("manhattan", "LCZ1", "曼哈顿 LCZ1"), ("manhattan", "LCZ2a", "曼哈顿 LCZ2a"),
            ("manhattan", "LCZ2b", "曼哈顿 LCZ2b")]
    var = {"paris": "S2", "manhattan": "MH"}

    def table(title, key, ref=None, fmt="%7.1f"):
        pr("\n" + title)
        pr("  仰角 " + "".join("%-18s" % c[2] for c in cols) + ("  38.811" if ref is not None else ""))
        for j, el in enumerate(EL9):
            row = "  %3d° " % el
            for c, g, _ in cols:
                v = o.get(key % ("%s|%s|%s" % (c, g, var[c])))
                row += "%-18s" % ((fmt % v[j]) if v is not None and np.isfinite(v[j]) else "     —")
            if ref is not None:
                row += fmt % ref[j]
            pr(row)

    pr("两城合成(巴黎 S2 无树,曼哈顿 MH 无树、关透射;8 方位合并,90° 只有 206°)")
    table("P_LOS [%](方位平均;38.811 稠密城区)", "plos|%s", o["ref_plos_dense"])
    table("NLOS CL 均值 [dB](单极化等效)", "mu_CL|NLOS|%s", o["ref_cl_nlos"])
    table("NLOS CL σ [dB](38.811 为 SF σ)", "sd_CL|NLOS|%s", o["ref_sf_nlos"])
    table("NLOS lgDS 均值 [log10 s]", "mu_lgDS|NLOS|%s", o["ref_lgDS_mu_NLOS"], "%7.2f")
    table("LOS lgDS 均值 [log10 s]", "mu_lgDS|LOS|%s", o["ref_lgDS_mu_LOS"], "%7.2f")
    table("NLOS lgASA 均值 [log10 deg]", "mu_lgASA|NLOS|%s", o["ref_lgASA_mu_NLOS"], "%7.2f")
    table("NLOS 漫散射功率占比", "diffuse_nlos|%s", None, "%7.2f")
    pr("\nNLOS CL d_corr [m](有效 1/e;括号 95% CI;38.811 为 50 m)")
    for j, el in enumerate(EL9[:-1]):
        row = "  %3d° " % el
        for c, g, _ in cols:
            v = o["dc_CL|NLOS|%s|%s|%s" % (c, g, var[c])][j]
            row += "%-18s" % ("%5.1f (%4.1f–%4.1f)" % tuple(v) if np.isfinite(v[0]) else "     —")
        pr(row)
    pr("\nK [dB]:曼哈顿 n_los = 1 点的中位 / 均值;巴黎 R1+R2 路径级均值;38.811 K μ")
    for j, el in enumerate(EL9[:-1]):
        row = "  %3d°  巴黎 dual %5.1f RR %5.1f | " % (el, o["kmean_k_dual|paris|R1+R2|S2"][j],
                                                     o["kmean_k_rr|paris|R1+R2|S2"][j])
        for g in ("LCZ1", "LCZ2a", "LCZ2b"):
            t = "manhattan|%s|MH" % g
            row += "%s dual %4.1f/%4.1f RR %4.1f/%4.1f  " % (g, o["kmed_k_dual|" + t][j], o["kmean_k_dual|" + t][j],
                                                            o["kmed_k_rr|" + t][j], o["kmean_k_rr|" + t][j])
        pr(row + "| %4.1f" % o["ref_K"][j])
    pr("\n巴黎树冠对照(S3M2 − S2):NLOS CL 均值差 [dB]")
    for g in ("R1+R2", "R3"):
        a, b = o["mu_CL|NLOS|paris|%s|S2" % g], o["mu_CL|NLOS|paris|%s|S3M2" % g]
        c_, d_ = o["mu_CL|LOS|paris|%s|S2" % g], o["mu_CL|LOS|paris|%s|S3M2" % g]
        pr("  %-6s NLOS " % g + " ".join("%+5.2f" % x for x in np.asarray(b) - np.asarray(a))
           + "   LOS " + " ".join("%+5.2f" % x for x in np.asarray(d_) - np.asarray(c_)))
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

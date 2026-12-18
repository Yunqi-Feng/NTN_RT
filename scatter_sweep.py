# -*- coding: utf-8 -*-
"""漫散射参数敏感性扫描(S 与方向图),在 S2 场景、validation 固定点集上

背景(2026-11-26):全项目统一 S = 0.3、Lambertian、Kx = 0.1,没有实测依据。
Degli-Esposti et al. 2007(IEEE TAP 55(1))实测三面墙(1296 MHz)给出:单瓣方向图
(瓣指向镜面方向)在三种墙上都最好,Lambertian 在法向附近高估散射功率;最佳
  金属机库 S 0.05 α_R 4;均匀砖墙 S 0.2 α_R 4;带门窗的乡村砖楼 S 0.4 α_R 3。
其 S 定义("从反射功率里分出的比例")与 Sionna 一致(漫散射幅度 S·|Γ|)。
Sionna 2.1 的单瓣方向图 = BackscatteringPattern(alpha_r, alpha_i, lambda_=1.0),
f ∝ ((1 + cos ψ_R)/2)^α_R,与论文 (11) 式同形。

只改建筑材质(facade、roof;S2 的 LiDAR 屋顶网格也是 roof),地面、沥青、水面保持
S = 0.3 Lambertian —— 论文只测了墙。Kx 不动(只影响 XPR,已另扫过)。

配置(标签 -> 建筑材质的 S、方向图):
  L02    S 0.2  Lambertian
  L04    S 0.4  Lambertian
  D4S03  S 0.3  单瓣 α_R 4        只换方向图,与基线比得到"方向图本身"的效应
  D4S02  S 0.2  单瓣 α_R 4        论文砖墙拟合
  D3S04  S 0.4  单瓣 α_R 3        论文乡村楼拟合
  B4S04  S 0.4  双瓣 α_R 4 α_I 4 Λ 0.75   探索性:论文认为突出构件(阳台、檐口)会有背向瓣,未拟合
基线 = 已存的 S2_s42(S 0.3 Lambertian,同种子;test 子命令核对本脚本能逐点复现它)。

两层:
  screen  每区 500 点(固定子集,种子 11)x 4 仰角 x 6 配置:均值、机制占比、逐点差
  full    选定配置跑全部 4500 点:相关距离(validation.compare 需要全点集)

【项目索引】
  所属    2. 求解器与参数标定(散射系数 S 与方向图)
  论文    暂未用;关系到 CL 与 38.811 差距的归因、d_corr 对散射模型的稳健性
  输入    xml/Paris1_bdtopo_s2/;results/validation/points.npz、S2_s42_el*.npz
  输出    results/validation/S2sc{标签}_s42_el*.npz(screen 只含子集点,文件名带 _sub)
          results/validation/scatter_sweep_summary.txt
  依赖    fast_solver.FastSolver;validation(SCENES、点集、设置常量)
  运行    python scatter_sweep.py test
          python scatter_sweep.py screen [标签 ...] [--seed 43]
          python scatter_sweep.py full 标签 [标签 ...]
          python scatter_sweep.py summary
  状态    2026-11-26 新建
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import sys, io, time, argparse
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8")
import validation as V                     # noqa: E402

VAL = V.OUT
BUILDING = ("facade", "roof")
CONFIGS = {
    "L02": (0.2, None), "L04": (0.4, None),
    "D4S03": (0.3, (4, 1, 1.0)), "D4S02": (0.2, (4, 1, 1.0)), "D3S04": (0.4, (3, 1, 1.0)),
    "B4S04": (0.4, (4, 4, 0.75)),
}
N_SUB, SEED_SUB = 500, 11


def subset():
    P, reg = V.load_points()
    rng = np.random.default_rng(SEED_SUB)
    idx = np.sort(np.concatenate([rng.choice(np.where(reg == g)[0], N_SUB, replace=False)
                                  for g in range(3)]))
    return idx


def make_solver(tag, seed=42):
    from fast_solver import FastSolver
    from sionna.rt import LambertianPattern, BackscatteringPattern
    S = FastSolver(V.SCENES["S2"], freq_hz=V.FREQ, proxy_km=V.PROXY, samples=V.SAMPLES,
                   edge_diffraction=True, seed=seed)
    if tag is None:
        return S
    s, pat = CONFIGS[tag]
    seen = {}
    for m in S.scene.radio_materials.values():
        if m.name in BUILDING:
            m.scattering_coefficient = s
            m.scattering_pattern = (LambertianPattern() if pat is None else
                                    BackscatteringPattern(alpha_r=pat[0], alpha_i=pat[1], lambda_=pat[2]))
        sp = m.scattering_pattern
        seen[m.name] = "S %.2f %s" % (float(np.array(m.scattering_coefficient).ravel()[0]),
                                     type(sp).__name__ + ("(%d,%d,%.2f)" % (sp.alpha_r, sp.alpha_i, float(np.array(sp.lambda_).ravel()[0]))
                                                          if hasattr(sp, "alpha_r") else ""))
    print("  %s 材质:%s" % (tag, "; ".join("%s %s" % kv for kv in sorted(seen.items()))), flush=True)
    return S


def run(tag, idx, suffix, elevs=V.ELEVS, seed=42):
    S = make_solver(tag, seed)
    P, reg = V.load_points()
    for el in elevs:
        fn = os.path.join(VAL, "S2sc%s%s_s%d_el%02.0f.npz" % (tag, suffix, seed, el))
        if os.path.exists(fn):
            print("  %s 已存在,跳过" % os.path.basename(fn), flush=True)
            continue
        rows, pdps, apss = [], [], []
        t0 = time.perf_counter()
        for i, k in enumerate(idx):
            g, pd, ap = S.lsp(S.solve([P[k, 0], P[k, 1], 1.5], el, V.AZ))
            rows.append(g); pdps.append(pd); apss.append(ap)
            if (i + 1) % 500 == 0:
                e = time.perf_counter() - t0
                print("    %s el %.0f %5d/%d  %.1f min(剩约 %.1f min)"
                      % (tag, el, i + 1, len(idx), e / 60, e / (i + 1) * (len(idx) - i - 1) / 60), flush=True)
        ks = sorted({k for r in rows for k in r})
        out = {k: np.array([float(r.get(k, np.nan)) for r in rows]) for k in ks}
        np.savez_compressed(fn, px=P[idx, 0], py=P[idx, 1], region=reg[idx], idx=idx, elev=el, azim=V.AZ,
                            samples=V.SAMPLES, seed=seed, scene="S2sc" + tag,
                            pdp=np.stack(pdps), aps=np.stack(apss), **out)
        print("  已保存 %s(%.1f min)" % (os.path.basename(fn), (time.perf_counter() - t0) / 60), flush=True)
    del S


def test():
    """1) 本脚本的基线(不改材质)逐点复现 S2_s42;2) 每个配置的单次求解耗时(10° 与 70°)"""
    P, reg = V.load_points()
    ids = subset()[::150]
    S = make_solver(None)
    for el in (10, 70):
        st = np.load(os.path.join(VAL, "S2_s42_el%02d.npz" % el))
        d = [S.lsp(S.solve([P[k, 0], P[k, 1], 1.5], el, V.AZ))[0]["cl_db"] - st["cl_db"][k] for k in ids]
        print("基线复现 %d°:%d 点 CL |差| 最大 %.4f dB" % (el, len(ids), np.nanmax(np.abs(d))), flush=True)
    del S
    for tag in CONFIGS:
        S = make_solver(tag)
        for el in (10, 70):
            st = np.load(os.path.join(VAL, "S2_s42_el%02d.npz" % el))
            t0 = time.perf_counter(); dcl = []
            for k in ids:
                dcl.append(S.lsp(S.solve([P[k, 0], P[k, 1], 1.5], el, V.AZ))[0]["cl_db"] - st["cl_db"][k])
            dt = (time.perf_counter() - t0) / len(ids)
            print("  %-6s %2d°  每次求解 %.2f s   ΔCL(相对 S2_s42)中位 %+.2f dB  范围 %+.1f..%+.1f"
                  % (tag, el, dt, np.nanmedian(dcl), np.nanmin(dcl), np.nanmax(dcl)), flush=True)
        del S


def summary(seed=42):
    """screen 结果:相对 S2_s42 同一批子集点的均值变化(LOS/NLOS 按 S2 划分),每格 R1 / R2 / R3"""
    buf = io.StringIO()

    def say(s=""):
        print(s, flush=True); buf.write(s + "\n")

    keys = [("cl_db", "CL", False), ("ds_ns", "lgDS", True), ("asa_deg", "lgASA", True),
            ("zsa_deg", "lgZSA", True), ("xpr_db", "XPR", False)]
    mech = ["mech_los", "mech_specular", "mech_diffuse", "mech_diffraction"]
    say("漫散射敏感性(建筑材质 facade + roof);基线 S2_s%d = S 0.3 Lambertian;每格 R1 / R2 / R3" % seed)
    for el in V.ELEVS:
        fa = V._load("S2_s%d" % seed, el)
        say("\n" + "=" * 100 + "\n仰角 %.0f°" % el)
        for tag in CONFIGS:
            fb = V._load("S2sc%s_sub_s%d" % (tag, seed), el)
            if fb is None:
                continue
            idx = np.asarray(fb["idx"]); reg = np.asarray(fb["region"], int)
            los = np.asarray(fa["mech_los"])[idx] > 1e-9
            say("  %-6s (S %.1f, %s)" % (tag, CONFIGS[tag][0],
                "Lambertian" if CONFIGS[tag][1] is None else "α_R %d α_I %d Λ %.2f" % CONFIGS[tag][1]))
            for st, sm in (("NLOS", ~los), ("LOS", los)):
                cells = []
                for key, lab, lg in keys:
                    a = np.asarray(fa[key], float)[idx]; b = np.asarray(fb[key], float)
                    if lg:
                        a, b = np.log10(np.maximum(a, 1e-3)), np.log10(np.maximum(b, 1e-3))
                    cells.append("Δ%s %s" % (lab, "/".join("%+.2f" % np.nanmean((b - a)[sm & (reg == g)])
                                                        if (sm & (reg == g)).any() else "—" for g in range(3))))
                say("    %-4s " % st + "  ".join(cells))
            say("    机制占比 " + "  ".join("%s %.3f->%.3f" % (k[5:], np.nanmean(np.asarray(fa[k])[idx]), np.nanmean(fb[k]))
                                         for k in mech))
            # 逐点 |Δ| 中位数(全部子集点),与噪声对照放在一起看
            say("    逐点|Δ|中位 " + "  ".join(
                "%s %.3f" % (lab, np.nanmedian(np.abs(
                    (np.log10(np.maximum(np.asarray(fb[key], float), 1e-3)) - np.log10(np.maximum(np.asarray(fa[key], float)[idx], 1e-3)))
                    if lg else (np.asarray(fb[key], float) - np.asarray(fa[key], float)[idx]))))
                for key, lab, lg in keys))
        # 蒙特卡洛噪声:D4S02 换种子(43 vs 42);Lambertian 的参照:S0 种子 43 vs 42(同一子集)
        f42, f43 = V._load("S2scD4S02_sub_s%d" % seed, el), V._load("S2scD4S02_sub_s43", el)
        n0a, n0b = V._load("S0_s42", el), V._load("S0_s43", el)
        if f42 is not None and f43 is not None:
            idx = np.asarray(f42["idx"])

            def md(x, y, lg):
                x, y = np.asarray(x, float), np.asarray(y, float)
                if lg:
                    x, y = np.log10(np.maximum(x, 1e-3)), np.log10(np.maximum(y, 1e-3))
                return np.nanmedian(np.abs(x - y))
            say("  噪声对照 逐点|Δ|中位:D4S02 s43 vs s42  " + "  ".join(
                "%s %.3f" % (lab, md(f43[key], f42[key], lg)) for key, lab, lg in keys)
                + ((";Lambertian S0 s43 vs s42  " + "  ".join(
                    "%s %.3f" % (lab, md(np.asarray(n0b[key])[idx], np.asarray(n0a[key])[idx], lg)) for key, lab, lg in keys))
                   if n0a is not None and n0b is not None else ""))
    fn = os.path.join(VAL, "scatter_sweep_summary.txt")
    open(fn, "w", encoding="utf-8").write(buf.getvalue())
    say("\n已写入 " + fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test"); sub.add_parser("summary")
    a1 = sub.add_parser("screen"); a1.add_argument("tags", nargs="*", default=list(CONFIGS))
    a1.add_argument("--seed", type=int, default=42, help="换种子 = 蒙特卡洛噪声对照(方向图非 Lambertian 时采样方差可能变大)")
    a2 = sub.add_parser("full"); a2.add_argument("tags", nargs="+")
    a2.add_argument("--seed", type=int, default=42, help="换种子 = 全点集噪声对照")
    a = ap.parse_args()
    if a.cmd == "test":
        test()
    elif a.cmd == "screen":
        for t in a.tags:
            run(t, subset(), "_sub", seed=a.seed)
    elif a.cmd == "full":
        for t in a.tags:
            run(t, np.arange(len(V.load_points()[0])), "", seed=a.seed)
    else:
        summary()

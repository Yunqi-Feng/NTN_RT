# -*- coding: utf-8 -*-
"""
相关距离改进第 3 步(2026-12-11):小间距十字网格,直接测 0.25–4 m 内的相关性(块金)。

为什么:正式扫描的点在 2 m 网格上,ACF 第一个可用箱是 2–4 m(中心 3 m),0–2 m 之间看不到,
块金 f 和衰减长度 d 只能靠拟合分(第 1 步:LOS 有 29/128 格对块金敏感)。

设计
  锚点    每区从正式扫描点集(每区前 1000 点)随机取 40 个(种子 7)。
  十字    锚点 + 沿 x、y 各偏移 ±0.25、±0.5、±1、±2 m,共 17 点;同一十字内两两成对,
          滞后 0.25–4 m(含斜向组合)。偏移点按正式点集同样的规则筛(巴黎:S0、S1 都在室外,
          离两套墙脚 ≥ 2 m,不在机动车道,离树干 ≥ 2 m;曼哈顿:向上射线不碰楼,8 个水平方向
          2 m 内不碰墙,不在机动车道),不合格的点去掉。
  求解    与正式扫描完全相同(巴黎:run_formal_sweep.Runner,S2 + 树冠模型 A 同次求解;
          曼哈顿:manhattan_formal_sweep,关透射);方位 206°,仰角 10/30/50/70°,种子 42。
          锚点本身也重算,用来核对和正式扫描一致。
  噪声    每区前 10 个锚点的十字用种子 43 再算一遍:同一点两种子的差给出射线采样造成的"块金"。
输出    results/dcorr_micro/{city}_pts.npz;{city}_{版本}_s{种子}_el{仰角}.npz(字段同正式扫描)
分析    每组、仰角、状态、LSP:γ(h)/σ²(半方差,σ² = 正式扫描 206° 该格去趋势后的方差,与正式 ACF 同一归一化),
        ρ_micro(h) = 1 − γ/σ²,锚点 bootstrap 给 CI;对照正式扫描 206° 单方位 ACF 的 3 m 箱;
        射线采样块金 f_MC = ½E[(x42 − x43)²]/σ²;再把块金固定为实测值,对 8 方位合并 ACF 重拟合有效距离。
用法    python dcorr_micro.py points {paris|manhattan}
        python dcorr_micro.py run {paris|manhattan} [--n-anchor 2 --els 30](冒烟写 _smoke 文件)
        python dcorr_micro.py analyze {paris|manhattan}
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import sys
import json
import time
import argparse

import numpy as np

ROOT = r"E:\SionnaProjects"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "vegetation"))
sys.stdout.reconfigure(encoding="utf-8")

OUT = os.path.join(ROOT, "results", "dcorr_micro")
N_ANCHOR, N_NOISE_ANCHOR, SEED_ANCHOR = 40, 10, 7
OFF = np.array([-2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0])
ELS = [10.0, 30.0, 50.0, 70.0]
AZ = 206.0
LAG_EDGES = np.arange(0.125, 4.2, 0.25)                    # 箱中心 0.25, 0.5, …, 4.0 m
LAG_CTR = 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:])


def cross(P):
    """锚点 → 十字点;返回点、锚点编号、偏移"""
    dxy = np.r_[[[0.0, 0.0]], np.c_[OFF, np.zeros_like(OFF)], np.c_[np.zeros_like(OFF), OFF]]
    Q = (P[:, None, :] + dxy[None]).reshape(-1, 2)
    a = np.repeat(np.arange(len(P)), len(dxy))
    return Q, a, np.tile(dxy, (len(P), 1))


# ================================================================ 点集
def paris_valid(Q):
    import validation as V
    from scipy.spatial import cKDTree
    M0 = os.path.join(ROOT, "xml", "Paris1", "meshes")
    M1 = os.path.join(ROOT, "xml", "Paris1_bdtopo", "meshes")
    roof0 = np.vstack([V._tris(os.path.join(M0, f)) for f in os.listdir(M0) if "buildings" in f])
    n = np.cross(roof0[:, 1] - roof0[:, 0], roof0[:, 2] - roof0[:, 0])
    roof0 = roof0[np.abs(n[:, 2]) > 0.95 * np.maximum(np.linalg.norm(n, axis=1), 1e-12)]
    wall0 = V._tris(os.path.join(M0, "map_10_osm_buildings-wall.ply"))
    roof1 = V._tris(os.path.join(M1, "bdtopo_roofs.ply"))
    wall1 = V._tris(os.path.join(M1, "bdtopo_walls.ply"))
    road = np.vstack([V._tris(os.path.join(M0, "map_10_osm_roads_%s.ply" % r)) for r in V.MOTOR])
    F0, F1 = V._foot_tree(wall0), V._foot_tree(wall1)
    trees = json.load(open(os.path.join(ROOT, "trees", "les_arbres_paris1.json"), encoding="utf-8"))
    TT = cKDTree(V.proj([r["geo_point_2d"]["lon"] for r in trees], [r["geo_point_2d"]["lat"] for r in trees]))
    ok = (F0.query(Q)[0] >= V.MIN_WALL) & (F1.query(Q)[0] >= V.MIN_WALL) & (TT.query(Q)[0] >= V.MIN_TREE)
    for T in (roof0, roof1, road):
        ok &= ~inside_tris(Q, T[:, :, :2])
    return ok


def inside_tris(Q, T2):
    """点是否落在任一三角形(水平投影)内;按包围盒预筛"""
    lo, hi = T2.min(1), T2.max(1)
    out = np.zeros(len(Q), bool)
    for i, q in enumerate(Q):
        c = np.flatnonzero((lo[:, 0] <= q[0]) & (hi[:, 0] >= q[0]) & (lo[:, 1] <= q[1]) & (hi[:, 1] >= q[1]))
        if not len(c):
            continue
        a, b, d = T2[c, 0], T2[c, 1], T2[c, 2]
        w1 = (b[:, 0] - a[:, 0]) * (q[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[0] - a[:, 0])
        w2 = (d[:, 0] - b[:, 0]) * (q[1] - b[:, 1]) - (d[:, 1] - b[:, 1]) * (q[0] - b[:, 0])
        w3 = (a[:, 0] - d[:, 0]) * (q[1] - d[:, 1]) - (a[:, 1] - d[:, 1]) * (q[0] - d[:, 0])
        out[i] = np.any(((w1 >= 0) & (w2 >= 0) & (w3 >= 0)) | ((w1 <= 0) & (w2 <= 0) & (w3 <= 0)))
    return out


def manhattan_valid(Q):
    import manhattan_points as MP
    import manhattan_cenni as MC
    ms, _ = MP.scene()
    hit = MP.caster(ms)
    O = np.c_[Q, np.full(len(Q), 1.5)]
    ok = ~hit(O, np.tile([0, 0, 1.0], (len(Q), 1)), 2000.0)[0]
    for a in np.arange(8) * np.pi / 4:
        idx = np.flatnonzero(ok)
        ok[idx] &= ~hit(O[idx], np.tile([np.cos(a), np.sin(a), 0.0], (len(idx), 1)), MP.MIN_WALL)[0]
    T, hw = MC.carriageway_tree()
    for i in np.flatnonzero(ok):
        q = T.query_ball_point(Q[i], 7.0)
        if q and np.any(np.linalg.norm(T.data[q] - Q[i], axis=1) <= hw[q] + 1.0):
            ok[i] = False
    return ok


def formal_points(city):
    if city == "paris":
        import run_formal_sweep as RF
        P, reg, _ = RF.points()
    else:
        import manhattan_formal_sweep as MF
        P, reg = MF.points()
    return P, reg


def cmd_points(city):
    fn = os.path.join(OUT, "%s_pts.npz" % city)
    if os.path.exists(fn):
        print("%s 已存在,不重新生成" % fn); return
    os.makedirs(OUT, exist_ok=True)
    P, reg = formal_points(city)
    rng = np.random.default_rng(SEED_ANCHOR)
    ai = np.concatenate([rng.choice(np.flatnonzero(reg == r), N_ANCHOR, replace=False) for r in np.unique(reg)])
    Q, a, dxy = cross(P[ai])
    ok = paris_valid(Q) if city == "paris" else manhattan_valid(Q)
    anchor_ok = ok[np.all(dxy == 0, axis=1)]
    print("锚点 %d 个,其中按规则复核合格 %d 个(应全部合格)" % (len(ai), anchor_ok.sum()))
    ok[np.isin(a, np.flatnonzero(~anchor_ok))] = False
    for r in np.unique(reg):
        m = reg[ai][a] == r
        print("  区 %d:十字点 %d,合格 %d(%.0f%%)" % (r, m.sum(), (ok & m).sum(), 100 * (ok & m).mean() / m.mean()))
    noise = np.isin(a, np.concatenate([np.flatnonzero(reg[ai] == r)[:N_NOISE_ANCHOR] for r in np.unique(reg)]))
    np.savez(fn, px=Q[ok, 0], py=Q[ok, 1], region=reg[ai][a][ok], anchor=a[ok], dx=dxy[ok, 0], dy=dxy[ok, 1],
             formal_idx=ai[a][ok], noise=noise[ok])
    print("已保存 %s:%d 点,其中种子 43 噪声子集 %d 点" % (fn, ok.sum(), (ok & noise).sum()))


# ================================================================ 求解
def fname(city, var, seed, el, smoke=False):
    return os.path.join(OUT, "%s_%s_s%d_el%02.0f%s.npz" % (city, var, seed, el, "_smoke" if smoke else ""))


def save_rows(fn, rows, base, dt):
    ks = sorted({k for r in rows for k in r})
    out = {k: np.array([float(r.get(k, np.nan)) for r in rows]) for k in ks}
    np.savez_compressed(fn, t_solve=dt, **base, **out)


def cmd_run(city, n_anchor=None, els=None):
    f = np.load(os.path.join(OUT, "%s_pts.npz" % city))
    pts = {k: f[k] for k in f.files}
    smoke = n_anchor is not None
    els = els or ELS
    for seed in (42, 43):
        sel = np.ones(len(pts["px"]), bool) if seed == 42 else pts["noise"].astype(bool)
        if smoke:
            first = np.concatenate([np.unique(pts["anchor"][pts["region"] == r])[:n_anchor] for r in np.unique(pts["region"])])
            sel &= np.isin(pts["anchor"], first)
        base = {k: v[sel] for k, v in pts.items()}
        P = np.c_[base["px"], base["py"]]
        if city == "paris":
            import run_formal_sweep as RF
            R = RF.Runner(seed)
        else:
            import manhattan_formal_sweep as MF
            S = MF.solver(seed)
        for el in els:
            vars_ = list(("S2", "S3M1", "S3M2")) if city == "paris" else ["MH"]
            if all(os.path.exists(fname(city, v, seed, el, smoke)) for v in vars_):
                continue
            t0 = time.time()
            if city == "paris":
                res, _, dt = R.cell(P, AZ, el, log_every=500, tag="s%d" % seed)
                for v, (rows, _, _) in res.items():
                    save_rows(fname(city, v, seed, el, smoke), rows, dict(base, elev=el, azim=AZ, seed=seed), dt)
            else:
                rows, _, _, dt = MF.cell(S, P, AZ, el, log_every=500, tag="s%d" % seed)
                save_rows(fname(city, "MH", seed, el, smoke), rows, dict(base, elev=el, azim=AZ, seed=seed), dt)
            print("%s 种子 %d 仰角 %.0f:%d 点,%.1f min,每点 %.2f s" % (city, seed, el, len(P), (time.time() - t0) / 60,
                                                                 np.median(dt)), flush=True)
    print("DONE", flush=True)


# ================================================================ 分析
def cmd_analyze(city, smoke=False):
    import analyze_elev_sweep as E
    import analyze_formal_sweep as A
    import dcorr_model as DM
    import dcorr_improve as DI
    A.configure(city)
    groups, combos = DI.city_cells(city)
    f0 = A.load(combos[0][0], 42, A.AZ_REF, 10)
    PF, REGF = np.c_[f0["px"], f0["py"]], f0["region"]
    A.REG_ALL = REGF
    IMP = {}
    for g, _ in groups:
        p = os.path.join(ROOT, "results", "dcorr_improve", "%s_%s.npy" % (city, g))
        if os.path.exists(p):
            for r in np.load(p, allow_pickle=True):
                r = dict(r); IMP[(r["g"], int(r["el"]), r["st"], r["v"], r["lab"])] = r
    rng = np.random.default_rng(3)
    L = []

    def pr(s):
        L.append(s); print(s, flush=True)
    pr("%s 微网格:方位 %.0f°,箱中心 %s m" % (city, AZ, " ".join("%.2g" % c for c in LAG_CTR)))
    recs = []
    for el in ELS:
        for v, lab in combos:
            fm = fname(city, v, 42, el, smoke)
            if not os.path.exists(fm):
                continue
            m42 = dict(np.load(fm)); m43 = dict(np.load(fname(city, v, 43, el, smoke))) if os.path.exists(fname(city, v, 43, el, smoke)) else None
            key, _, lg, off = DI.LSP[lab]
            xm = A.val(m42, key, lg, off)
            losm = m42["mech_los"] > 1e-9
            # 锚点与正式扫描一致性
            ff = A.load(v, 42, A.AZ_REF, el)
            xf = A.val(ff, key, lg, off)
            an = (m42["dx"] == 0) & (m42["dy"] == 0)
            dev = np.nanmax(np.abs(xm[an] - xf[m42["formal_idx"][an].astype(int)]))
            for g, regs in groups:
                sel = np.isin(REGF, regs)
                for st in ("LOS", "NLOS"):
                    s = A.smask(ff, sel, st, xf)
                    if s.sum() < 100:
                        continue
                    vv = np.empty(s.sum())
                    for r in np.unique(REGF[s]):
                        q = REGF[s] == r
                        vv[q] = E.detrend(PF[s][q], xf[s][q])
                    s2 = vv.var()
                    # 正式扫描 206° 单方位 ACF 的 3 m 箱(2–4 m)
                    num, cnt = A.iso_sums(PF[s], REGF[s], xf[s], np.zeros(s.sum(), int), 1)
                    acf3 = (num.sum(0) / np.maximum(cnt.sum(0), 1))[1]
                    # 微网格成对半方差
                    mm = np.isin(m42["region"], regs) & np.isfinite(xm) & (losm if st == "LOS" else ~losm)
                    I, J = [], []
                    for a in np.unique(m42["anchor"][mm]):
                        k = np.flatnonzero(mm & (m42["anchor"] == a))
                        ii, jj = np.triu_indices(len(k), 1)
                        I.append(k[ii]); J.append(k[jj])
                    if not I:
                        continue
                    I, J = np.concatenate(I), np.concatenate(J)
                    h = np.hypot(m42["px"][I] - m42["px"][J], m42["py"][I] - m42["py"][J])
                    sq = 0.5 * (xm[I] - xm[J]) ** 2 / s2
                    b = np.digitize(h, LAG_EDGES) - 1
                    anc = m42["anchor"][I]
                    ua = np.unique(anc)

                    def gam(w):
                        return np.array([np.sum(w[b == k] * sq[b == k]) / max(np.sum(w[b == k]), 1e-9) if np.any(b == k) else np.nan
                                         for k in range(len(LAG_CTR))])
                    g0 = gam(np.ones(len(sq)))
                    npair = np.bincount(b[(b >= 0) & (b < len(LAG_CTR))], minlength=len(LAG_CTR))
                    BS = []
                    for _ in range(200):
                        c = np.bincount(np.searchsorted(ua, rng.choice(ua, len(ua))), minlength=len(ua))
                        BS.append(gam(c[np.searchsorted(ua, anc)].astype(float)))
                    BS = np.array(BS)
                    lo, hi = np.nanpercentile(BS, 2.5, axis=0), np.nanpercentile(BS, 97.5, axis=0)
                    fmc = np.nan
                    if m43 is not None:
                        x43 = A.val(m43, key, lg, off)
                        k43 = {(round(a, 3), round(b_, 3)): i for i, (a, b_) in enumerate(zip(m43["px"], m43["py"]))}
                        pairs = [(i, k43[(round(px, 3), round(py, 3))]) for i, (px, py) in enumerate(zip(m42["px"], m42["py"]))
                                 if mm[i] and (round(px, 3), round(py, 3)) in k43]
                        if pairs:
                            p42, p43 = np.array(pairs).T
                            same = (m43["mech_los"][p43] > 1e-9) == losm[p42]
                            dd = (xm[p42] - x43[p43])[same & np.isfinite(x43[p43])]
                            fmc = 0.5 * np.mean(dd ** 2) / s2
                    rec = dict(g=g, el=el, st=st, v=v, lab=lab, rho=1 - g0, rho_lo=1 - hi, rho_hi=1 - lo, npair=npair,
                               nanch=len(ua), acf3=acf3, fmc=fmc, dev=dev, s2=s2)
                    imp = IMP.get((g, int(el), st, v, lab))
                    if imp is not None:
                        rec.update(f_fit=imp["f"], eff=imp["eff"], ci16=imp["ci16"], f_gp=imp.get("gp_f", np.nan))
                    recs.append(rec)
                    pr("%-6s %2.0f %-4s %-5s 锚点 %3d  ρ(0.25/0.5/1/2/3/4 m) %s | 正式 3 m 箱 %.2f | f_MC %.3f | 拟合 f %s | 锚点偏差 %.1e"
                       % (g, el, st, lab, len(ua), " ".join("%.2f" % x for x in (1 - g0)[[0, 1, 3, 7, 11, 15]]), acf3, fmc,
                          "%.2f" % rec.get("f_fit", np.nan), dev))
    np.save(os.path.join(OUT, "%s_analysis%s.npy" % (city, "_smoke" if smoke else "")), np.array(recs, dtype=object), allow_pickle=True)
    open(os.path.join(OUT, "%s_analysis%s.txt" % (city, "_smoke" if smoke else "")), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["points", "run", "analyze"])
    ap.add_argument("city", choices=["paris", "manhattan"])
    ap.add_argument("--n-anchor", type=int, default=None)
    ap.add_argument("--els", type=float, nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "points":
        cmd_points(a.city)
    elif a.cmd == "run":
        cmd_run(a.city, a.n_anchor, a.els)
    else:
        cmd_analyze(a.city, a.smoke)

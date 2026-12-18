# -*- coding: utf-8 -*-
"""快照流水线:求解 -> 剪枝 -> 微网格 -> 在线聚合

**为什么不能直接用 Sionna 的 rx_array 做微网格**:
那样微网格在求解内部就被展开,无法先剪枝。实测 65° + (6, 8e6) 下
829,140 路径 x 450 端口需要一次性分配 4 GB,直接 OOM;即使定稿配置
(4, 2e6) 在 65° 仍有 193,146 条路径 -> 1.4 GB,没有余量。

**为什么也不该按动态范围剪枝**:实测 65° 下 DR=40 dB 只保留 2/193147 条
路径(功率保住 96.96%),但 DS 从 11.6 ns 塌到 2.1 ns、ASA 从 15.21° 塌到 0°。
原因:DS 按 (τ-τ̄)^2 加权,远端弱径贡献极大;而 K 因子的 σ^2 本来就由那堆
弱径构成,剪掉后 K 趋于无穷。**剪枝会系统性破坏 LSP。**

**本流水线的做法 —— 分块累加,不剪枝**:
  1. 单接收点求解(0.19-0.23 s),拿到全部路径
  2. LSP 标量(CL / DS / ASA / ZSA / XPR)直接用**全部**路径算,
     单点的 [2, 2, N] 张量只有几 MB,无内存问题
  3. 微网格只需每点的**合成场**,不需要逐径逐点张量,所以对路径**分块求和**:
         F[n] = Σ_i a_i · exp(+j(2π/λ) k̂_i · l_n)
     每块 CHUNK 条路径,累加器只有 [225, 2, 2]。峰值内存与路径数无关。
     这正是 Sionna 的 synthetic_array 会 OOM 的原因 —— 它必须保留逐径
     系数 a[..., path],所以要物化 [450, 2, N_path]。
  4. 在线聚合成约 13 KB,落盘

**微网格必须挂在 tx_array 上。** 本项目 Tx = 地面 UE、Rx = 代理卫星,
挂在 rx_array 上就是给卫星装阵列,完全错位。

**相位符号必须对拍验证**:手写的 exp(+j...) 与 Sionna 内部约定若反号,
Σa_i e^{+jφ} 与 Σa_i e^{-jφ} 并不互为共轭(a_i 是复数),包络统计会错。
`validate_grid()` 用小网格与 Sionna 的 synthetic_array 结果逐点对比。

用法:
    python snapshot_pipeline.py            # 自检 + 对拍 + 剪枝扫描
    from snapshot_pipeline import Snapshotter

【项目索引】
  所属    2. 求解器(轴 A 二维版与轴 B 共用的单快照求解 + 聚合引擎)
  论文    Simulation setup 中的求解器设置(max_depth 4、2e6 采样、全部传播机制、
          代理卫星 20 km、互易:UE 作发射机)
  输入    场景 XML(调用方传入)
  输出    solve() 返回逐路径字典;aggregate() 返回约 15 KB 的快照摘要
  依赖    sionna.rt
  被调用  run_axis_a_2d.py、run_axis_b_v2.py、dump_paths_b.py
          (仰角扫描与轴 C 用的是更轻的 fast_solver.FastSolver)
  几何    UE = Transmitter,代理卫星 = Receiver,放在 UE 沿 (仰角, 方位) 方向
          proxy_km 处。所以 theta_t / phi_t 是 UE 端的角度,即下行的到达角。
          方位从 +x(东)起逆时针,与 leo_orbit.compass_to_scene 一致
  注意    构造函数默认 edge_diffraction 未开;轴 B v2 与 dump_paths_b 在外部
          设 S.cfg["edge_diffraction"] = True。默认微网格是 15 x 15 / 2 m,
          轴 B 用 9 x 9 / 1.143 m
  状态    在用
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import sys
import numpy as np
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

C0 = 299792458.0

# ---- 聚合输出的分辨率 ----
PDP_BINS = 128                      # 功率时延谱:128 格覆盖 0-1500 ns 超量时延
PDP_MAX_NS = 1500.0
APS_AZ_BINS, APS_EL_BINS = 36, 18   # 角功率谱:10° x 10° 格
DOP_BINS = 256                      # 逐径 Doppler 直方图(-250..250 Hz,场景内运动物体用)


class Snapshotter:
    """单个 (UE, 仰角, 方位) 快照的求解与在线聚合

    典型用法:
        S = Snapshotter(scene_xml)
        d = S.solve(ue_xyz, el_deg, az_deg)        # 逐路径
        g = S.aggregate(d, el_deg, az_deg, ue_xyz)  # LSP 标量 + 直方图 + 微网格场
    """

    def __init__(self, scene_path, freq_hz=2e9, proxy_km=20.0,
                 n_side=15, grid_a=2.0, dr_db=40.0,
                 max_depth=4, samples=2_000_000, seed=42):
        """
        scene_path  清理后的场景 XML
        freq_hz     载频
        proxy_km    代理卫星距离(远场近似,斜距修正见 slant_range.py)
        n_side      微网格每边点数;grid_a 微网格边长 [m]
        dr_db       动态范围(本类内未使用,保留给调用方)
        max_depth   最大交互次数;samples 每个源发射的射线数;seed 随机种子
        """
        self.freq = freq_hz
        self.lam = C0 / freq_hz
        self.proxy_m = proxy_km * 1e3
        self.n_side, self.grid_a, self.dr_db = n_side, grid_a, dr_db
        self.cfg = dict(max_depth=max_depth, samples_per_src=samples,
                        los=True, specular_reflection=True, diffraction=True,
                        refraction=True, diffuse_reflection=True,
                        synthetic_array=True, seed=seed)

        self.scene = load_scene(scene_path)
        self.scene.frequency = freq_hz
        self.scene.tx_array = PlanarArray(num_rows=1, num_cols=1,
                                          pattern="iso", polarization="VH")
        self.scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                                          pattern="iso", polarization="VH")
        self.solver = PathSolver()
        self.id2mat = {int(o.object_id): o.radio_material.name
                       for o in self.scene.objects.values()}
        # 微网格点偏移(水平面内,以 UE 为中心)
        g = np.linspace(-grid_a / 2, grid_a / 2, n_side)
        gx, gy = np.meshgrid(g, g)
        self.offsets = np.stack([gx.ravel(), gy.ravel(),
                                 np.zeros(gx.size)], axis=1)   # [225, 3]

    # ------------------------------------------------------------
    def _place(self, ue, el_deg, az_deg):
        """清掉旧的收发机,在 UE 放发射机,在 (仰角, 方位) 方向 proxy_m 处放接收机"""
        el, az = np.radians(el_deg), np.radians(az_deg)
        d = self.proxy_m
        for nm in list(self.scene.transmitters):
            self.scene.remove(nm)
        for nm in list(self.scene.receivers):
            self.scene.remove(nm)
        self.scene.add(Transmitter("tx", [float(x) for x in ue]))
        self.scene.add(Receiver("rx",
                                [float(ue[0] + d * np.cos(el) * np.cos(az)),
                                 float(ue[1] + d * np.cos(el) * np.sin(az)),
                                 float(ue[2] + d * np.sin(el))]))

    def solve(self, ue, el_deg, az_deg):
        """单接收点求解,返回剪枝后的路径字典"""
        self._place(ue, el_deg, az_deg)
        p = self.solver(self.scene, **self.cfg)
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        t = np.atleast_1d(np.squeeze(tau))
        v = t > 0                                # 无效路径的时延为 -1,去掉
        # a 的维度 [rx, rx_ant, tx, tx_ant, path, time];单收单发、单时刻,
        # 天线维就是 V/H 两个极化
        A = a[0, :, 0, :, :, 0][:, :, v]        # [rx_pol, tx_pol, path]
        P = np.sum(np.abs(A) ** 2, axis=(0, 1))  # 每径功率(对 2x2 极化矩阵求和)

        # interactions / objects:[深度, path],每次交互的类型码与命中物体 id
        inter = np.asarray(p.interactions)
        inter = inter.reshape(inter.shape[0], -1)[:, v]
        obj = np.asarray(p.objects)
        obj = obj.reshape(obj.shape[0], -1)[:, v]
        dop = np.asarray(p.doppler).reshape(-1)[v]

        d = dict(A=A, P=P, tau=t[v],
                 theta_t=np.degrees(np.atleast_1d(np.squeeze(p.theta_t)))[v],
                 phi_t=np.degrees(np.atleast_1d(np.squeeze(p.phi_t)))[v],
                 theta_r=np.degrees(np.atleast_1d(np.squeeze(p.theta_r)))[v],
                 phi_r=np.degrees(np.atleast_1d(np.squeeze(p.phi_r)))[v],
                 inter=inter, obj=obj, doppler=dop,
                 n_full=int(v.sum()), p_full=float(P.sum()))
        return d

    # ------------------------------------------------------------
    def grid_field(self, d, sign=+1.0, chunk=20_000):
        """窄带阵列近似:把**全部**路径展开到微网格并求和

        F[n] = Σ_i a_i · exp(+j(2π/λ) k̂_i · l_n)

        对路径分块累加 —— 累加器只有 [225, 2, 2],峰值内存与路径数无关。
        不剪枝:剪枝会系统性破坏 DS 和 K(见文件头说明)。

        返回 [n_point, rx_pol, tx_pol] 的复场。
        """
        th = np.radians(d["theta_t"])
        ph = np.radians(d["phi_t"])
        k = np.stack([np.sin(th) * np.cos(ph),
                      np.sin(th) * np.sin(ph),
                      np.cos(th)], axis=1)                 # [path, 3]
        npt = self.offsets.shape[0]
        F = np.zeros((npt, d["A"].shape[0], d["A"].shape[1]), np.complex128)
        c = 2 * np.pi / self.lam
        for s in range(0, k.shape[0], chunk):
            e = s + chunk
            psi = sign * c * (self.offsets @ k[s:e].T)     # [点, 块]
            F += np.einsum("np,ijp->nij", np.exp(1j * psi), d["A"][:, :, s:e])
        return F

    def validate_grid(self, ue, el_deg, az_deg, n_side=3, verbose=True):
        """对拍:手写窄带阵列 vs Sionna 的 synthetic_array

        ⚠️ 微网格必须挂在 **tx_array** 上 —— 本项目 Tx = 地面 UE。
           挂在 rx_array 上等于给代理卫星装阵列,完全错位。
        """
        a_grid = self.grid_a
        sp = (a_grid / (n_side - 1)) / self.lam
        arr = PlanarArray(num_rows=n_side, num_cols=n_side,
                          vertical_spacing=sp, horizontal_spacing=sp,
                          pattern="iso", polarization="VH")
        # ★ 不要猜阵元坐标:直接读 Sionna 自己的。
        #   normalized_positions 是 (3, n) 且以波长为单位;
        #   实测 PlanarArray 在 **y-z 平面**(x 恒为 0),y 变化最慢。
        ref_off = np.asarray(arr.normalized_positions).T * self.lam   # [n, 3]
        self.scene.tx_array = arr
        self._place(ue, el_deg, az_deg)
        p = self.solver(self.scene, **self.cfg)
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        t = np.atleast_1d(np.squeeze(tau))
        v = t > 0
        # a: [rx, rx_ant, tx, tx_ant, path, t] -> [rx_pol, tx_ant, path]
        REF = a[0, :, 0, :, :, 0][:, :, v]
        # ★ 必须**相干**地对路径求和,再取模方。
        #   直接用 Σ|a|²(非相干)去比 |Σa|²(相干)是两回事 —— 这是
        #   之前对拍差 5-11 dB 的真正原因,与相位符号无关。
        ref_pw = np.sum(np.abs(np.sum(REF, axis=2)) ** 2, axis=0)  # [tx_ant]
        self.scene.tx_array = PlanarArray(num_rows=1, num_cols=1,
                                          pattern="iso", polarization="VH")

        # 手写版:用**完全相同**的阵元坐标
        save = self.offsets
        self.offsets = ref_off
        d = self.solve(ue, el_deg, az_deg)
        res = {s: np.sum(np.abs(self.grid_field(d, sign=s)) ** 2, axis=(1, 2))
               for s in (+1.0, -1.0)}
        self.offsets = save

        best = None
        if verbose:
            print("  对拍:Sionna synthetic_array(tx 端 %dx%d, %.1f m) "
                  "vs 手写窄带阵列" % (n_side, n_side, a_grid))
        n = n_side ** 2
        cand = {"极化主序 [pol, 点]": ref_pw.reshape(2, n).sum(axis=0),
                "点主序   [点, pol]": ref_pw.reshape(n, 2).sum(axis=1)}
        for s in (+1.0, -1.0):
            for nm, rp in cand.items():
                err = 10 * np.log10(res[s] / rp)
                mx = float(np.abs(err).max())
                if best is None or mx < best[0]:
                    best = (mx, s, nm)
                if verbose:
                    print("    sign=%+d  %s : 最大偏差 %7.3f dB  "
                          "标准差 %6.3f dB" % (s, nm, mx, err.std()))
        if verbose:
            ok = best[0] < 0.5
            print("    -> 最佳: sign=%+d, %s, 最大偏差 %.3f dB   %s"
                  % (best[1], best[2], best[0],
                     "✅ 通过" if ok else "❌ 仍不匹配,需继续查"))
        return best

    # ------------------------------------------------------------
    def aggregate(self, d, el_deg, az_deg, ue):
        """在线聚合 -> 约 15 KB 的字典"""
        P, w = d["P"], d["P"] / d["P"].sum()    # w:功率权重
        t_ns = d["tau"] * 1e9
        ex = t_ns - t_ns.min()                   # 超量时延
        mean_ex = float(np.sum(w * ex))
        ds = float(np.sqrt(np.sum(w * (ex - mean_ex) ** 2)))   # RMS 时延扩展

        def cs(ang):
            """圆角度扩展 sqrt(-2 ln|Σ w e^{jφ}|) [度]

            与 38.901 Annex A.1 的定义在小扩展时一致,且不受 ±180° 跨越影响。
            """
            r = np.abs(np.sum(w * np.exp(1j * np.radians(ang))))
            return float(np.degrees(np.sqrt(-2.0 * np.log(max(r, 1e-12)))))

        F = self.grid_field(d)                       # [225, 2, 2]
        env = np.sqrt(np.sum(np.abs(F) ** 2, axis=(1, 2)))   # 225 点包络

        pdp, _ = np.histogram(ex, bins=PDP_BINS, range=(0, PDP_MAX_NS),
                              weights=P)
        aps, _, _ = np.histogram2d(d["phi_t"], 90.0 - d["theta_t"],
                                   bins=(APS_AZ_BINS, APS_EL_BINS),
                                   range=((-180, 180), (-90, 90)), weights=P)
        dh, dedges = np.histogram(d["doppler"], bins=DOP_BINS,
                                  range=(-250, 250), weights=P)

        # 同极化 (VV + HH) 与交叉极化 (VH + HV) 功率,XPR = 两者之比
        co = np.abs(d["A"][0, 0]) ** 2 + np.abs(d["A"][1, 1]) ** 2
        cr = np.abs(d["A"][0, 1]) ** 2 + np.abs(d["A"][1, 0]) ** 2

        # 传播机制占比:一条径只要有一次某类交互,其功率就计入该类
        # (所以各类占比之和可以 > 1);LOS = 全程无交互。类型码是 Sionna 的位标志
        mech = {}
        for b, nm in ((1, "specular"), (2, "diffuse"), (4, "refraction"),
                      (8, "diffraction")):
            m = (d["inter"] == b).any(axis=0)
            mech[nm] = float(P[m].sum() / P.sum()) if m.any() else 0.0
        mech["los"] = float(P[(d["inter"] == 0).all(axis=0)].sum() / P.sum())

        # ★ 必须把**所有**材质都列出来(未命中填 0)。
        #   只列命中的会让键集合随快照变化,批量 np.stack 时 KeyError ——
        #   轴 A(UE 移动)上实测踩过。
        mat = {mt: 0.0 for mt in set(self.id2mat.values())}
        for oid, mt in self.id2mat.items():
            m = (d["obj"] == np.uint32(oid)).any(axis=0)
            if m.any():
                mat[mt] += float(P[m].sum() / P.sum())

        # CL = 总路径损耗 - 代理距离下的自由空间损耗。总功率含 LOS,
        # 所以 LOS 快照的 CL 接近 0;这里是"全部路径不设门限"的定义
        fspl = 20 * np.log10(4 * np.pi * self.proxy_m * self.freq / C0)
        return dict(
            ue=np.asarray(ue, np.float32), elev=np.float32(el_deg),
            azim=np.float32(az_deg),
            n_full=d["n_full"],
            cl_db=np.float32(-10 * np.log10(d["p_full"]) - fspl),
            ds_ns=np.float32(ds), mean_ex_ns=np.float32(mean_ex),
            asa_deg=np.float32(cs(d["phi_t"])),
            zsa_deg=np.float32(cs(d["theta_t"])),
            xpr_db=np.float32(10 * np.log10(co.sum() / max(cr.sum(), 1e-30))),
            envelope=env.astype(np.float32),          # 225
            grid_2x2=F.astype(np.complex64),          # 225x2x2,K/XPR 用
            pdp=pdp.astype(np.float32),
            aps=aps.astype(np.float32),
            doppler_hist=dh.astype(np.float32),
            doppler_edges=dedges.astype(np.float32),
            mech=mech, mat=mat,
            # ★ 机制/材质占比必须同时以**标量**形式输出 ——
            #   字典在 np.savez 的落盘逻辑里会被丢掉,而 LOS/NLOS 条件化
            #   是 LSP 提取流程的第一步,不能丢。
            **{"mech_" + k: np.float32(v) for k, v in mech.items()},
            **{"mat_" + k: np.float32(v) for k, v in mat.items()},
            tau_min_s=np.float64(d["tau"].min()),
        )


# ================================================================
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
    UE = [-380.0, -600.0, 1.5]

    S = Snapshotter(SCENE)

    print("=" * 84)
    print("1) 相位符号对拍")
    print("=" * 84)
    S.validate_grid(UE, 20.0, 13.4, n_side=3)

    import time
    print("\n" + "=" * 84)
    print("2) 全路径 + 分块累加:耗时与峰值可行性(不剪枝)")
    print("=" * 84)
    print("%6s %10s %10s %10s %9s %9s %9s %9s"
          % ("仰角", "路径数", "求解s", "网格s", "CL dB", "DS ns",
             "ASA °", "XPR dB"))
    for el in (20.0, 40.0, 65.0):
        t0 = time.perf_counter()
        d = S.solve(UE, el, 13.4)
        t1 = time.perf_counter()
        g = S.aggregate(d, el, 13.4, UE)
        t2 = time.perf_counter()
        print("%6.0f %10d %10.3f %10.3f %9.2f %9.1f %9.2f %9.2f"
              % (el, d["n_full"], t1 - t0, t2 - t1, g["cl_db"], g["ds_ns"],
                 g["asa_deg"], g["xpr_db"]))

    print("\n" + "=" * 84)
    print("3) 单快照聚合输出大小")
    print("=" * 84)
    d = S.solve(UE, 20.0, 13.4)
    g = S.aggregate(d, 20.0, 13.4, UE)
    tot = 0
    for k, v in g.items():
        if isinstance(v, np.ndarray):
            tot += v.nbytes
            print("  %-16s %-22s %8.1f KB" % (k, str(v.shape) + " " +
                                              str(v.dtype), v.nbytes / 1024))
        else:
            tot += 8
    print("  %-16s %30s %8.1f KB" % ("合计", "", tot / 1024))
    for n in (1400, 3920):
        print("  %d 个快照 -> %.0f MB" % (n, n * tot / 1e6))

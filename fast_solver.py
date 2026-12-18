# -*- coding: utf-8 -*-
"""轻量求解器:只为"大量位置 x 多个仰角"的 LSP 扫描服务

与 snapshot_pipeline.Snapshotter 的区别(后者保持不动,别的脚本还在用):

  1. **改坐标,不 remove/add**。原来每次求解都 remove 掉 Tx/Rx 再 add 新的,
     触发场景重建,实测慢 25-30%。
  2. **不做微网格**。微网格(225 点合成场)只为 K 和 SF 服务,而这两个
     LSP 的 d_corr 本来就只有 0.4-1.2 m,用现有 0.5 m 轨迹数据即可,
     二维 2 m 网格分辨不了。省掉它就省掉 grid_field 的全部开销。
  3. **周期性刷 drjit 内核缓存** —— 这是"越跑越慢 6.6 倍"的真身。
     逐段计时定位(diag_ramp.py):GPU 只有 50 °C、14-25 W(不是热节流),
     显存水位 423-432 MB(4 GB 的卡,不是显存耗尽),而**进程 RSS 单调
     从 598 涨到 1550 MB**(1500 次迭代,0.63 MB/次),四段耗时同步上升。
     原因:每次求解的路径数差异极大(实测 3,826 - 99,338),drjit 为不同
     规模特化出新的编译内核并一直留着。
     实测缓解效果(diag_leak.py,每 50 次一轮):
         不处理                      +0.837 MB/次
         gc.collect()                +0.395
         dr.flush_malloc_cache()     +0.282
         再加 flush_kernel_cache()   **-1.353**(970 -> 428 MB,把积压全收回)
     代价为零:每点 0.254 s vs 不处理的 0.264 s。
     ⚠️ snapshot_pipeline.Snapshotter 没有任何清理,所以此前每一次长扫描
        都在这么漏 —— 包括已完成的 25° 那一轮(它只影响速度,不影响数值)。
  4. **默认 samples=5e5**。d_corr 在 0.5e6/2e6/8e6 上完全平
     (1.33/1.34/1.34,diag_raybudget.py),所以降 samples 不影响 d_corr。
     ⚠️ 但 LSP **均值**会随 samples 变(弱径影响 DS),和 38.811 比均值
     必须另跑高 samples 的小样本,见 run_elev_sweep.py 的扫描 B。
  5. **edge_diffraction 默认打开**。原 cfg 只设 diffraction=True,实测
     产生**零条**绕射径 —— 两个开关都要开。代价约 3 倍时间。

★ cl_db 的定义(2026-12-01 核实):cl_db = −10·lg(Σ_径 Σ_{2x2} |A|²) − FSPL。两端都是 VH 双极化,
  四项功率全加,等于单极化功率的 2 倍,所以 cl_db 比单极化 CL 低 10·lg2 = 3.01 dB
  (LOS 点上 cl_db − 10·lg(LOS 占比) 逐点恰为 −3.010 dB)。和 38.811 的 CL 比较时要加 3.01 dB;
  正式扫描的分析在 analyze_formal_sweep.CL_POL_DB 里统一处理。输出不改,以免新旧存盘不一致。

★★ BUG(2026-11-20 发现并修复):旧版 lsp() 的材质占比 mat_asphalt 错误
  p.objects 中"该深度没有交互"的位置填的是 INVALID_SHAPE = 4294967295。
  旧查表 np.minimum(obj, len(lut) - 1) 把它夹到最后一个下标,也就是最大的
  object_id(Paris1 里是 38,材质恰好是 asphalt)。于是**交互次数少于
  max_depth 的每一条路径(含 LOS)都被算作碰过 asphalt**。
  实测(UE (-380, -600),30°,-154°):查表给 asphalt 99.94%,逐物体精确比较给 4.64%;
  其余五种材质两种算法一致。仰角扫描 30° 存盘的 NLOS 平均 mat_asphalt = 98.7%。
  修复:_mat_index() 把越界 id(含 INVALID_SHAPE)记为 -1 再查表。
        回归检查 test_mat_lut.py(同一快照,samples=2e6):旧查表 asphalt 99.91%,
        新查表 = 精确 = 4.83%,其余材质一致;FastSolver.check_mat_lut() 可对任意快照复查。
  ⚠️ 修复前存盘的结果(run_elev_sweep.py、run_axis_c.py、diag_xpr_kx.py 的输出)
        里 mat_asphalt 仍是错的,无法事后修正:需重跑,或在 fig21_material 中去掉
        asphalt(经 make_figures 的 d8_sh_mat_asphalt -> gen_matlab 的 g_mech)。
        其他材质、所有 LSP 与机制占比不受影响。

【项目索引】
  所属    2. 求解器(仰角扫描、轴 C、XPR-Kx 等大批量 LSP 扫描用)
  论文    LSP、LOS 概率、相关距离、机制占比的全部数据都经过它
  输入    场景 XML
  输出    solve() 逐路径字典;lsp() 返回 (标量 LSP 字典, PDP[128], APS[36 x 18])
  依赖    sionna.rt、drjit
  被调用  run_elev_sweep.py、run_axis_c.py、diag_xpr_kx.py、recheck_edge_cl.py、
          test_fast_solver.py、test_mat_lut.py
  几何    与 snapshot_pipeline 相同:UE = Tx,代理卫星 = Rx(proxy_km 处)
  状态    在用(材质占比 BUG 已于 2026-11-20 修复;此前存盘的 mat_asphalt 无效,见上)
"""
import os
os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import gc
import numpy as np
import drjit as dr
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

C0 = 299792458.0
PDP_BINS, PDP_MAX_NS = 128, 1500.0
APS_AZ, APS_EL = 36, 18
MECHS = ((1, "specular"), (2, "diffuse"), (4, "refraction"), (8, "diffraction"))


class FastSolver:
    """批量 LSP 扫描用的轻量求解器(用法:d = S.solve(...); out, pdp, aps = S.lsp(d))"""

    def __init__(self, scene_path, freq_hz=2e9, proxy_km=20.0, max_depth=4,
                 samples=500_000, edge_diffraction=True, seed=42,
                 clean_every=100, refraction=True):
        """
        samples      每个源的射线数。run_elev_sweep.py 实际传 2e6
        clean_every  每求解多少次清一次 drjit 缓存(0 = 不清)
        refraction   是否算透射(默认 True,巴黎各场景不变)。曼哈顿场景一律传 False:楼是空壳
                     (只有外墙和屋顶),0.03 m 玻璃幕墙让信号几乎无损穿过整栋楼,
                     见 scene_audit/glass_transmission_check.py(2026-12-08 用户决定关透射)
        其余参数同 snapshot_pipeline.Snapshotter
        """
        self.freq = freq_hz
        self.proxy_m = proxy_km * 1e3
        self.clean_every = clean_every
        self._n = 0
        self.cfg = dict(max_depth=max_depth, samples_per_src=samples,
                        los=True, specular_reflection=True, diffraction=True,
                        edge_diffraction=edge_diffraction, refraction=refraction,
                        diffuse_reflection=True, synthetic_array=True,
                        seed=seed)
        self.scene = load_scene(scene_path)
        self.scene.frequency = freq_hz
        for w in ("tx_array", "rx_array"):
            setattr(self.scene, w,
                    PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                                polarization="VH"))
        self.solver = PathSolver()
        self.id2mat = {int(o.object_id): o.radio_material.name
                       for o in self.scene.objects.values()}
        self.mats = sorted(set(self.id2mat.values()))
        # ★ 材质占比用 object_id -> 材质序号 的查表,而不是对每个 shape
        #   各做一次 (obj == oid) 比较。场景有 34 个 shape 但材质只有几种,
        #   高仰角下路径数可达 25 万,34 趟 vs 几趟差出 150-300 ms/点。
        _mi = {m: i for i, m in enumerate(self.mats)}
        self._lut = np.full(max(self.id2mat) + 1, -1, np.int16)
        for _oid, _mt in self.id2mat.items():
            self._lut[_oid] = _mi[_mt]
        self.fspl = 20 * np.log10(4 * np.pi * self.proxy_m * freq_hz / C0)
        # 收发机只创建一次,之后 solve() 只改坐标(见文件头第 1 点)
        self.scene.add(Transmitter("tx", [0.0, 0.0, 1.5]))
        self.scene.add(Receiver("rx", [0.0, 0.0, 1000.0]))

    # ------------------------------------------------------------
    def _sat(self, ue, el_deg, az_deg):
        """代理卫星位置:UE 沿 (仰角, 方位) 方向 proxy_m 处;方位从 +x 起逆时针"""
        e, a = np.radians(el_deg), np.radians(az_deg)
        d = self.proxy_m
        return [float(ue[0] + d * np.cos(e) * np.cos(a)),
                float(ue[1] + d * np.cos(e) * np.sin(a)),
                float(ue[2] + d * np.sin(e))]

    def solve(self, ue, el_deg, az_deg, vertices=False):
        """求解一个快照,返回逐路径字典

        A [2, 2, N] 极化矩阵复增益;P [N] 每径功率;tau [N] 时延 [s];
        theta_t / phi_t [N] UE 端角度 [度];inter / obj [深度, N] 交互类型与物体 id;
        n_full 路径数。每 clean_every 次顺带清一次 drjit 缓存。
        vertices=True 时另给 vert [深度, N, 3] 交互点坐标(UE -> 卫星顺序;
        该深度无交互处为 0,以 inter == 0 判定),树冠后处理衰减用(vegetation/tree_atten.py)。
        """
        ue = [float(v) for v in ue]
        self.scene.transmitters["tx"].position = ue
        self.scene.receivers["rx"].position = self._sat(ue, el_deg, az_deg)
        p = self.solver(self.scene, **self.cfg)
        a, tau = p.cir(out_type="numpy", normalize_delays=False)
        t = np.atleast_1d(np.squeeze(tau))
        v = t > 0
        A = a[0, :, 0, :, :, 0][:, :, v]
        inter = np.asarray(p.interactions)
        inter = inter.reshape(inter.shape[0], -1)[:, v]
        obj = np.asarray(p.objects)
        obj = obj.reshape(obj.shape[0], -1)[:, v]
        d = dict(A=A, P=np.sum(np.abs(A) ** 2, axis=(0, 1)), tau=t[v],
                 theta_t=np.degrees(np.atleast_1d(np.squeeze(p.theta_t)))[v],
                 phi_t=np.degrees(np.atleast_1d(np.squeeze(p.phi_t)))[v],
                 inter=inter, obj=obj, n_full=int(v.sum()))
        if vertices:
            vt = np.asarray(p.vertices)
            d["vert"] = vt.reshape(vt.shape[0], -1, 3)[:, v]
        del p, a, tau
        self._n += 1
        if self.clean_every and self._n % self.clean_every == 0:
            gc.collect()
            dr.flush_malloc_cache()
            dr.flush_kernel_cache()
        return d

    # ------------------------------------------------------------
    def _mat_index(self, obj):
        """object_id [深度, N] -> 材质序号 [深度, N];无交互或未知 id 记 -1

        p.objects 中"该深度没有交互"填 INVALID_SHAPE = 0xFFFFFFFF。
        不能用 np.minimum 夹到表尾(那会落到最大 object_id 的材质上),
        越界的 id 一律记 -1,不属于任何材质。
        """
        obj = np.asarray(obj)
        ok = obj < len(self._lut)          # 含 INVALID_SHAPE 在内的越界都排除
        return np.where(ok, self._lut[np.where(ok, obj, 0)], np.int16(-1))

    def check_mat_lut(self, d, tol=1e-12):
        """回归检查:查表的材质占比 vs 逐 object_id 精确比较 (obj == oid)

        精确版对每种材质取其所有 object 掩码的并集(与 lsp() 的语义一致:
        一条路径碰过该材质任意物体即计入一次)。返回
        {材质: (查表, 精确)},任一材质差值超过 tol 就抛 AssertionError。
        """
        P = d["P"]
        tot = P.sum()
        mi = self._mat_index(d["obj"])
        res = {}
        for i, nm in enumerate(self.mats):
            m_lut = (mi == i).any(axis=0)
            m_ex = np.zeros(P.shape, bool)
            for oid, mt in self.id2mat.items():
                if mt == nm:
                    m_ex |= (d["obj"] == np.uint32(oid)).any(axis=0)
            res[nm] = (float(P[m_lut].sum() / tot), float(P[m_ex].sum() / tot))
        bad = {k: v for k, v in res.items() if abs(v[0] - v[1]) > tol}
        assert not bad, "材质查表与精确比较不一致: %r" % bad
        return res

    # ------------------------------------------------------------
    def lsp(self, d):
        """标量 LSP + PDP/APS(存下来,门限敏感性可事后重算,不必重跑 RT)

        ★ 零路径必须显式处理。实测 az=156° / el=10° 下存在室外点在
          max_depth=4 时**找不到任何路径**(深度阴影),原先
          ex.min() 对空数组直接抛 ValueError,把整轮扫描打断。
          这类位置是信息(完全无覆盖),所以 n_full 记 0、其余记 NaN,
          由分析侧统计其比例,而不是静默跳过。
        """
        P = d["P"]
        if P.size == 0:
            out = {k: np.nan for k in
                   ("cl_db", "ds_ns", "mean_ex_ns", "asa_deg", "zsa_deg",
                    "xpr_db")}
            out["n_full"] = 0.0
            for _, nm in MECHS:
                out["mech_" + nm] = np.nan
            out["mech_los"] = np.nan
            for nm in self.mats:
                out["mat_" + nm] = np.nan
            return (out, np.zeros(PDP_BINS, np.float32),
                    np.zeros((APS_AZ, APS_EL), np.float32))
        tot = P.sum()
        w = P / tot
        ex = d["tau"] * 1e9
        ex = ex - ex.min()
        mean_ex = float(np.sum(w * ex))

        def cs(ang):
            """圆角度扩展 sqrt(-2 ln|Σ w e^{jφ}|) [度],不受 ±180° 跨越影响"""
            r = np.abs(np.sum(w * np.exp(1j * np.radians(ang))))
            return float(np.degrees(np.sqrt(-2.0 * np.log(max(r, 1e-12)))))

        A = d["A"]
        # 同极化 (VV + HH) 与交叉极化 (VH + HV) 功率
        co = np.abs(A[0, 0]) ** 2 + np.abs(A[1, 1]) ** 2
        cr = np.abs(A[0, 1]) ** 2 + np.abs(A[1, 0]) ** 2
        out = dict(
            cl_db=-10 * np.log10(tot) - self.fspl,
            ds_ns=float(np.sqrt(np.sum(w * (ex - mean_ex) ** 2))),
            mean_ex_ns=mean_ex,
            asa_deg=cs(d["phi_t"]), zsa_deg=cs(d["theta_t"]),
            xpr_db=10 * np.log10(co.sum() / max(cr.sum(), 1e-30)),
            n_full=float(d["n_full"]))
        for b, nm in MECHS:
            m = (d["inter"] == b).any(axis=0)
            out["mech_" + nm] = float(P[m].sum() / tot) if m.any() else 0.0
        out["mech_los"] = float(P[(d["inter"] == 0).all(axis=0)].sum() / tot)
        # ★ 所有材质都要列出(未命中填 0),否则键集合随快照变化,
        #   批量 np.stack 时 KeyError —— 轴 A 上实测踩过。
        # ★ 查表必须先排除 INVALID_SHAPE(已修,见文件头和 _mat_index)
        mi = self._mat_index(d["obj"])
        for i, nm in enumerate(self.mats):
            m = (mi == i).any(axis=0)
            out["mat_" + nm] = float(P[m].sum() / tot) if m.any() else 0.0
        pdp, _ = np.histogram(ex, bins=PDP_BINS, range=(0, PDP_MAX_NS),
                              weights=P)
        aps, _, _ = np.histogram2d(d["phi_t"], 90.0 - d["theta_t"],
                                   bins=(APS_AZ, APS_EL),
                                   range=((-180, 180), (-90, 90)), weights=P)
        return out, pdp.astype(np.float32), aps.astype(np.float32)

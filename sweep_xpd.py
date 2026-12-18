# -*- coding: utf-8 -*-
"""交叉极化系数 Kx 敏感性扫描

为什么必须做:修正墙厚后漫散射占 99.9% 功率,而漫散射是主要去极化源。
    漫散射主导 -> 漫散射是主要去极化源 -> XPR 几乎完全由 Kx 决定
Kx 当前取 0.1,是未经验证的值,地位完全等同于已扫过的散射系数 S。

对照:S 在 0.2-0.5 内变动时 XPR 只变 0.5 dB,说明 XPR 确实由 Kx 而非 S 控制。

同时在两个仰角上测:20°(深度 NLOS,漫散射 99.9%)与 65°(近 LOS,镜面占比高)。
预期 Kx 对 20° 的 XPR 影响远大于 65°。

【项目索引】
  所属    2. 求解器与参数标定(交叉极化系数 Kx)
  论文    不出图;Kx = 0.1 的敏感性说明(XPR 相关距离对 Kx 的敏感性另见 diag_xpr_kx.py)
  输入    xml/Paris1/Paris1_sionna.xml
  输出    只打印
  依赖    sionna.rt
  运行    python sweep_xpd.py
  状态    已完成
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"
os.environ["PYTHONIOENCODING"] = "utf-8"

import sys
import numpy as np
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

sys.stdout.reconfigure(encoding="utf-8")

SCENE = r"E:\SionnaProjects\xml\Paris1\Paris1_sionna.xml"
UE_POS = [-380.0, -600.0, 1.5]
AZIM_DEG, PROXY_KM, FREQ = 13.4, 20.0, 2e9

KX_LIST = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
ELEVS = [20.0, 65.0]
SOLVER = dict(max_depth=4, samples_per_src=2_000_000, los=True,
              specular_reflection=True, diffraction=True, refraction=True,
              diffuse_reflection=True, synthetic_array=True, seed=42)

C = 299792458.0
FSPL = 20 * np.log10(4 * np.pi * PROXY_KM * 1e3 * FREQ / C)

scene = load_scene(SCENE)
scene.frequency = FREQ
scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                             polarization="VH")
scene.add(Transmitter("tx", UE_POS, power_dbm=20))
scene.add(Receiver("rx", [0.0, 0.0, 1e4]))
solver = PathSolver()

# --- 确认属性名 ---
m0 = next(iter(scene.objects.values())).radio_material
attr = None
for cand in ("xpd_coefficient", "xpd_coeff", "cross_polarization_discrimination"):
    if hasattr(m0, cand):
        attr = cand
        break
if attr is None:
    print("未找到交叉极化属性。RadioMaterial 的可用属性:")
    print([a for a in dir(m0) if not a.startswith("_")])
    sys.exit(1)
print("交叉极化属性名: %s   当前值 %.3f"
      % (attr, float(np.array(getattr(m0, attr)).flatten()[0])))


def put_sat(el_deg):
    """把代理卫星放到仰角 el_deg、方位 AZIM_DEG、距离 PROXY_KM 处"""
    el, az = np.radians(el_deg), np.radians(AZIM_DEG)
    d = PROXY_KM * 1e3
    scene.remove("rx")
    scene.add(Receiver("rx", [float(UE_POS[0] + d * np.cos(el) * np.cos(az)),
                              float(UE_POS[1] + d * np.cos(el) * np.sin(az)),
                              float(UE_POS[2] + d * np.sin(el))]))


def cspread(ang, w):
    """圆角度扩展 sqrt(-2 ln|Σ w e^{jφ}|) [度];w 为功率权重"""
    r = np.abs(np.sum(w * np.exp(1j * np.radians(ang))))
    return float(np.degrees(np.sqrt(-2.0 * np.log(max(r, 1e-12)))))


for el in ELEVS:
    put_sat(el)
    print("\n" + "=" * 92)
    print("仰角 %.0f°   (max_depth=4, samples=2e6)" % el)
    print("=" * 92)
    print("%6s %9s %9s %9s %9s %9s %11s %11s"
          % ("Kx", "路径数", "CL dB", "DS ns", "ASA °", "XPR dB",
             "CP→LP中值dB", "CP→LP跨度dB"))
    rows = []
    for kx in KX_LIST:
        for o in scene.objects.values():
            setattr(o.radio_material, attr, kx)
        paths = solver(scene, **SOLVER)
        a, tau = paths.cir(out_type="numpy", normalize_delays=False)
        t = np.atleast_1d(np.squeeze(tau))
        v = t > 0
        pa = a.ndim - 2
        P = np.sum(np.abs(a) ** 2,
                   axis=tuple(i for i in range(a.ndim) if i != pa))[v]
        w = P / P.sum()
        tn = t[v] * 1e9
        ex = tn - tn.min()
        ds = float(np.sqrt(np.sum(w * (ex - np.sum(w * ex)) ** 2)))
        phi = np.degrees(np.atleast_1d(np.squeeze(paths.phi_t)))[v]
        cl = -10 * np.log10(P.sum()) - FSPL

        A = a[0, :, 0, :, :, 0][:, :, v]          # [rx_pol, tx_pol, path]
        co = np.abs(A[0, 0]) ** 2 + np.abs(A[1, 1]) ** 2
        cr = np.abs(A[0, 1]) ** 2 + np.abs(A[1, 0]) ** 2
        xpr = 10 * np.log10(co.sum() / max(cr.sum(), 1e-30))

        # CP(RHCP 发) -> LP(UE 线极化,姿态角 psi)的失配损耗分布
        f_tx = np.array([1.0, 1.0j]) / np.sqrt(2.0)
        g_cp = np.einsum("ijp,j->ip", A, f_tx)     # [rx_pol, path]
        psis = np.radians(np.arange(0, 360, 5.0))
        pw = np.array([np.sum(np.abs(np.cos(p) * g_cp[0]
                                     + np.sin(p) * g_cp[1]) ** 2)
                       for p in psis])
        ref_tot = np.sum(np.abs(g_cp) ** 2)        # 双极化全收
        loss_db = -10 * np.log10(pw / ref_tot)

        rows.append((kx, int(v.sum()), cl, ds, cspread(phi, w), xpr,
                     float(np.median(loss_db)),
                     float(np.ptp(loss_db))))
        print("%6.2f %9d %9.2f %9.1f %9.2f %9.2f %11.2f %11.2f" % rows[-1])

    r = np.array(rows)
    print("\nKx 对各量的影响幅度(0.05~0.5 区间):")
    sel = r[:, 0] >= 0.05
    for j, nm in ((2, "CL dB"), (3, "DS ns"), (4, "ASA °"), (5, "XPR dB"),
                  (6, "CP→LP 中值 dB")):
        print("  %-16s 变动 %7.2f   (%.2f ~ %.2f)"
              % (nm, np.ptp(r[sel, j]), r[sel, j].min(), r[sel, j].max()))

print("\n理论参照:纯 LOS 下 RHCP -> 线极化的失配恰好 3.00 dB。")
print("          NLOS 漫散射改变极化态,该分布预期不以 3 dB 为中心。")

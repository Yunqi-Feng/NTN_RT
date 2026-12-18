# -*- coding: utf-8 -*-
"""开工前任务:三个极化验证测试

极化工作的头号 bug 是**基底与符号约定**。这三个测试专门抓它,成本极低,
但决定后面几千次仿真的 2x2 极化矩阵可不可信。极化不能事后补。

① 纯 LOS(自由空间)      -> 2x2 应为对角,交叉项应 << 同极化项
② CP -> LP(纯 LOS)       -> 失配恰好 3.00 dB,且**与姿态角 ψ 无关**
③ 单面墙扫入射角 0°-89°  -> Γ_TE / Γ_TM 与解析 Fresnel 吻合,
                            且 Γ_TM 在 Brewster 角处出现深零点

测试 ③ 的 Brewster 角是最灵敏判据:零点出现在正确角度**且只出现在一个
极化上**,说明整条极化链(基底、TE/TM 指派、材料参数)都正确。


【项目索引】
  所属    8. 极化(开工前的极化约定验证)
  论文    不出图;"极化基底与符号约定已验证" 的依据
  输入    无(在 _poltest/ 下临时生成一面墙的场景)
  输出    只打印;临时文件写在 E:/SionnaProjects/_poltest/
  依赖    sionna.rt
  运行    python pretest_polarization.py
  状态    已完成
"""
import os
os.environ["OPTIX_CACHE_MAXSIZE"] = "0"
os.environ["PYTHONIOENCODING"] = "utf-8"

import sys
import numpy as np
from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                       PathSolver, ITURadioMaterial)

sys.stdout.reconfigure(encoding="utf-8")

FREQ = 2e9
LAM = 299792458.0 / FREQ
TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_poltest")
os.makedirs(TMP, exist_ok=True)

# 墙体做得很厚 -> 板内多次反射被吸收殆尽 -> 退化为单界面 Fresnel,
# 才能和解析式对比。正式场景用 0.5 m。
WALL_THICKNESS = 50.0
EPS_R, SIGMA = 5.24, 0.0795        # ITU concrete @2 GHz


# ============================================================
# 生成受控场景:x = 0 平面上的一面大墙(法线沿 +x)
# ============================================================
def make_wall_scene(half=500.0):
    """在 _poltest/ 下生成一面边长 2 x half 的竖直墙(PLY + XML),返回场景 XML 路径"""
    ply = os.path.join(TMP, "wall.ply")
    with open(ply, "w") as f:
        f.write("ply\nformat ascii 1.0\n"
                "element vertex 4\n"
                "property float x\nproperty float y\nproperty float z\n"
                "element face 2\nproperty list uchar int vertex_indices\n"
                "end_header\n")
        for y, z in ((-half, -half), (half, -half), (half, half), (-half, half)):
            f.write("0.0 %.1f %.1f\n" % (y, z))
        f.write("3 0 1 2\n3 0 2 3\n")

    xml = os.path.join(TMP, "wall.xml")
    with open(xml, "w", encoding="utf-8") as f:
        f.write(
            '<scene version="2.1.0">\n'
            '  <bsdf type="itu-radio-material" id="wallmat" name="wallmat">\n'
            '    <string name="type" value="concrete"/>\n'
            '    <float name="scattering_coefficient" value="0.0"/>\n'
            '    <float name="xpd_coefficient" value="0.0"/>\n'
            '    <float name="thickness" value="%.1f"/>\n'
            '  </bsdf>\n'
            '  <shape type="ply" id="wall">\n'
            '    <string name="filename" value="wall.ply"/>\n'
            '    <ref id="wallmat" name="bsdf"/>\n'
            '  </shape>\n'
            '</scene>\n' % WALL_THICKNESS)
    return xml


def setup(scene):
    """设频率与收发两端的单天线 V/H 极化阵列(不放置收发机),返回场景"""
    scene.frequency = FREQ
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                                 polarization="VH")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso",
                                 polarization="VH")
    return scene


def one_path_matrix(scene, solver, **cfg):
    """求解并返回最强路径的 2x2 极化矩阵与路径数"""
    paths = solver(scene, **cfg)
    a, tau = paths.cir(out_type="numpy", normalize_delays=False)
    t = np.atleast_1d(np.squeeze(tau))
    v = t > 0
    if not v.any():
        return None, 0
    A = a[0, :, 0, :, :, 0][:, :, v]          # [rx_pol, tx_pol, path]
    P = np.sum(np.abs(A) ** 2, axis=(0, 1))
    k = int(np.argmax(P))
    return A[:, :, k], int(v.sum())


# ============================================================
# ① 纯 LOS:2x2 应为对角
# ============================================================
print("=" * 86)
print("测试 ① 纯 LOS(自由空间):2x2 应为对角,交叉项应远低于同极化项")
print("=" * 86)
sc = setup(load_scene())
sc.add(Transmitter("tx", [0.0, 0.0, 0.0]))
sc.add(Receiver("rx", [1000.0, 0.0, 0.0]))
solver = PathSolver()
M, n = one_path_matrix(sc, solver, max_depth=0, samples_per_src=100_000,
                       los=True, specular_reflection=False, diffraction=False,
                       refraction=False, diffuse_reflection=False,
                       synthetic_array=True, seed=42)
if M is None:
    print("  未找到路径 —— 空场景 LOS 失败,需检查")
else:
    mag = np.abs(M)
    print("  |2x2| 幅度矩阵:")
    print("        tx_V        tx_H")
    print("  rx_V  %.4e  %.4e" % (mag[0, 0], mag[0, 1]))
    print("  rx_H  %.4e  %.4e" % (mag[1, 0], mag[1, 1]))
    co = mag[0, 0] ** 2 + mag[1, 1] ** 2
    cr = mag[0, 1] ** 2 + mag[1, 0] ** 2
    iso = 10 * np.log10(co / max(cr, 1e-300))
    fs = LAM / (4 * np.pi * 1000.0)
    print("  同极化/交叉极化 = %.1f dB   %s"
          % (iso, "✅ 通过(> 60 dB)" if iso > 60 else "❌ 基底或符号约定有误"))
    print("  |a_VV| = %.4e,自由空间理论 λ/(4πd) = %.4e,比值 %.4f"
          % (mag[0, 0], fs, mag[0, 0] / fs))

    # ========================================================
    # ② CP -> LP:应恰好 3.00 dB,且与 ψ 无关
    # ========================================================
    print("\n" + "=" * 86)
    print("测试 ② CP -> LP(纯 LOS):失配应恰好 3.00 dB,且与姿态角 ψ 无关")
    print("=" * 86)
    for name, f_tx in (("RHCP", np.array([1.0, -1.0j]) / np.sqrt(2)),
                       ("LHCP", np.array([1.0, +1.0j]) / np.sqrt(2))):
        g = M @ f_tx                                   # [rx_pol]
        tot = float(np.sum(np.abs(g) ** 2))
        psis = np.radians(np.arange(0, 360, 5.0))
        pw = np.array([abs(np.cos(p) * g[0] + np.sin(p) * g[1]) ** 2
                       for p in psis])
        loss = -10 * np.log10(pw / tot)
        print("  %s -> 线极化: 损耗 中值 %.3f dB, 范围 %.3f ~ %.3f dB, "
              "跨度 %.4f dB"
              % (name, np.median(loss), loss.min(), loss.max(), np.ptp(loss)))
        ok = abs(np.median(loss) - 3.0103) < 0.02 and np.ptp(loss) < 0.05
        print("     %s" % ("✅ 通过" if ok else
                           "❌ 归一化或左右旋定义有误"))

# ============================================================
# ③ 单面墙扫入射角:Fresnel + Brewster 角
# ============================================================
print("\n" + "=" * 86)
print("测试 ③ 单面墙扫入射角:Γ_TE / Γ_TM vs 解析 Fresnel,找 Brewster 角")
print("=" * 86)
print("  墙在 x=0 平面(法线 +x),入射面取**水平面**(x-y):")
print("    E ⊥ 入射面 = 竖直 = z 方向 -> TE(垂直极化)")
print("    E ∥ 入射面 = 水平        -> TM(平行极化)")
print("  材料 ITU concrete: eps_r=%.2f, sigma=%.4f, 厚度 %.0f m(等效半空间)"
      % (EPS_R, SIGMA, WALL_THICKNESS))

sc = setup(load_scene(make_wall_scene()))
solver = PathSolver()
D = 200.0                      # Tx/Rx 到墙面反射点的距离

eps_c = EPS_R - 1j * SIGMA / (2 * np.pi * FREQ * 8.8541878128e-12)


def fresnel(th_i):
    """单界面 Fresnel 反射系数(入射角从法线量起)"""
    ci = np.cos(th_i)
    s = np.sqrt(eps_c - np.sin(th_i) ** 2)
    r_te = (ci - s) / (ci + s)                 # 垂直极化(E ⊥ 入射面)
    r_tm = (eps_c * ci - s) / (eps_c * ci + s)  # 平行极化(E ∥ 入射面)
    return abs(r_te), abs(r_tm)


print("\n%8s %11s %11s %11s %11s %9s %9s"
      % ("入射角°", "|Γ_TE|仿真", "|Γ_TE|解析", "|Γ_TM|仿真", "|Γ_TM|解析",
         "ΔTE dB", "ΔTM dB"))
rows = []
for th_deg in [0, 10, 20, 30, 40, 50, 55, 60, 63, 65, 66, 67, 68, 70,
               75, 80, 85, 89]:
    th = np.radians(th_deg)
    # 入射面 = 水平面;Tx 与 Rx 关于墙面镜像对称,反射点在原点
    tx = [float(D * np.cos(th)), float(-D * np.sin(th)), 0.0]
    rx = [float(D * np.cos(th)), float(+D * np.sin(th)), 0.0]
    for nm in list(sc.transmitters):
        sc.remove(nm)
    for nm in list(sc.receivers):
        sc.remove(nm)
    sc.add(Transmitter("tx", tx))
    sc.add(Receiver("rx", rx))

    M, n = one_path_matrix(sc, solver, max_depth=1,
                           samples_per_src=2_000_000, los=False,
                           specular_reflection=True, diffraction=False,
                           refraction=False, diffuse_reflection=False,
                           synthetic_array=True, seed=42)
    if M is None:
        print("%8.0f   未找到反射路径" % th_deg)
        continue
    # 总路程 = 2D,自由空间参考
    fs = LAM / (4 * np.pi * 2 * D)
    g_v = abs(M[0, 0]) / fs          # rx_V <- tx_V
    g_h = abs(M[1, 1]) / fs          # rx_H <- tx_H
    te, tm = fresnel(th)
    rows.append((th_deg, g_v, te, g_h, tm))
    print("%8.0f %11.4f %11.4f %11.4f %11.4f %9.2f %9.2f"
          % (th_deg, g_v, te, g_h, tm,
             20 * np.log10(max(g_v, 1e-9) / max(te, 1e-9)),
             20 * np.log10(max(g_h, 1e-9) / max(tm, 1e-9))))

if rows:
    r = np.array(rows)
    th_b = np.degrees(np.arctan(np.sqrt(EPS_R)))
    i_sim = int(np.argmin(r[:, 3]))
    i_ana = int(np.argmin(r[:, 4]))
    print("\n  Brewster 角(解析 arctan√εr) : %.1f°" % th_b)
    print("  仿真 |Γ_TM| 最小值位置         : %.0f°  (值 %.4f)"
          % (r[i_sim, 0], r[i_sim, 3]))
    print("  解析 |Γ_TM| 最小值位置         : %.0f°  (值 %.4f)"
          % (r[i_ana, 0], r[i_ana, 4]))
    err_te = np.abs(20 * np.log10(np.maximum(r[:, 1], 1e-9)
                                  / np.maximum(r[:, 2], 1e-9)))
    print("\n  |Γ_TE| 最大偏差 %.2f dB  平均 %.2f dB" % (err_te.max(),
                                                        err_te.mean()))
    ok_te = err_te.max() < 1.0
    ok_br = abs(r[i_sim, 0] - th_b) <= 3.0
    ok_only = r[i_sim, 1] > 0.3          # 同一角度上 TE 不塌陷
    print("  ✅ TE 与解析吻合" if ok_te else "  ❌ TE 偏离解析 > 1 dB")
    print("  ✅ Brewster 零点位置正确" if ok_br else
          "  ❌ Brewster 零点位置错误 -> TE/TM 指派可能反了")
    print("  ✅ 零点只出现在 TM 上" if ok_only else
          "  ❌ 两个极化同时塌陷 -> 基底有误")

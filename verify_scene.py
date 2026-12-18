# -*- coding: utf-8 -*-
"""
场景导入正确性核查 —— 仿真前必跑

针对本项目实际踩过的坑逐项自动检查,避免"场景看起来正常但其实错了":
  1. 文件完整性   XML 引用的每个 .ply 是否都在
  2. 地理溯源     反查源 OSM,把经纬度范围换算成米,与网格实际尺寸比对
                 -> 确认导入的是**正确的城市**且**比例正确**
  3. 几何合理性   竖直轴是哪个(Blender 导出设置会改变它!)、地面高度、楼高分布
  4. 杂物检测     Blender 默认立方体等遗留物(本项目中确实出现过)
  5. 材质解析     必须是 ITURadioMaterial 且 itu_type 非空 —— 这是最可靠的判据:
                 名字写错(带空格、.001 后缀、非 itu_ 前缀)时不会被解析成 ITU 材质,
                 电磁参数会退化成占位值,但场景照样能加载、不报错
  6. 散射配置     scattering_coefficient=0 时漫散射路径恒为 0(静默失效)
  7. 地面覆盖     地面是否盖住全部建筑(否则电波从边缘漏下去)
  8. 实例检查     XML 里残留 shapegroup/instance 会让 Sionna 直接报错

用法: python verify_scene.py [场景xml路径]

【项目索引】
  所属    1. 场景构建(清理后的验收)
  论文    不出图;"场景范围、竖直轴、材质均已核对" 的依据
  输入    场景 XML(默认 Beijing,Paris1 需显式传 xml/Paris1/Paris1_sionna.xml)
          及其 meshes/;源 .osm 在 E:/SionnaProjects 下递归查找
  输出    打印核查报告;在场景目录下生成 verify_topview.png(俯视渲染图)
  依赖    sionna.rt(load_scene, Camera)
  运行    python verify_scene.py xml/Paris1/Paris1_sionna.xml
  上下游  上游 clean_scene_city.py;通过后才跑任何 RT 脚本
  注意    杂物判据与 clean_scene_city.py 一致(非 map 前缀且三边 < 20 m);
          地理溯源的尺寸比在 0.85-1.25 之间算正常
  状态    在用
"""
import os
import re
import sys
import glob
import xml.etree.ElementTree as ET

os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
import numpy as np

SCENE = (sys.argv[1] if len(sys.argv) > 1
         else r"E:\SionnaProjects\xml\Beijing\Beijing_sionna.xml")
OSM_SEARCH_ROOT = r"E:\SionnaProjects"
FREQ_HZ = 2e9
RENDER = True

OK, WARN, BAD = "[OK]  ", "[WARN]", "[FAIL]"
issues = []


def report(level, msg):
    """打印一条检查结果;非 OK 的同时记入 issues,最后汇总"""
    print(f"  {level} {msg}")
    if level is not OK:
        issues.append(msg)


def read_ply_bounds(path):
    """直接读 PLY 顶点,返回 (min, max, 顶点数)"""
    raw = open(path, "rb").read()
    k = raw.find(b"end_header\n")
    if k < 0:
        return None
    hdr = raw[:k].decode("ascii", errors="ignore")
    nv = int([l for l in hdr.splitlines()
              if l.startswith("element vertex")][0].split()[-1])
    nprop = len([l for l in hdr.splitlines() if l.startswith("property float")])
    if b"binary_little_endian" not in raw[:k]:
        return None
    v = np.frombuffer(raw[k + 11:k + 11 + nv * nprop * 4],
                      dtype="<f4").reshape(nv, nprop)[:, :3]
    return v.min(0), v.max(0), nv


print("=" * 78)
print(f"场景核查: {SCENE}")
print("=" * 78)

# ------------------------------------------------------------
# 1) 文件完整性
# ------------------------------------------------------------
print("\n[1] 文件完整性")
if not os.path.isfile(SCENE):
    print(f"  {BAD} 场景文件不存在"); sys.exit(1)
base = os.path.dirname(SCENE)
root = ET.parse(SCENE).getroot()
refs = [e.get("value") for e in root.iter("string") if e.get("name") == "filename"]
missing = [r for r in refs if not os.path.isfile(os.path.join(base, r))]
if missing:
    report(BAD, f"XML 引用但缺失的 mesh: {missing}")
else:
    report(OK, f"XML 引用 {len(refs)} 个 mesh,全部存在")

# 8) 实例检查(放这里一并做)
inst = [s.get("type") for s in root.findall("shape")
        if s.get("type") in ("shapegroup", "instance")]
if inst:
    report(BAD, f"XML 残留 {len(inst)} 个 shapegroup/instance,"
                f"Sionna 会报 'Only triangle meshes are supported'")
else:
    report(OK, "无 shapegroup/instance 残留")

# ------------------------------------------------------------
# 2) 几何与杂物
# ------------------------------------------------------------
print("\n[2] 几何与杂物检测")
meshes = {}
for r in refs:
    b = read_ply_bounds(os.path.join(base, r))
    if b:
        meshes[r] = b
if not meshes:
    report(BAD, "无法解析任何 mesh 顶点"); sys.exit(1)

all_min = np.min([b[0] for b in meshes.values()], axis=0)
all_max = np.max([b[1] for b in meshes.values()], axis=0)
span = all_max - all_min
# 跨度最小的轴是竖直轴:城市场景水平尺度(km)远大于楼高(几十 m)
vax = int(np.argmin(span))
AX = "XYZ"[vax]
report(OK, f"场景跨度 {np.round(span,1)} m -> 竖直轴 = {AX} 轴 "
           f"(地面 {all_min[vax]:.1f} m,最高 {all_max[vax]:.1f} m)")
print(f"         ** 放置 Tx/Rx 时高度用第 {vax} 个坐标分量 **")

# 区分建筑 / 地面 / 杂物
horiz = [i for i in range(3) if i != vax]
big = max(span[horiz[0]], span[horiz[1]])
print(f"\n  {'mesh':<44}{'顶点':>7}{'水平跨度(m)':>16}{'高度(m)':>10}")
print("  " + "-" * 78)
strays = []
for name, (mn, mx, nv) in meshes.items():
    hs = (mx - mn)[horiz]
    h = (mx - mn)[vax]
    print(f"  {os.path.basename(name):<44}{nv:>7d}"
          f"{f'{hs[0]:.0f} x {hs[1]:.0f}':>16}{h:>10.1f}")
    # 杂物判据**不能**用"相对全场尺寸":一栋 30 m 的楼在 2 km 的场景里只占
    # 1.5%,会被整批误判(巴黎场景里曾一口气报 8 个假阳性,全是带颜色标签的
    # 真建筑)。改用两条硬证据:
    #   a) 不是 Blosm 图层(Blosm 导出的 mesh 一律以 map 开头)
    #   b) 绝对尺寸很小(三边都 < 20 m)
    # Blender 默认立方体(2x2x2,名为 Cube)两条都满足;真建筑第 a 条就排除了。
    bn = os.path.basename(name).lower()
    if not bn.startswith("map") and bn != "plane.ply" and max(mx - mn) < 20.0:
        strays.append((name, mn, mx))
if strays:
    for name, mn, mx in strays:
        report(WARN, f"疑似遗留杂物: {os.path.basename(name)} "
                     f"位于 {np.round((mn+mx)/2,1)},尺寸 {np.round(mx-mn,1)} m "
                     f"(Blender 默认立方体是 2x2x2) -> 建议在 Blender 中删除后重导")
else:
    report(OK, "未发现可疑杂物")

# 7) 地面覆盖
ground = [n for n, (mn, mx, _) in meshes.items() if (mx - mn)[vax] < 1e-3]
bld = [n for n in meshes if n not in ground and n not in [s[0] for s in strays]]
if not ground:
    report(WARN, "未找到平面地面(高度跨度≈0 的 mesh)。OSM 不含地面,"
                 "缺地面电波会从下方漏出")
elif bld:
    gmn = np.min([meshes[g][0] for g in ground], axis=0)
    gmx = np.max([meshes[g][1] for g in ground], axis=0)
    bmn = np.min([meshes[b][0] for b in bld], axis=0)
    bmx = np.max([meshes[b][1] for b in bld], axis=0)
    cover = all(gmn[i] <= bmn[i] and gmx[i] >= bmx[i] for i in horiz)
    report(OK if cover else WARN,
           f"地面 {np.round((gmx-gmn)[horiz],0)} m "
           f"{'完全覆盖' if cover else '**未完全覆盖**'} "
           f"建筑 {np.round((bmx-bmn)[horiz],0)} m")

# ------------------------------------------------------------
# 3) 地理溯源:反查源 OSM
# ------------------------------------------------------------
print("\n[3] 地理溯源(确认导入的是正确城市且比例正确)")
stem = None
for r in refs:
    m = re.match(r"(.+?)_osm_", os.path.basename(r))
    if m:
        stem = m.group(1); break
cands = []
for f in glob.glob(os.path.join(OSM_SEARCH_ROOT, "**", "*.osm"), recursive=True):
    if stem and os.path.basename(f).startswith(stem):
        cands.append(f)
if not cands:
    report(WARN, f"未找到源 OSM(mesh 前缀 '{stem}'),无法核对地理范围。"
                 f"建议把源 .osm 与场景一起归档")
else:
    f = cands[0]
    head = open(f, encoding="utf-8", errors="ignore").read(4000)
    m = re.search(r'minlat="([\d.\-]+)" minlon="([\d.\-]+)" '
                  r'maxlat="([\d.\-]+)" maxlon="([\d.\-]+)"', head)
    if not m:
        report(WARN, f"源 OSM {os.path.basename(f)} 无 bounds 标签")
    else:
        la0, lo0, la1, lo1 = map(float, m.groups())
        lat_m = (la1 - la0) * 111320.0
        lon_m = (lo1 - lo0) * 111320.0 * np.cos(np.radians((la0 + la1) / 2))
        report(OK, f"源 OSM: {os.path.basename(f)}  "
                   f"中心 {(la0+la1)/2:.4f}°N, {(lo0+lo1)/2:.4f}°E")
        print(f"         OSM 范围 {lon_m:.0f} (E-W) x {lat_m:.0f} (N-S) m")
        if bld:
            bs = (np.max([meshes[b][1] for b in bld], axis=0)
                  - np.min([meshes[b][0] for b in bld], axis=0))[horiz]
            # 用较长边比较:较短边受跨界建筑影响更大,比值更不稳定
            ratio = sorted(bs)[1] / max(sorted([lon_m, lat_m])[1], 1e-9)
            print(f"         建筑网格 {bs[0]:.0f} x {bs[1]:.0f} m")
            if 0.85 < ratio < 1.25:
                report(OK, f"尺寸比 {ratio:.2f} —— 比例正确"
                           f"(略大于 OSM 边界属正常:跨界建筑被整体导入)")
            else:
                report(BAD, f"尺寸比 {ratio:.2f} 异常 —— 可能导错区域或缩放不对")

# ------------------------------------------------------------
# 5/6) 材质解析与散射配置(必须真正加载进 Sionna 才能验证)
# ------------------------------------------------------------
print("\n[4] 材质解析(Sionna 实际生效的电磁参数)")
from sionna.rt import load_scene, Camera          # noqa: E402
scene = load_scene(SCENE)
scene.frequency = FREQ_HZ
print(f"  {'对象':<16}{'材质名':<22}{'ITU类型':<12}{'eps_r':>8}{'sigma':>9}{'S':>7}")
print("  " + "-" * 78)
bad_mat, zero_s = [], []
for n, o in scene.objects.items():
    mt = o.radio_material
    itu = getattr(mt, "itu_type", None)
    eps = float(np.array(mt.relative_permittivity).flatten()[0])
    sig = float(np.array(mt.conductivity).flatten()[0])
    S = float(np.array(mt.scattering_coefficient).flatten()[0])
    print(f"  {n:<16}{mt.name:<22}{str(itu):<12}{eps:>8.3f}{sig:>9.4f}{S:>7.3f}")
    # ITU 材质必须有 itu_type;自定义 radio-material 只要 eps_r/sigma 合理即可
    # (如水体:ITU 没有 water 类型,需显式给复介电常数)
    is_itu = type(mt).__name__ == "ITURadioMaterial" and itu is not None
    is_custom_ok = (type(mt).__name__ == "RadioMaterial"
                    and 1.0 <= eps <= 100.0 and 0.0 <= sig <= 10.0)
    if not (is_itu or is_custom_ok):
        bad_mat.append((n, mt.name))
    if re.search(r"\s", mt.name) or re.search(r"\.\d{3}$", mt.name):
        bad_mat.append((n, mt.name + "  <- 名字含空格或 .00N 后缀"))
    if S == 0.0:
        zero_s.append(n)
if bad_mat:
    report(BAD, f"未被解析为 ITU 材质的对象: {bad_mat} —— "
                f"电磁参数是占位值,仿真结果不可信")
else:
    report(OK, f"全部 {len(scene.objects)} 个对象的材质均正确解析为 ITU 材质")
if zero_s:
    report(WARN, f"{len(zero_s)} 个材质的 scattering_coefficient = 0 —— "
                 f"若求解器开了 diffuse_reflection,漫散射路径会**恒为 0**(静默失效)。"
                 f"需在脚本中显式设置")
else:
    report(OK, "散射系数已设置")

# ------------------------------------------------------------
# 9) 渲染俯视图供肉眼复核
# ------------------------------------------------------------
if RENDER:
    print("\n[5] 渲染俯视图(肉眼复核建筑形态是否像目标城市)")
    # 按**建筑**范围取景:地面平面常远大于建筑,按整体包围盒会把建筑压成一小块
    if bld:
        fmin = np.min([meshes[b][0] for b in bld], axis=0)
        fmax = np.max([meshes[b][1] for b in bld], axis=0)
    else:
        fmin, fmax = all_min, all_max
    c = (fmin + fmax) / 2
    pos = c.copy(); pos[vax] = fmax[vax] + max((fmax - fmin)[horiz]) * 0.75
    look = c.copy(); look[vax] = fmin[vax]
    out = os.path.join(os.path.dirname(SCENE), "verify_topview.png")
    scene.render_to_file(camera=Camera(position=[float(x) for x in pos],
                                       look_at=[float(x) for x in look]),
                         filename=out, resolution=[900, 650])
    report(OK, f"已渲染: {out}")

print("\n" + "=" * 78)
if issues:
    print(f"核查完成:发现 {len(issues)} 项需要关注")
    for i, m in enumerate(issues, 1):
        print(f"  {i}. {m[:110]}")
else:
    print("核查完成:全部通过")
print("=" * 78)

# -*- coding: utf-8 -*-
"""
把 Blosm 导出的 Mitsuba 场景清理成 Sionna 兼容版(通用,按城市切换)

    python clean_scene_city.py Paris
    python clean_scene_city.py NYC

★ 在 Blender 里**不需要**改材质名。Blosm 所有图层原样勾选、原样导出即可。
   本脚本按 **材质名 + 物体 id + mesh 文件名** 三者联合匹配图层,
   避免 Blosm 按颜色命名材质(mat-Material.003)时把森林误判成立面。

做六件事:
  1. 把 shapegroup+instance(道路/人行道/树木)**转换**为普通三角网格
     —— Sionna 不支持实例
  2. 剔除杂散几何体(Blender 默认立方体等)
  3. 按图层把材质映射到合适的 ITU 材质(逐城市可覆盖)
  4. 把散射系数 / 交叉极化系数固化进 XML
     (默认为 0 时漫散射会**静默**产出 0 条路径)
  5. 把道路/人行道抬高几厘米,避免与地面 Plane 共面
     —— 共面表面在 SBR 里命中哪一个是不确定的
  6. 打印所有图层的映射结果,便于核对

注意:bsdf 的 id **不能以 itu_ 开头** —— Sionna 的 process_xml 会对 itu_* 执行
bsdf.clear(),只保留 type/thickness/color,把 scattering_coefficient 丢掉。

【项目索引】
  所属    1. 场景构建(正式版,生成论文用的 Paris1 场景)
  论文    Simulation setup 中的场景与材质描述(6 类通用 ITU 材质,S = 0.3,
          Kx = 0.1,立面 0.5 m、屋顶 0.2 m 厚)
  输入    xml/{CITY}/{CITY}.xml 及其 meshes/(Blosm 在 Blender 里导出)
  输出    xml/{CITY}/{CITY}_sionna.xml(网格文件不改,只改 XML)
  依赖    无项目内依赖
  运行    python clean_scene_city.py Paris1      然后 python verify_scene.py
  上下游  上游:Blender + Blosm 导出(坏网格先用 blender_find_bad_meshes.py /
          blender_fix_meshes.py 修);下游:verify_scene.py 核查,之后所有 RT 脚本
          都加载 *_sionna.xml
  状态    在用。S 与 Kx 的敏感性见 sweep_scattering.py / sweep_xpd.py,
          墙厚见 sweep_thickness.py;材质未按 BD TOPO 逐楼赋值(待办)
"""
import os
import re
import sys
import numpy as np
import xml.etree.ElementTree as ET

# ============================================================
# 逐城市配置
# ============================================================
CITY = sys.argv[1] if len(sys.argv) > 1 else "Paris"
ROOT_DIR = r"E:\SionnaProjects\xml"

# ---- 固化进场景文件的电磁参数 ----
SCATTERING_COEFFICIENT = 0.3        # 正式研究需扫 0.1 / 0.3 / 0.5
XPD_COEFFICIENT = 0.1

# ---- 板厚(m):决定穿墙折射径的损耗,**不能用默认值** ----
# Sionna 的 RadioMaterial 默认厚度是 0.1 m。巴黎 20° 仰角的首次仿真里,
# 穿墙折射径占了 72.6% 的总功率 —— 就是这个默认值造成的:
#   concrete @2GHz 垂直入射穿透损耗   0.1 m -> 7.1 dB   0.5 m -> 29.8 dB
# 奥斯曼式建筑是 pierre de taille 承重墙,底层 0.5~0.6 m,上层 0.35~0.4 m,
# 取 0.5 m 作代表值。少算 23 dB 会让 DS / ASA / 杂波损耗全部失真。
#
# 地面类材质给大厚度:否则射线会穿过地面从底下钻出来,产生非物理路径。
MAT_THICKNESS = {
    "facade": 0.50,
    "roof": 0.20,               # 锌皮 + 木望板 + 阁楼,等效取 0.2 m
    "ground": 2.0,
    "vegetation_ground": 2.0,
    "asphalt": 2.0,
    "water": 10.0,
}
DEFAULT_THICKNESS = 0.5

# 贴地图层的抬升量(m)。Blosm 的水体/绿地/道路和地面 Plane 全在 z=0,
# **四层共面** —— SBR 命中哪一个是不确定的,会随机丢路径。
# 给每类一个**互不相同**的微小抬升,顺带也解除它们彼此之间的共面。
# 几 cm 对 2 GHz(λ=15 cm)的几何没有实质影响。
Z_LIFT = {
    "water": 0.03,
    "vegetation_ground": 0.06,
    "asphalt": 0.09,
}

# ---- 图层 -> 材质 规则(自上而下,首个命中生效)----
#     (匹配模式, 新bsdf_id, ITU类型 或 None=自定义)
COMMON_RULES = [
    (r"water|river|sea|lake|canal|seine",
     "water", None),                               # 水体:显式 eps/sigma(见下)
    (r"road|street|highway|footway|path|steps|pedestrian|service|"
     r"primary|secondary|tertiary|residential|unclassified|motorway|trunk",
     "asphalt", "asphalt_concrete"),               # 路面:沥青
    (r"forest|tree|veget|wood|scrub|grass|park|green|garden|meadow",
     "vegetation_ground", "medium_dry_ground"),    # 植被区:**仅地被**,不是冠层衰减
    (r"ground|terrain|plane|soil|earth|landuse",
     "ground", "medium_dry_ground"),               # 地面
]
# 屋顶/立面单独处理 —— 这两条的 ITU 类型来自 CITY_CFG,见下
ROOF_PAT = r"roof"
WALL_PAT = r"wall|facade"

# 各城市的立面/屋顶材质
# ITU 可选类型:concrete / brick / plasterboard / wood / glass / ceramic / metal
#              / very_dry_ground / medium_dry_ground / wet_ground
#
# 屋顶材质的依据(map_10.osm,巴黎市中心 2x2 km,4188 栋):
#   roof:material 只有 3.2%(136 栋)有标注,其中金属类(metal/copper/zinc/
#   gold/lead)占 57%,slate 16、glass 31。巴黎锌皮芒萨屋顶确实普遍,但
#   3.2% 的标注率、且地标建筑才会被标,**不足以把全部屋顶设成金属**。
#   故默认 concrete;ROOF_METAL=True 可一键切到 metal 做敏感性对比。
#   这对 NTN 很可能是重要的:高仰角时屋顶反射占主导,而 metal 是全反射、
#   零穿透,与 concrete 的差别远大于立面材质的差别。
ROOF_METAL = False

CITY_CFG = {
    # 巴黎:奥斯曼式石灰石砌体。石灰石 eps_r≈7,ITU 里 concrete(5.24)
    # 比 brick(3.91)更接近,故立面用 concrete。
    "Paris":   dict(facade="concrete", roof="concrete"),
    "Paris1":  dict(facade="concrete", roof="concrete"),
    # 布鲁克林:大量褐砂石/砖砌排屋
    "NYC":     dict(facade="brick", roof="concrete"),
    "Beijing": dict(facade="concrete", roof="concrete"),
}

SRC = os.path.join(ROOT_DIR, CITY, f"{CITY}.xml")
DST = os.path.join(ROOT_DIR, CITY, f"{CITY}_sionna.xml")
cfg = CITY_CFG.get(CITY, dict(facade="concrete", roof="concrete"))
FACADE_MAT = ("facade", cfg["facade"])
ROOF_MAT = ("roof", "metal" if ROOF_METAL else cfg["roof"])
# 未命中的归入立面 —— Blosm 按颜色命名的建筑 mesh(mat-beige / mat-bfbfbf …)
# 是未命中的主体,它们都是建筑外墙
DEFAULT_MAT = FACADE_MAT

# 水体:ITU 没有 water 类型,用显式复介电常数(数量级依 ITU-R P.527 微咸水)
WATER_EPS_R, WATER_SIGMA = 75.0, 2.0

# ---- 杂物剔除 ----
# 判据**不能**用"相对全场尺寸"—— 巴黎的建筑被拆成很多小 mesh,
# 一栋 20 m 的楼在 1500 m 的场景里只占 1.3%,会被当成杂物删掉。
# 改用"不是 Blosm 图层"+"绝对尺寸很小":Blosm 导出的 mesh 一律以 map 开头,
# 其余(Cube/Sphere/Suzanne…)才是 Blender 自带原始体。Plane 是你手加的地面,保留。
BLOSM_PREFIX = "map"
KEEP_BY_NAME = ("plane.ply",)          # 手加的地面,无论多大都留
STRAY_MAX_ABS_M = 20.0                 # 非 Blosm 图层且三边都 < 20 m -> 杂物
DROP_BY_NAME = ()


def ply_bounds(path):
    """读二进制小端 PLY 的顶点包围盒,返回 (min_xyz, max_xyz, 顶点数)

    只解析头部和顶点块,假设顶点属性全是 float32。文件不存在或不是
    binary_little_endian 格式时返回 None(该网格不参与杂物判断)。
    """
    try:
        raw = open(path, "rb").read()
    except OSError:
        return None
    k = raw.find(b"end_header\n")
    if k < 0 or b"binary_little_endian" not in raw[:k]:
        return None
    hdr = raw[:k].decode("ascii", errors="ignore")
    nv = int([l for l in hdr.splitlines()
              if l.startswith("element vertex")][0].split()[-1])
    nprop = len([l for l in hdr.splitlines() if l.startswith("property float")])
    # k + 11:跳过 "end_header\n" 这 11 个字节,紧接着就是顶点块
    v = np.frombuffer(raw[k + 11:k + 11 + nv * nprop * 4],
                      dtype="<f4").reshape(nv, nprop)[:, :3]
    return v.min(0), v.max(0), nv


def shape_tokens(s):
    """把一个 shape 的所有可辨识图层的字符串拼起来:材质名 + 物体 id + 文件名"""
    bits = [s.get("id") or ""]
    ref = s.find("ref")
    if ref is not None:
        bits.append(ref.get("id") or "")
    fn = s.find("string[@name='filename']")
    if fn is not None:
        bits.append(os.path.basename(fn.get("value") or ""))
    return " ".join(bits).lower()


def map_material(tokens):
    """图层标识字符串 -> (新 bsdf id, ITU 类型 或 None 表示自定义)"""
    # 屋顶/立面优先:Blosm 把它们导成 buildings-roof / buildings-wall
    if re.search(ROOF_PAT, tokens):
        return ROOF_MAT
    if re.search(WALL_PAT, tokens):
        return FACADE_MAT
    for pat, new_id, itu in COMMON_RULES:
        if re.search(pat, tokens):
            return new_id, itu
    return DEFAULT_MAT


tree = ET.parse(SRC)
root = tree.getroot()

# 1) 去掉相机与点光源
for tag in ("sensor", "emitter"):
    for el in root.findall(tag):
        root.remove(el)

# 2) ★ shapegroup + instance -> 普通 ply
#    Mitsuba 的 ply shape 本身支持 to_world,把 instance 的变换搬过去即可
groups = {}
for s in list(root.findall("shape")):
    if s.get("type") == "shapegroup":
        inner = s.find("shape")
        if inner is not None:
            groups[s.get("id")] = inner
        root.remove(s)

n_conv = 0
for s in list(root.findall("shape")):
    if s.get("type") != "instance":
        continue
    ref = s.find("ref")
    inner = groups.get(ref.get("id")) if ref is not None else None
    if inner is None:
        root.remove(s)
        continue
    new = ET.Element("shape", {"type": "ply", "id": s.get("id")})
    for child in inner:                     # filename / ref(bsdf) / 其他属性
        new.append(child)
    tr = s.find("transform")
    if tr is not None:
        new.append(tr)                      # 保留 instance 的位姿
    idx = list(root).index(s)
    root.remove(s)
    root.insert(idx, new)
    n_conv += 1

# 3) 剔除杂散几何体(Blender 默认 Cube 等)
base = os.path.dirname(SRC)
info = {}
for s in root.findall("shape"):
    fn_el = s.find("string[@name='filename']")
    if fn_el is None:
        continue
    b = ply_bounds(os.path.join(base, fn_el.get("value")))
    if b:
        info[s] = (fn_el.get("value"), b)

dropped = []
for s, (fn, (mn, mx, nv)) in list(info.items()):
    bn = os.path.basename(fn).lower()
    if bn in KEEP_BY_NAME:
        continue
    is_blosm = bn.startswith(BLOSM_PREFIX)
    tiny = max(mx - mn) < STRAY_MAX_ABS_M
    if (not is_blosm and tiny) or fn in DROP_BY_NAME:
        root.remove(s)
        dropped.append((fn, np.round((mn + mx) / 2, 1), np.round(mx - mn, 1)))

# 4) 重写材质引用(按三者联合匹配)
kept = list(root.findall("shape"))
used, seen_src = {}, {}
n_lift = 0
for s in kept:
    tokens = shape_tokens(s)
    new_id, itu = map_material(tokens)
    ref = s.find("ref")
    if ref is None:
        ref = ET.SubElement(s, "ref")
    ref.set("id", new_id)
    ref.set("name", "bsdf")
    used[new_id] = itu
    seen_src.setdefault(new_id, set()).add(tokens.strip()[:60])

    # 5) 贴地图层抬升,解除与地面 Plane(及彼此)的共面
    dz = Z_LIFT.get(new_id)
    if dz:
        # 在已有的 to_world 变换后追加一个平移;没有变换就新建一个
        tr = s.find("transform")
        if tr is None:
            tr = ET.SubElement(s, "transform", {"name": "to_world"})
        ET.SubElement(tr, "translate", {"z": f"{dz}"})
        n_lift += 1

# 6) 写 bsdf 定义(电磁参数固化进 XML)
for b in root.findall("bsdf"):
    root.remove(b)
insert_at = list(root).index(kept[0]) if kept else len(list(root))
for new_id, itu in used.items():
    if itu is None:                          # 自定义材质(水体)
        b = ET.Element("bsdf", {"type": "radio-material", "id": new_id,
                                "name": new_id})
        ET.SubElement(b, "float", {"name": "relative_permittivity",
                                   "value": f"{WATER_EPS_R}"})
        ET.SubElement(b, "float", {"name": "conductivity",
                                   "value": f"{WATER_SIGMA}"})
    else:
        b = ET.Element("bsdf", {"type": "itu-radio-material", "id": new_id,
                                "name": new_id})
        ET.SubElement(b, "string", {"name": "type", "value": itu})
    ET.SubElement(b, "float", {"name": "scattering_coefficient",
                               "value": f"{SCATTERING_COEFFICIENT}"})
    ET.SubElement(b, "float", {"name": "xpd_coefficient",
                               "value": f"{XPD_COEFFICIENT}"})
    ET.SubElement(b, "float", {"name": "thickness",
                               "value": f"{MAT_THICKNESS.get(new_id, DEFAULT_THICKNESS)}"})
    root.insert(insert_at, b)

ET.indent(tree, space="\t")
tree.write(DST, encoding="utf-8", xml_declaration=False)

print("=" * 72)
print(f"城市 {CITY}")
print(f"  源文件 {SRC}")
print(f"  已生成 {DST}")
print("=" * 72)
print(f"  instance -> 普通网格 : {n_conv} 个")
print(f"  剔除杂散几何体       : {len(dropped)} 个")
for fn, c, sz in dropped:
    print(f"      {fn}  中心{c}  尺寸{sz} m")
print(f"  贴地图层抬升(解共面) : {n_lift} 个  "
      + ", ".join(f"{k} +{v*100:.0f}cm" for k, v in Z_LIFT.items()))
print(f"  保留物体             : {len(kept)} 个")

print("\n材质映射(请逐条核对,**未命中的会落到默认立面材质**):")
for new_id, itu in used.items():
    kind = itu if itu else f"自定义 eps_r={WATER_EPS_R}, sigma={WATER_SIGMA}"
    print(f"  {new_id:<20} -> {kind}")
    for src in sorted(seen_src[new_id])[:6]:
        print(f"       {src}")
    if len(seen_src[new_id]) > 6:
        print(f"       … 共 {len(seen_src[new_id])} 种图层")
print(f"\n  散射系数 S={SCATTERING_COEFFICIENT}, "
      f"Kx={XPD_COEFFICIENT} 已固化进 XML")
print("  板厚: " + ", ".join(
    f"{k}={MAT_THICKNESS.get(k, DEFAULT_THICKNESS)}m" for k in used))
print(f"\n下一步:  python verify_scene.py {DST}")

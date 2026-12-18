# -*- coding: utf-8 -*-
"""
把 Blosm 导出的 Mitsuba 场景清理成 Sionna 兼容版

★ 在 Blender 里**不需要**改材质名 —— 本脚本按 Blosm 的原始材质名自动映射,
   避免手打 itu_ 名时的空格/.001 后缀错误。Blosm 里全部图层都可以勾上。

做五件事:
  1. 把道路/人行道的 shapegroup+instance **转换**为普通三角网格
     (Sionna 不支持实例;以前是直接删掉,现在改为保留并赋沥青材质 ——
      道路几何的价值不在遮挡,而在于能把路面与土壤地面分开赋材质)
  2. 剔除杂散几何体(Blender 默认立方体等遗留物)
  3. 按名字模式把每种 Blosm 材质映射到合适的 ITU 材质
  4. 把散射系数固化进 XML(默认为 0 时漫散射会**静默**产出 0 条路径)
  5. 打印所有遇到的材质名及其映射,便于核对与补充映射表

注意:bsdf 的 id **不能以 itu_ 开头** —— Sionna 的 process_xml 会对 itu_* 执行
bsdf.clear(),只保留 type/thickness/color,把 scattering_coefficient 丢掉。

【项目索引】
  所属    1. 场景构建(早期版本,只针对 NYC)
  论文    不直接使用;Paris1 场景由 clean_scene_city.py 生成
  输入    xml/NYC/NYC.xml(Blosm 导出的 Mitsuba 场景)
  输出    xml/NYC/NYC_sionna.xml
  依赖    无项目内依赖
  运行    python clean_scene.py      (路径写死在 SRC / DST)
  状态    已被 clean_scene_city.py 取代。主要缺陷:没有写墙体厚度(Sionna 默认
          0.1 m 会让穿墙径功率严重高估),杂物判据按相对场景尺寸,会误删巴黎的
          小块建筑网格,也没有处理贴地图层共面
"""
import os
import re
import numpy as np
import xml.etree.ElementTree as ET

SRC = r"E:\SionnaProjects\xml\NYC\NYC.xml"
DST = r"E:\SionnaProjects\xml\NYC\NYC_sionna.xml"

# ---- 固化进场景文件的电磁参数 ----
SCATTERING_COEFFICIENT = 0.3        # 正式研究需扫 0.1/0.3/0.5
XPD_COEFFICIENT = 0.1

# ---- 材质映射:按 Blosm 材质名的**子串**匹配(从上往下,首个命中生效)----
#  (匹配模式, 新bsdf_id, ITU类型)
MAT_RULES = [
    (r"road|path|footway|steps|pedestrian|service|highway",
     "asphalt", "asphalt_concrete"),          # 路面:沥青
    (r"water|river|sea|lake",
     "water", None),                          # 水体:用显式 eps/sigma(见下)
    (r"forest|tree|veget|grass|scrub|park|wood|green",
     "vegetation_ground", "medium_dry_ground"),  # 植被区:仅作地被材质,**不是**冠层衰减
    (r"ground|terrain|plane|soil",
     "ground", "medium_dry_ground"),          # 地面
    (r"roof",
     "roof", "concrete"),                     # 屋顶
    (r"wall|building|facade",
     "facade", "brick"),                      # 立面:曼哈顿多砖石
]
DEFAULT_MAT = ("facade", "brick")             # 未命中(含 Blosm 按颜色命名的)归入立面

# 水体:ITU 没有 water 类型,用显式复介电常数(数量级依 ITU-R P.527 微咸水)
WATER_EPS_R, WATER_SIGMA = 75.0, 2.0

# ---- 杂物剔除 ----
# 顶点数 < 100 且水平尺寸 < 全场景 5% 的网格视为杂物;DROP_BY_NAME 可按文件名强制删除
STRAY_MAX_VERTS, STRAY_MAX_FRAC = 100, 0.05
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
    v = np.frombuffer(raw[k + 11:k + 11 + nv * nprop * 4],
                      dtype="<f4").reshape(nv, nprop)[:, :3]
    return v.min(0), v.max(0), nv


def map_material(old_id):
    """Blosm 材质名 -> (新 bsdf id, ITU 类型 或 None 表示自定义)"""
    name = (old_id or "").lower()
    for pat, new_id, itu in MAT_RULES:
        if re.search(pat, name):
            return new_id, itu
    return DEFAULT_MAT


tree = ET.parse(SRC)
root = tree.getroot()

# 1) 去掉相机与点光源
for tag in ("sensor", "emitter"):
    for el in root.findall(tag):
        root.remove(el)

# 2) ★ 把 shapegroup + instance 转换为普通 ply(而非删除)
#    Mitsuba 的 ply shape 本身支持 to_world 变换,把 instance 的变换搬过去即可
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

# 3) 剔除杂散几何体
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
if info:
    all_min = np.min([b[0] for _, (_, b) in info.items()], axis=0)
    all_max = np.max([b[1] for _, (_, b) in info.items()], axis=0)
    # 场景最扁的轴就是竖直轴(城市场景水平跨度远大于楼高)
    vax = int(np.argmin(all_max - all_min))
    horiz = [i for i in range(3) if i != vax]
    big = max((all_max - all_min)[horiz])
    for s, (fn, (mn, mx, nv)) in list(info.items()):
        hs = (mx - mn)[horiz]
        if (max(hs) < big * STRAY_MAX_FRAC and nv < STRAY_MAX_VERTS) \
                or fn in DROP_BY_NAME:
            root.remove(s)
            dropped.append((fn, np.round((mn + mx) / 2, 1), np.round(mx - mn, 1)))

# 4) 重写材质引用
kept = list(root.findall("shape"))
used, seen_src = {}, {}
for s in kept:
    ref = s.find("ref")
    if ref is None:
        continue
    old = ref.get("id")
    new_id, itu = map_material(old)
    ref.set("id", new_id)
    ref.set("name", "bsdf")
    used[new_id] = itu
    seen_src.setdefault(new_id, set()).add(old)

# 5) 写 bsdf 定义(电磁参数固化进 XML)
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
    root.insert(insert_at, b)

ET.indent(tree, space="\t")
tree.write(DST, encoding="utf-8", xml_declaration=False)

print("已生成:", DST)
print(f"  instance -> 普通网格 : {n_conv} 个(道路/人行道已保留)")
print(f"  剔除杂散几何体       : {len(dropped)} 个")
for fn, c, sz in dropped:
    print(f"      {fn}  中心{c}  尺寸{sz} m")
print(f"  保留物体             : {len(kept)} 个")
print("\n材质映射(请核对,未命中的会归入默认立面材质):")
for new_id, itu in used.items():
    src = ", ".join(sorted(seen_src[new_id]))
    kind = itu if itu else f"自定义 eps_r={WATER_EPS_R}, sigma={WATER_SIGMA}"
    print(f"  {new_id:<20} <- {kind:<20}")
    print(f"      来自: {src[:110]}")
print(f"\n  散射系数 S={SCATTERING_COEFFICIENT}, Kx={XPD_COEFFICIENT} 已固化进 XML")

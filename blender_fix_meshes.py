# -*- coding: utf-8 -*-
"""
在 **Blender 的 Scripting 工作区**里运行(不是在命令行 python 里)。

修 mitsuba-blender 导出时的  "invalid normals!"  ——
Blosm 的面状图层(areas_pedestrian / 绿地 / 水体)在曲线转网格后常含:
  * 重复顶点 -> 零面积面 -> 法线是零向量 -> Mitsuba 拒收
  * 残留的自定义分离法线(custom split normals),数值可能为零
  * 游离的点和边(没有面),导出器也不喜欢

对场景里每个网格物体依次做:
  1. 清除自定义分离法线
  2. 按距离合并顶点(0.1 mm)
  3. 删除零面积面
  4. 删除游离边 / 游离点
  5. 重算法线朝外
最后打印哪些物体被动过、哪些仍然可疑。

用法:
  Blender 顶部切到 Scripting -> Open -> 选本文件 -> Run Script (Alt+P)

【项目索引】
  所属    1. 场景构建(Blender 导出前的修复,第一步)
  论文    不涉及
  输入    当前打开的 .blend 场景(Blosm 导入后)
  输出    就地修改所有网格物体;打印改动清单
  依赖    bpy、bmesh(Blender 自带 Python)
  上下游  若修完仍报 invalid normals,改用 blender_find_bad_meshes.py 删除问题物体
  注意    步骤 1 用 bpy.ops,需要把物体设为活动对象,所以必须在物体模式下运行;
          合并顶点会永久改变网格,运行前最好先存一份 .blend
  状态    已完成(Paris1 场景已导出)
"""
import bpy
import bmesh

MERGE_DIST = 1e-4        # 0.1 mm
MIN_FACE_AREA = 1e-9     # m^2,小于此视为退化面

# 先退回物体模式,否则 bmesh 写回会和编辑模式打架
if bpy.context.mode != "OBJECT":
    bpy.ops.object.mode_set(mode="OBJECT")

report = []
suspicious = []

for ob in list(bpy.data.objects):
    if ob.type != "MESH" or ob.data is None:
        continue
    me = ob.data
    n0 = (len(me.vertices), len(me.polygons))

    # 1) 清除自定义分离法线
    cleared = False
    if getattr(me, "has_custom_normals", False):
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        try:
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
            cleared = True
        except RuntimeError:
            pass

    bm = bmesh.new()
    bm.from_mesh(me)

    # 2) 合并重复顶点
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=MERGE_DIST)

    # 3) 删除零面积面
    degen = [f for f in bm.faces if f.calc_area() < MIN_FACE_AREA]
    if degen:
        bmesh.ops.delete(bm, geom=degen, context="FACES")

    # 4) 删除游离边 / 游离点
    le = [e for e in bm.edges if not e.link_faces]
    if le:
        bmesh.ops.delete(bm, geom=le, context="EDGES")
    lv = [v for v in bm.verts if not v.link_faces]
    if lv:
        bmesh.ops.delete(bm, geom=lv, context="VERTS")

    # 5) 重算法线朝外
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    bm.to_mesh(me)
    bm.free()
    me.update()

    n1 = (len(me.vertices), len(me.polygons))
    if cleared or n0 != n1:
        report.append((ob.name, n0, n1, len(degen), cleared))
    if n1[1] == 0:
        suspicious.append(ob.name)

print("=" * 76)
print("网格清理完成")
print("=" * 76)
if not report:
    print("  没有物体需要修改(说明问题不在退化面,见下方提示)")
for name, n0, n1, nd, cl in report:
    print("  %-52s 顶点 %6d->%-6d 面 %6d->%-6d %s%s"
          % (name[:52], n0[0], n1[0], n0[1], n1[1],
             "退化面%d " % nd if nd else "",
             "清自定义法线" if cl else ""))

print("\n处理物体数: %d / %d"
      % (len(report), sum(1 for o in bpy.data.objects if o.type == "MESH")))

if suspicious:
    print("\n★ 以下物体清理后**没有任何面**,导出前应删掉:")
    for n in suspicious:
        print("    " + n)
else:
    print("\n没有空物体。现在可以重新 File -> Export -> Mitsuba。")

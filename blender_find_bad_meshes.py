# -*- coding: utf-8 -*-
"""
在 **Blender 的 Text Editor** 里运行。

定位并删除导致 mitsuba-blender "invalid normals!" 的物体。

上一版查的是**多边形法线**,查错了地方 —— Mitsuba 的 BlenderMesh 插件读的是
**逐角法线(corner / loop normals)**。多边形法线正常、角法线为零向量是完全
可能的(自定义分离法线数据损坏时就是这样),所以 areas_pedestrian 被放过了。

本脚本在 evaluated mesh(导出器实际看到的那份)上检查三项:
  * 逐角法线长度 ~ 0   <- Mitsuba 就是在这里抛 invalid normals
  * 多边形法线长度 ~ 0
  * 网格一个面都没有

DELETE_BAD = True 时直接删除问题物体。这些面状图层(人行广场多边形等)
对射线追踪贡献极小 —— 路面已由 roads_* 图层覆盖 —— 而且 Mitsuba 本来
就拒收它们,删掉不损失任何可用信息。

【项目索引】
  所属    1. 场景构建(Blender 导出前的修复,第二步)
  论文    不涉及
  输入    当前打开的 .blend 场景(Blosm 导入后)
  输出    直接修改 Blender 场景(删除问题物体);打印清单
  依赖    bpy、numpy(Blender 自带 Python)
  运行    Blender -> Scripting -> Text Editor 打开本文件 -> Run Script;
          反复运行直到不再报问题物体,再 File -> Export -> Mitsuba
  上下游  先跑 blender_fix_meshes.py 修可修的;仍报 invalid normals 的用本脚本删除;
          之后导出,再用 clean_scene_city.py 清理 XML
  状态    已完成(Paris1 场景已导出)
"""
import bpy
import numpy as np

DELETE_BAD = True       # False 时只列出,不删除
EPS = 1e-6              # 法线长度小于此视为零向量

# evaluated depsgraph:修改器(modifier)作用之后的网格,也就是导出器实际拿到的那份
dg = bpy.context.evaluated_depsgraph_get()

rows, bad_objs = [], []     # rows 用于打印;bad_objs 是待删除的物体
for ob in list(bpy.data.objects):
    if ob.type != "MESH":
        continue
    try:
        eo = ob.evaluated_get(dg)
        me = eo.to_mesh()
    except Exception as e:
        rows.append((ob.name, "-", "-", "-", "to_mesh 失败: %s" % e))
        bad_objs.append(ob)
        continue

    npoly, nloop = len(me.polygons), len(me.loops)
    if npoly == 0:
        rows.append((ob.name, 0, "-", "-", "没有面"))
        bad_objs.append(ob)
        eo.to_mesh_clear()
        continue

    # --- 逐角法线:Mitsuba 真正读的东西 ---
    n_zero_corner, note = 0, ""
    try:
        cn = np.empty(nloop * 3, dtype=np.float32)
        me.corner_normals.foreach_get("vector", cn)
        cl = np.linalg.norm(cn.reshape(nloop, 3), axis=1)
        n_zero_corner = int((cl < EPS).sum())
    except Exception as e:
        note = "角法线读取失败: %s" % type(e).__name__

    # --- 多边形法线 ---
    pn = np.empty(npoly * 3, dtype=np.float32)
    me.polygons.foreach_get("normal", pn)
    n_zero_poly = int((np.linalg.norm(pn.reshape(npoly, 3), axis=1) < EPS).sum())

    if ob.modifiers:
        note = (note + " ") if note else ""
        note += "挂着 %d 个修改器" % len(ob.modifiers)
    eo.to_mesh_clear()

    if n_zero_corner or n_zero_poly or note.startswith("角法线"):
        bad_objs.append(ob)
        rows.append((ob.name, npoly, n_zero_corner, n_zero_poly, note))

print("=" * 90)
print("evaluated mesh 检查(= 导出器看到的数据)")
print("=" * 90)
if not rows:
    print("  没找到零法线 —— 说明问题另有原因,请把这条输出告诉我。")
else:
    print("  %-46s %8s %10s %10s  %s"
          % ("物体", "面数", "零角法线", "零面法线", "备注"))
    for name, npoly, zc, zp, note in rows:
        print("  %-46s %8s %10s %10s  %s"
              % (name[:46], npoly, zc, zp, note))

print("\n问题物体 %d 个 / 网格物体 %d 个"
      % (len(bad_objs),
         sum(1 for o in bpy.data.objects if o.type == "MESH")))

if DELETE_BAD and bad_objs:
    names = [o.name for o in bad_objs]
    for o in bad_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    print("\n已删除 %d 个:" % len(names))
    for n in names:
        print("    " + n)
    print("\n现在重新 File -> Export -> Mitsuba。")
    print("若又报另一个物体,再跑一次本脚本即可(逐轮收敛)。")

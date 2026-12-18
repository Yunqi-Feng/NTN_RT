# Sionna RT 场景渲染示例(慕尼黑内置场景)
# 注意:本机驱动 596.08 的 OptiX 缓存有 bug,已通过环境变量 OPTIX_CACHE_MAXSIZE=0 规避
import sionna.rt
from sionna.rt import load_scene, Camera

scene = load_scene(sionna.rt.scene.munich)   # 换成自己的 "路径/scene.xml" 即可用 OSM 场景

# 脚本模式下不能用 camera="preview",需自建相机
cam = Camera(position=[-250, 250, 150], look_at=[-15, 30, 28])
scene.render_to_file(camera=cam, filename="scene.png", resolution=[650, 500])
print("已保存 scene.png")

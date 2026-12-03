# 方山校园 3D 模型同步产物

| 文件 | 用途 |
|---|---|
| `campus_textured.glb` | 正式 3D 交互系统默认材质版。 |
| `campus_geometry.glb` | 同轮廓几何检查版；交互入口可用 `?model=geometry`。 |
| `campus_layout.glb` | 同轮廓轻量布局版；交互入口可用 `?model=layout`。 |
| `synced_scene_report.json` | 三份 GLB 的场景来源版本与完整性校验值。 |

三份 GLB 的建筑和环境形体与 `docs/离线预览.html` 使用同一套场景。正式网站优先使用 WebGL；不能启用时在同一页嵌入轻量离线模型，仍可缩放、平移、选宿舍和漫游。

修改场景后在云端运行：

```bash
python scripts/sync_scene_catalog.py
node scripts/build_synced_scene.mjs
python scripts/verify_synced_scene.py
```

`data/dorm_shapes.json` 管理宿舍位置和确证楼层；未核实层数为 `null`。旧的 CSV 布局及旧版建模脚本仅供历史参考，与当前的 GLB 生成分开。所有模型均为教学示意，非测绘或导航数据。未提交公开发布前，本地修改不影响线上站点。

Windows 本地查看：在仓库内执行 `python scripts/open_campus.py --open`，只启动本机预览，不重新生成模型。

## 상자·소품·기계 모델을 한 장에 줄 세워 찍는다(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_props.tscn -- --out=/경로 [--only=container|prop|machine|resource] [--ids=a,b] [--yaw=-28] [--cols=7] [--empty]
extends Node3D

const TILE := 2.3

var out_dir := "user://captures"
var only := "container"
var ids: PackedStringArray = []
var yaw := -28.0
var cols := 7
var empty := false


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out_dir = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7)
		elif a.begins_with("--ids="):
			ids = a.substr(6).split(",")
		elif a.begins_with("--yaw="):
			yaw = float(a.substr(6))
		elif a.begins_with("--cols="):
			cols = int(a.substr(7))
		elif a == "--empty":
			empty = true
	_light()
	ModelLibrary.validate()
	var list := _models()
	var i := 0
	for id: String in list:
		var parts: Array = list[id]
		if parts.is_empty() or not (ids.is_empty() or ids.has(id)):
			continue
		var holder := Node3D.new()
		var size := ModelLibrary.parts_aabb(parts).size
		var s := minf(1.0, 1.9 / maxf(size.x, maxf(size.y, size.z)))
		holder.position = Vector3((i % cols) * TILE, 0, (i / cols) * TILE * 1.5)
		holder.rotation_degrees.y = yaw
		holder.scale = Vector3.ONE * s
		add_child(holder)
		for p: Dictionary in parts:
			var mi := MeshInstance3D.new()
			mi.mesh = p["mesh"]
			mi.transform = p["xform"]
			mi.material_override = p.get("material")
			holder.add_child(mi)
		var label := Label3D.new()
		label.text = id
		label.font_size = 34
		label.position = holder.position + Vector3(0, 0.02, 1.35)
		label.rotation_degrees.x = -50
		add_child(label)
		i += 1
	var rows := ceili(float(i) / cols)
	var cam := Camera3D.new()
	cam.projection = Camera3D.PROJECTION_ORTHOGONAL
	var mid := Vector3((cols - 1) * TILE * 0.5, 0.5, (rows - 1) * TILE * 0.75)
	var view := get_viewport().get_visible_rect().size
	cam.size = maxf(cols * TILE * view.y / view.x, rows * TILE * 1.5 * 0.75 + 1.2)
	cam.position = mid + Vector3(0, 24, 24)
	add_child(cam)
	cam.look_at(mid)
	for f in 6:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/props_%s.png" % [out_dir, only])
	get_tree().quit()


func _models() -> Dictionary:
	var out := {}
	match only:
		"container":
			for k: String in ModelLibrary.cfg.get("containers", {}):
				if not LootDB.has_container(k):
					continue
				out[k] = ModelLibrary.container_parts(k, LootDB.container_def(k)["size"], empty)
		"prop":
			for k: String in ModelLibrary.cfg.get("props", {}):
				out[k] = ModelLibrary.prop_parts(k)
		"resource":
			for k: String in ["scrap", "rock"]:
				var shapes := ModelLibrary.resource_variants(k)
				for i in shapes.size():
					out["%s%d" % [k, i]] = shapes[i]
		"machine":
			for k: String in ["workbench", "campfire", "rain_collector"]:
				out[k] = ModelLibrary.machine_parts(k)
	return out


func _light() -> void:
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	var sky := Sky.new()
	sky.sky_material = ProceduralSkyMaterial.new()
	env.environment.background_mode = Environment.BG_SKY
	env.environment.sky = sky
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.environment.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50, -35, 0)
	sun.shadow_enabled = true
	add_child(sun)
	var ground := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(120, 120)
	pm.material = SurfaceMaterials.get_material("concrete_floor")
	ground.mesh = pm
	add_child(ground)

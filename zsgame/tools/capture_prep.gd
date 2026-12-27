## 미리 만든 모델(assets/models/drop·outer·power·farm·gunparts, assets/prep/held)을 칸칸이 찍는다(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_prep.tscn -- --out=그림.png [--ids=a,b] [--yaw=-30,150] [--pitch=18] [--tile=300] [--cols=6]
extends Node

const DIRS := ["res://assets/models/drop/", "res://assets/models/outer/", "res://assets/models/power/", "res://assets/models/farm/", "res://assets/models/gunparts/", "res://assets/prep/held/"]

var opt := {"out": "/tmp/prep.png", "ids": "", "yaw": "-30,150", "pitch": "18", "tile": "300", "cols": "6"}


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=")
		if kv.size() == 2:
			opt[kv[0]] = kv[1]
	var tile := int(opt["tile"])
	var ids: PackedStringArray = str(opt["ids"]).split(",", false)
	var shots: Array = []
	for d: String in DIRS:
		for f in ResourceLoader.list_directory(d):
			if f.ends_with(".res") and (ids.is_empty() or ids.has(f.get_basename())):
				for y in str(opt["yaw"]).split(","):
					shots.append([d + f, float(y)])
	var vp := SubViewport.new()
	vp.size = Vector2i(tile, tile)
	vp.own_world_3d = true
	vp.msaa_3d = Viewport.MSAA_4X
	vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	add_child(vp)
	var we := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.52, 0.58, 0.62)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.75, 0.8, 0.9)
	env.ambient_light_energy = 0.55
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	we.environment = env
	vp.add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-46, -32, 0)
	sun.light_energy = 1.1
	sun.shadow_enabled = true
	vp.add_child(sun)
	var cam := Camera3D.new()
	cam.fov = 28.0
	vp.add_child(cam)
	var mi := MeshInstance3D.new()
	vp.add_child(mi)
	var cols := int(opt["cols"])
	var sheet := Image.create(cols * tile, ceili(shots.size() / float(cols)) * tile, false, Image.FORMAT_RGB8)
	for i in shots.size():
		mi.mesh = load(shots[i][0])
		var box := mi.mesh.get_aabb()
		var r := box.size.length() * 0.5
		var dir := Basis.from_euler(Vector3(deg_to_rad(-float(opt["pitch"])), deg_to_rad(shots[i][1]), 0)) * Vector3.BACK
		var dist := r / sin(deg_to_rad(14.0)) * 0.92
		cam.near = maxf(0.001, dist - r * 2.0)
		cam.far = dist + r * 3.0
		sun.directional_shadow_max_distance = dist + r * 2.0
		cam.look_at_from_position(box.get_center() + dir * dist, box.get_center())
		for k in 3:
			await RenderingServer.frame_post_draw
		var img := vp.get_texture().get_image()
		img.convert(Image.FORMAT_RGB8)
		sheet.blit_rect(img, Rect2i(0, 0, tile, tile), Vector2i(i % cols, i / cols) * tile)
	sheet.save_png(opt["out"])
	print("찍음 ", shots.size())
	get_tree().quit()

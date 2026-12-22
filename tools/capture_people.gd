## 사람·좀비 모델 확인용 캡처(개발용): 모델이나 동작을 한 줄로 세워 찍는다.
## 실행: godot --path . res://tools/capture_people.tscn -- --out=/경로 --shots="이름:모델[@동작[@비율[@각도[@든 도구]]]],…;이름2:…" [--view=body|face|side]
extends Node3D


func _ready() -> void:
	var opt := {"out": "user://", "shots": "", "view": "body"}
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=", true, 1)
		if kv.size() == 2:
			opt[kv[0]] = kv[1]
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color(0.5, 0.54, 0.57)
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color(0.8, 0.85, 0.9)
	env.environment.ambient_light_energy = 0.55
	env.environment.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation = Vector3(-0.7, PI - 0.6, 0)
	sun.shadow_enabled = true
	add_child(sun)
	var floor_mi := FacilityNodes.box_mesh(Vector3(30, 0.1, 30), Vector3(0, -0.05, 0), SurfaceMaterials.get_material("concrete"))
	add_child(floor_mi)
	var cam := Camera3D.new()
	add_child(cam)
	for shot: String in str(opt["shots"]).split(";", false):
		var holder := Node3D.new()
		add_child(holder)
		var items := shot.get_slice(":", 1).split(",", false)
		var gap := 0.42 if opt["view"] == "face" else 1.15
		for i in items.size():
			var f := items[i].split("@")
			_one(holder, f, Vector3((items.size() - 1) * 0.5 * gap - i * gap, 0, 0))
		var wide := items.size() * gap
		var ratio := float(get_viewport().get_visible_rect().size.x) / get_viewport().get_visible_rect().size.y
		cam.fov = 25.0
		var h := maxf(0.42 if opt["view"] == "face" else 2.3, wide / ratio)
		var y := 1.62 if opt["view"] == "face" else 0.98
		cam.position = Vector3(0, y + (0.0 if opt["view"] == "face" else 0.25), -h * 0.5 / tan(deg_to_rad(12.5)) - 0.1)
		cam.look_at(Vector3(0, y, 0))
		for i in 4:
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_jpg(str(opt["out"]) + "/people_%s.jpg" % shot.get_slice(":", 0), 0.9)
		print("shot ", shot.get_slice(":", 0))
		holder.queue_free()
	get_tree().quit()


## f = [모델, 동작, 비율, 각도]. 모델이 "z:종류"면 게임이 만드는 그대로(장식 포함).
func _one(parent: Node3D, f: PackedStringArray, at: Vector3) -> void:
	var yaw := deg_to_rad(float(f[3]) if f.size() > 3 else 20.0)
	var action := f[1] if f.size() > 1 and f[1] != "" else ""
	var t := float(f[2]) if f.size() > 2 and f[2] != "" else 0.0
	var m := {}
	var h := Node3D.new()
	parent.add_child(h)
	h.position = at
	h.rotation.y = yaw
	if f[0].begins_with("z/"):
		m = ModelLibrary.make_zombie_model(f[0].substr(2))
		h.scale = Vector3.ONE * float(ZombieDB.get_type(f[0].substr(2)).get("scale", 1.0))
	elif f[0].begins_with("s/"):
		m = ModelLibrary.make_scientist_model(f[0].substr(2))
	elif f[0].begins_with("p/"):
		m = ModelLibrary.make_survivor_model(f[0].substr(2))
	else:
		m = People.make(f[0], 1.8)
	h.add_child(m["root"])
	if f.size() > 4:
		People.give(m["skeleton"], f[4], "tool")
	if f[0].begins_with("z/"):
		ModelLibrary.attach_zombie_parts(f[0].substr(2), m["root"], m["mesh"], m["skeleton"])
	(m["mesh"] as MeshInstance3D).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
	if action != "":
		var ap: AnimationPlayer = m["player"]
		ap.play(action)
		ap.advance(ap.get_animation(action).length * t)

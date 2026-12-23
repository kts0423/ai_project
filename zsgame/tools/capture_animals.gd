## 동물 모델 확인용 캡처(개발용): 동작의 여러 순간을 한 줄로 세워 찍는다.
## 실행: godot --path . res://tools/capture_animals.tscn -- --out=/경로 --shots="이름:모델@동작@비율@각도,…;…"
extends Node3D


func _ready() -> void:
	var opt := {"out": "user://", "shots": "", "y": ""}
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
	add_child(FacilityNodes.box_mesh(Vector3(60, 0.1, 60), Vector3(0, -0.05, 0), SurfaceMaterials.get_material("concrete")))
	var cam := Camera3D.new()
	cam.fov = 45.0
	add_child(cam)
	for shot: String in str(opt["shots"]).split(";", false):
		var holder := Node3D.new()
		add_child(holder)
		var items := shot.get_slice(":", 1).split(",", false)
		var x := 0.0
		var tall := 0.0
		var nodes: Array[Node3D] = []
		for it in items:
			var f := it.split("@")
			var m := Beasts.make(f[0])
			var root: Node3D = m["root"]
			var h := Node3D.new()
			holder.add_child(h)
			h.add_child(root)
			var yaw := deg_to_rad(float(f[3]) if f.size() > 3 else 65.0)
			h.rotation.y = yaw
			(m["mesh"] as MeshInstance3D).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
			if f.size() > 1 and f[1] != "":
				var ap: AnimationPlayer = m["player"]
				ap.play(f[1])
				ap.advance(ap.get_animation(f[1]).length * float(f[2]) + 0.0001)
			if opt.get("fur", "high") != "off":
				(m["mesh"] as MeshInstance3D).material_overlay = Beasts.fur_material(f[0], opt.get("fur", "high"))
			var box := (m["mesh"] as MeshInstance3D).mesh.get_aabb()
			var w := absf(sin(yaw)) * box.size.z + absf(cos(yaw)) * box.size.x
			tall = maxf(tall, box.size.y)
			h.position.x = -(x + w * 0.55)
			x += w * 1.1
			nodes.append(h)
		for h in nodes:
			h.position.x += x * 0.5
		var ratio := get_viewport().get_visible_rect().size.aspect()
		var high := maxf(tall * 1.25, x / ratio)
		var y := tall * 0.5
		cam.position = Vector3(0, y + high * 0.25, -high * 0.5 / tan(deg_to_rad(22.5)) - 0.3)
		cam.look_at(Vector3(0, y, 0))
		for i in 4:
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_jpg(str(opt["out"]) + "/animals_%s.jpg" % shot.get_slice(":", 0), 0.9)
		print("shot ", shot.get_slice(":", 0))
		holder.queue_free()
	get_tree().quit()

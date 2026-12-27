## 기지 식구의 새 동작·물건 확인용 캡처(개발용): 동작마다 한 줄, 시간을 나눠 다섯 순간.
## 실행: godot --path . --resolution 1200x500 res://tools/capture_crew_prep.tscn -- --out=/경로 [--only=동작,…] [--yaw=도]
extends Node3D

const HELD := {"work_sweep": ["broom", "tool"], "work_water": ["watering_can", "tool"], "rifle_reload": ["rifle", "rifle"], "pistol_reload": ["pistol", "pistol"], "work_chop": ["stone_axe", "tool"]}
const CLIPS := ["work_sweep", "work_water", "work_sit", "work_downed", "rifle_reload", "pistol_reload"]
const SHOTS := 5


func _ready() -> void:
	var out := "/tmp/cap"
	var only := PackedStringArray(CLIPS)
	var yaw := 35.0
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
		elif a.begins_with("--yaw="):
			yaw = float(a.substr(6))
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color(0.5, 0.54, 0.57)
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color(0.8, 0.85, 0.9)
	env.environment.ambient_light_energy = 0.55
	add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation = Vector3(-0.7, PI - 0.6, 0)
	sun.shadow_enabled = true
	add_child(sun)
	add_child(FacilityNodes.box_mesh(Vector3(30, 0.1, 30), Vector3(0, -0.05, 0), SurfaceMaterials.get_material("concrete")))
	var cam := Camera3D.new()
	cam.fov = 25.0
	add_child(cam)
	cam.position = Vector3(0, 1.5, -7.0)
	cam.look_at(Vector3(0, 0.85, 0))
	for clip: String in only:
		var row := Node3D.new()
		add_child(row)
		for i in SHOTS:
			var m := People.make(["lis", "matt", "sam"][only.find(clip) % 3], 1.76)
			var h := Node3D.new()
			row.add_child(h)
			h.position.x = (SHOTS - 1) * 0.55 - i * 1.1
			h.rotation.y = deg_to_rad(yaw)
			h.add_child(m["root"])
			if clip == "work_sit":
				h.add_child(FacilityNodes.box_mesh(Vector3(0.42, 0.44, 0.42), Vector3(0, 0.22, 0.05), SurfaceMaterials.get_material("planks")))
			var ap: AnimationPlayer = m["player"]
			ap.play(clip)
			ap.advance(0.0)
			ap.advance(ap.current_animation_length * i / SHOTS)
			_give(m["skeleton"], clip)
		for i in 4:
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_jpg("%s/crew_%s.jpg" % [out, clip], 0.9)
		print("shot ", clip)
		row.queue_free()
	get_tree().quit()


func _give(skel: Skeleton3D, clip: String) -> void:
	if not HELD.has(clip):
		return
	var item: String = HELD[clip][0]
	if not ModelLibrary.held_parts(item).is_empty():
		People.give(skel, item, HELD[clip][1])
		return
	var bone := BoneAttachment3D.new()
	bone.bone_name = "Hand.R"
	skel.add_child(bone)
	var mi := MeshInstance3D.new()
	mi.mesh = load("res://assets/prep/held/%s.res" % item)
	mi.transform = People.TOOL_GRIP
	bone.add_child(mi)

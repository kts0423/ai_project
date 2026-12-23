## 무장 과학자 화면 확인용 캡처(개발용, 게임에 포함 안 됨): 종류별 앞·옆모습과 동작.
## 실행: godot --path . res://tools/capture_scientists.tscn -- --out=/경로
extends Node3D

var out := "user://"


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color(0.45, 0.5, 0.54)
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color(0.8, 0.85, 0.9)
	env.environment.ambient_light_energy = 0.7
	add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation = Vector3(-0.8, 0.5, 0)
	add_child(sun)
	var cam := Camera3D.new()
	cam.fov = 38.0
	add_child(cam)
	cam.position = Vector3(0, 1.25, -5.6)
	cam.look_at(Vector3(0, 1.0, 0))
	var types := ScientistDB.types().keys()
	for i in types.size():
		_pose(types[i], Vector3(3.3 - i * 0.95, 0, 0), 0.35, "idle", 0.3)
	_pose(types[0], Vector3(-0.8, 0, 0), PI * 0.5, "walk", 0.4)
	_pose(types[2], Vector3(-1.9, 0, 0), PI * 0.5, "run", 0.3)
	_pose(types[0], Vector3(-2.9, 0, 0), PI * 0.35, "crouch", 0.18)
	_pose(types[1], Vector3(-3.7, 0, 0), PI * 0.35, "crouch", 0.8)
	for i in 6:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png(out + "/scientists_lineup.png")
	print("shot")
	get_tree().quit()


func _pose(type_id: String, at: Vector3, yaw: float, action: String, t: float) -> void:
	var m := ModelLibrary.make_scientist_model(type_id)
	var holder := Node3D.new()
	add_child(holder)
	holder.position = at
	holder.rotation.y = yaw
	holder.add_child(m["root"])
	var ap: AnimationPlayer = m["player"]
	ap.play(m["anims"][action])
	ap.advance(ap.get_animation(m["anims"][action]).length * t if action != "crouch" else t)
	print(action, " ", ap.get_animation(m["anims"][action]).length)

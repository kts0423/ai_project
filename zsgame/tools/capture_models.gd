## 모델 줄 세우기 캡처(개발용, 게임에 포함 안 됨): 폴더의 모델들을 격자로 놓고 찍는다.
## 실행: godot --path . res://tools/capture_models.tscn -- --dir=res://assets/models/quaternius_nature/ --match=Tree --out=/경로 [--name=파일이름] [--scale=1.0] [--yaw=도]
extends Node3D

var out_dir := "user://captures"
var dir := "res://assets/models/quaternius_nature/"
var name_filter := ""
var shot_name := "models"
var model_scale := 1.0
var model_yaw := 0.0


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--dir="):
			dir = arg.substr(6)
		elif arg.begins_with("--match="):
			name_filter = arg.substr(8)
		elif arg.begins_with("--name="):
			shot_name = arg.substr(7)
		elif arg.begins_with("--scale="):
			model_scale = float(arg.substr(8))
		elif arg.begins_with("--yaw="):
			model_yaw = float(arg.substr(6))
	DirAccess.make_dir_recursive_absolute(out_dir)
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
	pm.size = Vector2(80, 80)
	var gm := StandardMaterial3D.new()
	gm.albedo_color = Color("6f7a3e")
	pm.material = gm
	ground.mesh = pm
	add_child(ground)
	var files: Array[String] = []
	for f in DirAccess.get_files_at(dir):
		if (f.ends_with(".fbx") or f.ends_with(".glb") or f.ends_with(".gltf")) and (name_filter == "" or f.contains(name_filter)):
			files.append(f)
	files.sort()
	var cols := ceili(sqrt(files.size() * 2.0))
	var spacing := 2.6 * model_scale
	for i in files.size():
		var inst: Node3D = (load(dir + files[i]) as PackedScene).instantiate()
		for mi: MeshInstance3D in inst.find_children("*", "MeshInstance3D", true, false):
			if mi.mesh.surface_get_material(0) == null:
				mi.material_override = ModelLibrary.vertex_color_material()
		inst.scale = Vector3.ONE * model_scale
		inst.rotation_degrees.y = model_yaw
		var row := i / cols
		var col := i % cols
		inst.position = Vector3((col - (cols - 1) / 2.0) * spacing, 0, -row * spacing * 1.2)
		add_child(inst)
	var rows := ceili(files.size() / float(cols))
	var cam := Camera3D.new()
	var w := cols * spacing
	cam.position = Vector3(0, w * 0.18, w * 0.42 + 2.0)
	add_child(cam)
	cam.look_at(Vector3(0, 1.2 * model_scale, -rows * spacing * 0.5))
	cam.current = true
	print("files: ", files)
	for i in 8:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, shot_name])
	print("shot ", shot_name)
	get_tree().quit(0)

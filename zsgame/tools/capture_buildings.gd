## 건물 외형 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . res://tools/capture_buildings.tscn -- --out=/경로
## 종류별 건물을 평평한 바닥 위에 같은 빛으로 놓고 앞·뒤를 찍는다(실제 월드 모습은 capture_town).
extends Node3D

var out_dir := "user://captures"
var cam: Camera3D


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	var sky := Sky.new()
	sky.sky_material = ProceduralSkyMaterial.new()
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation = Vector3(deg_to_rad(-40), deg_to_rad(-35), 0)
	sun.shadow_enabled = true
	add_child(sun)
	var ground := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(2000, 2000)
	ground.mesh = pm
	var gm := StandardMaterial3D.new()
	gm.albedo_color = Color(0.32, 0.38, 0.26)
	ground.material_override = gm
	add_child(ground)
	cam = Camera3D.new()
	cam.fov = 60
	add_child(cam)
	cam.current = true
	var bcfg: Dictionary = DataFiles.load_dict("res://data/buildings.json")
	var shots := [
		["house", 1, Vector3(-7, 2.2, 9), "front"], ["house", 2, Vector3(7, 2.4, 9.5), "front"], ["house", 3, Vector3(-9, 2.0, -8), "back"],
		["store", 1, Vector3(-8, 2.4, 11), "front"], ["store", 2, Vector3(10, 3.0, -9), "back"],
		["garage", 1, Vector3(-6, 2.0, 9), "front"], ["shed", 1, Vector3(-5, 1.8, 7), "front"], ["ruin", 1, Vector3(-6, 5.0, 8), "front"],
	]
	var x := 0.0
	for s: Array in shots:
		var t: Dictionary = bcfg["types"][s[0]]
		var origin := Vector3(x, 0, 0)
		var b := BuildingGen.build({"type": s[0], "seed": s[1], "yaw": 0.0, "origin": origin}, t, "cap")
		var chunk := TerrainChunk.new()
		add_child(chunk)
		chunk._build_building(b, {})
		ground.position = Vector3(origin.x, 0, 0)
		cam.global_position = origin + (s[2] as Vector3)
		cam.look_at(origin + Vector3(0, 1.4, 0))
		for i in 6:
			await RenderingServer.frame_post_draw
		_save("bd_%s_%d_%s" % [s[0], s[1], s[3]])
		chunk.queue_free()
		x += 60.0
	get_tree().quit()


func _save(name_: String) -> void:
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_dir.path_join(name_ + ".png"))
	print("[bd] saved ", name_)

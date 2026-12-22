extends Node3D
## 버려진 차량 가까이 찍기.
## 실행: godot --path . res://tools/capture_vehicles.tscn -- --out=/경로 [--ids=a,b] [--back] [--empty]

const KINDS := ["car_pickup", "car_truck", "army_truck", "army_pickup"]


func _ready() -> void:
	var out := "/tmp/cap"
	var ids := PackedStringArray(KINDS)
	var back := false
	var empty := false
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--ids="):
			ids = a.substr(6).split(",")
		elif a == "--back":
			back = true
		elif a == "--empty":
			empty = true
	var we := WorldEnvironment.new()
	we.environment = Environment.new()
	we.environment.background_mode = Environment.BG_SKY
	we.environment.sky = Sky.new()
	we.environment.sky.sky_material = ProceduralSkyMaterial.new()
	we.environment.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	we.environment.ambient_light_energy = 0.6
	add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-42, 35 if not back else 215, 0)
	sun.light_energy = 1.1
	sun.shadow_enabled = true
	add_child(sun)
	var ground := MeshInstance3D.new()
	ground.mesh = PlaneMesh.new()
	(ground.mesh as PlaneMesh).size = Vector2(60, 60)
	ground.material_override = SurfaceMaterials.road_material()
	add_child(ground)
	var cam := Camera3D.new()
	cam.fov = 34
	add_child(cam)
	cam.make_current()
	for id in ids:
		var def: Dictionary = LootDB.container_def(id)
		var size: Vector3 = def["size"]
		var holder := Node3D.new()
		add_child(holder)
		for p: Dictionary in ModelLibrary.container_parts(id, size, empty):
			var mi := MeshInstance3D.new()
			mi.mesh = p["mesh"]
			mi.transform = p["xform"]
			mi.material_override = p["material"]
			holder.add_child(mi)
		cam.position = Vector3(5.2, 2.1, -6.0 if back else 6.0)
		cam.look_at(Vector3(0, 1.05, 0))
		for i in 6:
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_jpg("%s/veh_%s%s.jpg" % [out, id, "_b" if back else ""], 0.92)
		holder.free()
	get_tree().quit()

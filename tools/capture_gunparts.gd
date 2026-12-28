## 부착물을 총에 얹은 모습을 확인한다(개발용, 게임에 포함 안 됨). 자리는 tools/art/build_gunparts.gd의 MOUNTS.
## 실행: godot --path . res://tools/capture_gunparts.tscn -- --out=그림.png
extends Node

const PARTS := "res://assets/models/gunparts/"
const KIT := preload("res://tools/art/build_gunparts.gd")
const TILE := Vector2i(640, 300)


func _ready() -> void:
	var out := "/tmp/gunparts.png"
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
	var vp := SubViewport.new()
	vp.size = TILE
	vp.own_world_3d = true
	vp.msaa_3d = Viewport.MSAA_4X
	vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	add_child(vp)
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.6, 0.65, 0.68)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.8, 0.85, 0.9)
	env.ambient_light_energy = 0.7
	var we := WorldEnvironment.new()
	we.environment = env
	vp.add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-40, 60, 0)
	vp.add_child(sun)
	var cam := Camera3D.new()
	cam.fov = 20.0
	cam.near = 0.01
	vp.add_child(cam)
	var shots: Array = []
	for g: String in KIT.MOUNTS:
		var sights: Array = (KIT.MOUNTS[g] as Dictionary).keys().filter(func(k: String) -> bool: return k.begins_with("sight"))
		for s: String in (sights if not sights.is_empty() else [""]):
			shots.append([g, s])
	shots.append(["crossbow", "cocked"])
	var sheet := Image.create(TILE.x * 2, TILE.y * ceili(shots.size() / 2.0), false, Image.FORMAT_RGB8)
	for i in shots.size():
		var g: String = shots[i][0]
		var root := Node3D.new()
		vp.add_child(root)
		if g == "crossbow":
			_add(root, load(PARTS + "crossbow_body.res"), Transform3D.IDENTITY)
			var cocked: bool = shots[i][1] == "cocked"
			_add(root, load(PARTS + "crossbow_bow_%d.res" % (CrossbowView.STEPS if cocked else 0)), Transform3D.IDENTITY)
			_add(root, load("res://assets/prep/held/bolt_iron.res"), Transform3D(Basis(), Vector3(0, KIT.RAIL + 0.005, KIT.string_z(1.0 if cocked else 0.0) - 0.004)))
		else:
			_add(root, load("res://assets/models/held/%s.res" % g), Transform3D.IDENTITY)
			if ResourceLoader.exists(PARTS + "mag_%s.res" % g):
				_add(root, load(PARTS + "mag_%s.res" % g), Transform3D.IDENTITY)
		for part: String in KIT.MOUNTS[g]:
			if not part.begins_with("sight") or part == shots[i][1]:
				var m: Array = KIT.MOUNTS[g][part]
				_add(root, load(PARTS + part + ".res"), Transform3D(Basis.from_scale(Vector3.ONE * float(m[3])), Vector3(m[0], m[1], m[2])))
		var box := AABB()
		for c: MeshInstance3D in root.get_children():
			box = box.merge(c.transform * c.mesh.get_aabb())
		var dir := (Vector3(-1, 0.28, -0.32) if g != "crossbow" else Vector3(-0.8, 0.75, -0.5)).normalized()
		cam.look_at_from_position(box.get_center() + dir * maxf(box.size.z, box.size.x * 1.3) * 1.62, box.get_center())
		for k in 3:
			await RenderingServer.frame_post_draw
		var img := vp.get_texture().get_image()
		img.convert(Image.FORMAT_RGB8)
		sheet.blit_rect(img, Rect2i(Vector2i.ZERO, TILE), Vector2i(i % 2, i / 2) * TILE)
		root.free()
	sheet.save_png(out)
	print("찍음 ", shots.size())
	get_tree().quit()


func _add(root: Node3D, mesh: Mesh, xf: Transform3D) -> void:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.transform = xf
	root.add_child(mi)

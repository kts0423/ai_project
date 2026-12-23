## 먼 나무 그림(assets/textures/nature/tree_far.png) 굽기(개발용): 나무 모양마다 앞에서 본 모습을 그늘 없이 그려 칸에 담는다.
## data/models.json의 나무나 TreeMesh를 바꾸면 다시 실행: godot --path . res://tools/art/bake_tree_cards.tscn
extends Node

const CELL := 512
const SS := 2


func _ready() -> void:
	var trees: Array = []
	for kind: String in TreeMesh.FAR_KINDS:
		trees.append_array(ModelLibrary.resource_variants(kind))
	var grid := TreeMesh.FAR_GRID
	var atlas := Image.create(grid.x * CELL, grid.y * CELL, false, Image.FORMAT_RGBA8)
	var vp := SubViewport.new()
	vp.size = Vector2i(CELL, CELL) * SS
	vp.transparent_bg = true
	vp.own_world_3d = true
	vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	add_child(vp)
	var we := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_CLEAR_COLOR
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color.WHITE
	env.ambient_light_energy = 1.0
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	we.environment = env
	vp.add_child(we)
	var cam := Camera3D.new()
	cam.projection = Camera3D.PROJECTION_ORTHOGONAL
	vp.add_child(cam)
	TreeMesh.leaf_material().set_shader_parameter("wind", 0.0)
	for snowy: bool in [true, false]:
		TreeMesh.zone_material(snowy).set_shader_parameter("wind", 0.0)
	for i in trees.size():
		var side := TreeMesh.far_side(trees[i])
		cam.size = side
		cam.position = Vector3(0, side * 0.5, 30)
		cam.far = 60.0
		var holder := Node3D.new()
		holder.position.x = 0.001 * i
		vp.add_child(holder)
		for part: Dictionary in trees[i]:
			var mi := MeshInstance3D.new()
			mi.mesh = part["mesh"]
			mi.transform = part["xform"]
			holder.add_child(mi)
		for k in 4:
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		var img := vp.get_texture().get_image()
		img.convert(Image.FORMAT_RGBA8)
		img.fix_alpha_edges()
		img.resize(CELL, CELL, Image.INTERPOLATE_LANCZOS)
		atlas.blit_rect(img, Rect2i(0, 0, CELL, CELL), Vector2i(i % grid.x, i / grid.x) * CELL)
		holder.free()
		print("baked %d side %.1f" % [i, side])
	atlas.fix_alpha_edges()
	atlas.save_png("res://assets/textures/nature/tree_far.png")
	get_tree().quit()

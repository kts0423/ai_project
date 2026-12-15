extends RefCounted
## 시작할 때 잡몹·아이템·탄·바닥·스킬 아이콘 그림을 텍스처로 한 번 구워 GameData에 넣습니다.
## 전투 중에는 구운 텍스처만 찍어서 그리기 비용을 줄입니다. (GameData에서 분리)

static func bake(gd: Node) -> void:
	if DisplayServer.get_name() == "headless":
		return  # 화면이 없으면 굽지 않고 도형으로 그립니다.
	var Enemy := load("res://scripts/run/enemy.gd")
	var EnemyArt := load("res://scripts/run/enemy_art.gd")
	var jobs: Array = []
	for kind in Enemy.TYPES:
		if Enemy.BOSSES.has(kind):
			continue
		var r: float = Enemy.TYPES[kind]["r"]
		var sz := int(ceil(r * 4.4)) + 8
		var nframes: int = gd.BAKE_FRAMES.get(kind, 1)
		for state in ["n", "f", "r"]:
			for fr in nframes:
				var vp := SubViewport.new()
				vp.transparent_bg = true
				vp.size = Vector2i(sz, sz)
				vp.render_target_update_mode = SubViewport.UPDATE_ONCE
				var e = EnemyArt.new()
				e.kind = kind
				e.radius = r
				e.color = Enemy.TYPES[kind]["color"]
				e.baking = true
				e.set_process(false)
				e.position = Vector2(sz, sz) / 2.0
				e.anim_t = 0.0
				if kind == "bat":
					e.anim_t = (TAU / 18.0) * float(fr) / float(nframes)
				elif kind == "bee":
					e.anim_t = (PI / 60.0) * float(2 * fr - 1)
				elif kind == "bomber":
					e.anim_t = 0.1 * fr
				if state == "f":
					e.flash = 1.0
				elif state == "r":
					e.telegraph = 0.01
				vp.add_child(e)
				gd.add_child(vp)
				jobs.append(["%s:%s:%d" % [kind, state, fr], vp])
	var PL := load("res://scripts/run/pickup_layer.gd")
	for pk in [["xp1", "xp", 1], ["xp3", "xp", 3], ["xp10", "xp", 10], ["coin", "coin", 1], ["heart", "heart", 1],
			["magnet", "magnet", 1], ["chest", "chest", 1], ["bomb", "bomb", 1], ["clock", "clock", 1], ["shrine", "shrine", 1]]:
		var vp := SubViewport.new()
		vp.transparent_bg = true
		vp.size = Vector2i(80, 80)
		vp.render_target_update_mode = SubViewport.UPDATE_ONCE
		var d := PickupBaker.new()
		d.layer_script = PL
		d.kind = pk[1]
		d.value = pk[2]
		d.position = Vector2(40, 40)
		vp.add_child(d)
		gd.add_child(vp)
		jobs.append(["pickup:" + pk[0], vp])
	var Proj := load("res://scripts/run/projectile.gd")
	for pj in gd.PROJ_BAKE:
		var vp := SubViewport.new()
		vp.transparent_bg = true
		var psz := int(ceil(Proj.BAKE_R * 3.6))
		vp.size = Vector2i(psz, psz)
		vp.render_target_update_mode = SubViewport.UPDATE_ONCE
		var d := ProjBaker.new()
		d.proj_script = Proj
		d.kind = pj[0]
		d.col = Color(pj[1])
		d.position = Vector2(psz, psz) / 2.0
		vp.add_child(d)
		gd.add_child(vp)
		jobs.append(["proj:" + ("boom:" if pj[0] == "boomerang" else "star:") + pj[1], vp])
	var SI := load("res://scripts/ui/skill_icons.gd")
	var ivp := SubViewport.new()
	ivp.transparent_bg = true
	ivp.size = Vector2i(SI.CELL * SI.COLS, SI.CELL * ceili(SI.ATLAS_IDS.size() / float(SI.COLS)))
	ivp.render_target_update_mode = SubViewport.UPDATE_ONCE
	var ib := IconBaker.new()
	ib.si = SI
	ivp.add_child(ib)
	gd.add_child(ivp)
	jobs.append(["icons", ivp])
	var Ground := load("res://scripts/run/ground.gd")
	for bi in Ground.BIOMES.size():
		var gvp := SubViewport.new()
		var gsz := int(Ground.CELL * Ground.PERIOD)
		gvp.size = Vector2i(gsz, gsz)
		gvp.render_target_update_mode = SubViewport.UPDATE_ONCE
		var gb := GroundBaker.new()
		gb.ground_script = Ground
		gb.biome = bi
		gvp.add_child(gb)
		gd.add_child(gvp)
		jobs.append(["ground:%d" % bi, gvp])
	await RenderingServer.frame_post_draw
	await RenderingServer.frame_post_draw
	for j in jobs:
		var vp: SubViewport = j[1]
		var img := vp.get_texture().get_image()
		if img != null and not img.is_empty():
			var key: String = j[0]
			if key == "icons":
				SI.atlas = ImageTexture.create_from_image(img)
			elif key.begins_with("ground:"):
				gd.ground_texs[int(key.substr(7))] = ImageTexture.create_from_image(img)
			elif key.begins_with("pickup:"):
				gd.pickup_art[key.substr(7)] = ImageTexture.create_from_image(img)
			elif key.begins_with("proj:"):
				gd.proj_art[key.substr(5)] = ImageTexture.create_from_image(img)
			else:
				var tex := ImageTexture.create_from_image(img)
				gd.enemy_art[key] = tex
				var parts := key.split(":")
				if not gd.enemy_tex.has(parts[0]):
					gd.enemy_tex[parts[0]] = {"n": [], "f": [], "r": []}
				gd.enemy_tex[parts[0]][parts[1]].append(tex)
		vp.queue_free()


class PickupBaker extends Node2D:
	var layer_script
	var kind := "xp"
	var value := 1

	func _draw() -> void:
		layer_script.draw_pickup(self, kind, value, Vector2.ZERO, 0.0)


class ProjBaker extends Node2D:
	var proj_script
	var kind := "star"
	var col := Color.WHITE

	func _draw() -> void:
		proj_script.draw_body(self, kind, Vector2.ZERO, proj_script.BAKE_R, col, 0.0, false)


class IconBaker extends Node2D:
	var si

	func _draw() -> void:
		si.draw_atlas(self)


class GroundBaker extends Node2D:
	var ground_script
	var biome := 0

	func _draw() -> void:
		var n: int = ground_script.PERIOD
		draw_rect(Rect2(0, 0, n * ground_script.CELL, n * ground_script.CELL), ground_script.BIOMES[biome]["bg"])
		# 가장자리에 걸친 장식도 이어지도록 바깥 한 칸씩 더 그림 (무늬가 주기적이라 이음매가 없음)
		ground_script.draw_cells(self, -1, n, -1, n, biome)

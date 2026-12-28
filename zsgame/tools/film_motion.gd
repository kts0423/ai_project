## 동작 확인용 연속 촬영(개발용, 게임에 포함 안 됨): 작은 시험장에서 플레이어를 정해진 순서로 움직이고 프레임을 이어 찍는다.
## 실행: godot --path . --fixed-fps 60 --resolution 640x360 res://tools/film_motion.tscn -- --out=/경로 --clips="move:fire_axe,hit:stone_axe,air:knife,foe:barbed_bat,gun:rifle,switch,zombies,person:fire_axe"
## 결과는 /경로/<장면>_<물건>_000.jpg …(60프레임으로 움직이고 EVERY 프레임마다 한 장 = 초당 30장)
extends Node3D

const EVERY := 2

var out := "/tmp/film"
var clips: PackedStringArray = []
var player: Player
var spawner: ZombieSpawner
var side_cam: Camera3D
var tree: ResourceNode
var _name := ""
var _n := 0
var short := false


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a == "--short":  # 한 번씩만
			short = true
		elif a.begins_with("--clips="):
			clips = a.substr(8).split(",")
	Settings.apply_quality("low")  # 동작만 보므로 그림은 가볍게
	DirAccess.make_dir_recursive_absolute(out)
	_scene()
	for i in 20:
		await get_tree().physics_frame
	get_window().mode = Window.MODE_WINDOWED
	get_window().content_scale_mode = Window.CONTENT_SCALE_MODE_DISABLED
	get_window().min_size = Vector2i.ZERO
	get_window().size = Vector2i(640, 360)
	for c in clips:
		await _reset(c)
		var item := c.get_slice(":", 1) if c.contains(":") else ""
		await call("_clip_" + c.get_slice(":", 0), item)
		print("film %s %d장" % [_name, _n])
	get_tree().quit()


func _scene() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	env.sky.sky_material = ProceduralSkyMaterial.new()
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.7, 0.76, 0.85)
	env.ambient_light_energy = 0.55
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-42, 32, 0)
	sun.light_energy = 1.2
	sun.shadow_enabled = true
	add_child(sun)
	var ground := StaticBody3D.new()
	var cs := CollisionShape3D.new()
	cs.shape = BoxShape3D.new()
	(cs.shape as BoxShape3D).size = Vector3(300, 1, 300)
	cs.position.y = -0.5
	ground.add_child(cs)
	add_child(ground)
	add_child(FacilityNodes.box_mesh(Vector3(300, 0.1, 300), Vector3(0, -0.05, 0), _plain("concrete_pavement", 0.4)))
	for i in 24:  # 길가의 기둥: 속도와 흔들림이 보이게
		var z := 6.0 - i * 5.0
		for x: float in [-3.2, 3.2]:
			add_child(FacilityNodes.box_mesh(Vector3(0.35, 2.6, 0.35), Vector3(x, 1.3, z), _plain("cracked_concrete_wall", 1.0)))
	player = load("res://game/player/player.tscn").instantiate()
	player.use_device_input = false
	add_child(player)
	spawner = ZombieSpawner.new()
	spawner.enabled = false
	add_child(spawner)
	side_cam = Camera3D.new()
	side_cam.fov = 40.0
	add_child(side_cam)
	tree = ResourceNode.new()
	tree.kind = "tree"
	tree.node_id = "film_tree"
	tree.position = Vector3(40, 0, -1.7)
	add_child(tree)
	for n: Node in tree.find_children("*", "GeometryInstance3D", true, false):
		(n as GeometryInstance3D).visible = false
	var trunk := MeshInstance3D.new()  # 잎에 가리지 않게 줄기만
	trunk.mesh = CylinderMesh.new()
	(trunk.mesh as CylinderMesh).height = 7.0
	(trunk.mesh as CylinderMesh).top_radius = 0.24
	(trunk.mesh as CylinderMesh).bottom_radius = 0.28
	trunk.material_override = _plain("concrete_pavement", 1.0)
	(trunk.material_override as StandardMaterial3D).albedo_color = Color(0.55, 0.4, 0.28)
	trunk.position = Vector3(40, 3.5, -1.7)
	add_child(trunk)


## 싼 재질: 움직임만 보면 되므로 바닥과 기둥은 그림 한 장으로.
func _plain(file: String, tile: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_texture = load("res://assets/textures/polyhaven/%s_diff_1k.jpg" % file)
	m.uv1_triplanar = true
	m.uv1_world_triplanar = true
	m.uv1_scale = Vector3.ONE * tile
	m.specular_mode = BaseMaterial3D.SPECULAR_DISABLED
	return m


func _reset(c: String) -> void:
	_name = c.replace(":", "_").replace("+", "_")
	_n = 0
	spawner.despawn_all()
	player.set_equipped("")
	player.move_input = Vector2.ZERO
	player.sprint_input = false
	player.attack_held = false
	player.velocity = Vector3.ZERO
	player.global_position = Vector3(0, 0.05, 0)
	player.rotation = Vector3.ZERO
	player.head.rotation = Vector3.ZERO
	player.camera.make_current()
	player.stats.revive() if player.stats.dead else null
	player.stats.stamina = 100.0


## 화면을 찍으며 sec초 동안 돌린다. 찍지 않는 프레임은 그리지 않는다.
func _run(sec: float, each := Callable()) -> void:
	for i in roundi(sec * 60.0):
		if each.is_valid():
			each.call(i)
		var shoot := i % EVERY == 0
		RenderingServer.render_loop_enabled = false
		await get_tree().process_frame
		if shoot:
			RenderingServer.render_loop_enabled = true
			await RenderingServer.frame_post_draw
			get_viewport().get_texture().get_image().save_jpg("%s/%s_%03d.jpg" % [out, _name, _n], 0.92)
			_n += 1
	RenderingServer.render_loop_enabled = true


func _wait(sec: float) -> void:
	RenderingServer.render_loop_enabled = false
	for i in roundi(sec * 60.0):
		await get_tree().process_frame
	RenderingServer.render_loop_enabled = true


func _hold(id: String) -> void:
	player.view_model.fitted = Array(id.split("+")).slice(1)
	id = id.get_slice("+", 0)
	if not id.is_empty():
		player.inventory.add_item(id, 1)
		if ItemDB.is_gun(id):
			player.inventory.add_item(str(ItemDB.get_gun(id)["ammo"]), 60)
			player.arms.set_mag(id, 8)
	player.set_equipped(id)


## 버튼을 누른 것과 같은 공격(누름과 닿는 순간이 나뉜 판이면 그 길로).
func _click() -> void:
	if player.has_method(&"press_attack"):
		player.call(&"press_attack")
	else:
		player.try_attack()


## 서기 → 걷기 → 달리기 → 뛰어오르기 → 달리다 멈춤 → 둘러보기.
func _clip_move(item: String) -> void:
	_hold(item)
	await _wait(0.6)
	await _run(0.4)
	player.move_input = Vector2(0, 1)
	await _run(0.5 if short else 1.4)
	player.sprint_input = true
	await _run(1.0 if short else 2.0)
	if short:
		return
	player.request_jump()
	await _run(1.3)
	player.move_input = Vector2.ZERO
	player.sprint_input = false
	await _run(0.6)
	await _run(0.9, func(i: int) -> void: player.rotate_look(-0.045 if i < 18 else (0.045 if i < 36 else 0.0), 0.0))


func _swing_at(item: String, times: int) -> void:
	_hold(item)
	await _wait(0.6)
	await _run(0.2)
	var gap := float(player.arms.get_weapon_stats()["cooldown"]) + 0.02
	for i in times:
		_click()
		await _run(gap)
	await _run(0.3)


func _clip_air(item: String) -> void:
	await _swing_at(item, 2 if short else 3)


func _clip_hit(item: String) -> void:
	player.global_position = Vector3(40, 0.05, 0)
	player.head.rotation.x = -0.1
	tree.set_remaining(tree.capacity)
	await _swing_at(item, 2 if short else 3)


func _clip_foe(item: String) -> void:
	var z := spawner.spawn("walker", Vector3(0, 0.05, -1.5), 5)
	z.rotation.y = PI
	player.unnoticed = true
	await _swing_at(item, 4)
	player.unnoticed = false


func _clip_gun(item: String) -> void:
	_hold(item)
	await _wait(0.6)
	await _run(0.2)
	for i in (1 if short else 4):
		player.try_attack()
		await _run(maxf(0.22, player.attack_cooldown_left + 0.03))
	if short:
		return
	await _run(0.3)
	GameCommands.combat.request_reload(player)
	await _run(player.arms.reload_time + 0.4)


func _clip_switch(_item: String) -> void:
	await _wait(0.4)
	for id: String in ["stone_axe", "rifle", "knife", "bow", "pistol", ""]:
		_hold(id)
		await _run(0.75)


## 좀비가 옆으로 지나가고(걷기·뛰기), 다가와 때린다.
func _clip_zombies(_item: String) -> void:
	player.global_position = Vector3(-60, 0.05, 0)
	side_cam.make_current()
	var kinds: Array[String] = ["walker", "runner", "brute", "walker"]
	var zs: Array[Zombie] = []
	for i in kinds.size():
		var z := spawner.spawn(kinds[i], Vector3(4.0, 0.05, -3.0 - i * 1.8), 11 + i * 7)
		z.set_physics_process(false)
		z.visual.rotation.y = PI * 0.5
		zs.append(z)
	side_cam.position = Vector3(0, 1.7, 5.0)
	side_cam.look_at(Vector3(0, 0.95, -5))
	await _run(0.0 if short else 4.0, func(_i: int) -> void:
		for z in zs:
			var v := float(z.cfg["chase_speed"])
			z.global_position.x -= v * (1.0 / 60.0)
			z.figure.view_dist = 5.0
			z.figure.animate(1.0 / 60.0, v))
	side_cam.position = Vector3(0, 1.5, 3.0)
	side_cam.look_at(Vector3(0, 1.0, -1.5))
	for i in zs.size():
		zs[i].global_position = Vector3(2.2 - i * 1.5, 0.05, -1.5)
		zs[i].visual.rotation.y = PI * (0.7 if i < 2 else 1.3)
	await _run(4.0, func(i: int) -> void:
		for z in zs:
			if i % 80 == 10:
				z.figure.attack_anim = 1.0
			if i % 160 == 130:
				z.figure.hit_anim = 1.0
			z.figure.animate(1.0 / 60.0, 0.0))


## 함께 하는 사람의 모습: 걷기 → 달리기 → 휘두르기.
func _clip_person(item: String) -> void:
	player.global_position = Vector3(-60, 0.05, 0)
	side_cam.make_current()
	var who := PersonView.new("", str(SurvivorDB.cfg()["characters"].keys()[0]) if SurvivorDB.cfg().has("characters") else "", Color.WHITE)
	add_child(who)
	var pose := PersonPose.new()
	pose.held = item
	pose.at = Vector3(4, 0, -1)
	pose.yaw = PI * 0.5
	side_cam.position = Vector3(0, 1.5, 4.5)
	side_cam.look_at(Vector3(0, 0.95, -1))
	await _run(6.6, func(i: int) -> void:
		var v := 2.8 if i < 90 else (5.5 if i < 180 else 0.0)
		if i == 90:
			pose.at.x = 5.0
			pose.flags |= PersonPose.SPRINT
		if i == 180:
			pose.at.x = 0.0
			pose.yaw = PI * 0.8
			pose.flags = 0
		if i == 130 or i >= 210 and i % 50 == 10:
			pose.act += 1
		pose.at.x -= v / 60.0
		who.show_pose(pose, 1.0 / 60.0))
	who.queue_free()


## 짐승: 늑대·곰·말이 달려 지나가고, 늑대와 곰이 문다.
func _clip_animals(_item: String) -> void:
	player.global_position = Vector3(-60, 0.05, 0)
	side_cam.make_current()
	side_cam.position = Vector3(0, 1.3, 4.2)
	side_cam.look_at(Vector3(0, 0.8, -2))
	for kind: String in ["wolf", "bear", "horse"]:
		var cfg := AnimalDB.get_type(kind)
		var m := Beasts.make(str((cfg["models"] as Array)[0]) if cfg.has("models") else kind, float(cfg.get("size", 1.0)))
		var root: Node3D = m["root"]
		var anim: AnimationPlayer = m["player"]
		var holder := Node3D.new()
		holder.add_child(root)
		add_child(holder)
		holder.rotation.y = PI * 0.5
		var v := float(cfg["run_speed"])
		holder.position = Vector3(v * 0.5, 0, -1.5)
		anim.play("run")
		anim.speed_scale = v / float(cfg["run_ref"])
		await _run(1.0, func(_i: int) -> void:
			holder.position.x -= v / 60.0
			anim.advance(1.0 / 60.0))
		if anim.has_animation("attack"):
			holder.position.x = 0.0
			holder.rotation.y = PI * 0.7
			anim.speed_scale = 1.0
			anim.play("attack")
			await _run(0.9, func(_i: int) -> void: anim.advance(1.0 / 60.0))
		holder.queue_free()

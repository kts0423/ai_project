## README용 화면·움직이는 그림 캡처(개발용, 게임에 포함 안 됨). 실제 섬 위에서 찍고 F3 정보와 조작 안내 줄만 끈다.
## 화면: godot --path . --resolution 1280x720 res://tools/capture_portfolio.tscn -- --out=/경로 --only=base,yard,home,settlers,garage,craft,tech,farm,fort,ride,drive,boat,fish,map,combat,cave,stalkers,camp [--lang=en]
## 움직이는 그림(프레임별 jpg, ffmpeg으로 묶음): --fixed-fps 12 --resolution 640x360 ... -- --out=/경로 --clip=ride|drive|boat|chop|build|live|garage|cave|dig
extends Node

const SETTLER_FROM := Vector3(3.6, 2.3, 17.6)
const SETTLER_TO := Vector3(5.2, 0.9, 9.0)
const GARAGE_FROM := Vector3(-13.2, 3.0, 18.6)
const GARAGE_TO := Vector3(-4.6, 2.0, 5.5)
const G := PieceShapes.G
const H := PieceShapes.H
## 꾸미기: 층마다 [겉면, 색]. 붓과 같은 규칙(등급에 없는 겉면은 못 씀)
const PAINT := {
	"stone": ["plaster", "white"], "wood": ["fine_boards", "olive"], "roof": ["", "red"], "door": ["", "green"],
}

var out_dir := "user://captures"
var only: PackedStringArray = []
var clip := ""
var world: Node3D
var player: Player
var cm: ChunkManager
var bs: BuildingSystem
var fs: FactorySystem
var sp: ZombieSpawner
var hud: CanvasLayer
var cam := Camera3D.new()
var base := Transform3D()  # 기지의 원점(왼쪽 뒤 토대 가운데)과 방향. +Z가 앞
var ride: Vehicle
var road: PathLine
var cave_no := 0
var ore_no := 0
var camp_no := 0
var road_no := 2
var road_at := 900.0
var sail_goal := Vector2.ZERO
var placed := {}  # 이름 -> StructurePiece


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
		elif arg.begins_with("--only="):
			only = arg.substr(7).split(",")
		elif arg.begins_with("--clip="):
			clip = arg.substr(7)
		elif arg.begins_with("--road="):  # 몇 번째 길의 몇 m부터 달릴지
			road_no = int(arg.substr(7).get_slice(",", 0))
			road_at = float(arg.substr(7).get_slice(",", 1))
		elif arg.begins_with("--pick="):  # 몇 번째 종유굴의 몇 번째 구리 광맥, 몇 번째 숲 자리
			var n := arg.substr(7).split_floats(",")
			cave_no = int(n[0])
			ore_no = int(n[1])
			camp_no = int(n[2])
		elif arg.begins_with("--lang="):
			Settings.set_value("language", arg.substr(7))
	DirAccess.make_dir_recursive_absolute(out_dir)
	DevMode.forced = false
	Settings.apply_quality("high")
	WorldTime.time_scale = 0.0
	WorldTime.day = 12
	WorldTime.set_hour(10.0)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	world.get_node("RaidDirector").enabled = false
	world.get_node("Animals").enabled = false
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	cm = world.get_node("ChunkManager")
	bs = world.get_node("BuildingSystem")
	fs = world.get_node("FactorySystem")
	sp = world.get_node("ZombieSpawner")
	hud = world.get_node("HUD")
	(hud.get("_help") as Label).self_modulate.a = 0.0
	cam.fov = 62.0
	cam.far = 4800.0
	add_child(cam)
	get_tree().physics_frame.connect(func() -> void: player.stats.health = maxf(player.stats.health, 82.0))
	get_viewport().disable_3d = true
	match clip:
		"ride":
			await _clip_ride()
		"drive":
			await _clip_drive()
		"boat":
			await _clip_boat()
		"chop":
			await _clip_chop()
		"build":
			await _clip_build()
		"live":
			await _clip_live()
		"garage":
			await _clip_garage()
		"cave":
			await _clip_cave()
		"dig":
			await _clip_dig()
		_:
			await _stills()
	print("CAPTURE_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


func _want(n: String) -> bool:
	return only.is_empty() or only.has(n)


# --- 화면 ---

func _stills() -> void:
	if _want("base") or _want("menu") or _want("yard") or _want("home") or _want("settlers") or _want("garage") or _want("craft") or _want("fort") or _want("farm") or _want("tech"):
		await _find_site()
		for step in _plan():
			_do(step)
		_paint(1.0)
		await _start_machines()
	if _want("base"):
		await _hour(16.4)
		await _view(Vector3(-4.5, 3.2, 20.0), Vector3(7.6, 2.7, 2.0), "base")
	if _want("menu"):  # 시작 메뉴 배경(assets/ui/menu_base.jpg): 메뉴가 놓이는 왼쪽을 비우고 집은 오른쪽에
		await _hour(18.45)
		await _view(Vector3(-4.5, 2.6, 19.0), Vector3(1.2, 3.6, -1.0), "menu")
	if _want("yard"):
		await _hour(10.5)
		await _view(Vector3(26.6, 4.4, 9.4), Vector3(17.6, 0.7, 1.6), "factory")
	if _want("home"):
		await _hour(18.6)
		hud.visible = true
		player.visible = true
		player.global_position = base * Vector3(3.0, 0.05, 5.4)
		player.velocity = Vector3.ZERO
		_look_at(base * Vector3(1.0, 0.9, -1.0))
		player.camera.make_current()
		await _physics(90)
		await _shot("home")
	if _want("settlers"):
		await _settlers()
	if _want("garage"):
		await _garage()
	if _want("craft"):
		await _craft()
	if _want("tech"):
		await _tech()
	if _want("farm"):
		await _farm()
	if _want("fort"):
		await _fort()
	if _want("cave"):
		await _cave_mine()
		await _shot("cave")
	if _want("stalkers"):
		await _cave_fight()
	if _want("camp"):
		await _camp()
	if _want("ride"):
		await _hour(9.0)
		await _saddle()
		await _physics(120)
		await _shot("ride")
		player.seat.mount.ride.dismount()
		player.move_input = Vector2.ZERO
		player.sprint_input = false
	if _want("drive"):
		await _hour(9.5)
		await _start_drive()
		for i in 200:
			await _steer_frame()
		print("달린 자리 ", road_at, " 속도 ", snappedf(ride.drive.v, 0.1), " 부딪힘 ", ride.crashes)
		await _shot("drive%s" % ("_%d_%d" % [road_no, road_at] if OS.get_cmdline_user_args().has("--try") else ""))
		player.seat.get_off()
	if _want("boat"):
		await _hour(9.5)
		await _start_boat()
		for i in 520:
			await _sail_frame()
		await _shot("boat")
		player.seat.get_off()
	if _want("fish"):
		await _fish()
	if _want("map"):
		await _map()
	if _want("combat"):
		await _combat()


## 집 앞에서 함께 사는 생존자들이 일하는 모습. 밭과 모닥불에서 동시에 일하는 순간을 기다려 찍는다.
func _settlers() -> void:
	await _wait_for_work()
	await _view(SETTLER_FROM, SETTLER_TO, "settlers", 4)


func _wait_for_work() -> void:
	await _hour(10.0)
	bs.destroy(placed["fireplace"])  # 요리를 마당의 모닥불에서 하게
	await _move_in()
	var t := 0
	while t < 60 * 90:
		await get_tree().physics_frame
		t += 1
		if _people_working() >= 2:
			break
	print("일하는 생존자 %d명, %.0f초" % [_people_working(), t / 60.0])


## 위층 침대 셋에 생존자를 들이고 농사·요리·채집을 맡긴다.
func _move_in() -> void:
	player.global_position = base * Vector3(4.0, 0.3, 15.5)
	await _physics(30)
	var t0 := Time.get_ticks_msec()
	while cm.nav_rebuild_pending() and Time.get_ticks_msec() - t0 < 60000:
		await get_tree().process_frame
	var store := fs.sim.get_machine((placed["store2"] as StructurePiece).piece_id)
	for item: Array in [["potato", 16], ["wood", 60], ["raw_meat", 12], ["rain_water", 14], ["river_water", 10], ["pistol_ammo", 60]]:
		fs.sim.insert(store, item[0], item[1])
	player.waking.home_bed = (placed["bed"] as StructurePiece).piece_id
	var sys: SettlerSystem = world.get_node("Settlers")
	var who := [["farm", "medic", "lis"], ["cook", "trader", "matt"], ["gather", "mechanic", "shaun"]]
	for k in who.size():
		var beds := sys.free_beds()
		if beds.is_empty():
			print("침대 없음 ", k)
			return
		var s := Settler.new()
		s.key = "cap_%d" % k
		s.job = who[k][0]
		s.role = who[k][1]
		s.character = who[k][2]
		s.health = SettlerDB.num("health", "max")
		s.fed = 500.0
		sys._give_bed(s, beds[0])
		var at := base * Vector3(3.0 + k * 2.4, 0, 10.4)
		s.pos = Vector3(at.x, cm.gen.height(at.x, at.z), at.z)
		sys.people.append(s)


func _people_working() -> int:
	var n := 0
	for s in (world.get_node("Settlers") as SettlerSystem).people:
		var at := base.affine_inverse() * s.pos
		n += int(s.working and at.z > 8.0 and at.x < 13.0)
	return n


## 도로에 고친 픽업을 세우고 탄다.
func _start_drive() -> void:
	var lines: Array = cm.gen.island.roads.lines
	road = lines[road_no]
	var p := road.point(road_at)
	var f := road.tangent(road_at)
	var at := Vector3(p.x, road.height_at(road_at) + 0.25, p.y)
	await _go(at)
	ride = _vehicle("car_pickup", Transform3D(Basis(Vector3.UP, atan2(f.x, f.y)), at))
	ride.board(player)
	player.stats.health = 100.0
	hud.visible = true
	player.camera.make_current()


## 굽은 길의 앞 점을 보고 꺾는다.
func _steer_frame() -> void:
	var p := Vector2(ride.global_position.x, ride.global_position.z)
	while road_at < road.length() and road.point(road_at + 1.0).distance_to(p) < road.point(road_at).distance_to(p):
		road_at += 1.0
	_turn_to(road.point(road_at + 7.0 + maxf(ride.drive.v, 0.0) * 0.7), 2.6)
	await get_tree().physics_frame


## 포구 앞바다에서 모터보트로 가장 가까운 시추대를 향한다.
func _start_boat() -> void:
	var rig := _place("sea_rig", 0)
	sail_goal = FacilityGen.to_world(rig, Vector2(0, 0))
	var from := sail_goal
	for k in 16:  # 시추대에서 150m 떨어진 깊은 물 가운데 해를 등지는 쪽
		var q: Vector2 = sail_goal + Vector2.from_angle(PI * 0.75 + k * TAU / 16.0) * 150.0
		if cm.gen.water_depth(q.x, q.y) > 3.0:
			from = q
			break
	var level := cm.gen.water_level(from.x, from.y)
	var d := (sail_goal - from).normalized().rotated(0.12)
	await _go_sea(Vector3(from.x, level + 0.5, from.y))
	ride = _vehicle("boat_motor", Transform3D(Basis(Vector3.UP, atan2(d.x, d.y)), Vector3(from.x, level - 0.1, from.y)))
	ride.board(player)
	hud.visible = true
	player.camera.make_current()
	player.head.rotation.x = -0.1


func _sail_frame() -> void:
	_turn_to(sail_goal + Vector2(ride.global_position.z - sail_goal.y, sail_goal.x - ride.global_position.x).normalized() * 28.0, 2.2)
	await get_tree().physics_frame


func _turn_to(goal: Vector2, gain: float) -> void:
	var f := ride.global_transform.basis.z
	var to := goal - Vector2(ride.global_position.x, ride.global_position.z)
	player.move_input = Vector2(clampf(-wrapf(atan2(to.x, to.y) - atan2(f.x, f.z), -PI, PI) * gain, -1.0, 1.0), 1.0)


func _vehicle(kind: String, xf: Transform3D) -> Vehicle:
	var v := VehicleSystem.find(get_tree()).add_vehicle(kind, xf)
	v.parts = (v.def["parts"] as Dictionary).duplicate()
	v.fuel = float(v.def["tank"])
	v.hp = v.max_hp()
	v.refresh_look()
	return v


func _place(kind: String, n: int) -> Dictionary:
	return cm.gen.atlas.places().filter(func(e: Dictionary) -> bool: return e["kind"] == kind)[n]


## 물 위로 옮긴다: 땅이 준비될 때까지 자리를 붙든다.
func _go_sea(at: Vector3) -> void:
	cm.load_around_now(at, 1)
	for i in 600:
		player.global_position = at
		player.velocity = Vector3.ZERO
		await get_tree().physics_frame
		if i > 20 and cm._pending.is_empty() and cm._collision_queue.is_empty():
			break


## 포구 선착장에서 고등어를 감아올린다.
func _fish() -> void:
	await _hour(7.2)
	var f := _place("harbor", 0)
	var at := FacilityGen.to_world(f, Vector2(3.2, 13.6))
	await _go_sea(Vector3(at.x, cm.gen.island.sea + 1.6, at.y))
	hud.visible = true
	player.visible = true
	player.camera.make_current()
	player.rotation.y = (f["xform"] as Transform3D).basis.get_euler().y + PI + 0.42
	player.move_input = Vector2.ZERO
	player.head.rotation.x = -0.12
	player.inventory.add_item("fishing_rod", 1)
	player.inventory.add_item("raw_meat", 3)
	player.set_equipped("fishing_rod")
	player.fishing.next_bait(player.inventory)
	await _physics(60)
	player.try_attack()
	await _physics(90)
	player.fishing.hooked = {"item": "mackerel", "n": 1, "power": 0.5}
	player.fishing.state = Fishing.BITE
	player.fishing.click(player)
	player.attack_held = true
	await _physics(26)
	await _shot("fish")
	player.attack_held = false
	player.fishing.stop(player)


## 산불 감시탑에 올라 둘러본 뒤의 지도.
func _map() -> void:
	await _hour(10.0)
	hud.visible = true
	player.camera.make_current()
	var f: Dictionary = cm.gen.atlas.places().filter(func(e: Dictionary) -> bool: return e["kind"] == "fire_tower")[2]
	var at: Vector3 = f["xform"] * Vector3(0, 0.2, 5.0)
	await _go(at)
	for n: Node in world.find_children("*", "StaticBody3D", true, false):
		if n is Lookout and n.place == f["id"]:
			player.global_position = n.global_position + (f["xform"] as Transform3D).basis * Vector3(0, 0.05, 1.0)
			player.rotation.y = f["yaw"]
			await _physics(20)
			GameCommands.sites.request_lookout(player, n)
	await _physics(900)  # 알림이 사라질 때까지
	hud.call("set_map_open", true)
	hud.get("map_screen").view.finish_now()
	await _physics(20)
	await _shot("map")
	hud.call("set_map_open", false)


## 마을 길에서 부착물을 단 기관단총으로 좀비 여섯과 맞선다.
func _combat() -> void:
	await _hour(10.0)
	hud.visible = true
	player.camera.make_current()
	var g := cm.gen
	var town := g.atlas.first_town()
	var road: Vector2i = town["road"]
	var t: float = float(town["t0"]) + 24.0
	var a := g.roads.point(road, t)
	var b := g.roads.point(road, t + 30.0)
	var fwd := (b - a).normalized()
	await _go(Vector3(a.x, 0, a.y))
	_look_at(Vector3(b.x, g.height(b.x, b.y) + 1.2, b.y))
	player.inventory.add_item("smg", 1)
	player.inventory.add_item(ItemDB.get_gun("smg")["ammo"], 60)
	for e: Array in [["muzzle", "suppressor"], ["sight", "sight_reddot"], ["mag", "mag_extended"]]:
		player.arms.kit.put("smg", e[0], e[1])
	GameCommands.items.request_equip(player, "smg")
	player.arms.set_mag("smg", 30)
	await _physics(420)  # 알림이 사라질 때까지
	var kinds: Array[String] = ["walker", "runner", "brute", "walker", "bloater", "walker"]
	var side := Vector2(-fwd.y, fwd.x)
	for i in kinds.size():
		var q: Vector2 = a + fwd * (7.0 + i * 1.7) + side * (float(i % 3) - 1.0) * 2.4
		var z := sp.spawn(kinds[i], Vector3(q.x, g.height(q.x, q.y) + 0.1, q.y), 40 + i)
		z.hunting = true
		z.go_investigate(player.global_position)
	await _physics(45)
	player.try_attack()
	await get_tree().process_frame
	await _shot("combat")
	sp.despawn_all()


## 집 옆에 두 칸 폭 차고를 짓고 안에 정비대와 보관함을 놓는다.
func _build_garage() -> void:
	for z in 3:
		for x: float in [-9.0, -6.0]:
			bs.place("foundation", base * Transform3D(Basis(), Vector3(x, 0, z * G)), 1.0, "stone", 0, true)
			bs.place("floor", base * Transform3D(Basis(), Vector3(x, H * 1.5, z * G)), 1.0, "wood")
		for e: Array in [[-10.5, -90.0], [-4.5, 90.0]]:
			_garage_wall(Vector3(e[0], 0, z * G), e[1])
	for x: float in [-9.0, -6.0]:
		_garage_wall(Vector3(x, 0, -0.5 * G), 180.0)
		bs.place("ramp", base * Transform3D(Basis(), Vector3(x, 0, 2.5 * G)), 1.0, "stone", 0, true)
	bs.place("garage_frame", base * Transform3D(Basis(), Vector3(-7.5, 0, 2.5 * G)), 1.0, "stone")
	placed["garage_door"] = bs.place("garage_door", base * Transform3D(Basis(), Vector3(-7.5, 0, 2.5 * G)), 1.0, "metal")
	(placed["garage_door"] as StructurePiece).set_decor("", "green")
	await _physics(4)
	_do(["service_bay", Vector3(-9.2, 0.3, -0.7), 0, "", "in", "bay"])
	_do(["storage_big", Vector3(-6.0, 0.3, -0.8), 0, "", "in", "garage_store"])
	for e: Array in [["metal_plate", 20], ["fuel", 60]]:
		fs.sim.insert(fs.sim.get_machine((placed["garage_store"] as StructurePiece).piece_id), e[0], e[1])
	await _physics(30)


func _garage_wall(at: Vector3, yaw: float) -> void:
	for e: Array in [["wall", 0.0], ["wall_half", H]]:
		var p := bs.place(e[0], base * Transform3D(Basis(Vector3.UP, deg_to_rad(yaw)), at + Vector3.UP * float(e[1])), 1.0, "stone")
		p.set_decor(PAINT["stone"][0], PAINT["stone"][1])


## 고친 픽업을 차고 앞에 세우고 탄다. 문은 운전석에서 왼쪽 클릭으로 연다.
func _park_outside(back: float) -> void:
	var at := base * Vector3(-7.5, 0, 7.5 + back)
	at.y = cm.gen.height(at.x, at.z) + 0.3
	ride = _vehicle("car_pickup", Transform3D(base.basis * Basis(Vector3.UP, PI), at))
	await _physics(20)
	ride.board(player)


func _garage_step() -> void:
	var door: StructurePiece = placed["garage_door"]
	if not door.is_open and GameCommands.build.garage_ahead(player) == door:
		player.try_attack()
	var z := (base.affine_inverse() * ride.global_position).z
	player.move_input = Vector2(0, 0.42 if z > 2.6 else 0.0)
	if z <= 2.6:
		player.jump_requested = true
	await get_tree().physics_frame


func _garage() -> void:
	await _build_garage()
	await _hour(16.4)
	await _park_outside(11.0)
	for i in 600:
		await _garage_step()
		if (base.affine_inverse() * ride.global_position).z < 9.6:
			break
	var z := (base.affine_inverse() * ride.global_position).z
	print("차고 앞 ", snappedf(z, 0.1), " 문 ", (placed["garage_door"] as StructurePiece).is_open, " 부딪힘 ", ride.crashes)
	await _view(GARAGE_FROM, GARAGE_TO, "garage", 1)
	player.seat.get_off()


func _clip_garage() -> void:
	await _find_site()
	for step in _plan():
		_do(step)
	_paint(1.0)
	await _start_machines()
	await _build_garage()
	await _hour(16.4)
	await _park_outside(19.0)
	player.visible = false
	hud.visible = false
	cam.make_current()
	cam.look_at_from_position(base * GARAGE_FROM, base * GARAGE_TO)
	get_tree().physics_frame.connect(_garage_step)
	await _film("garage", 56, func(_i: int) -> void: pass)


## 집 안에서 연 제작 창.
func _craft() -> void:
	await _hour(12.0)
	hud.visible = true
	player.visible = true
	player.global_position = base * Vector3(3.0, 0.35, 5.4)
	player.velocity = Vector3.ZERO
	_look_at(base * Vector3(1.0, 0.9, -1.0))
	player.camera.make_current()
	for e: Array in [["wood", 60], ["stone", 40], ["metal_plate", 12], ["cloth", 12], ["leather", 6], ["scrap_metal", 24], ["pistol", 1], ["pistol_ammo", 30], ["bandage", 3], ["stone_axe", 1]]:
		player.inventory.add_item(e[0], e[1])
	await _physics(700)  # 알림이 사라질 때까지
	hud.call("set_crafting_open", true)
	await _physics(20)
	await _shot("craft")
	hud.call("set_crafting_open", false)


## 작업대에서 연 기술 나무(중간까지 연구한 모습).
func _tech() -> void:
	await _hour(12.0)
	hud.visible = true
	player.visible = true
	player.camera.make_current()
	player.tech.start_new()
	for t: String in ["fire", "mining", "farming", "furnishing", "first_aid", "tailoring", "archery", "weapon_craft", "metalwork", "fortify"]:
		player.tech.unlock(t)
	for e: Array in [["wood", 60], ["stone", 40], ["metal_plate", 14], ["cloth", 12], ["scrap_metal", 24], ["gear", 3], ["copper_wire", 2]]:
		player.inventory.add_item(e[0], e[1])
	var bench: StructurePiece = placed["workbench_3"]
	player.global_position = bench.to_global(Vector3(0, 0.1, 1.5))
	player.velocity = Vector3.ZERO
	_look_at(bench.global_position + Vector3.UP * 0.8)
	await _physics(700)  # 알림이 사라질 때까지
	hud.get("desk").open_machine(bench)
	hud.call("_refresh_crafting")
	hud.get("_research_list").select("automation")
	await _physics(20)
	await _shot("tech")
	hud.call("set_crafting_open", false)


## 집 옆의 밭: 긴 재배 상자 넷에 다 자란 작물, 물뿌리개와 거름통.
func _farm() -> void:
	var i := 0
	for e: Array in [["corn", 0.92], ["tomato", 0.95], ["cabbage", 0.95], ["carrot", 0.9]]:
		_do(["planter_long", Vector3(-10.4 + (i % 2) * 4.2, 0, 11.0 - (i / 2) * 3.0), 0, "", "ground", "plot%d" % i])
		var m := fs.sim.get_machine((placed["plot%d" % i] as StructurePiece).piece_id)
		m.crop = e[0]
		m.sown = Garden.beds(m)
		m.job = true
		m.fuel_left = 600.0
		m.progress = float(CropDB.get_crop(e[0])["grow_sec"]) * float(e[1])
		if e[0] == "tomato":
			m.outputs = {"tomato": 6}
		i += 1
	_do(["sprinkler", Vector3(-8.3, 0, 9.4), 0, "", "ground", "spray"])
	_do(["compost_bin", Vector3(-4.0, 0, 5.6), 0, "", "ground", "compost"])
	fs.sim.insert(fs.sim.get_machine((placed["spray"] as StructurePiece).piece_id), "river_water", 10)
	await _physics(90)
	await _hour(10.0)
	await _view(Vector3(-12.4, 2.5, 15.6), Vector3(-5.6, 0.5, 6.4), "farm")


## 높은 돌담과 대문을 두른 기지. 담 위에는 철조망, 대문 곁에는 간판.
func _fort() -> void:
	var edge := {}
	for k in 6:
		edge[Vector2(-3.0 + k * 6.0, 22.0)] = 0.0
		edge[Vector2(-3.0 + k * 6.0, -8.0)] = 180.0
	for k in 5:
		edge[Vector2(30.0, -5.0 + k * 6.0)] = 90.0
		edge[Vector2(-6.0, -5.0 + k * 6.0)] = -90.0
	for at: Vector2 in edge:
		var p := base * Vector3(at.x, 0, at.y)
		p.y = cm.gen.height(p.x, p.z)
		var gate := at == Vector2(9.0, 22.0)
		var w := bs.place("outer_gate" if gate else "outer_wall", Transform3D(base.basis * Basis(Vector3.UP, deg_to_rad(edge[at])), p), 1.2, "wood" if gate else "stone", 0, true)
		if gate:
			placed["gate"] = w
		await _physics(1)
		var ev := bs.placer.evaluate("wire_top", {"collider": w, "position": w.global_position + Vector3.UP * 2.0, "normal": w.global_basis.z}, w.to_global(Vector3(0, 1.6, 4)), 0.0)
		if ev["ok"]:
			bs.place("wire_top", ev["xform"], ev["depth"], "", 0, bool(ev["grounded"]))
		else:
			print("배치 실패 wire_top ", ev["reason"])
	var gate_piece: StructurePiece = placed["gate"]
	gate_piece.set_open(true, gate_piece.to_global(Vector3(0, 0, 4)))
	for e: Array in [["sign_large", Vector3(3.2, 0, 24.4), 0], ["sign_post", Vector3(13.4, 0, 24.0), 13]]:
		var p := base * (e[1] as Vector3)
		p.y = cm.gen.height(p.x, p.z)
		bs.place(e[0], Transform3D(base.basis, p), 1.0, "", 0, true).set_mark(e[2])
	await _physics(30)
	print("담으로 막힘 ", bs.walled_in(base * Vector3(10, 1, 6)))
	await _hour(11.0)
	await _view(Vector3(-3.0, 10.5, 36.0), Vector3(10.0, 0.8, 10.0), "fort")
	await _view(Vector3(15.5, 2.4, 34.0), Vector3(7.0, 2.6, 14.0), "fort_gate")


func _cave(kind: String, n: int) -> Dictionary:
	return cm.gen.atlas.caves().filter(func(e: Dictionary) -> bool: return e["kind"] == kind)[n]


## 동굴 안의 자리(동굴 기준)로 옮기고 손전등을 켠다.
func _go_cave(f: Dictionary, at: Vector3) -> void:
	hud.visible = true
	player.visible = true
	player.camera.make_current()
	await _go_sea((f["xform"] as Transform3D) * at + Vector3.UP * 0.15)
	if player.inventory.count_item(Flashlight.ITEM) == 0:
		player.inventory.add_item(Flashlight.ITEM, 1)
	player.flashlight.switch(true)
	await _physics(40)


## 깊은 종유굴의 구리 광맥 앞에 곡괭이를 들고 선다.
func _cave_mine() -> void:
	await _hour(12.0)
	var f := _cave("cave_deep", cave_no)
	var xf: Transform3D = f["xform"]
	var ores: Array = (f["cave"]["ores"] as Array).filter(func(o: Array) -> bool: return o[0] == "copper")
	var glow := func(o: Array) -> float: return (f["cave"]["glows"] as Array).reduce(func(m: float, e: Array) -> float: return minf(m, (e[1] as Vector3).distance_to(o[1])), 99.0)
	ores.sort_custom(func(a: Array, b: Array) -> bool: return glow.call(a) < glow.call(b))  # 빛나는 버섯에 가까운 것부터
	var ore: Array = ores[ore_no]
	print("배치 광맥과 버섯 사이 ", snappedf(glow.call(ore), 0.1))
	var room: Dictionary = (f["cave"]["rooms"] as Array).reduce(func(a: Dictionary, b: Dictionary) -> Dictionary:
		return a if (a["at"] as Vector3).distance_to(ore[1]) < (b["at"] as Vector3).distance_to(ore[1]) else b)
	var out := ((room["at"] as Vector3) - (ore[1] as Vector3)).slide(Vector3.UP).normalized()
	await _go_cave(f, (ore[1] as Vector3) + out * 2.1)
	player.inventory.add_item("iron_pickaxe", 1)
	GameCommands.items.request_equip(player, "iron_pickaxe")
	_look_at(xf * ((ore[1] as Vector3) + Vector3.UP * 0.55))
	await _physics(420)
	for i in 40:  # 두 번 내려쳐 약점이 드러난 모습
		player.try_attack()
		await get_tree().physics_frame


## 종유굴 방에서 손전등 빛에 드러난 야행꾼들과 맞선다.
func _cave_fight() -> void:
	await _hour(12.0)
	var f := _cave("cave_deep", cave_no)
	var xf: Transform3D = f["xform"]
	var room: Dictionary = (f["cave"]["rooms"] as Array).reduce(func(a: Dictionary, b: Dictionary) -> Dictionary: return a if float(a["r"]) > float(b["r"]) else b)
	var a: float = room["links"][0]
	var d := Vector3(sin(a), 0, cos(a))
	var side := Vector3(d.z, 0, -d.x)
	await _go_cave(f, (room["at"] as Vector3) + d * float(room["r"]) * 0.95)
	player.inventory.add_item("pistol", 1)
	player.inventory.add_item("pistol_ammo", 24)
	GameCommands.items.request_equip(player, "pistol")
	player.arms.set_mag("pistol", 9)
	_look_at(xf * ((room["at"] as Vector3) + Vector3.UP * 1.1))
	await _physics(420)
	sp.despawn_all()
	var kinds: Array[String] = ["stalker", "walker", "stalker", "stalker"]
	for i in kinds.size():
		var z := sp.spawn(kinds[i], xf * ((room["at"] as Vector3) + d * (0.6 - i * 1.3) + side * [1.3, -1.2, 0.2, -2.4][i] + Vector3.UP * 0.1), 40 + i)
		z.hunting = true
		z.go_investigate(player.global_position)
	await _physics(14)
	player.try_attack()
	await get_tree().process_frame
	await _shot("stalkers")
	sp.despawn_all()


## 숲 가장자리에 세운 전진 기지의 저녁.
func _camp() -> void:
	var at := _open_ground("forest", camp_no)
	await _go(at + Vector3(0, 0, 6))
	for r: ResourceNode in get_tree().get_nodes_in_group("resource_nodes"):
		if r.global_position.distance_to(at) < 9.0:
			r.set_remaining(0)
	base = Transform3D(Basis(Vector3.UP, atan2(at.x, at.z)), at)
	for e: Array in [["tent", Vector3(-1.6, 0, 0), 0.0], ["outpost_flag", Vector3(1.9, 0, -1.2), 0.0], ["campfire", Vector3(0.6, 0, 2.6), 0.0], ["storage", Vector3(3.4, 0, 1.0), -45.0]]:
		_do([e[0], e[1], e[2], "", "ground", {"campfire": "fire"}.get(e[0], e[0])])
	await _physics(130)
	await _hour(17.7)
	await _view(Vector3(2.8, 1.9, 7.8), Vector3(0.5, 1.35, 0), "camp")


# --- 움직이는 그림 ---

## 낮의 들판에서 갱도로 걸어 들어간 뒤, 종유굴에서 구리를 캔다.
func _clip_cave() -> void:
	await _hour(10.0)
	var f := _cave("cave_mine", 0)
	var xf: Transform3D = f["xform"]
	await _go_cave(f, Vector3(0, 0, 11.0))
	var map := cm.get_world_3d().navigation_map
	for i in 1200:
		await get_tree().physics_frame
		if i > 30 and cm.chunks.values().all(func(c: TerrainChunk) -> bool: return c.is_nav_on_map()):
			break
	var path := TestHelpers.floor_path(map, player.global_position, xf * (f["cave"]["rooms"][0]["at"] as Vector3))
	print("굴 길 ", path.size(), "점")
	hud.visible = false
	var at := [1]
	var step := func() -> void:
		if at[0] >= path.size():
			player.move_input = Vector2.ZERO
			return
		var q: Vector3 = path[at[0]]
		var to := q - player.global_position
		if Vector2(to.x, to.z).length() < 0.6:
			at[0] += 1
		player.rotation.y = lerp_angle(player.rotation.y, atan2(-to.x, -to.z), 0.08)
		player.head.rotation.x = -0.08
		player.move_input = Vector2(0, 1)
		player.sprint_input = true
	player.rotation.y = atan2(player.global_position.x - path[-1].x, player.global_position.z - path[-1].z)
	get_tree().physics_frame.connect(step)
	await _film("cave_a", 36, func(_i: int) -> void: pass)
	get_tree().physics_frame.disconnect(step)
	player.move_input = Vector2.ZERO
	player.sprint_input = false
	await _cave_mine()
	hud.visible = false
	await _film("cave_b", 24, func(_i: int) -> void: player.press_attack())


## 돌아가는 거대 굴착기의 바퀴가 땅을 깎는 모습.
func _clip_dig() -> void:
	await _hour(10.0)
	var f: Dictionary = cm.gen.atlas.facilities().filter(func(e: Dictionary) -> bool: return e["kind"] == "strip_mine")[0]
	hud.visible = false
	player.visible = false
	var at := FacilityGen.to_world(f, Vector2(-36.0, 0.0))
	await _go(Vector3(at.x, 0, at.y))
	var sys := FacilitySystem.find(get_tree())
	for s: Dictionary in sys.power_cfg(f)["steps"]:
		sys.do_step(f["id"], s["id"])
	var st := sys.state_of(f["id"])
	st["power"] = FacilitySystem.POWER_ON
	st["until"] = 999.0
	EventBus.facility_power_changed.emit(f["id"], FacilitySystem.POWER_ON)
	cam.make_current()
	var to := FacilityGen.to_world(f, Vector2(-50.0, -15.0))
	cam.look_at_from_position(Vector3(at.x, f["pad_h"] - 5.3, at.y), Vector3(to.x, f["pad_h"] - 0.4, to.y))
	await _hour(10.0)
	await _film("dig", 30, func(_i: int) -> void: pass)


func _clip_ride() -> void:
	await _hour(9.0)
	await _saddle()
	await _physics(20)
	hud.visible = false
	await _film("ride", 36, func(_i: int) -> void: pass)


func _clip_drive() -> void:
	await _hour(9.5)
	await _start_drive()
	for i in 90:
		await _steer_frame()
	hud.visible = false
	await _film("drive", 30, func(_i: int) -> void: _steer_frame())


func _clip_boat() -> void:
	await _hour(9.5)
	await _start_boat()
	for i in 200:
		await _sail_frame()
	hud.visible = false
	await _film("boat", 30, func(_i: int) -> void: _sail_frame())


## 숲에서 도끼로 나무 한 그루를 베어 넘긴다.
func _clip_chop() -> void:
	await _hour(10.0)
	hud.visible = true
	player.camera.make_current()
	player.inventory.add_item("fire_axe", 1)
	GameCommands.items.request_equip(player, "fire_axe")
	await _go(_open_ground("forest", 0))
	var tree: ResourceNode = null
	for n: Node in get_tree().get_nodes_in_group("resource_nodes"):
		var r := n as ResourceNode
		if r.kind == "tree" and (tree == null or r.global_position.distance_to(player.global_position) < tree.global_position.distance_to(player.global_position)):
			tree = r
	var away := (player.global_position - tree.global_position).slide(Vector3.UP).normalized()
	await _go(tree.global_position + away * 1.9)
	_look_at(tree.global_position + Vector3.UP * 1.5)
	tree.set_remaining(maxi(1, mini(tree.capacity, 16)))  # 두 번에 넘어감
	hud.visible = false
	await _film("chop", 60, func(_i: int) -> void:
		if tree.remaining > 0:
			player.press_attack()
		else:
			player.head.rotation.x = lerpf(player.head.rotation.x, 0.16, 0.12))


## 빈 들판에서 기지가 자라나는 모습. 그동안 해가 뜨고 진다.
func _clip_build() -> void:
	await _find_site()
	var steps := _plan()
	var n := 100
	cam.make_current()
	hud.visible = false
	player.visible = false
	var done := [0]
	await _film("build", n, func(i: int) -> void:
		var k := clampf(float(i) / 70.0, 0.0, 1.0)
		while done[0] < int(k * steps.size()):
			_do(steps[done[0]])
			done[0] += 1
		_paint(clampf(float(i - 70) / 16.0, 0.0, 1.0))
		WorldTime.set_hour(lerpf(8.0, 18.9, float(i) / n))
		var a := lerpf(-0.42, 0.12, smoothstep(0.0, 1.0, float(i) / n))
		var mid := base * Vector3(7.5, 1.8, 3.0)
		cam.global_position = mid + base.basis * (Vector3(sin(a), 0, cos(a)) * 21.5 + Vector3.UP * 4.6)
		cam.look_at(mid))


## 왼쪽부터 part(0~1)만큼 칠한다.
func _paint(part: float) -> void:
	if part <= 0.0:
		return
	for p: StructurePiece in bs.pieces.values():
		var at := base.affine_inverse() * p.global_position
		if (at.x + 2.0) / 13.0 > part or not p.color.is_empty() or not DecorDB.can_paint(p) or p.is_machine():
			continue
		var look := ""
		if p.type.begins_with("roof"):
			look = "roof"
		elif p.type.ends_with("door"):
			look = "door"
		elif p.type.begins_with("wall") or p.type in ["window", "doorway"]:
			look = p.tier
		if PAINT.has(look):
			p.set_decor(PAINT[look][0], PAINT[look][1])


## 집 앞에서 일하는 생존자들.
func _clip_live() -> void:
	await _find_site()
	for step in _plan():
		_do(step)
	_paint(1.0)
	await _start_machines()
	await _wait_for_work()
	player.visible = false
	cam.make_current()
	await _film("live", 36, func(i: int) -> void:
		cam.look_at_from_position(base * (SETTLER_FROM + Vector3(i * 0.03, 0, 0)), base * SETTLER_TO))


func _film(prefix: String, n: int, each: Callable) -> void:
	get_viewport().disable_3d = false
	for i in 3:
		await get_tree().process_frame
	for i in n:
		each.call(i)
		await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_jpg("%s/%s_%03d.jpg" % [out_dir, prefix, i], 0.95)
	get_viewport().disable_3d = true


# --- 기지 ---

## 섬 가운데 산이 뒤로 보이는 평평한 들판을 찾는다.
func _find_site() -> void:
	var at := _open_ground("plains", 1)
	var to := Vector3(-at.x, 0, -at.z).normalized()
	base = Transform3D(Basis(Vector3.UP, atan2(-to.x, -to.z)), Vector3.ZERO)
	base.origin = at - base.basis * Vector3(9.0, 0, 3.0)
	var top := -INF
	for x in range(-1, 12):
		for z in range(-1, 9):
			var p := base * Vector3(x, 0, z)
			top = maxf(top, cm.gen.height(p.x, p.z))
	base.origin.y = top + 0.25
	print("site ", base.origin.round())
	await _go(base * Vector3(5, 0, 16))
	player.visible = false
	hud.visible = false
	var fort := _want("fort")
	for r: Node in get_tree().get_nodes_in_group("resource_nodes"):  # 집터의 나무와 바위는 먼저 캔 것으로 친다
		var p := base.affine_inverse() * (r as Node3D).global_position
		if p.x > (-24.0 if fort or _want("garage") or clip == "garage" else -13.0) and p.x < (35.0 if fort else 29.0) and p.z > (-12.0 if fort else -5.0) and p.z < (52.0 if fort else 30.0):
			(r as ResourceNode).set_remaining(0)


## 평평하고 트인 땅(pick번째). 들판은 뒤에 산이 있는 쪽만 고른다.
func _open_ground(biome: String, pick: int) -> Vector3:
	var g := cm.gen
	var sys: AnimalSystem = world.get_node("Animals")
	var rng := RandomNumberGenerator.new()
	rng.seed = 11
	var n := 0
	for i in 40000:
		var x := rng.randf_range(-1500, 1500)
		var z := rng.randf_range(-1500, 1500)
		if g.biome(x, z) != biome:
			continue
		var h := g.height(x, z)
		if not sys.is_wild_place(g, Vector3(x, h, z)):
			continue
		var ok := true
		for k in 12:
			var d := Vector2.from_angle(k * TAU / 12.0) * (8.0 if k % 2 == 0 else 17.0)
			ok = ok and absf(g.height(x + d.x, z + d.y) - h) < 1.0 and g.water_depth(x + d.x, z + d.y) <= 0.0
		if ok and biome == "plains":
			var to := -Vector2(x, z).normalized()
			ok = g.height(x + to.x * 500.0, z + to.y * 500.0) > h + 50.0 or g.height(x + to.x * 750.0, z + to.y * 750.0) > h + 80.0
		if ok:
			if n == pick:
				return Vector3(x, h, z)
			n += 1
	return Vector3.ZERO


## 짓는 순서대로 [종류, 자리(기지 기준), 도, 등급, 땅에 놓는가, 이름]
func _plan() -> Array:
	var s := []
	for z in 3:
		for x in 4:
			s.append(["foundation", Vector3(x * G, 0, z * G), 0, "stone"])
	s.append(["foundation_steps", Vector3(2 * G, 0, 2.5 * G), 0, "stone"])
	for x in 4:
		s.append(["window" if x == 1 else "wall", Vector3(x * G, 0, -0.5 * G), 180, "stone"])
	for z in 3:
		s.append(["window" if z == 1 else "wall", Vector3(-0.5 * G, 0, z * G), -90, "stone"])
		s.append(["window" if z == 1 else "wall", Vector3(3.5 * G, 0, z * G), 90, "stone"])
	for x in 4:
		s.append([["window", "window", "doorway", "wall_frame"][x], Vector3(x * G, 0, 2.5 * G), 0, "stone"])
	s.append(["door", Vector3(2 * G - PieceShapes.DOOR_W * 0.5, 0, 2.5 * G), 0, "metal"])
	s.append(["double_door", Vector3(3 * G, 0, 2.5 * G), 0, "metal"])
	for z in 3:
		s.append(["doorway" if z == 2 else "wall", Vector3(1.5 * G, 0, z * G), 90, "stone"])
	s.append(["stairs_u", Vector3(3 * G, 0, 0), 180, "wood"])
	for z in 3:
		for x in 4:
			s.append(["floor_frame" if x == 3 and z == 0 else "floor", Vector3(x * G, H, z * G), 0, "wood"])
	# 위층 두 칸 × 두 칸과 맞배지붕, 앞과 옆은 옥상 마당
	for x in 2:
		s.append(["window", Vector3(x * G, H, -0.5 * G), 180, "wood"])
		s.append(["doorway" if x == 1 else "window", Vector3(x * G, H, 1.5 * G), 0, "wood"])
	for z in 2:
		s.append(["wall" if z == 0 else "window", Vector3(-0.5 * G, H, z * G), -90, "wood"])
		s.append(["window" if z == 0 else "wall", Vector3(1.5 * G, H, z * G), 90, "wood"])
	for x in 2:
		s.append(["roof", Vector3(x * G, 2 * H, 0), 180, "wood"])
		s.append(["roof", Vector3(x * G, 2 * H, G), 0, "wood"])
	for x in 4:
		s.append(["wall_low", Vector3(x * G, H, 2.5 * G), 0, "wood"])
	for z in 3:
		s.append(["wall_low", Vector3(3.5 * G, H, z * G), 90, "wood"])
	s.append(["wall_low", Vector3(-0.5 * G, H, 2 * G), -90, "wood"])
	for x in [2, 3]:
		s.append(["wall_low", Vector3(x * G, H, -0.5 * G), 180, "wood"])
	# 살림
	for e: Array in [["rug", 1.53, 1.75, 0], ["fireplace", 1.4, -0.95, 0], ["bed", -0.6, 0.6, 0], ["sofa", 3.7, 2.2, -90], ["table", 1.53, 1.75, 0], ["chair", 0.25, 1.75, -90], ["shelf", 3.4, -1.0, 0], ["planter", 0.1, -1.0, 0], ["lantern", 4.0, 0.2, 0],
			["workbench_3", 6.2, 0.0, 0], ["planter", 4.0, 6.6, 0]]:
		s.append([e[0], Vector3(e[1], 0.3, e[2]), e[3], "", "in", e[0]])
	s.append(["storage_big", Vector3(5.4, 0.3, 2.6), 90, "", "in", "store2"])
	for x in 3:  # 함께 사는 생존자의 침대
		s.append(["bed", Vector3(-0.5 + x * 1.9, H + 0.3, 0.0), 0, "", "in", ""])
	# 마당: 자동화 줄과 전기, 텃밭
	s.append(["generator", Vector3(14.6, 0, -2.6), 0, "", "ground", "gen"])
	s.append(["wind_turbine", Vector3(20.0, 0, -4.0), 0, "", "ground", "wind"])
	s.append(["power_pole", Vector3(16.4, 0, 0.0), 0, "", "ground", ""])
	for i in 4:
		s.append([["drill", "storage", "smelter", "assembler"][i], Vector3(24.4 - i * 3.1, 0, 3.2), 0, "", "ground", ["drill", "store", "smelter", "asm"][i]])
	for i in 3:
		s.append(["link", ["drill", "store", "smelter"][i], ["store", "smelter", "asm"][i]])
	s.append(["power_pole", Vector3(20.0, 0, 6.2), 0, "", "ground", ""])
	s.append(["solar_panel", Vector3(6.6, H + 0.3, 0.6), 0, "", "in", ""])
	s.append(["solar_panel", Vector3(6.6, H + 0.3, 3.2), 0, "", "in", ""])
	for i in 3:
		s.append(["garden", Vector3(5.6 + i * 2.6, 0, 12.6), 0, "", "ground", "garden"])
	s.append(["rain_collector", Vector3(12.4, 0, 7.0), 0, "", "ground", ""])
	s.append(["campfire", Vector3(1.2, 0, 11.4), 0, "", "ground", "fire"])
	s.append(["light", Vector3(4.2, 0, 8.6), 0, "", "ground", "lamp"])
	s.append(["light", Vector3(10.8, 0, 8.9), 0, "", "ground", "lamp2"])
	s.append(["power_pole", Vector3(12.8, 0, 9.4), 0, "", "ground", ""])
	s.append(["turret", Vector3(9.0, H + 0.3, 5.6), 0, "", "in", ""])
	return s


func _do(e: Array) -> void:
	if e[0] == "link":
		var a: StructurePiece = placed.get(e[1])
		var b: StructurePiece = placed.get(e[2])
		if a != null and b != null and fs.evaluate_link(a, b)["ok"]:
			fs.create_link(a, b)
		else:
			print("컨베이어 실패 ", e)
		return
	var type: String = e[0]
	if e.size() < 5:
		var tier: String = e[3] if StructureDB.tiers_for(type).has(e[3]) else StructureDB.default_tier(type)
		bs.place(type, base * Transform3D(Basis(Vector3.UP, deg_to_rad(e[2])), e[1]), 1.0, tier, 0, type.begins_with("foundation"))
		return
	# 살림과 기계는 게임과 같은 배치 검사를 거친다
	var at := base * (e[1] as Vector3)
	var inside: bool = e[4] == "in"
	var from := at + Vector3.UP * (1.6 if inside else 40.0)
	var q := PhysicsRayQueryParameters3D.create(from, at + Vector3.DOWN * (1.4 if inside else 40.0), 1 | 16 if inside else 1)
	var hit := world.get_world_3d().direct_space_state.intersect_ray(q)
	if hit.is_empty():
		print("바닥 없음 ", e)
		return
	var ev := bs.placer.evaluate(type, hit, at + base.basis * Vector3(0, 1.6, 2.0), base.basis.get_euler().y + deg_to_rad(e[2]))
	if not ev["ok"]:
		print("배치 실패 ", type, " ", ev["reason"])
		return
	var p := bs.place(type, ev["xform"], ev["depth"], "", 0, bool(ev["grounded"]))
	if e[5] != "":
		placed[e[5]] = p
	for f: Array in [["gen", "wood", 40], ["store", "scrap_metal", 24], ["asm", "stone", 20], ["fireplace", "wood", 20], ["fire", "wood", 10], ["garden", "potato", 1], ["garden", "river_water", 2]]:
		if e[5] == f[0]:
			fs.sim.insert(fs.sim.get_machine(p.piece_id), f[1], f[2])
	if e[5] == "asm":
		fs.sim.set_recipe(fs.sim.get_machine(p.piece_id), "ammo")


func _start_machines() -> void:
	await _physics(4)
	for i in 90:
		fs.advance(1.0)
	for id: int in fs.sim.machines:
		print("MACHINE %s %s" % [fs.sim.machines[id].type, fs.sim.machines[id].status])


# --- 시점·대기 ---

## 들판의 말에 올라 달리기 시작한다.
func _saddle() -> void:
	hud.visible = true
	player.camera.make_current()
	var at := _open_ground("plains", 3)
	await _go(at)
	var sys: AnimalSystem = world.get_node("Animals")
	var h := sys.spawn("horse", sys.ground_at(at) + Vector3.UP * 0.1, 0, 7, "horse_a")
	h.ride.saddled = true
	h.figure.refresh_model()
	h.rotation.y = atan2(at.x, at.z)
	h.ride.mount(player)
	player.rotation.y = h.rotation.y
	player.head.rotation.x = -0.1
	player.move_input = Vector2(0, 1)
	player.sprint_input = true


func _hour(h: float) -> void:
	WorldTime.set_hour(h)
	world.get_node("EnvironmentController").apply_now()
	await get_tree().process_frame


func _view(from: Vector3, to: Vector3, shot_name: String, wait := 30) -> void:
	hud.visible = false
	player.visible = false
	cam.make_current()
	cam.look_at_from_position(base * from, base * to)
	await _physics(wait)
	await _shot(shot_name)


func _go(pos: Vector3) -> void:
	cm.load_around_now(pos, 1)
	player.global_position = Vector3(pos.x, cm.gen.height(pos.x, pos.z) + 0.05, pos.z)
	player.velocity = Vector3.ZERO
	for i in 260:
		await get_tree().physics_frame
		if i > 20 and cm._pending.is_empty() and cm._collision_queue.is_empty() and cm._grass_queue.is_empty():
			break


func _look_at(target: Vector3) -> void:
	var to := target - player.get_eye_position()
	player.rotation.y = atan2(-to.x, -to.z)
	player.head.rotation.x = atan2(to.y, Vector2(to.x, to.z).length())


func _physics(n: int) -> void:
	for i in n:
		await get_tree().physics_frame


func _shot(shot_name: String) -> void:
	get_viewport().disable_3d = false
	for i in 6:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out_dir, shot_name])
	get_viewport().disable_3d = true
	print("shot ", shot_name)

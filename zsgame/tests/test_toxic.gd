## v0.89: 오염 지대 — 화학 공장 자리(월드 판 17, 온화한 땅), 배치 자료, 독한 공기와 중독, 방독면·필터·방호복·해독제, 오염체의 독가스, 정화탑.
extends TestCase

const ID := "f_chem_plant"
const SEEDS := [20261217, 1, 5, 42]

var cfg: Dictionary
var world: Node3D
var player: Player
var cm: ChunkManager
var sys: FacilitySystem
var f: Dictionary


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]


func after_each() -> void:
	if is_instance_valid(world):
		world.free()
	world = null


static func _find(g: TerrainGen) -> Dictionary:
	for e: Dictionary in g.atlas.facilities():
		if e["kind"] == "chem_plant":
			return e
	return {}


func _at(x: float, z: float, lift := 0.0) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]) + lift, w.y)


func _go(x: float, z: float, lift := 0.1) -> void:
	if not is_instance_valid(world):
		world = load("res://game/world/open_world.tscn").instantiate()
		var sp: ZombieSpawner = world.get_node("ZombieSpawner")
		sp.enabled = false
		sp.max_alive = 0
		add_child(world)
		player = world.get_node("Player")
		player.use_device_input = false
		cm = world.get_node("ChunkManager")
		sys = FacilitySystem.find(get_tree())
		f = _find(cm.gen)
	var p := _at(x, z, lift)
	cm.load_around_now(p, 2)
	player.global_position = p
	player.velocity = Vector3.ZERO
	await physics_frames(3)


func _device(kind: String) -> FacilityDevice:
	for n: Node in world.find_children("*", "Node3D", true, false):
		if n is FacilityDevice and n.facility == ID and n.kind == kind:
			return n
	return null


func _wear(id: String) -> void:
	player.inventory.add_item(id, 1)
	assert_true(GameCommands.items.request_wear(player, player.inventory.first_slot_of(id)), id + " 입기")


## 숨을 sec초만큼 쉰다(프레임을 기다리지 않고 규칙만 돌린다).
func _breathe(sec: float) -> void:
	for i in int(sec * 10.0):
		player.breathing.update(player, 0.1)
		player.stats._absorb_toxin(0.1)


# ---------------------------------------------------------------- 자리와 자료

func test_new_islands_get_a_blight_and_nothing_else_moves() -> void:
	for s: int in SEEDS:
		var tag := "시드 %d: " % s
		var old := TerrainGen.new(cfg, {}, 16, s)
		var g := TerrainGen.new(cfg, {}, 17, s)
		var c := _find(g)
		assert_true(_find(old).is_empty() and old.toxic_zones().is_empty(), tag + "판 16 저장에는 없음")
		assert_false(c.is_empty(), tag + "화학 공장이 있음")
		if c.is_empty():
			continue
		assert_eq(g.atlas.facilities().size(), old.atlas.facilities().size() + 1)
		for i in old.atlas.facilities().size():
			assert_eq(g.atlas.facilities()[i]["center"], old.atlas.facilities()[i]["center"], tag + "다른 시설은 그 자리")
		var z: Dictionary = g.toxic_zones()[0]
		var at: Vector2 = z["center"]
		assert_eq(g.biome(at.x, at.y), "deadland", tag + "가운데는 오염된 땅")
		assert_almost(g.toxic_at(at.x, at.y), 1.0, 0.01, tag + "가운데 공기가 가장 독함")
		assert_almost(g.toxic_at(at.x + float(z["air"]) + float(z["edge"]) + 1.0, at.y), 0.0, 0.001, tag + "밖은 맑음")
		var gate := FacilityGen.to_world(c, Vector2(0, 62))
		assert_true(g.toxic_at(gate.x, gate.y) < 0.6, tag + "정문 앞은 아직 옅음 %.2f" % g.toxic_at(gate.x, gate.y))
		assert_almost(g.toxic_at(0.0, 0.0), 0.0, 0.001, tag + "시작점은 맑음")
		for t: Dictionary in g.atlas.all_towns():
			var r: Rect2 = t["bbox"]
			assert_almost(g.toxic_at(r.get_center().x, r.get_center().y), 0.0, 0.001, tag + "마을은 맑음")


func test_layout_data_is_valid() -> void:
	f = _find(TerrainGen.new(cfg))
	var def: Dictionary = f["def"]
	var kinds := {}
	var steps := {}  # 단계 → 그 장치의 수
	for e: Dictionary in def["buildings"]:
		var own: Vector2 = FacilityGen.SIZES[e["type"]]
		var data := FacilityShapes.build(e["type"], 7, "t_", Transform3D())
		for c: Dictionary in data["containers"]:
			kinds[c["kind"]] = true
			assert_true(absf(c["pos"].x) < own.x and absf(c["pos"].z) < own.y, "%s의 상자는 건물 안 %s" % [e["type"], c["pos"]])
		for n: Dictionary in data["nodes"]:
			if n["kind"] == "device" and n.has("step"):
				if e.get("devices", true):
					steps[n["step"]] = int(steps.get(n["step"], 0)) + 1
		var body := AABB()
		for b: Dictionary in data["boxes"]:
			if b["collide"]:
				body = body.merge((b["xform"] as Transform3D) * AABB(-b["size"] * 0.5, b["size"]))
		assert_true(maxf(absf(body.position.x), body.end.x) <= own.x + 0.05 and maxf(absf(body.position.z), body.end.z) <= own.y + 0.05, "%s의 몸통은 자리 크기 안 %s" % [e["type"], body])
	for k: String in kinds:
		assert_true(LootDB.has_container(k), "상자 종류 " + k)
	for k: String in ["chem_shelf", "chem_vault", "hazmat_locker", "decon_locker"]:
		assert_true(kinds.has(k), k + "가 있음")
	for st: Dictionary in def["power"]["steps"]:
		assert_eq(int(steps.get(st["id"], 0)), 1, "단계마다 장치 하나: " + str(st["id"]))
	for r: Array in def["residents"]:
		assert_true(ZombieDB.types().has(r[0]), "좀비 종류 " + str(r[0]))


# ---------------------------------------------------------------- 공기와 몸

func test_bare_breath_poisons_and_clean_air_clears_it() -> void:
	await _go(-14, -23)
	assert_gt(ToxicAir.at(get_tree(), cm.gen, player.global_position), 0.9, "공장 안쪽 공기는 독함")
	_breathe(10.0)
	var after := player.stats.toxin
	assert_almost(after, 25.0, 3.0, "맨얼굴 10초")
	assert_true(player.stats.toxin > 20.0)
	player.stats.fatigue = 90.0
	assert_eq(GameCommands.rest.sleep_blocker(player), "air", "독한 공기 속에서는 못 잠")
	player.global_position = Vector3(0, 60, 0)
	_breathe(10.0)
	assert_almost(player.stats.toxin, after - 6.0, 1.5, "맑은 곳에서 천천히 빠짐")
	assert_almost(player.stats.toxic_dose, 0.0, 0.001)


func test_poison_hurts_blocks_healing_and_antitoxin_cures() -> void:
	await _go(0, 200)
	var s := player.stats
	s.poison(80.0)
	assert_true(s.is_badly_poisoned())
	var hp := s.health
	for i in 20:
		s.tick(0.1, false)
	assert_true(s.health < hp, "깊은 중독은 체력을 깎음 %.1f → %.1f" % [hp, s.health])
	player.inventory.add_item("antitoxin", 1)
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("antitoxin")), "used")
	assert_true(s.toxin < 21.0, "해독제로 씻어 냄 %.1f" % s.toxin)
	var saved := s.to_dict()
	s.poison(50.0)
	s.from_dict(saved)
	assert_true(s.toxin < 21.0, "저장·불러오기")
	s.reset()
	assert_almost(s.toxin, 0.0, 0.001, "되살아나면 맑음")


func test_mask_filter_wears_down_swaps_and_runs_out() -> void:
	await _go(-14, -23)
	_wear("gas_mask")
	assert_eq(player.gear.filter_left(), 300)
	player.inventory.add_item("mask_filter", 1)
	_breathe(20.0)
	assert_almost(player.gear.filter_left(), 280, 2, "독한 공기에서 1초에 1씩")
	assert_true(player.stats.toxin < 10.0, "숨은 막고 살갗으로만 조금 %.1f" % player.stats.toxin)
	player.gear.use_filter(280.0)
	assert_eq(player.gear.filter_left(), 0)
	assert_eq(player.gear.worn_id("face"), "gas_mask", "다 돼도 방독면은 남음")
	assert_eq(GameCommands.items.request_use_slot(player, player.inventory.first_slot_of("mask_filter")), "used")
	assert_eq(player.gear.filter_left(), 300, "새 필터")
	# 숨 쉬다 다 되면 저절로 간다
	player.inventory.add_item("mask_filter", 1)
	player.gear.use_filter(299.0)
	_breathe(3.0)
	assert_gt(player.gear.filter_left(), 290, "가방의 필터로 저절로 갊")
	assert_eq(player.inventory.count_item("mask_filter"), 0)
	player.gear.use_filter(400.0)
	_breathe(1.0)
	assert_false(player.breathing.masked, "필터가 없으면 못 거름")
	# 맑은 곳에서는 닳지 않는다
	player.gear.refill_filter()
	player.global_position = Vector3(0, 60, 0)
	_breathe(20.0)
	assert_eq(player.gear.filter_left(), 300)


func test_mask_and_suit_together_keep_everything_out() -> void:
	await _go(-14, -23)
	_wear("gas_mask")
	_wear("hazmat_suit")
	_breathe(30.0)
	assert_almost(player.stats.toxin, 0.0, 0.001, "방독면 + 방호복")
	var g := WornGear.new()
	assert_almost(Breathing.dose_share(g, player.stats.cfg["toxin"]), 1.0, 0.001, "맨몸은 그대로 다")


func test_poisoned_player_coughs_and_zombies_hear() -> void:
	await _go(0, 200)
	var heard := [0]
	var on_noise := func(_p: Vector3, _r: float) -> void: heard[0] += 1
	EventBus.noise_emitted.connect(on_noise)
	_breathe(15.0)
	assert_eq(heard[0], 0, "멀쩡하면 기침하지 않음")
	player.stats.poison(60.0)
	_breathe(15.0)
	EventBus.noise_emitted.disconnect(on_noise)
	assert_gt(heard[0], 0, "중독되면 기침 소리")


# ---------------------------------------------------------------- 오염체

func test_toxic_zombie_poisons_and_leaves_gas() -> void:
	await _go(0, 200)
	var z: Zombie = load("res://game/zombies/zombie.tscn").instantiate()
	world.add_child(z)
	z.activate("toxic", player.global_position + Vector3(1.2, 0, 0), 7)
	await physics_frames(3)
	z.take_damage(9999.0)
	await physics_frames(3)
	var clouds := get_tree().get_nodes_in_group(GasCloud.GROUP)
	assert_eq(clouds.size(), 1, "쓰러진 자리에 독가스")
	if clouds.is_empty():
		return
	assert_gt(ToxicAir.at(get_tree(), cm.gen, (clouds[0] as Node3D).global_position), 1.0, "맑은 땅에서도 구름 속은 독함")
	assert_almost(GasCloud.strength_at(get_tree(), (clouds[0] as Node3D).global_position + Vector3(6, 0, 0)), 0.0, 0.001, "조금 떨어지면 괜찮음")
	for i in 9:
		GasCloud.release(world, Vector3(i * 20.0, 0, 0), {"radius": 3.0, "seconds": 5.0, "strength": 1.0})
	assert_true(get_tree().get_nodes_in_group(GasCloud.GROUP).size() <= GasCloud.MAX, "한 번에 떠 있는 수를 지킴")


# ---------------------------------------------------------------- 정화탑

func test_scrubber_cleans_the_air_for_a_while() -> void:
	await _go(18, 6)
	var spot := _at(-14, -23, 1.0)
	assert_gt(ToxicAir.at(get_tree(), cm.gen, spot), 0.9)
	assert_eq(sys.missing_steps(ID).size(), 3)
	player.inventory.add_item("charcoal", 25)
	player.inventory.add_item("cloth", 5)
	var hopper := _device("hopper")
	assert_true(hopper != null, "활성탄 투입구")
	for st: String in ["breaker", "valve", "carbon"]:
		var d: FacilityDevice = null
		for n: Node in world.find_children("*", "Node3D", true, false):
			if n is FacilityDevice and n.facility == ID and n.step == st:
				d = n
		assert_true(d != null, "장치 " + st)
		if d == null:
			return
		player.global_position = d.global_transform * Vector3(0, 0.05, 1.1)
		assert_true(GameCommands.sites.request_use_device(player, d), "단계 " + st)
	assert_true(sys.missing_steps(ID).is_empty(), "준비 끝")
	var lever := _device("lever")
	player.global_position = lever.global_transform * Vector3(0, 0.05, 1.1)
	assert_true(GameCommands.sites.request_use_device(player, lever), "정화탑 돌리기")
	assert_eq(sys.power(ID), FacilitySystem.POWER_STARTING)
	assert_gt(ToxicAir.at(get_tree(), cm.gen, spot), 0.9, "아직은 독함")
	for i in 90:
		sys._physics_process(1.0)
	assert_eq(sys.power(ID), FacilitySystem.POWER_ON, "버티면 돎")
	assert_almost(ToxicAir.at(get_tree(), cm.gen, spot), 0.0, 0.001, "지대의 공기가 맑아짐")
	assert_true(sys.has_step(ID, "breaker"))
	WorldTime.day += 4
	for i in 3:
		sys._physics_process(1.0)
	assert_eq(sys.power(ID), FacilitySystem.POWER_OFF, "며칠 뒤 멈춤")
	assert_gt(ToxicAir.at(get_tree(), cm.gen, spot), 0.9, "다시 독해짐")
	assert_true(sys.has_step(ID, "breaker"), "차단기는 그대로")
	assert_eq(sys.missing_steps(ID).size(), 2, "밸브와 활성탄부터 다시")

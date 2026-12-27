## v0.87: 기후 지역(월드 판 15) — 눈 지대와 마른 땅의 자리, 땅·식물, 기온·더위, 지역 날씨, 새 자원과 물건, 예전 판은 그대로.
extends TestCase

const SEEDS := [20261217, 1, 3]
const COLD := ["snowfield", "taiga", "snow"]
const DRY := ["desert", "scrub", "badlands", "palm_beach"]

var cfg: Dictionary
var world: Node3D


func before_each() -> void:
	cfg = DataFiles.load_dict("res://data/world.json")["terrain"]


func after_each() -> void:
	WorldTime.reset(1)
	if is_instance_valid(world):
		world.free()
	world = null


func assert_between(v: float, lo: float, hi: float, msg := "") -> void:
	assert_true(v >= lo and v <= hi, "%s %.2f는 %.2f~%.2f 밖" % [msg, v, lo, hi])


func _gen(sd := 20261217, v := TerrainGen.LATEST_WORLD) -> TerrainGen:
	return TerrainGen.new(cfg, DataFiles.load_dict("res://data/buildings.json"), v, sd)


## 섬 전체를 성기게 훑어 땅인 점마다 f(x, z)를 부른다.
func _each_land(g: TerrainGen, f: Callable, step := 96.0) -> void:
	var r := g.island.radius
	for i in range(-ceili(r / step), ceili(r / step) + 1):
		for j in range(-ceili(r / step), ceili(r / step) + 1):
			var p := g.island.center + Vector2(i, j) * step
			if g.island.coarse(p.x, p.y) > g.island.sea + 0.5:
				f.call(p.x, p.y)


## 바이옴 b가 둘레까지 이어지는 평평한 자리.
func _spot(g: TerrainGen, want: Array) -> Vector2:
	var best := [Vector2.INF]
	_each_land(g, func(x: float, z: float) -> void:
		if best[0] == Vector2.INF and g.biome(x, z) in want and g.slope(x, z) < 0.2 and g.water_depth(x, z) <= 0.0:
			for k in 6:
				var q := Vector2(x, z) + Vector2.from_angle(k * TAU / 6.0) * 24.0
				if not g.biome(q.x, q.y) in want:
					return
			best[0] = Vector2(x, z), 64.0)
	return best[0]


# ---------------------------------------------------------------- 자리

func test_regions_split_the_island() -> void:
	for sd: int in SEEDS:
		var g := _gen(sd)
		var n := {"all": 0, "cold": 0, "dry": 0}
		_each_land(g, func(x: float, z: float) -> void:
			var c := g.climate(x, z)
			n["all"] += 1
			n["cold"] += 1 if c.x > 0.5 else 0
			n["dry"] += 1 if c.y > 0.5 else 0
			assert_true(minf(c.x, c.y) < 0.5, "눈과 사막이 겹치지 않음"))
		assert_between(float(n["cold"]) / n["all"], 0.2, 0.45, "시드 %d 눈 지대" % sd)
		assert_between(float(n["dry"]) / n["all"], 0.12, 0.35, "시드 %d 마른 땅" % sd)
		assert_eq(g.zone_names().size(), 2)


func test_start_and_first_town_are_mild() -> void:
	for sd: int in SEEDS + [77, 4242, 5]:
		var g := _gen(sd)
		assert_eq(g.climate(0.0, 0.0), Vector2.ZERO, "시드 %d" % sd)
		for k in 8:
			var p := Vector2.from_angle(k * TAU / 8.0) * 150.0
			assert_lt(maxf(g.climate(p.x, p.y).x, g.climate(p.x, p.y).y), 0.5, "시드 %d 시작점 둘레" % sd)


func test_biomes_follow_the_region() -> void:
	var g := _gen()
	var seen := {}
	_each_land(g, func(x: float, z: float) -> void:
		var b := g.biome(x, z)
		var c := g.climate(x, z)
		seen[b] = true
		if c.x > 0.5:
			assert_true(b in COLD or b == "beach", "눈 지대의 %s" % b)
		elif c.y > 0.5:
			assert_true(b in DRY, "마른 땅의 %s" % b)
		else:
			assert_false(b in ["snowfield", "taiga"] or b in DRY, "온화한 곳의 %s" % b)
		assert_true(g.kin(b) in ["plains", "forest", "hills", "beach", "snow"]))
	for b: String in ["plains", "forest", "hills", "snowfield", "taiga", "desert", "scrub", "badlands"]:
		assert_true(seen.has(b), "%s 없음" % b)


func test_old_worlds_have_no_regions() -> void:
	var old := _gen(20261217, 14)
	assert_false(old.has_climate())
	assert_eq(old.zone_names(), [])
	_each_land(old, func(x: float, z: float) -> void:
		assert_eq(old.climate(x, z), Vector2.ZERO)
		assert_true(old.biome(x, z) in ["plains", "forest", "hills", "beach", "snow"])
		assert_eq((GroundPaint.ground_point(old, x, z)[0] as Color).a, 1.0, "갈라진 땅 없음"), 200.0)
	assert_eq(old.heat_at(900.0, -900.0, 0.0), 0.0)


## 땅의 모양은 지역과 상관없다(색과 식물만 다름).
func test_regions_do_not_move_the_land() -> void:
	var a := _gen(1, 14)
	var b := _gen(1)
	var n := [0, 0]
	_each_land(b, func(x: float, z: float) -> void:
		assert_eq(a.island.coarse(x, z), b.island.coarse(x, z))
		n[0] += 1
		n[1] += 1 if a.height(x, z) == b.height(x, z) else 0, 200.0)
	assert_gt(float(n[1]) / n[0], 0.93, "작은 볼거리가 옮겨 간 자리만 다름")


# ---------------------------------------------------------------- 땅과 식물

func test_ground_materials() -> void:
	var g := _gen()
	var s := _spot(g, ["snowfield"])
	assert_gt((GroundPaint.ground_point(g, s.x, s.y)[1] as Color).a, 0.6, "설원은 눈")
	assert_eq(Footing.on_ground(g, s.x, s.y), "step_snow")
	var cracked := [0.0]
	var sandy := [0.0]
	_each_land(g, func(x: float, z: float) -> void:
		if g.biome(x, z) == "desert":
			var p := GroundPaint.ground_point(g, x, z)
			cracked[0] = maxf(cracked[0], 1.0 - (p[0] as Color).a)
			sandy[0] = maxf(sandy[0], (p[1] as Color).g))
	assert_gt(cracked[0], 0.6, "갈라진 땅이 드러난 곳")
	assert_gt(sandy[0], 0.6, "모래벌판")


func test_plants_match_the_region() -> void:
	var g := _gen()
	var allowed := {"taiga": ["tree_snow", "rock", "iron", "sulfur"], "desert": ["rock", "scrap", "iron", "sulfur", "palm", "dead_tree", "cactus", "dry_bush"]}
	for b: String in allowed:
		var at := _spot(g, [b])
		var c := Vector2i((at / g.chunk_size).floor())
		var kinds := {}
		for dx in range(-1, 2):
			for dz in range(-1, 2):
				for o: Dictionary in ChunkBuilder.build_chunk(g, c.x + dx, c.y + dz)["objects"]:
					var p := g.chunk_origin(c.x + dx, c.y + dz) + (o["pos"] as Vector3)
					if g.biome(p.x, p.z) == b and o["kind"] != "barrel":
						kinds[o["kind"]] = int(kinds.get(o["kind"], 0)) + 1
		for k: String in kinds:
			assert_true(k in allowed[b] or HarvestDB.def(k).get("strike", false) and k in HarvestDB.ROCKS, "%s의 %s" % [b, k])
		assert_gt(int(kinds.get("tree_snow" if b == "taiga" else "cactus", 0)), 0, "%s의 식물 %s" % [b, kinds])


## 야자수는 물가에만 선다.
func test_palms_stand_near_water() -> void:
	var g := _gen()
	var found: Array[Vector2] = []
	_each_land(g, func(x: float, z: float) -> void:
		if g.biome(x, z) == "palm_beach":
			found.append(Vector2(x, z)), 40.0)
	assert_gt(found.size(), 0)
	var c := Vector2i((found[found.size() / 2] / g.chunk_size).floor())
	var palms := 0
	for dx in range(-1, 2):
		for dz in range(-1, 2):
			for o: Dictionary in ChunkBuilder.build_chunk(g, c.x + dx, c.y + dz)["objects"]:
				if o["kind"] == "palm":
					var p := g.chunk_origin(c.x + dx, c.y + dz) + (o["pos"] as Vector3)
					palms += 1
					assert_true(g.biome(p.x, p.z) == "palm_beach" or ChunkBuilder.near_water(g, p.x, p.z))
	assert_gt(palms, 0)


func test_new_trees_can_be_felled() -> void:
	for k: String in ["tree_snow", "palm", "dead_tree", "cactus"]:
		assert_true(HarvestDB.is_tree(k) and HarvestDB.is_strike(k) and bool(HarvestDB.def(k)["fells"]), k)
		var n := ResourceNode.new()
		n.kind = k
		n.node_id = "t_" + k
		add_child(n)
		n.refresh_weak(n.global_position + Vector3(0, 1.6, 2.0), false)
		assert_true(n.weak_active)
		assert_between(Vector2(n.weak_pos.x, n.weak_pos.z).length(), 0.0, 0.9, "%s 약점은 줄기에" % k)
		assert_true(ResourceNode.cut_meshes(k, 0).has("top"))
		n.free()
	assert_false(HarvestDB.gives_wood("cactus"))
	assert_eq(HarvestDB.gather_as("palm"), "tree")
	assert_eq(HarvestDB.gather_as("rock"), "rock")
	assert_eq(ModelLibrary.resource_variants("tree_snow").size(), 4)


func test_snow_lies_on_roofs() -> void:
	var b := DataFiles.load_dict("res://data/buildings.json")
	var site := {"seed": 5, "center": Vector2.ZERO, "pad_h": 0.0, "yaw": 0.0}
	for s: Dictionary in _gen().atlas.all_towns()[0]["lots"]:
		site = s
		break
	var plain := BuildingGen.build(site, b["types"]["house"], "a")
	var white := BuildingGen.build(site, b["types"]["house"], "a", true)
	assert_false((plain["mesh"] as Dictionary).has("roof_snow"))
	assert_true((white["mesh"] as Dictionary).has("roof_snow"))
	assert_eq(white["nav_faces"], plain["nav_faces"], "길찾기는 그대로")
	assert_eq(white["containers"], plain["containers"])


# ---------------------------------------------------------------- 기온과 날씨

func test_temperature_by_region() -> void:
	var g := _gen()
	var cold := _spot(g, ["snowfield"])
	var hot := _spot(g, ["desert"])
	assert_almost(g.cold_at(cold.x, cold.y), 14.0, 4.0)
	assert_eq(g.cold_at(0.0, 0.0), 0.0)
	assert_gt(g.heat_at(hot.x, hot.y, 0.0), 14.0, "한낮의 더위")
	assert_lt(g.heat_at(hot.x, hot.y, 1.0), 0.0, "밤에는 식음")
	assert_eq(g.falls_as(cold.x, cold.y), "snow")
	assert_eq(g.falls_as(hot.x, hot.y), "dry")
	assert_eq(g.falls_as(0.0, 0.0), "rain")


func test_weather_changes_with_the_ground() -> void:
	WorldTime.force_weather("storm")
	assert_eq(WorldTime.here_id(), "storm")
	assert_true(WorldTime.is_wet())
	WorldTime.ground = "snow"
	assert_eq(WorldTime.here_id(), "blizzard")
	assert_true(WorldTime.is_wet())
	assert_lt(WorldTime.wetness(), 0.7, "눈은 비보다 덜 젖음")
	WorldTime.ground = "dry"
	assert_eq(WorldTime.here_id(), "sandstorm")
	assert_false(WorldTime.is_wet())
	assert_eq(WorldTime.wetness(), 0.0)
	assert_lt(WorldTime.zombie_sight_multiplier(), 0.6)
	WorldTime.force_weather("rain")
	assert_eq(WorldTime.here_id(), "overcast", "마른 땅에는 비가 오지 않음")
	WorldTime.force_weather("clear")
	assert_eq(WorldTime.here_id(), "clear")
	assert_eq(WorldTime.here_cfg(), WorldTime.weather_cfg())
	assert_eq(float(WorldTime.weather_cfg("storm")["light"]), 0.35, "섬 전체 날씨 값은 바뀌지 않음")


func test_every_local_weather_has_a_sound_level() -> void:
	var db: Dictionary = DataFiles.load_dict("res://data/sfx.json")["ambient"]["wind_db"]
	for falls: String in WorldTime.cfg["weather"]["local"]:
		for w: String in WorldTime.cfg["weather"]["local"][falls]:
			assert_true(WorldTime.cfg["weather"]["states"].has(w))
			assert_true(db.has(WorldTime.cfg["weather"]["local"][falls][w]["id"]))
	var c := {"where": "outside", "biome": "desert", "ruin": 0.0, "mine": false, "dark": 0.0, "weather": "sandstorm", "wind": 1.0, "shore": 0.0, "stream": 0.0, "sea": 0.0, "roof": false}
	assert_eq(Ambience.calls(c)["thunder"], 0.0, "모래바람에는 천둥이 없음")
	assert_gt(Ambience.beds(c)["high_wind"], 0.3)


func test_rain_reaches_machines_by_region() -> void:
	var sim := FactorySim.new()
	var a := 1
	var b := 2
	sim.add_machine(a, "rain_collector", Vector3.ZERO)
	sim.add_machine(b, "rain_collector", Vector3(5, 0, 0))
	sim.machines[b].rain_share = 0.0
	for i in 60:
		sim.tick(1.0, 1.0, 1.0)
	assert_gt(int(sim.machines[a].outputs.get("rain_water", 0)), 0)
	assert_eq(int(sim.machines[b].outputs.get("rain_water", 0)), 0, "마른 땅에서는 안 모임")
	assert_eq(sim.machines[b].status, "waiting_rain")


# ---------------------------------------------------------------- 더위

func _stats() -> SurvivalStats:
	return SurvivalStats.new(DataFiles.load_dict("res://data/survival.json"))


func test_heat_exhausts_and_strikes() -> void:
	var s := _stats()
	for i in 200:
		s.tick(1.0, false, 36.0)
	assert_true(s.is_hot(), "%.2f" % s.body_temp)
	assert_false(s.is_heatstruck(), "가만히 있으면 열사병까지는 아님")
	var worn := _stats()
	var hp := worn.health
	for i in 200:
		worn.tick(1.0, true, 40.0)
		worn.stamina = 100.0
	assert_true(worn.is_heatstruck(), "두껍게 입고 달리면 열사병 %.2f" % worn.body_temp)
	assert_lt(worn.health, hp)
	var mild := _stats()
	for i in 200:
		mild.tick(1.0, true, 19.0)
	assert_false(mild.is_hot(), "온화한 곳에서는 달려도 덥지 않음")


func test_fever_alone_is_not_heatstroke() -> void:
	var s := _stats()
	s.infection = 100.0
	assert_lt(s.target_body_temp(20.0, 0.0, true), float(s.cfg["temperature"]["heatstroke_threshold"]))


func test_drinking_and_getting_wet_cool_down() -> void:
	var s := _stats()
	s.body_temp = 39.4
	s.thirst = 40.0
	assert_true(s.apply_effects({"thirst": 40}))
	assert_lt(s.body_temp, 39.1)
	assert_lt(s.target_body_temp(36.0, 1.0, false), s.target_body_temp(36.0, 0.0, false) - 1.0)
	s.body_temp = 36.0
	s.apply_effects({"thirst": 40})
	assert_almost(s.body_temp, 36.0, 0.001, "덥지 않으면 그대로")


func test_clothes_and_hat_in_the_heat() -> void:
	var w := WornGear.new()
	assert_almost(w.felt_temperature(36.0, 12.0, 0.0, 28.0), 36.0, 0.001)
	w.put_on({"id": "fur_coat"})
	assert_gt(w.felt_temperature(36.0, 12.0, 0.0, 28.0), 38.0, "털외투는 더 더움")
	assert_eq(w.felt_temperature(20.0, 12.0, 0.0, 28.0), 20.0, "선선하면 그대로")
	w.take_off("body")
	w.put_on({"id": "sun_hat"})
	assert_almost(w.felt_temperature(36.0, 12.0, 0.0, 28.0), 31.0, 0.001)
	assert_almost(w.felt_temperature(30.0, 12.0, 0.0, 28.0), 28.0, 0.001, "시원해지지는 않음")
	assert_true(WornGear.describe("sun_hat").contains("5"))


# ---------------------------------------------------------------- 실제 월드

func test_player_feels_the_region() -> void:
	var g := _gen()
	var hot := _spot(g, ["desert"])
	var cold := _spot(g, ["snowfield"])
	WorldTime.reset(1)
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(12.0)
	WorldTime.force_weather("rain")
	SaveSystem.pending_seed = 20261217
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = false
	add_child(world)
	var p: Player = world.get_node("Player")
	p.use_device_input = false
	var cm: ChunkManager = world.get_node("ChunkManager")
	var ctl := world.get_node("EnvironmentController")
	for e: Array in [[hot, "overcast", 30.0, 40.0], [cold, "snow", -8.0, 6.0]]:
		var at: Vector2 = e[0]
		p.global_position = Vector3(at.x, cm.gen.height(at.x, at.y) + 0.2, at.y)
		cm.load_around_now(p.global_position, 1)
		await physics_frames(40)
		assert_eq(WorldTime.here_id(), e[1])
		assert_between(p.senses.local_temperature(), e[2], e[3])
		ctl.apply_now()
		assert_false(ctl.rain.emitting)
		assert_eq(ctl.snow.emitting, e[1] == "snow")
	assert_eq(p.senses.regions_met, ["dry", "cold"], "처음 들어선 지역을 알림")
	assert_eq(p.save_state()["regions_met"], ["dry", "cold"])
	WorldTime.force_weather("storm")
	assert_between(p.senses.wetness(), 0.3, 0.7, "눈보라에는 반쯤 젖음")
	WorldTime.ground = "dry"
	ctl.apply_now()
	assert_true(ctl.sand.emitting and not ctl.snow.emitting)
	assert_almost(p.senses.feel(36.0, 15.0), 36.0, 0.001, "모닥불이 더위를 보태지 않음")
	assert_almost(p.senses.feel(5.0, 30.0), 24.0, 0.001)

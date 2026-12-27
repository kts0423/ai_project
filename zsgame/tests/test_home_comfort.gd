## 가구와 아늑함(v0.61): 서로 다른 가구 합, 지붕, 불·촛불, 푹 쉼, 양탄자 위 배치, 목표.
extends TestCase

var arena: Node3D
var ground: StaticBody3D
var player: Player
var bs: BuildingSystem
var fs: FactorySystem


func before_each() -> void:
	var a := TestHelpers.make_arena(self)
	arena = a["root"]
	player = a["player"]
	ground = arena.get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	player.global_position = Vector3(0, 0.05, 12)
	await physics_frames(3)


func _put(type: String, pos: Vector3) -> StructurePiece:
	return bs.place(type, Transform3D(Basis(), pos), 1.0, "", 0, true)


func test_comfort_counts_different_furniture() -> void:
	var at := Vector3(0, 0, 0)
	assert_eq(fs.comfort_at(at), 0.0)
	_put("chair", Vector3(1, 0, 0))
	_put("chair", Vector3(2, 0, 0))
	assert_eq(fs.comfort_at(at), 10.0, "같은 의자는 한 번만")
	_put("table", Vector3(0, 0, 3))
	_put("bed", Vector3(-3, 0, 0))
	assert_eq(fs.comfort_at(at), 30.0)
	assert_almost(fs.comfort_at(at, false), 12.0, 0.01, "지붕이 없으면 덜함")
	_put("sofa", Vector3(20, 0, 0))
	assert_eq(fs.comfort_at(at), 30.0, "먼 것은 안 셈")
	assert_eq(fs.comfort_at(Vector3(0, 6, 0)), 0.0, "다른 층")
	var hearth := _put("fireplace", Vector3(3, 0, 3))
	assert_eq(fs.comfort_at(at), 30.0, "꺼진 벽난로는 안 셈")
	fs.sim.insert(fs.sim.get_machine(hearth.piece_id), "wood", 5)
	fs.advance(0.5)
	assert_eq(fs.comfort_at(at), 50.0, "불을 피우면")
	assert_gt(fs.warmth_at(Vector3(3, 0, 1)), 15.0, "따뜻함")
	for t: String in ["rug", "shelf", "planter", "lantern", "sofa"]:
		_put(t, Vector3(-2, 0, 4))
	assert_eq(fs.comfort_at(at), 96.0)


func test_resting_and_rested_bonus() -> void:
	var home := SurvivalStats.new()
	var plain := SurvivalStats.new()
	for st: SurvivalStats in [home, plain]:
		st.fatigue = 50.0
		st.health = 20.0
	home.comfort = 80.0
	for i in 60:
		home.tick(1.0, false)
		plain.tick(1.0, false)
	assert_lt(home.fatigue, 50.0, "집에서는 피로가 풀림")
	assert_gt(plain.fatigue, 50.0)
	assert_gt(home.health - 20.0, (plain.health - 20.0) * 2.0, "체력도 빨리 회복")
	assert_almost(home.rested, 576.0, 0.1, "아늑함에 비례해 쌓임(720초의 80%)")
	assert_eq(plain.rested, 0.0)
	# 집을 나서면
	home.comfort = 0.0
	home.fatigue = 10.0
	plain.fatigue = 10.0
	home.stamina = 0.0
	plain.stamina = 0.0
	for i in 4:
		home.tick(1.0, false)
		plain.tick(1.0, false)
	assert_almost(home.rested, 572.0, 0.1, "나가 있는 동안 줄어듦")
	assert_almost((home.fatigue - 10.0) / (plain.fatigue - 10.0), 0.6, 0.02, "덜 지침")
	assert_gt(home.stamina, plain.stamina * 1.25, "스태미나 빨리 참")
	var back := SurvivalStats.new()
	back.from_dict(home.to_dict())
	assert_almost(back.rested, 572.0, 0.1, "저장됨")
	# 잠도 아늑한 곳에서 더 빨리
	var a := SurvivalStats.new()
	var b := SurvivalStats.new()
	a.fatigue = 90.0
	b.fatigue = 90.0
	a.comfort = 100.0
	a.sleep_tick(10.0)
	b.sleep_tick(10.0)
	assert_almost((90.0 - a.fatigue) / (90.0 - b.fatigue), 1.6, 0.01)


func test_player_feels_home_and_hud() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	# 지붕: 토대 네 귀퉁이에 벽을 세우고 바닥을 얹는 대신 머리 위 덮개 하나로 충분하다
	bs.place("floor", Transform3D(Basis(), Vector3(0, 3, 12)), 1.0, "wood")
	for e: Array in [["bed", 2.0], ["table", -2.0]]:
		_put(e[0], Vector3(e[1], 0, 12))
	await physics_frames(40)
	assert_almost(player.stats.comfort, 20.0, 0.1)
	await process_frames(2)
	assert_true(hud.vitals._comfort_label.visible and hud.vitals._comfort_label.text.contains("아늑함 20"), hud.vitals._comfort_label.text)
	player.global_position = Vector3(40, 0.05, 12)
	await physics_frames(40)
	await process_frames(2)
	assert_eq(player.stats.comfort, 0.0)
	assert_true(hud.vitals._comfort_label.text.begins_with("푹 쉼"), hud.vitals._comfort_label.text)


func test_rug_goes_under_furniture() -> void:
	bs.place("foundation", Transform3D(Basis(), Vector3(0, 0.3, 0)), 1.0, "wood")
	await physics_frames(2)
	var from := Vector3(0, 2, 5)
	var deck := {"collider": bs.pieces[1], "position": Vector3(0, 0.3, 0), "normal": Vector3.UP, "from": from, "dir": Vector3(0, -0.3, -1).normalized()}
	var ev := bs.placer.evaluate("rug", deck, from, 0.0)
	assert_true(ev["ok"], ev["reason"])
	var bad := {"collider": ground, "position": Vector3(10, 0, 0), "normal": Vector3.UP, "from": from, "dir": Vector3.DOWN}
	assert_false(bs.placer.evaluate("rug", bad, from, 0.0)["ok"], "땅에는 못 깖")
	var rug := bs.place("rug", ev["xform"], ev["depth"], "", 0, ev["grounded"])
	await physics_frames(2)
	assert_eq(rug.supporters, [1] as Array[int], "바닥이 받침")
	assert_true(rug.nav_solids().is_empty(), "좀비 길을 막지 않음")
	assert_false(rug.can_interact())
	assert_false(bs.placer.evaluate("rug", deck, from, 0.0)["ok"], "겹쳐 깔 수 없음")
	var on_rug := {"collider": rug, "position": Vector3(0.3, 0.33, 0.2), "normal": Vector3.UP, "from": from, "dir": Vector3(0, -0.3, -1).normalized()}
	ev = bs.placer.evaluate("table", on_rug, from, 0.0)
	assert_true(ev["ok"], ev["reason"])
	assert_almost(ev["xform"].origin.y, 0.3, 0.001, "바닥 높이에")
	var table := bs.place("table", ev["xform"], ev["depth"], "", 0, ev["grounded"])
	bs.destroy(rug)
	assert_true(is_instance_valid(table) and bs.pieces.has(table.piece_id), "양탄자를 걷어도 탁자는 남음")


func test_lantern_lights_without_power() -> void:
	var l := _put("lantern", Vector3.ZERO)
	var m := fs.sim.get_machine(l.piece_id)
	WorldTime.reset()
	WorldTime.set_hour(23.0)
	for i in 20:
		await physics_frames(3)
	assert_eq(m.status, "working", "밤에 켜짐")
	assert_true(l.power_look.lit)
	assert_true(fs.is_lit(Vector3(2, 0, 0)))
	assert_eq(fs.sim.network_of(m), null, "전력망과 상관없음")


func test_comfort_objective() -> void:
	bs.place("floor", Transform3D(Basis(), Vector3(0, 3, 12)), 1.0, "wood")
	player.objectives.from_dict({"active": true, "step": 13, "id": "comfort"})
	_put("bed", Vector3(2, 0, 12))
	_put("chair", Vector3(-1, 0, 12))
	await physics_frames(3)
	EventBus.structure_built.emit("chair")
	assert_true(player.objectives.display_text().contains("(20/30)"), player.objectives.display_text())
	_put("table", Vector3(-2, 0, 13))
	EventBus.structure_built.emit("table")
	assert_eq(player.objectives.current()["id"], "furnace")

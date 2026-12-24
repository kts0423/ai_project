## v0.41 전기 방어(감지 센서·경보기·전기 울타리)와 자원 분류기.
extends TestCase

var arena: Node3D
var ground: Node
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var spawner: ZombieSpawner
var notes: PackedStringArray


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	player.global_position = Vector3(20, 0.1, 20)
	ground = (a["region"] as Node).get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	spawner = ZombieSpawner.new()
	spawner.enabled = false
	arena.add_child(spawner)
	notes = PackedStringArray()
	EventBus.notification.connect(_note)
	await physics_frames(5)


func after_each() -> void:
	EventBus.notification.disconnect(_note)


func _note(t: String) -> void:
	notes.append(t)


func _put(type: String, pos: Vector3, yaw := 0.0) -> FactorySim.Machine:
	var ev := bs.placer.evaluate(type, {"collider": ground, "position": pos, "normal": Vector3.UP}, pos + Vector3(0, 0.3, 4), yaw)
	assert_true(ev["ok"], type + ": " + str(ev["reason"]))
	return fs.sim.get_machine(bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"]).piece_id)


func _generator(pos: Vector3) -> FactorySim.Machine:
	var g := _put("generator", pos)
	fs.sim.insert(g, "wood", 50)
	return g


## 뇌를 끈 좀비: 그 자리에 서 있는다.
func _zombie(type: String, pos: Vector3) -> Zombie:
	var z := spawner.spawn(type, pos, 7)
	z.idle_left = 1e6
	return z


func test_data() -> void:
	assert_eq(MachineDB.load_errors, PackedStringArray())
	assert_eq(TechDB.validate(), PackedStringArray())
	for t: String in ["electric_fence", "sensor", "alarm"]:
		assert_eq(TechDB.unlocked_by("machines", t), "security")
	assert_eq(TechDB.unlocked_by("machines", "sorter"), "automation")
	assert_eq(GuardSystem.compass(Vector3(0, 0, -5)), "북")
	assert_eq(GuardSystem.compass(Vector3(5, 0, 0)), "동")
	assert_eq(GuardSystem.compass(Vector3(-3, 0, 3)), "남서")


func test_fence_shocks_touching_zombies_only_with_power() -> void:
	var f := _put("electric_fence", Vector3(0, 0, 0))
	var near := _zombie("walker", Vector3(0.3, 0, -0.55))
	var far := _zombie("walker", Vector3(0, 0, -2.2))
	await physics_frames(60)
	assert_eq(f.status, "no_power")
	assert_almost(near.health, near.max_health, 0.01, "전기가 없으면 그냥 울타리")
	_generator(Vector3(3, 0, 0))
	await physics_frames(30)
	assert_eq(f.status, "live", "센서가 없으면 늘 켜져 있음")
	assert_almost(near.health, near.max_health - 14.0, 0.01, "0.8초에 한 번")
	assert_gt(near.stun_left, 0.0)
	assert_almost(far.health, far.max_health, 0.01)
	await physics_frames(260)
	assert_true(near.is_dead(), "여러 번 닿으면 쓰러짐")
	assert_eq(fs.guards.shocks, 5)
	player.global_position = Vector3(0.5, 0.05, 0.5)
	var hp := player.stats.health
	await physics_frames(60)
	assert_almost(player.stats.health, hp, 0.5, "사람은 다치지 않음")


func test_shock_ignores_front_armor_and_does_not_stop_boss() -> void:
	_put("electric_fence", Vector3(0, 0, 0))
	_generator(Vector3(3, 0, 0))
	var a := _zombie("armored", Vector3(-0.6, 0, -0.55))
	a.face(Vector3(-0.6, 0, 5))
	var armor: float = a.skills.armor
	assert_gt(armor, 0.0)
	await physics_frames(20)
	assert_almost(a.health, a.max_health - 14.0, 0.01)
	assert_almost(a.skills.armor, armor, 0.01, "앞 철판은 전기를 막지 못함")
	a.deactivate()
	var boss := _zombie("tyrant", Vector3(0.4, 0, -1.0))
	await physics_frames(60)
	assert_lt(boss.health, boss.max_health)
	assert_almost(boss.stun_left, 0.0, 0.001)


func test_stunned_zombie_stops_then_goes_on() -> void:
	var z := spawner.spawn("runner", Vector3(0, 0, 0), 7)
	player.global_position = Vector3(0, 0.1, 9)
	z.hear_noise(player.global_position, 40.0)
	await physics_frames(40)
	assert_gt(Vector2(z.velocity.x, z.velocity.z).length(), 0.5)
	z.shock(1.0, 0.5)
	await physics_frames(2)
	var at := z.global_position
	await physics_frames(20)
	assert_almost(z.global_position.distance_to(at), 0.0, 0.05, "굳어 있음")
	await physics_frames(40)
	assert_gt(z.global_position.distance_to(at), 0.3, "풀리면 다시 움직임")


## 울타리 넷으로 둘러싼 사람을 노리는 좀비들: 실제 AI가 울타리를 부수려다 감전된다.
func test_fence_ring_holds_against_real_zombies() -> void:
	_generator(Vector3(0, 0, 4))
	for e: Array in [[Vector3(0, 0, -1.25), 0.0], [Vector3(0, 0, 1.25), 0.0], [Vector3(-1.32, 0, 0), PI * 0.5], [Vector3(1.32, 0, 0), PI * 0.5]]:
		_put("electric_fence", e[0], e[1])
	player.global_position = Vector3(0, 0.1, 0)
	await physics_frames(60)
	var zs: Array[Zombie] = []
	for x: float in [-1.0, 0.0, 1.0]:
		zs.append(spawner.spawn("walker", Vector3(x, 0, -7), 7))
	# 먼저 죽은 좀비는 3초 뒤 시체가 치워져 is_dead가 풀리므로 체력으로 본다
	for i in 180:
		for z in zs:
			z.hear_noise(player.global_position, 40.0)
		await physics_frames(10)
		if zs.all(func(z: Zombie) -> bool: return z.health <= 0.0):
			break
	assert_true(zs.all(func(z: Zombie) -> bool: return z.health <= 0.0), "남은 체력 %s" % str(zs.map(func(z: Zombie) -> float: return z.health)))
	assert_gt(zs.reduce(func(n: int, z: Zombie) -> int: return n + z.bash_hits, 0), 0, "울타리를 때리기는 함")
	assert_eq(bs.pieces.size(), 5, "울타리가 모두 버팀")


func test_sensor_switches_fence_and_alarm() -> void:
	var s := _put("sensor", Vector3(0, 0, 0))
	var f := _put("electric_fence", Vector3(3, 0, 0))
	var al := _put("alarm", Vector3(0, 0, 3))
	_generator(Vector3(3, 0, 3))
	await physics_frames(30)
	assert_eq([s.status, f.status, al.status], ["watching", "armed", "armed"])
	assert_almost(fs.sim.network_of(s).demand, 3.0, 0.01, "조용할 때는 센서만 전기를 씀")
	var heard: Array = []
	var listen := func(pos: Vector3, r: float) -> void: heard.append([pos, r])
	EventBus.noise_emitted.connect(listen)
	player.global_position = Vector3(0, 0.1, 20)
	_zombie("walker", Vector3(0, 0, -12))
	_zombie("walker", Vector3(2, 0, -14))
	await physics_frames(30)
	EventBus.noise_emitted.disconnect(listen)
	assert_eq([s.status, f.status, al.status], ["detected", "live", "ringing"])
	assert_almost(fs.sim.network_of(s).demand, 17.0, 0.01)
	assert_true(notes.has("경보: 북쪽 32m에 좀비 2"), str(notes))
	assert_true(heard.any(func(e: Array) -> bool: return e[1] == 24.0), "좀비도 듣는 소리")
	assert_true(fs.guards.is_sounding(al.id))
	spawner.despawn_all()
	await physics_frames(120)
	assert_eq(al.status, "ringing", "3초 동안은 이어짐")
	await physics_frames(100)
	assert_eq([s.status, f.status, al.status], ["watching", "armed", "armed"])
	assert_eq(notes.size(), 1, "알림은 한 번")


func test_sensor_needs_power_and_same_grid() -> void:
	var s := _put("sensor", Vector3(0, 0, 0))
	var lone := _put("alarm", Vector3(12, 0, 0))
	_generator(Vector3(14, 0, 0))
	_zombie("walker", Vector3(3, 0, 3))
	await physics_frames(40)
	assert_eq(s.status, "no_power")
	assert_true("\n".join(fs.panel.panel_info(s.id, null)["lines"]).contains("공급 0W / 사용 3W (부족 100%)"), str(fs.panel.panel_info(s.id, null)["lines"]))
	assert_eq(lone.status, "no_sensor", "다른 전력망의 센서는 모름")
	var g := _generator(Vector3(2, 0, 0))
	await physics_frames(30)
	assert_eq(s.status, "detected")
	assert_eq(lone.status, "no_sensor")
	s.enabled = false
	await physics_frames(30)
	assert_eq(s.status, "off")
	assert_true(g.enabled and notes.is_empty())
	fs.advance(30.0)
	assert_false(s.wanted, "자는 동안에는 조용한 것으로 침")


# --- 자원 분류기 ---

## 보관함 → 분류기 → 보관함 셋(고철, 돌, 나머지)
func _line(sim: FactorySim) -> Dictionary:
	var out := {}
	out["gen"] = sim.add_machine(1, "generator", Vector3(0, 0, 3))
	sim.insert(out["gen"], "wood", 50)
	out["src"] = sim.add_machine(2, "storage", Vector3(-4, 0, 0))
	out["sorter"] = sim.add_machine(3, "sorter", Vector3.ZERO)
	var i := 4
	for k: String in ["a", "b", "rest"]:
		out[k] = sim.add_machine(i, "storage", Vector3(4, 0, i))
		i += 1
	sim.add_link(2, 3, 3.0)
	for k in 3:
		out["l%d" % k] = sim.links[sim.add_link(3, 4 + k, 3.0)]
	return out


func test_sorter_splits_by_filter() -> void:
	var sim := FactorySim.new()
	var m := _line(sim)
	sim.insert(m["src"], "scrap_metal", 20)
	sim.insert(m["src"], "stone", 20)
	sim.insert(m["src"], "cloth", 8)
	assert_true(sim.set_pick(m["l0"], "scrap_metal"))
	assert_true(sim.set_pick(m["l1"], "stone"))
	assert_false(sim.set_pick(m["l0"], "없는것"))
	assert_false(sim.set_pick(sim.links[1], "stone"), "분류기에서 나가는 것만")
	for i in 60 * 40:
		sim.tick(1.0 / 60.0)
	assert_eq(m["a"].inputs, {"scrap_metal": 20})
	assert_eq(m["b"].inputs, {"stone": 20})
	assert_eq(m["rest"].inputs, {"cloth": 8})
	assert_eq(Array(sim.filter_choices(m["sorter"])), ["cloth", "scrap_metal", "stone"])


func test_sorter_full_branch_does_not_block_others_and_needs_power() -> void:
	var sim := FactorySim.new()
	var m := _line(sim)
	sim.set_pick(m["l0"], "scrap_metal")
	sim.insert(m["a"], "wood", 300)  # 고철 보관함이 가득 참
	sim.insert(m["sorter"], "scrap_metal", 10)
	sim.insert(m["src"], "stone", 10)
	for i in 60 * 20:
		sim.tick(1.0 / 60.0)
	assert_eq(int(m["b"].inputs.get("stone", 0)) + int(m["rest"].inputs.get("stone", 0)), 10, "돌은 계속 흐름")
	assert_false(m["b"].inputs.has("scrap_metal") or m["rest"].inputs.has("scrap_metal"), "맡은 곳이 있으면 딴 데로 새지 않음")
	assert_gt(int(m["b"].inputs.get("stone", 0)), 2, "나머지는 고르게")
	assert_gt(int(m["rest"].inputs.get("stone", 0)), 2)
	m["gen"].enabled = false
	sim.insert(m["sorter"], "stone", 5)
	for i in 300:
		sim.tick(1.0 / 60.0)
	assert_eq(m["sorter"].status, "no_power")
	assert_eq(int(m["sorter"].inputs["stone"]), 5, "전기가 없으면 멈춤")
	sim.remove_link(m["l0"].id)
	assert_true(m["sorter"].filters.is_empty(), "컨베이어를 없애면 맡긴 것도 풀림")


func test_sorter_panel_command_and_save() -> void:
	var so := _put("sorter", Vector3(0, 0, 0))
	var box := _put("storage", Vector3(0, 0, -4))
	_generator(Vector3(3, 0, 0))
	var lid := fs.create_link(fs.machine_piece(so.id), fs.machine_piece(box.id))
	fs.sim.insert(so, "stone", 1)
	player.global_position = Vector3(0, 0.1, 1.8)
	var info := fs.panel.panel_info(so.id, player.inventory)
	assert_true("\n".join(info["lines"]).contains("북쪽 3m 보관함 ← 나머지 모두"), str(info["lines"]))
	var open: Dictionary = (info["actions"] as Array).filter(func(a: Dictionary) -> bool: return a["kind"] == "sub")[0]
	assert_eq(open["label"], "북쪽 3m 보관함: 보낼 것 고르기 ▸")
	var act: Dictionary = fs.panel.sub_actions(so.id, open["sub"], player.inventory).filter(func(a: Dictionary) -> bool: return a.get("pick", "") == "stone")[0]
	assert_true(GameCommands.machines.request_sorter_pick(player, fs.machine_piece(so.id), act["link"], act["pick"], act["on"]))
	assert_eq(fs.sim.links[lid].picks, {"stone": [0, 0]})
	assert_false(GameCommands.machines.request_sorter_pick(player, fs.machine_piece(box.id), lid, ""), "다른 기계의 컨베이어")
	var data: Dictionary = JSON.parse_string(JSON.stringify(fs.save_state()))
	fs.load_state(data)
	assert_eq(fs.sim.links[lid].picks, {"stone": [0, 0]})
	assert_true(fs.sim.get_machine(so.id).filters.has("stone") and fs.sim.get_machine(so.id).seen.has("stone"))

## v0.84 전기 스위치·타이머·배터리 계기·전력 분배기와 자원 분류기의 최소·최대.
extends TestCase

var arena: Node3D
var ground: Node
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var _hour := 0.0


func before_each() -> void:
	_hour = WorldTime.hour
	WorldTime.set_hour(12.0)
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	player.global_position = Vector3(20, 0.1, 20)
	ground = (a["region"] as Node).get_child(0)
	bs = BuildingSystem.new()
	arena.add_child(bs)
	fs = FactorySystem.new()
	arena.add_child(fs)
	await physics_frames(5)


func after_each() -> void:
	WorldTime.set_hour(_hour)


func _put(type: String, pos: Vector3) -> FactorySim.Machine:
	var ev := bs.placer.evaluate(type, {"collider": ground, "position": pos, "normal": Vector3.UP}, pos + Vector3(0, 0.3, 4), 0.0)
	assert_true(ev["ok"], type + ": " + str(ev["reason"]))
	return fs.sim.get_machine(bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"]).piece_id)


## 숫자만 돌리는 전력망: 이름 → 기계. 모두 서로 이어질 만큼 가깝다.
func _net(sim: FactorySim, types: Array) -> Array:
	var out: Array = []
	for i in types.size():
		out.append(sim.add_machine(i + 1, types[i], Vector3(i * 0.4, 0, 0)))
	PowerGrid.rebuild_networks(sim)
	return out


func test_data() -> void:
	assert_eq(MachineDB.load_errors, PackedStringArray())
	assert_eq(TechDB.validate(), PackedStringArray())
	for t: String in ["power_switch", "power_timer"]:
		assert_eq(TechDB.unlocked_by("machines", t), "electric")
	for t: String in ["battery_gauge", "power_splitter"]:
		assert_eq(TechDB.unlocked_by("machines", t), "power_storage")


func test_switch_cuts_only_held_machines() -> void:
	var sim := FactorySim.new()
	var m := _net(sim, ["generator", "drill", "drill", "power_switch"])
	sim.insert(m[0], "wood", 20)
	assert_true(PowerControl.set_targets(sim, m[3], [m[1].id], true))
	sim.tick(0.1)
	assert_eq([m[1].status, m[2].status, m[3].status], ["working", "working", "feeding"])
	m[3].enabled = false
	sim.tick(0.1)
	assert_eq([m[1].status, m[2].status, m[3].status], ["cut", "working", "holding"])
	assert_true(m[1].enabled and not m[1].on, "사람이 켜 둔 것은 그대로")
	assert_almost(sim.network_of(m[2]).demand, 20.0, 0.01, "꺼 둔 기계는 전기를 쓰지 않음")
	var at: float = m[1].progress
	sim.tick(1.0)
	assert_almost(m[1].progress, at, 0.0001)
	sim.remove_machine(m[3].id)
	sim.tick(0.1)
	assert_eq(m[1].status, "working", "스위치를 없애면 풀림")


func test_two_devices_must_both_allow() -> void:
	var sim := FactorySim.new()
	var m := _net(sim, ["generator", "drill", "power_switch", "power_timer"])
	sim.insert(m[0], "wood", 20)
	PowerControl.set_targets(sim, m[2], [m[1].id], true)
	PowerControl.set_targets(sim, m[3], [m[1].id], true)
	sim.hour = 20.0
	sim.tick(0.1)
	assert_eq(m[1].status, "working")
	sim.hour = 9.0
	sim.tick(0.1)
	assert_eq(m[1].status, "cut", "타이머가 끔")
	sim.hour = 20.0
	m[2].enabled = false
	sim.tick(0.1)
	assert_eq(m[1].status, "cut", "스위치가 끔")


func test_targets_must_share_the_network() -> void:
	var sim := FactorySim.new()
	var m := _net(sim, ["generator", "power_switch", "battery", "storage"])
	var far := sim.add_machine(9, "drill", Vector3(40, 0, 0))
	PowerGrid.rebuild_networks(sim)
	assert_false(PowerControl.set_targets(sim, m[1], [far.id], true), "다른 전력망")
	assert_false(PowerControl.set_targets(sim, m[1], [m[2].id], true), "배터리는 맡길 수 없음")
	assert_false(PowerControl.set_targets(sim, m[1], [m[3].id], true), "전기와 상관없는 것")
	assert_false(PowerControl.set_targets(sim, m[0], [m[0].id], true), "장치가 아님")
	assert_true(PowerControl.set_targets(sim, m[1], [m[0].id], true), "연료 발전기는 됨")
	assert_eq(PowerControl.reachable(sim, m[1]).size(), 1)


func test_timer_hours_and_marks() -> void:
	assert_true(PowerControl.in_hours(18.0, 18, 6) and PowerControl.in_hours(23.9, 18, 6) and PowerControl.in_hours(0.0, 18, 6))
	assert_false(PowerControl.in_hours(6.0, 18, 6) or PowerControl.in_hours(17.99, 18, 6))
	assert_true(PowerControl.in_hours(8.0, 8, 12))
	assert_false(PowerControl.in_hours(12.0, 8, 12) or PowerControl.in_hours(2.0, 8, 12))
	var sim := FactorySim.new()
	var t: FactorySim.Machine = _net(sim, ["power_timer"])[0]
	assert_eq([t.mark_on, t.mark_off], [18, 6])
	assert_false(PowerControl.set_mark(t, true, 6), "켜는 때와 끄는 때는 같을 수 없음")
	assert_false(PowerControl.set_mark(t, true, 24))
	assert_true(PowerControl.set_mark(t, true, 8))
	assert_eq(t.mark_on, 8)


func test_gauge_sheds_load_when_battery_is_low() -> void:
	var sim := FactorySim.new()
	var m := _net(sim, ["battery", "drill", "battery_gauge"])
	PowerControl.set_targets(sim, m[2], [m[1].id], true)
	m[0].charge = 6000.0 * 0.5
	sim.tick(0.1)
	assert_eq(m[1].status, "cut", "아직 켜는 양(60%)이 아님")
	m[0].charge = 6000.0 * 0.6
	sim.tick(0.1)
	assert_eq(m[1].status, "working")
	m[0].charge = 6000.0 * 0.3
	sim.tick(0.1)
	assert_eq(m[1].status, "working", "두 양 사이에서는 그대로")
	m[0].charge = 6000.0 * 0.2
	sim.tick(0.1)
	assert_eq(m[1].status, "cut", "20%를 남겨 둠")
	assert_almost(m[0].charge, 1200.0, 0.01)


func test_gauge_starts_generator_and_refills_battery() -> void:
	var sim := FactorySim.new()
	var m := _net(sim, ["generator", "battery", "drill", "battery_gauge"])
	sim.insert(m[0], "wood", 50)
	sim.insert(m[0], "wood", 50)
	PowerControl.set_mark(m[3], false, 80)
	PowerControl.set_mark(m[3], true, 30)
	PowerControl.set_targets(sim, m[3], [m[0].id], true)
	m[1].charge = 6000.0 * 0.5
	sim.tick(0.1)
	assert_eq(m[0].status, "cut", "아직 넉넉함")
	assert_eq(m[2].status, "working", "배터리로 돎")
	m[1].charge = 6000.0 * 0.3
	sim.tick(1.0)
	assert_eq(m[0].status, "working")
	assert_almost(m[1].charge, 1800.0 + 60.0, 0.1, "채굴기에 주고 남은 전기로 60W까지 채움")
	for i in 60:
		sim.tick(1.0)
	assert_eq(m[0].status, "cut", "80%가 되면 멈춤")
	assert_gt(m[1].charge, 6000.0 * 0.75)
	# 태운 연료: 발전기가 낸 전기만큼. (80W 가운데 100W 발전기)
	var burnt: float = (50 - int(m[0].inputs["wood"])) * 30.0 - m[0].fuel_left
	var made: float = (m[1].charge - 1800.0) + 20.0 * 61.0  # 뒤쪽은 배터리가 준 몫까지 합쳐도 같다
	assert_almost(burnt * 100.0, made, 25.0, "공짜 전기가 생기지 않음")


func test_plain_generator_still_does_not_charge() -> void:
	var sim := FactorySim.new()
	var m := _net(sim, ["generator", "battery", "drill"])
	sim.insert(m[0], "wood", 20)
	sim.tick(1.0)
	assert_almost(m[1].charge, 0.0, 0.001)
	assert_eq(m[0].status, "working")


func test_gauge_without_battery() -> void:
	var sim := FactorySim.new()
	var m := _net(sim, ["generator", "drill", "battery_gauge"])
	sim.insert(m[0], "wood", 20)
	PowerControl.set_targets(sim, m[2], [m[1].id], true)
	sim.tick(0.1)
	assert_eq([m[1].status, m[2].status], ["cut", "no_battery"])


func test_splitter_feeds_ranks_in_order() -> void:
	var sim := FactorySim.new()
	var m := _net(sim, ["solar_panel", "solar_panel", "turret", "drill", "smelter"])  # 40W, 15+20W + 제련기는 재료가 없어 안 씀
	sim.insert(m[2], "ammo", 10)
	sim.tick(0.1, 0.5)  # 20W / 35W
	assert_almost(m[2].power, 20.0 / 35.0, 0.001, "분배기가 없으면 고르게 줄어듦")
	assert_almost(m[3].power, 20.0 / 35.0, 0.001)
	var sp := sim.add_machine(20, "power_splitter", Vector3(1, 0, 0))
	PowerGrid.rebuild_networks(sim)
	assert_true(PowerControl.set_rank(sim, sp, [m[2].id], 1))
	assert_false(PowerControl.set_rank(sim, sp, [m[0].id], 1), "만드는 쪽에는 순위가 없음")
	assert_false(PowerControl.set_rank(sim, sp, [m[2].id], 4))
	sim.tick(0.1, 0.5)
	assert_almost(m[2].power, 1.0, 0.001, "포탑부터")
	assert_almost(m[3].power, 5.0 / 20.0, 0.001, "남은 5W")
	assert_eq(sp.status, "short")
	sim.tick(0.1, 1.0)
	assert_eq([m[3].status, sp.status], ["working", "sharing"])
	sp.enabled = false
	sim.tick(0.1, 0.5)
	assert_almost(m[2].power, 20.0 / 35.0, 0.001, "꺼 두면 다시 고르게")


func test_splitter_row_off() -> void:
	var sim := FactorySim.new()
	var m := _net(sim, ["generator", "drill", "drill", "power_splitter"])
	sim.insert(m[0], "wood", 20)
	PowerControl.set_rank(sim, m[3], [m[2].id], 3)
	m[3].closed_rows[3] = true
	sim.tick(0.1)
	assert_eq([m[1].status, m[2].status], ["working", "cut"])
	m[3].closed_rows.clear()
	sim.tick(0.1)
	assert_eq(m[2].status, "working")


func _sort_line(sim: FactorySim) -> Dictionary:
	var out := {"gen": sim.add_machine(1, "generator", Vector3(0, 0, 3))}
	sim.insert(out["gen"], "wood", 50)
	out["src"] = sim.add_machine(2, "storage", Vector3(-4, 0, 0))
	out["sorter"] = sim.add_machine(3, "sorter", Vector3.ZERO)
	out["a"] = sim.add_machine(4, "storage", Vector3(4, 0, 0))
	out["rest"] = sim.add_machine(5, "storage", Vector3(4, 0, 4))
	sim.add_link(2, 3, 3.0)
	out["to_a"] = sim.links[sim.add_link(3, 4, 3.0)]
	out["to_rest"] = sim.links[sim.add_link(3, 5, 3.0)]
	return out


func _run(sim: FactorySim, sec: float) -> void:
	for i in roundi(sec * 60.0):
		sim.tick(1.0 / 60.0)


func test_sorter_limit_spills_and_refills() -> void:
	var sim := FactorySim.new()
	var m := _sort_line(sim)
	sim.insert(m["src"], "scrap_metal", 40)
	assert_true(sim.set_pick(m["to_a"], "scrap_metal"))
	assert_false(sim.set_limit(m["to_a"], "stone", 0, 5), "맡지 않은 것")
	assert_false(sim.set_limit(m["to_a"], "scrap_metal", 10, 10), "최소는 최대보다 작아야 함")
	assert_true(sim.set_limit(m["to_a"], "scrap_metal", 4, 10))
	_run(sim, 40.0)
	assert_eq(m["a"].inputs, {"scrap_metal": 10}, "최대까지만")
	assert_eq(m["rest"].inputs, {"scrap_metal": 30}, "넘치는 것은 나머지 쪽으로")
	sim.insert(m["src"], "scrap_metal", 20)
	sim.take(m["a"], "scrap_metal", 5)
	_run(sim, 10.0)
	assert_eq(m["a"].inputs, {"scrap_metal": 5}, "최소보다 많으면 기다림")
	sim.insert(m["src"], "scrap_metal", 20)
	sim.take(m["a"], "scrap_metal", 1)
	_run(sim, 20.0)
	assert_eq(m["a"].inputs, {"scrap_metal": 10}, "최소로 줄면 다시 채움")


func test_sorter_takes_several_items_and_full_item_does_not_block_input() -> void:
	var sim := FactorySim.new()
	var m := _sort_line(sim)
	sim.set_pick(m["to_a"], "scrap_metal")
	sim.set_pick(m["to_a"], "cloth")
	sim.set_pick(m["to_rest"], "stone")  # 나머지를 받는 곳이 없음
	sim.set_limit(m["to_a"], "cloth", 0, 5)
	sim.insert(m["src"], "cloth", 60)
	sim.insert(m["src"], "scrap_metal", 30)
	sim.insert(m["src"], "stone", 30)
	_run(sim, 60.0)
	assert_eq(m["a"].inputs, {"cloth": 5, "scrap_metal": 30})
	assert_eq(m["rest"].inputs, {"stone": 30}, "갈 곳 없는 천이 길을 막지 않음")
	assert_eq(int(m["src"].inputs["cloth"]) + int(m["sorter"].inputs["cloth"]), 55, "없어지지 않음")


func test_old_sorter_save_is_read() -> void:
	var sim := FactorySim.new()
	var m := _sort_line(sim)
	FactorySave.apply_link_picks(sim, m["to_a"], {"filter": "stone"})
	assert_eq(m["to_a"].picks, {"stone": [0, 0]})
	FactorySave.apply_link_picks(sim, m["to_rest"], {"picks": {"cloth": [3.0, 9.0], "없는것": [0, 0]}, "held": ["cloth"]})
	assert_eq(m["to_rest"].picks, {"cloth": [3, 9]})
	assert_true(m["to_rest"].held.has("cloth"))


func test_window_commands_look_and_save() -> void:
	var gen := _put("generator", Vector3(3, 0, 0))
	fs.sim.insert(gen, "wood", 50)
	var a := _put("drill", Vector3(0, 0, -3))
	var b := _put("drill", Vector3(-2.5, 0, -3))
	var sw := _put("power_switch", Vector3(0, 0, 0))
	var sp := _put("power_splitter", Vector3(1.2, 0, 0))
	var piece := fs.machine_piece(sw.id)
	player.global_position = Vector3(0, 0.1, 1.8)
	await physics_frames(3)
	assert_false(piece.quick_switch(), "맡긴 것이 없으면 창을 염")
	var rows := fs.panel.sub_actions(sw.id, "targets", player.inventory)
	assert_eq(rows[0]["sub"], "", "돌아가기")
	var drills: Dictionary = rows.filter(func(r: Dictionary) -> bool: return str(r["label"]).contains("채굴기"))[0]
	assert_eq(drills["label"], "○ 채굴기 2대")
	assert_true(GameCommands.machines.request_control_targets(player, piece, drills["ids"], drills["on"]))
	assert_eq(fs.panel.sub_actions(sw.id, "targets/each", player.inventory)[0]["sub"], "targets")
	assert_true(piece.quick_switch())
	assert_true(piece.get_interaction_prompt().contains("끄기"), piece.get_interaction_prompt())
	piece.interact(player)
	await physics_frames(3)
	assert_false(sw.enabled)
	assert_eq([a.status, b.status], ["cut", "cut"])
	assert_true("\n".join(fs.panel.panel_info(a.id, player.inventory)["lines"]).contains("맡은 장치: 남쪽 3m 전기 스위치 (꺼 둠)"), str(fs.panel.panel_info(a.id, player.inventory)["lines"]))
	await physics_frames(30)
	var look := piece.power_look as ControlLook
	assert_almost(look.levers[0].rotation.x, deg_to_rad(ControlLook.LEVER_OFF), 0.01)
	assert_true(GameCommands.machines.request_power_rank(player, fs.machine_piece(sp.id), [b.id], 3))
	assert_true(GameCommands.machines.request_power_row(player, fs.machine_piece(sp.id), 1))
	assert_false(GameCommands.machines.request_power_row(player, piece, 1), "분배기만")
	player.global_position = Vector3(20, 0.1, 20)
	assert_false(GameCommands.machines.request_control_targets(player, piece, [a.id], false), "멀면 안 됨")
	var data: Dictionary = JSON.parse_string(JSON.stringify(fs.save_state()))
	fs.load_state(data)
	await physics_frames(3)
	var sw2 := fs.sim.get_machine(sw.id)
	assert_true(sw2.targets.has(a.id) and sw2.targets.has(b.id) and not sw2.enabled)
	assert_eq(fs.sim.get_machine(a.id).status, "cut")
	assert_eq(fs.sim.get_machine(b.id).rank, 3)
	assert_true(fs.sim.get_machine(sp.id).closed_rows.has(1))


func test_timer_and_gauge_window_and_hands() -> void:
	var t := _put("power_timer", Vector3(0, 0, 0))
	var g := _put("battery_gauge", Vector3(1.5, 0, 0))
	var bat := _put("battery", Vector3(3, 0, 0))
	bat.charge = 1500.0
	player.global_position = Vector3(0.8, 0.1, 1.8)
	WorldTime.set_hour(18.0)
	await physics_frames(40)
	assert_eq(t.status, "no_targets")
	assert_true("\n".join(fs.panel.panel_info(t.id, player.inventory)["lines"]).contains("18시에 켜고 6시에 끕니다"))
	var hours := fs.panel.sub_actions(t.id, "on", player.inventory)
	assert_eq(hours.size(), 1 + 23, "끄는 때(6시)는 빠짐")
	assert_true(GameCommands.machines.request_control_mark(player, fs.machine_piece(t.id), true, 20))
	assert_false(GameCommands.machines.request_control_mark(player, fs.machine_piece(t.id), true, 6))
	var tl := fs.machine_piece(t.id).power_look as ControlLook
	assert_almost(fposmod(tl.hand.rotation.z, TAU), TAU * 0.75, 0.05, "18시 = 한 바퀴의 4분의 3")
	var gl := fs.machine_piece(g.id).power_look as ControlLook
	assert_almost(gl.hand.rotation.z, ControlLook.gauge_turn(25.0), 0.02)
	assert_almost(gl.marks[0].rotation.z, ControlLook.gauge_turn(60.0), 0.01)


func _press(action: String) -> void:
	var ev := InputEventAction.new()
	ev.action = action
	ev.pressed = true
	player.use_device_input = true
	player._unhandled_input(ev)
	player.use_device_input = false


## 창에서 label로 시작하는 줄을 실행한다.
func _pick(hud: Node, label: String) -> void:
	var lines: PackedStringArray = hud.desk.get_machine_lines()
	for i in lines.size():
		if lines[i].strip_edges().begins_with(label):
			hud.desk._on_machine_action(i)
			return
	assert_true(false, "줄 없음: %s / %s" % [label, lines])


## 처음 누르면 창, 맡긴 뒤에는 바로 켜고 끄기, 설정 키로 다시 창. 창의 목록을 따라가 값이 바뀌는지.
func test_switch_keys_and_window_lists() -> void:
	var hud: Node = load("res://game/ui/hud.gd").new()
	arena.add_child(hud)
	var gen := _put("generator", Vector3(3, 0, 0))
	fs.sim.insert(gen, "wood", 50)
	var a := _put("drill", Vector3(0, 0, -3))
	var sw := _put("power_switch", Vector3(0, 0, 0))
	var ti := _put("power_timer", Vector3(1.5, 0, 0))
	player.global_position = Vector3(0, 0.05, 1.5)
	player.rotation = Vector3.ZERO
	player.head.rotation.x = -0.4
	await physics_frames(6)
	assert_eq(player.get_focused(), fs.machine_piece(sw.id))
	_press("interact")
	assert_true(hud.machine_open, "맡긴 것이 없으면 창")
	_pick(hud, "맡길 기계 고르기")
	_pick(hud, "○ 채굴기")
	assert_true(sw.targets.has(a.id))
	_pick(hud, "◂ 돌아가기")
	assert_eq(hud.desk._sub, "")
	hud.desk.close_machine()
	await physics_frames(3)
	_press("interact")
	assert_false(hud.machine_open)
	assert_false(sw.enabled, "바로 꺼짐")
	await physics_frames(3)
	assert_eq(a.status, "cut")
	_press("reload")
	assert_true(hud.machine_open, "설정 키로 창")
	hud.desk.open_machine(fs.machine_piece(ti.id))
	_pick(hud, "켜는 때")
	_pick(hud, "○ 9시")
	assert_eq([ti.mark_on, hud.desk._sub], [9, ""])
	hud.desk.close_machine()

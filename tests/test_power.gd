## v0.38 전력 저장: 배터리·풍력 발전기의 계산, 바람 값, 전등, 자동문 장치, 저장.
extends TestCase

var arena: Node3D
var ground: Node
var player: Player
var bs: BuildingSystem
var fs: FactorySystem
var _saved_time := {}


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
	_saved_time = {"hour": WorldTime.hour, "day": WorldTime.day, "scale": WorldTime.time_scale}
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(12.0)
	WorldTime.force_weather("clear")
	await physics_frames(5)


func after_each() -> void:
	WorldTime.time_scale = float(_saved_time["scale"])
	WorldTime.day = int(_saved_time["day"])
	WorldTime.set_hour(float(_saved_time["hour"]))
	WorldTime.force_weather("clear")


func _place(type: String, pos: Vector3) -> StructurePiece:
	var ev := bs.placer.evaluate(type, {"collider": ground, "position": pos, "normal": Vector3.UP}, pos + Vector3(0, 0.3, 4), 0.0)
	if not ev["ok"]:
		_fail("%s 배치 실패: %s" % [type, ev["reason"]])
		return null
	return bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])


func _sim_with(types: Array) -> FactorySim:
	var sim := FactorySim.new()
	for i in types.size():
		sim.add_machine(i + 1, types[i], Vector3(i * 2.0, 0, 0))
	return sim


func test_data() -> void:
	assert_eq(MachineDB.load_errors, PackedStringArray())
	assert_eq(TechDB.validate(), PackedStringArray())
	for type: String in PowerLook.KINDS:
		assert_true(StructureDB.machine_menu.has(type), type + " 메뉴")
		assert_false(TechDB.unlocked_by("machines", type).is_empty(), type + " 기술")
	for id in WorldTime.weather_ids():
		assert_true(WorldTime.weather_cfg(id).has("wind"), id + " 바람")


# --- 계산 ---

func test_battery_stores_spare_and_covers_shortage() -> void:
	var sim := _sim_with(["solar_panel", "battery", "turret"])
	sim.insert(sim.get_machine(3), "ammo", 5)
	var b := sim.get_machine(2)
	for i in 100:
		sim.tick(1.0, 1.0)
	assert_almost(b.charge, 100.0 * (20.0 - 15.0), 0.5, "남는 5W만 모음")
	assert_eq(b.status, "charging")
	assert_almost(sim.networks[0].flow, 5.0, 0.01)
	sim.tick(1.0, 0.0)
	assert_eq(sim.get_machine(3).status, "ready", "밤에도 포탑이 돎")
	assert_almost(sim.get_machine(3).power, 1.0, 0.001)
	assert_eq(b.status, "discharging")
	assert_almost(b.charge, 485.0, 0.5)
	for i in 40:
		sim.tick(1.0, 0.0)
	assert_almost(b.charge, 0.0, 0.01, "다 씀")
	assert_eq(b.status, "empty")
	assert_eq(sim.get_machine(3).status, "no_power")
	# 가득 차면 더 모으지 않음
	b.charge = 5999.0
	for i in 5:
		sim.tick(1.0, 1.0)
	assert_almost(b.charge, 6000.0, 0.001)
	assert_eq(b.status, "full")


func test_battery_rate_fuel_order_and_off() -> void:
	# 배터리 하나는 60W까지. 모자란 몫은 발전기가 낸다
	var sim := _sim_with(["battery", "generator", "radio", "radio"])
	var b := sim.get_machine(1)
	var g := sim.get_machine(2)
	b.charge = 6000.0
	sim.insert(g, "wood", 5)
	for i in 10:
		sim.tick(1.0, 0.0)
	assert_almost(b.charge, 6000.0 - 600.0, 0.5, "배터리 먼저, 60W까지")
	assert_almost(sim.networks[0].satisfaction, 1.0, 0.001)
	assert_almost(g.fuel_left, 30.0 - 10.0 * 0.2, 0.05, "나머지 20W만 연료로")
	b.charge = 0.0
	for i in 10:
		sim.tick(1.0, 0.0)
	assert_almost(b.charge, 0.0, 0.001, "연료로는 충전하지 않음")
	b.charge = 3000.0
	b.enabled = false
	sim.tick(1.0, 0.0)
	assert_eq(b.status, "off")
	assert_almost(b.charge, 3000.0, 0.001, "끄면 그대로")


func test_two_batteries_share() -> void:
	var sim := _sim_with(["battery", "battery", "wind_turbine", "radio"])
	sim.get_machine(1).charge = 1000.0
	sim.get_machine(2).charge = 30.0
	sim.tick(1.0, 0.0, 0.0, 0.0)
	assert_almost(sim.get_machine(1).charge + sim.get_machine(2).charge, 990.0, 0.01, "40W를 나눠 냄")
	assert_gt(sim.get_machine(2).charge, 0.0)
	sim.get_machine(4).enabled = false
	sim.tick(1.0, 0.0, 0.0, 1.0)
	assert_almost(sim.get_machine(1).charge + sim.get_machine(2).charge, 1040.0, 0.01, "바람 50W를 나눠 담음")


func test_long_step_equals_short_steps() -> void:
	# 잠자는 동안처럼 큰 걸음으로 계산해도 전기가 새지 않는다
	var a := _sim_with(["solar_panel", "battery"])
	var b := _sim_with(["solar_panel", "battery"])
	for i in 600:
		a.tick(0.1, 0.5)
	b.tick(60.0, 0.5)
	assert_almost(a.get_machine(2).charge, 600.0, 0.5)
	assert_almost(b.get_machine(2).charge, 600.0, 0.5)


func test_turbine_output_follows_wind_and_site() -> void:
	var sim := _sim_with(["wind_turbine", "radio"])
	var t := sim.get_machine(1)
	assert_almost(PowerGrid.free_output(sim, t, 1.0, 0.5), 25.0, 0.01)
	t.site = 1.4
	assert_almost(PowerGrid.free_output(sim, t, 0.0, 0.5), 35.0, 0.01)
	assert_almost(PowerGrid.free_output(sim, t, 0.0, 1.0), 50.0, 0.01, "최대를 넘지 않음")
	sim.tick(1.0, 1.0, 0.0, 0.02)
	assert_eq(t.status, "calm")
	sim.tick(1.0, 0.0, 0.0, 1.0)
	assert_eq(t.status, "working")
	assert_eq(sim.get_machine(2).status, "listening")


func test_wind_changes_slowly_with_weather() -> void:
	WorldTime.force_weather("storm")
	assert_gt(WorldTime.wind_strength(), 0.6)
	WorldTime.force_weather("fog")
	assert_lt(WorldTime.wind_strength(), 0.2)
	var before: float = WorldTime._wind
	WorldTime._set_weather("storm", false)
	assert_almost(WorldTime._wind, before, 0.001, "날씨가 바뀐 순간 그대로")
	WorldTime.weather_left = 1000.0
	WorldTime.advance(10.0)
	assert_almost(WorldTime._wind, before + 0.2, 0.01, "서서히 세짐")
	var saved: Dictionary = WorldTime.save_state()
	WorldTime.force_weather("clear")
	WorldTime.load_state(saved)
	assert_almost(WorldTime._wind, before + 0.2, 0.01)
	saved.erase("wind")
	WorldTime.load_state(saved)
	assert_almost(WorldTime._wind, 1.0, 0.001, "예전 저장은 날씨의 바람")


# --- 놓은 자리 ---

func test_turbine_site_and_look() -> void:
	WorldTime.force_weather("storm")
	var p := _place("wind_turbine", Vector3(0, 0, 0))
	var m := fs.sim.get_machine(p.piece_id)
	await physics_frames(3)
	assert_almost(m.site, FactoryGround.WIND_LOW, 0.01, "트인 낮은 땅")
	assert_eq(m.status, "working")
	assert_gt(p.power_look.spin_goal, 1.0)
	await physics_frames(60)
	assert_gt(p.power_look.spin, 0.3, "날개가 돎")
	arena.add_child(TestHelpers.make_box_body(Vector3(1, 12, 30), Vector3(4, 6, 0)))
	await physics_frames(2)
	fs.ground.update_cover()
	assert_lt(m.site, FactoryGround.WIND_LOW * 0.85, "옆이 막히면 약함")
	arena.add_child(TestHelpers.make_box_body(Vector3(6, 0.5, 6), Vector3(0, 9, 0)))
	await physics_frames(2)
	fs.ground.update_cover()
	assert_almost(m.site, 0.1, 0.001, "지붕 아래")


func test_light_turns_on_after_dark() -> void:
	var lamp := _place("light", Vector3(0, 0, 0))
	var bat := _place("battery", Vector3(2, 0, 0))
	fs.sim.get_machine(bat.piece_id).charge = 1000.0
	await physics_frames(40)
	assert_false(lamp.power_look.lit, "낮에는 꺼짐")
	assert_eq(fs.sim.get_machine(lamp.piece_id).status, "standby")
	assert_almost(fs.sim.get_machine(bat.piece_id).charge, 1000.0, 0.01, "낮에는 전기를 안 씀")
	WorldTime.set_hour(23.0)
	await physics_frames(40)
	assert_true(lamp.power_look.lit)
	assert_true(lamp.power_look.glow.visible)
	assert_lt(fs.sim.get_machine(bat.piece_id).charge, 1000.0)
	# 많아도 실제 빛은 REAL_LIGHTS개까지
	_place("power_pole", Vector3(0, 0, 2))
	for i in 7:
		_place("light", Vector3(i * 1.5 - 5.0, 0, 4))
	await physics_frames(40)
	var real := 0
	var glowing := 0
	for id: int in bs.pieces:
		var look: PowerLook = bs.pieces[id].power_look
		if look != null and look.kind == "light":
			real += 1 if look.glow.visible else 0
			glowing += 1 if look.lit else 0
	assert_eq(real, FactoryLooks.REAL_LIGHTS)
	assert_gt(glowing, float(FactoryLooks.REAL_LIGHTS))


func _door_set() -> Dictionary:
	var found := _place("foundation", Vector3(0, 0, 0))
	var frame_xf := found.global_transform
	var wall := bs.place("doorway", frame_xf * Transform3D(Basis.IDENTITY, Vector3(0, 0, -1.5)), 1.0, "wood", 0, false)
	var door := bs.place("door", wall.global_transform, 1.0, "wood", 0, false)
	var opener := bs.place("door_opener", frame_xf * Transform3D(Basis.IDENTITY, Vector3(1.0, 0, -0.9)), 1.0, "", 0, false)
	var bat := bs.place("battery", frame_xf * Transform3D(Basis.IDENTITY, Vector3(1.0, 0, 0.6)), 1.0, "", 0, false)
	fs.sim.get_machine(bat.piece_id).charge = 3000.0
	return {"door": door, "opener": opener, "battery": bat}


func test_door_opens_for_player_and_closes() -> void:
	var d := _door_set()
	var door: StructurePiece = d["door"]
	await physics_frames(20)
	assert_eq(fs.sim.get_machine(d["opener"].piece_id).status, "watching")
	assert_false(door.is_open)
	player.global_position = door.global_position + Vector3(0, 0.1, -1.8)
	await physics_frames(20)
	assert_true(door.is_open, "다가가면 열림")
	door.set_open(false)
	await physics_frames(20)
	assert_false(door.is_open, "곁에서 손으로 닫으면 그대로")
	door.set_open(true)
	player.global_position = Vector3(20, 0.1, 20)
	await physics_frames(30)
	assert_true(door.is_open, "바로 닫지는 않음")
	await physics_frames(60)
	assert_false(door.is_open, "떠나고 잠시 뒤 닫힘")
	# 전기가 없으면 움직이지 않는다
	fs.sim.get_machine(d["battery"].piece_id).charge = 0.0
	await physics_frames(5)
	assert_eq(fs.sim.get_machine(d["opener"].piece_id).status, "no_power")
	player.global_position = door.global_position + Vector3(0, 0.1, -1.8)
	await physics_frames(30)
	assert_false(door.is_open)
	assert_true(GameCommands.build.request_toggle_door(player, door), "손으로는 열림")
	assert_true(door.is_open)


func test_zombie_does_not_trigger_door_and_no_door_status() -> void:
	var alone := _place("door_opener", Vector3(-12, 0, 0))
	var bat := _place("battery", Vector3(-10, 0, 0))
	fs.sim.get_machine(bat.piece_id).charge = 500.0
	await physics_frames(5)
	assert_eq(fs.sim.get_machine(alone.piece_id).status, "no_door")
	var d := _door_set()
	var z := (arena.find_children("*", "ZombieSpawner", true, false)[0] as ZombieSpawner).spawn("walker", d["door"].global_position + Vector3(0, 0.1, -2.0), 5)
	await physics_frames(20)
	assert_false((d["door"] as StructurePiece).is_open, "좀비에게는 열어 주지 않음")
	z.deactivate()


# --- 창·저장 ---

func test_panel_and_save() -> void:
	var bat := _place("battery", Vector3(0, 0, 0))
	var tur := _place("wind_turbine", Vector3(2.5, 0, 0))
	await physics_frames(3)
	fs.sim.get_machine(bat.piece_id).charge = 3000.0
	await physics_frames(1)
	var info := "\n".join(fs.panel.panel_info(bat.piece_id, player.inventory)["lines"])
	assert_true(info.contains("모아 둔 전기: 50%"), info)
	assert_true(info.contains("뒤 가득"), info)
	assert_true(bat.get_interaction_prompt().contains("50% · 충전 중"), bat.get_interaction_prompt())
	assert_true("\n".join(fs.panel.panel_info(tur.piece_id, player.inventory)["lines"]).contains("이 자리: 바람 80%"))
	await physics_frames(30)
	assert_eq(bat.power_look.gauge_on, 3, "절반이면 다섯 칸 중 세 칸")
	var charge := fs.sim.get_machine(bat.piece_id).charge
	var data: Dictionary = JSON.parse_string(JSON.stringify(fs.save_state()))
	fs.sim.get_machine(bat.piece_id).charge = 0.0
	fs.load_state(data)
	assert_almost(fs.sim.get_machine(bat.piece_id).charge, charge, 0.06)
	data["machines"][str(bat.piece_id)]["charge"] = 1e9
	fs.load_state(data)
	assert_almost(fs.sim.get_machine(bat.piece_id).charge, 6000.0, 0.01, "용량을 넘는 값은 자름")

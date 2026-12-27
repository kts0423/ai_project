## 미리 만든 전기 장치·농사 시설·부엌 모델을 진짜 섬에 놓아 보고 찍는다(개발용, 게임에 포함 안 됨). 그리기 비용도 적는다.
## 실행: godot --path . res://tools/capture_prep_farm.tscn -- --only=garage --out=/경로
extends "res://tools/capture_prep_world.gd"

const CROPS := ["corn", "tomato", "carrot", "cabbage"]


func _garage() -> void:
	var at := _flat(20.0)
	await _go(at + Vector3(0, 0.5, 9))
	_clear(at, 24.0)
	await _frames(4)
	props = Node3D.new()
	world.add_child(props)
	for i in 4:  # 재배 상자 넷: 작물마다 하나, 왼쪽 반은 자라는 중, 오른쪽 반은 익음
		var p := _ground(at.x - 1.8 + (i % 2) * 3.6, at.z - 1.0 - (i / 2) * 1.9)
		_add("farm/planter_long", p)
		var soil := _add("farm/planter_soil", p)
		if i % 2 == 0:  # 젖은 흙
			var wet := soil.mesh.surface_get_material(0).duplicate() as StandardMaterial3D
			wet.albedo_color *= Color(0.55, 0.55, 0.55)
			soil.set_surface_override_material(0, wet)
		for k in 10:
			var x := -1.2 + 0.6 * (k % 5)
			var stage: String = "sprout" if k % 5 == 0 else CROPS[i] + ("_grown" if k % 5 < 3 else "_ripe")
			_add("farm/" + stage, p + Vector3(x, 0.45, -0.2 + 0.4 * (k / 5)), k * 77.0 + i * 31.0, 1.0)
	var lamp_at := _ground(at.x - 1.8, at.z - 1.0)
	_add("farm/grow_lamp", lamp_at)
	_glow(_add("farm/grow_tubes", lamp_at), Color(1.0, 0.62, 0.92), 3.0)
	_add("farm/sprinkler", _ground(at.x, at.z - 1.95))
	_add("farm/sprinkler_head", _ground(at.x, at.z - 1.95) + Vector3.UP * 1.32, 40)
	_add("farm/compost_bin", _ground(at.x + 4.6, at.z - 1.6), 200)
	_add("farm/fertilizer", _ground(at.x + 4.3, at.z - 0.6), 190)
	var kitchen := _ground(at.x + 3.1, at.z + 2.4)
	_add("farm/kitchen_counter", kitchen, 215)
	var turn := Basis(Vector3.UP, deg_to_rad(215.0))
	for f: String in ["cook_pot", "pot_soup"]:
		_add("farm/" + f, kitchen + turn * Vector3(-0.45, 0.94, 0.02), 215)
	for i in 5:
		_add("farm/" + ["meat_stew", "tomato_soup", "salad", "kimchi", "roast_corn"][i], kitchen + turn * Vector3(0.62 - 0.2 * i, 0.94, -0.24), i * 40.0)
	var fire := _ground(at.x + 0.6, at.z + 2.8)
	_add("farm/pot_tripod", fire, 10)
	for f: String in ["cook_pot", "pot_soup"]:
		_add("farm/" + f, fire + Vector3.UP * 0.52, 10)
	# 전기 장치: 앞(-Z)이 카메라(+Z)를 보게 180° 돌림
	var row := at + Vector3(-4.4, 0, 2.6)
	var kinds := [["switch_box", [["switch_lever", Vector3(0, 1.04, -0.135), Vector3(-35, 0, 0)], ["lamp", Vector3(0, 1.215, -0.112), Vector3.ZERO]]],
		["timer_box", [["timer_hand", Vector3(0, 1.09, -0.137), Vector3(0, 0, 215)], ["lamp", Vector3(0.1, 0.895, -0.112), Vector3.ZERO]]],
		["battery_gauge", [["gauge_needle", Vector3(0, 1.03, -0.137), Vector3(0, 0, 36)], ["gauge_mark", Vector3(0, 1.03, -0.137), Vector3(0, 0, -50)], ["gauge_mark", Vector3(0, 1.03, -0.137), Vector3(0, 0, 60)], ["lamp", Vector3(0, 0.885, -0.112), Vector3.ZERO]]],
		["power_splitter", [["splitter_lever", Vector3(0.02, 1.19, -0.16), Vector3(-35, 0, 0)], ["splitter_lever", Vector3(0.02, 0.87, -0.16), Vector3(-35, 0, 0)], ["splitter_lever", Vector3(0.02, 0.55, -0.16), Vector3(-145, 0, 0)],
			["lamp", Vector3(0.22, 1.19, -0.145), Vector3.ZERO], ["lamp", Vector3(0.22, 0.87, -0.145), Vector3.ZERO], ["lamp", Vector3(0.22, 0.55, -0.145), Vector3.ZERO]]]]
	for i in kinds.size():
		var body := _add("power/" + str(kinds[i][0]), _ground(row.x + i * 0.75 + (0.25 if i == 3 else 0.0), row.z), 180)
		var n := 0
		for e: Array in kinds[i][1]:
			var mi := _add("power/" + str(e[0]), Vector3.ZERO)
			mi.reparent(body, false)
			mi.transform = Transform3D(Basis.from_euler((e[2] as Vector3) * PI / 180.0), e[1])
			if e[0] == "lamp":
				n += 1
				_glow(mi, Color(0.95, 0.2, 0.12) if n == 3 else Color(0.25, 0.95, 0.35), 2.0)
	await _frames(20)
	await _shot("farm_all", at + Vector3(-1.0, 3.0, 7.6), at + Vector3(0, 0.6, -1.0))
	await _shot("farm_beds", at + Vector3(-4.2, 1.75, 1.7), at + Vector3(-0.6, 0.75, -1.9))
	await _shot("farm_power", row + Vector3(1.2, 1.5, 2.3), row + Vector3(1.25, 0.85, 0))
	await _shot("farm_kitchen", at + Vector3(1.2, 1.65, 5.2), at + Vector3(2.0, 0.85, 2.4))
	var cam := Camera3D.new()
	add_child(cam)
	cam.look_at_from_position(at + Vector3(-1.0, 3.0, 7.6), at + Vector3(0, 0.6, -1.0))
	cam.current = true
	get_viewport().disable_3d = false
	for on: bool in [true, false]:
		props.visible = on
		for i in 5:
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		print("[그리기] 모델 %s: 그리기 호출 %d, 삼각형 %d" % ["있음" if on else "없음", Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME), Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME)])


## tier 면을 빛나는 색으로 바꿔 끼운다(상태 등·재배등을 켠 모습).
static func _glow(mi: MeshInstance3D, color: Color, energy: float) -> void:
	for i in mi.mesh.get_surface_count():
		var m := mi.mesh.surface_get_material(i) as StandardMaterial3D
		if m.resource_path.ends_with("/tier.tres"):
			m = m.duplicate()
			m.albedo_color = color
			m.emission_enabled = true
			m.emission = color
			m.emission_energy_multiplier = energy
			mi.set_surface_override_material(i, m)

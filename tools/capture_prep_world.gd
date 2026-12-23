## 미리 만든 외곽 담·대문·간판·보급품 투하 모델을 진짜 섬에 세워 보고 찍는다(개발용, 게임에 포함 안 됨). 그리기 비용도 적는다.
## 실행: godot --path . res://tools/capture_prep_world.tscn -- --only=garage --out=/경로
extends "res://tools/capture_garage.gd"

var props: Node3D


func _add(file: String, at: Vector3, yaw := 0.0, scale := 1.0, cell := -1) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = load("res://assets/models/%s.res" % file)
	mi.transform = Transform3D(Basis(Vector3.UP, deg_to_rad(yaw)).scaled(Vector3.ONE * scale), at)
	props.add_child(mi)
	for i in mi.mesh.get_surface_count():
		var m := mi.mesh.surface_get_material(i) as StandardMaterial3D
		if cell >= 0 and m.resource_path.ends_with("sign_face.tres"):
			m = m.duplicate()
			m.uv1_offset = Vector3((cell % 6) / 6.0, (cell / 6) / 4.0, 0)
			mi.set_surface_override_material(i, m)
	return mi


func _ground(x: float, z: float) -> Vector3:
	return Vector3(x, cm.gen.height(x, z), z)


func _garage() -> void:
	var at := _flat(26.0)
	await _go(at + Vector3(0, 0.5, 14))
	_clear(at, 34.0)
	await _frames(4)
	props = Node3D.new()
	world.add_child(props)
	for i in 4:  # 앞쪽: 나무 담 둘, 나무 대문, 돌담 / 옆: 돌담과 돌 대문
		var x := at.x - 9.0 + i * 6.0
		var p := _ground(x, at.z)
		if i == 1:
			_add("outer/gate_wood_frame", p)
			_add("outer/gate_wood_left", p + Vector3(-2.38, 0, 0), 70)
			_add("outer/gate_wood_right", p + Vector3(2.38, 0, 0), -25)
		else:
			_add("outer/wall_wood", p)
			if i > 1:
				_add("outer/wire_top", p + Vector3.UP * 4.75)
	for i in 3:
		var p := _ground(at.x + 12.0, at.z - 3.0 - i * 6.0)
		if i == 1:
			_add("outer/gate_stone_frame", p, 90)
			_add("outer/gate_stone_left", p + Vector3(0, 0, 2.18), 90 + 60)
			_add("outer/gate_stone_right", p + Vector3(0, 0, -2.18), 90)
		else:
			_add("outer/wall_stone", p, 90)
			_add("outer/wire_top", p + Vector3.UP * 4.95, 90)
	_add("outer/sign_post", _ground(at.x - 6.8, at.z + 2.6), 12, 1.0, 0)
	_add("outer/sign_large", _ground(at.x + 5.5, at.z + 2.2), 0, 1.0, 13)
	_add("outer/sign_wall", _ground(at.x - 9.0, at.z) + Vector3(0, 2.3, 0.26), 0, 1.0, 14)
	var drop := _ground(at.x + 1.0, at.z + 8.0)
	_add("drop/supply_crate", drop, 24)
	for i in 4:
		_add("drop/" + ["pack_small", "pack_hiker", "pack_army", "drop_bag"][i], _ground(drop.x - 2.6 + i * 0.75, drop.z + 1.3), 14 - i * 9)
	var air := _ground(at.x + 6.0, at.z - 16.0) + Vector3.UP * 17.0
	_add("drop/supply_crate", air, 60)
	_add("drop/parachute", air + Vector3.UP * 1.29)
	var plane := _add("drop/cargo_plane", at + Vector3(-34, 62, -95), 62)
	for s: float in [-1.0, 1.0]:
		var pr := _add("drop/propeller", Vector3.ZERO)
		pr.reparent(plane, false)
		pr.transform = Transform3D(Basis(Vector3.BACK, 0.5 + s), Vector3(s * 4.6, 1.75, 4.55))
	await _frames(20)
	await _shot("prep_front", at + Vector3(-9, 3.4, 17), at + Vector3(1.5, 6.0, -6))
	await _shot("prep_crate", drop + Vector3(-2.6, 1.7, 4.2), drop + Vector3(0, 0.7, 0))
	await _shot("prep_stone", at + Vector3(24, 3.0, 2), at + Vector3(11, 2.6, -9))
	# 그리기 비용: 같은 자리에서 보이고 안 보일 때의 차이
	var cam := Camera3D.new()
	add_child(cam)
	cam.look_at_from_position(at + Vector3(-9, 3.4, 17), at + Vector3(1.5, 6.0, -6))
	cam.current = true
	get_viewport().disable_3d = false
	for on: bool in [true, false]:
		props.visible = on
		for i in 5:
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		print("[그리기] 모델 %s: 그리기 호출 %d, 삼각형 %d" % ["있음" if on else "없음", Performance.get_monitor(Performance.RENDER_TOTAL_DRAW_CALLS_IN_FRAME), Performance.get_monitor(Performance.RENDER_TOTAL_PRIMITIVES_IN_FRAME)])

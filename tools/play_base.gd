## 이어서 하는 플레이 점검에 차고·선착장·전진 기지를 더한 것(실제 입력만).
## --try=garage 재료를 모아 차고와 정비대를 짓기, --try=park 차를 고쳐 몰고 와 차고에 넣기, --try=dock 선착장을 지어 배를 대기, --try=camp 먼 곳에 야영지를 세우고 자고 쓰러졌다 돌아오기.
## 놓는 자리는 사람처럼 파란 미리보기가 원하는 곳에 뜰 때까지 겨누어 찾는다.
extends "res://tools/play_foes.gd"

var spent := {}  # 지은 것에 든 재료
var pacifist := false  # 쓰러지는 것을 볼 때: 싸우지도 고치지도 않는다


func before_goals() -> void:
	await super()
	until = str(p.objectives.current().get("id", ""))  # 시킨 것만 하고 끝낸다


func fight() -> void:
	if pacifist:
		_ignore_near(40.0, 120)
		return
	await super()


func _care() -> void:
	if pacifist and not p.stats.dead:
		return
	await super()


func _threat(r: float) -> Creature:
	return null if pacifist else super(r)


func hours(from: float) -> String:
	return "게임 %.1f시간" % (now() - from)


## 재료 합계.
func bill(list: Dictionary) -> Dictionary:
	var out := {}
	for type: String in list:
		var c := cost_of(type)
		for item: String in c:
			out[item] = int(out.get(item, 0)) + int(c[item]) * int(list[type])
	return out


## 미리보기가 want 자리에 뜰 때까지 겨누고 놓는다. stands = 서 볼 자리들(INF면 지금 자리).
func fit(type: String, want: Vector3, stands: Array, tol := 0.45) -> StructurePiece:
	await need(cost_of(type))
	if p.stats.dead:
		return null
	var why := ""
	var seen := {}
	for s: Vector3 in stands:
		if s != Vector3.INF:
			if type == "pier" or on_pier():  # 물 위에는 길찾기 바닥이 없다
				if not await walk_to(s, 0.35):
					continue
			elif not await go(s, 0.45, 14.0):
				continue
		if p.build.mode != BuildMode.Mode.PLAN or p.build.selected_type() != type:
			if not await choose_piece(type):
				return null
		for k in 40:
			var a := k * 2.4
			if k in [14, 27] and not why.is_empty() and StructureDB.piece_class(type) == "machine":  # 걸리면 돌려 본다
				await act("rotate_piece")
			look(want + Vector3(cos(a), 0.4 * sin(a * 1.7), sin(a)) * 0.055 * k)
			await wait(3)
			var ev := p.build.last_eval
			var o: Vector3 = (ev["xform"] as Transform3D).origin if ev.has("xform") else Vector3.INF
			if o.distance_to(want) > tol:
				continue
			if not ev["ok"]:
				why = str(ev["reason"])
				seen[why] = int(seen.get(why, 0)) + 1
				continue
			var before := bs.pieces.size()
			await click()
			await wait(4)
			if bs.pieces.size() > before:
				for item: String in cost_of(type):
					spent[item] = int(spent.get(item, 0)) + int(cost_of(type)[item])
				return bs.pieces.values().back()
	say("!! 자리에 못 놓음: %s @%s 까닭 %s, 마지막 '%s'" % [type, want.snappedf(0.1), seen, p.build.last_eval.get("reason", "")])
	if not skip.has("nofit_" + type):
		skip["nofit_" + type] = true
		await shot("nofit_" + type)
	return null


func on_pier() -> bool:
	return machines("pier").any(func(q: StructurePiece) -> bool: return flat(q.global_position) < 2.2 and p.global_position.y > q.global_position.y - 0.4)


## 기지 가까이의 평평하고 빈 자리(반지름 r). 나무가 적은 곳을 고르고, 남은 것은 벤다.
func open_ground(r: float, near: Vector3, from_m := 14.0, to_m := 80.0) -> Vector3:
	var best := Vector3.INF
	var low := INF
	var g := cm.gen
	var nodes := get_tree().get_nodes_in_group("resource_nodes")
	var m := from_m
	while m < to_m:
		for k in 20:
			var c := near + Vector3(cos(TAU * k / 20.0), 0, sin(TAU * k / 20.0)) * m
			var lo := INF
			var hi := -INF
			var bad := 0.0
			for i in 25:
				var q := Vector2(c.x + (i % 5 - 2) * r * 0.5, c.z + (i / 5 - 2) * r * 0.5)
				lo = minf(lo, g.height(q.x, q.y))
				hi = maxf(hi, g.height(q.x, q.y))
				if g.water_depth(q.x, q.y) > 0.0:
					bad += 100.0
			for n: Node3D in nodes:
				if Vector2(n.global_position.x - c.x, n.global_position.z - c.z).length() < r and (n as ResourceNode).can_interact():
					bad += 0.35
			for q: StructurePiece in bs.pieces.values():
				if Vector2(q.global_position.x - c.x, q.global_position.z - c.z).length() < r + 3.0:
					bad += 100.0
			for n: Node3D in get_tree().get_nodes_in_group("no_build"):
				if Vector2(n.global_position.x - c.x, n.global_position.z - c.z).length() < r + 5.0:
					bad += 100.0
			if g.atlas.in_town(c.x, c.z) or not g.atlas.facility_at(c.x, c.z, 20.0).is_empty():
				bad += 100.0
			var score := (hi - lo) * 1.0 + bad + m * 0.01
			if score < low:
				low = score
				best = Vector3(c.x, g.height(c.x, c.z), c.z)
		m += 6.0
	say("빈터: 기지에서 %.0fm, 점수 %.2f" % [best.distance_to(near), low])
	return best


## 자리에 남은 나무·바위를 실제로 베고 캔다.
func clear_ground(at: Vector3, r: float) -> void:
	for round_no in 3:
		for n: ResourceNode in get_tree().get_nodes_in_group("resource_nodes"):
			if not is_instance_valid(n) or not n.can_interact() or Vector2(n.global_position.x - at.x, n.global_position.z - at.z).length() > r or p.stats.dead:
				continue
			var kind := n.kind
			if not await go(n.global_position, 1.9, 25.0):
				continue
			if kind in ["tree", "rock", "iron", "sulfur"]:
				await equip("stone_axe" if kind == "tree" else "stone_pickaxe")
			for k in 40:
				if not is_instance_valid(n) or not n.can_interact():
					break
				await interact_with(n, n.to_global(n.weak_pos) if n.weak_active else Vector3.INF)
				await wait(int(float(p.arms.get_weapon_stats()["cooldown"]) * 60.0) + 2)
	await wait(30)


# ---------------------------------------------------------------- 차고

func try_garage() -> void:
	await sleep_night()
	var t := now()
	while machines("workbench").size() > 0:
		if p.inventory.count_item("gear") < 4:
			await do_gears()
		await do_bench2()
		if p.stats.dead or shown.has("bench_try"):
			break
		shown["bench_try"] = true
	say("2단계 작업대: %s, 상자 %d개" % [hours(t), boxes])
	await keep_save("bench2")
	for k in 4:
		if p.tech.unlocked.has("car_repair") or p.inventory.count_item("gear") >= 2:
			break
		await loot_until(func() -> bool: return p.inventory.count_item("gear") >= 2, 20, "gear")
	if not await research("car_repair"):
		say("!! 자동차 정비를 연구하지 못함: 가진 것 %s" % str(_bag()))
		return
	say("자동차 정비 연구까지 %s, 상자 %d개" % [hours(t), boxes])
	await keep_save("car_repair")
	await build_garage(t)


func _bag() -> Dictionary:
	var out := {}
	for s: Variant in p.inventory.slots:
		if s != null and not (s as Dictionary).is_empty():
			out[s["id"]] = int(out.get(s["id"], 0)) + int(s["count"])
	return out


func build_garage(t: float) -> void:
	await sleep_night()
	await need({"metal_plate": 6, "scrap_metal": 15, "gear": 1})
	var list := {"foundation": 6, "ramp": 2, "garage_frame": 1, "garage_door": 1, "wall": 8, "wall_half": 8, "floor": 6, "service_bay": 1, "storage": 1}
	say("차고 재료 합: %s" % bill(list))
	var at := open_ground(8.0, base)
	await go(at + Vector3(0, 0, 9.0), 2.0)
	await clear_ground(at, 8.5)
	await need({"wood": 90})
	spent = {}
	var t1 := now()
	await go(at + Vector3(-1.5, 0, 6.0), 0.6)
	if not await choose_piece("foundation"):
		return
	var first: StructurePiece = null
	for d: float in [4.5, 4.0, 5.0, 3.5]:
		look(p.global_position + Vector3(0, 0, -d))
		await wait(5)
		if p.build.last_eval.get("ok", false):
			await click()
			await wait(4)
			first = bs.pieces.values().back()
			spent["wood"] = 5
			break
	if first == null:
		say("!! 첫 토대를 못 놓음: %s" % p.build.last_eval.get("reason", ""))
		await shot("garage_no_first")
		return
	var x := first.global_transform
	var cell := func(i: int, k: int) -> Vector3: return x * Vector3(3.0 * i, 0, -3.0 * k)
	var bad := 0
	for c: Vector2i in [Vector2i(1, 0), Vector2i(0, 1), Vector2i(1, 1), Vector2i(0, 2), Vector2i(1, 2)]:
		var from: Vector3 = cell.call(0, c.y) if c.x == 1 else cell.call(0, c.y - 1)
		bad += int(await fit("foundation", cell.call(c.x, c.y), [from, Vector3.INF, from.lerp(cell.call(c.x, c.y), 0.35)]) == null)
	say("토대 6칸: 못 놓은 것 %d" % bad)
	for i in 2:
		if cm.gen.height((x * Vector3(3.0 * i, 0, 3.3)).x, (x * Vector3(3.0 * i, 0, 3.3)).z) > first.global_position.y - 0.15:
			say("경사로 %d: 땅과 높이가 같아 필요 없음" % i)
			continue
		var q := await fit("ramp", x * Vector3(3.0 * i, 0, 1.5), [x * Vector3(3.0 * i, 0, 0.2), x * Vector3(3.0 * i, 0, 4.6)], 1.8)
		say("경사로 %d: %s" % [i, q])
	var mid := x * Vector3(1.5, 0, -1.5)
	var frame := await fit("garage_frame", x * Vector3(1.5, 0, 1.5), [mid, x * Vector3(1.5, 0, -2.5), x * Vector3(1.5, 0, 0.3)], 0.6)
	for h: Array in [["wall", 0.0], ["wall_half", 3.0]]:
		for k in 3:
			for s: float in [-1.0, 1.0]:
				await fit(h[0], x * Vector3(1.5 + s * 3.0, h[1], -3.0 * k), [x * Vector3(1.5 + s * 0.6, 0, -3.0 * k), x * Vector3(1.5 - s, 0, -3.0 * k)], 0.6)
		for i in 2:
			await fit(h[0], x * Vector3(3.0 * i, h[1], -7.5), [x * Vector3(3.0 * i, 0, -5.0), x * Vector3(3.0 * i, 0, -3.5)], 0.6)
	await shot("garage_walls")
	for k in 3:
		for i in 2:
			await fit("floor", x * Vector3(3.0 * i, 4.5, -3.0 * k), [x * Vector3(3.0 * i, 0, -3.0 * k), mid, x * Vector3(1.5, 0, -4.5)], 0.6)
	await need({"wood": 90})  # 문을 달면 갇히므로 남은 나무를 먼저
	var door := await fit("garage_door", x * Vector3(1.5, 0, 1.5), [mid, x * Vector3(1.5, 0, -3.0)], 0.6)
	say("문틀 %s 문 %s" % [frame, door])
	var bay := await fit("service_bay", x * Vector3(-0.2, 0, -6.9), [x * Vector3(0.4, 0, -4.4), x * Vector3(1.5, 0, -4.0)], 0.5)
	var box := await fit("storage", x * Vector3(3.2, 0, -6.8), [x * Vector3(3.0, 0, -4.4), x * Vector3(1.5, 0, -4.0)], 0.5)
	var have := {}
	for q: StructurePiece in bs.pieces.values():
		if q.global_position.distance_to(x * Vector3(1.5, 0, -3)) < 9.0:
			have[q.type] = int(have.get(q.type, 0)) + 1
	say("차고: 부품 %s, 든 재료 %s, 짓는 데 %s, 모두 %s" % [have, spent, hours(t1), hours(t)])
	await act("toggle_build")
	await shot("garage_built")
	if bay != null:
		await open_at(bay)
		await close()
	# 안에서 문을 여닫고 걸어 나갔다 들어온다
	if door != null:
		for want: bool in [true, false, true]:
			await work_door(door, want)
			say("걸어서 문 %s: %s, 안내 '%s'" % ["열기" if want else "닫기", door.is_open == want, hud.get_prompt_text()])
		var out_ok := await go(x * Vector3(1.5, 0, 6.5), 1.0, 25.0)
		var in_ok := await go(mid, 1.0, 25.0)
		say("걸어 나가기 %s, 들어오기 %s" % [out_ok, in_ok])
	if box != null:
		skip["garage_box"] = true
	await keep_save("garage")


## 안에 서서 [E]로 차고 문을 여닫는다: 닫힌 문은 문짝을, 열린 문은 문틀 기둥을 바라본다.
func work_door(door: StructurePiece, want: bool) -> void:
	var frame := bs.get_piece(door.supporters[0])
	var x := frame.global_transform
	var inward := -1.0 if (x.affine_inverse() * p.global_position).z < 0.0 else 1.0
	for spot: Array in [[Vector3(0, 0, 1.4), door, Vector3(0, 1.3, 0)], [Vector3(-1.5, 0, 1.2), frame, Vector3(-2.85, 1.3, 0)], [Vector3(1.5, 0, 1.2), frame, Vector3(2.85, 1.3, 0)]]:
		if door.is_open == want:
			return
		await go(x * ((spot[0] as Vector3) * Vector3(1, 1, inward)), 0.5, 15.0)
		await interact_with(spot[1], x * (spot[2] as Vector3))
		await wait(40)


func _gate() -> StructurePiece:
	var g := machines("garage_door")
	return g[0] if not g.is_empty() else null


## 차를 고쳐 몰고 돌아와 차고에 넣고 정비한다.
func try_park() -> void:
	var gate := _gate()
	if gate != null and flat(gate.global_position) < 9.0:
		await work_door(gate, true)
		await go(gate.global_transform * Vector3(0, 0, 5.0 * signf((base - gate.global_position).dot(gate.global_basis.z))), 1.0, 15.0)
	var t := now()
	var car := _my_car()
	if car == null:
		await do_car()
		car = _my_car()
	if car == null:
		say("!! 고친 차가 없음")
		return
	say("차까지 %s, 기지에서 %.0fm" % [hours(t), car.global_position.distance_to(base)])
	await keep_save("car")
	var door := _gate()
	if door == null:
		say("!! 차고가 없음")
		return
	await stock_garage(door)
	if not await _get_in(car):
		return
	var front := door.global_position + _outside(door) * 11.0
	if not await drive_to(car, front, 5.0, 420.0):
		say("!! 차고 앞까지 못 감: %.0fm 남음" % car.global_position.distance_to(front))
		await shot("drive_fail")
		return
	await park(car, door)


## 화로에 남은 철판과 가방의 연료를 차고 보관함에 넣는다(정비대가 쓸 것).
func stock_garage(door: StructurePiece) -> void:
	await go_far(base, 6.0)
	for q in machines("furnace") + machines("smelter"):
		if await open_at(q):
			await panel_do("take", "metal_plate")
			await close()
	await work_door(door, true)
	for q in machines("storage"):
		if q.global_position.distance_to(door.global_position) < 10.0 and await open_at(q):
			var had := [p.inventory.count_item("metal_plate"), p.inventory.count_item("fuel")]
			await panel_do("insert", "metal_plate")
			await panel_do("insert", "fuel")
			await close()
			say("차고 보관함에 넣음(철판·연료): %s → 가방에 %s" % [had, [p.inventory.count_item("metal_plate"), p.inventory.count_item("fuel")]])
			break
	await go(door.global_position + _outside(door) * 4.0, 1.0, 20.0)


## 차고 문에서 바깥쪽. 정비대가 있는 쪽이 안이다.
func _outside(door: StructurePiece) -> Vector3:
	var z := door.global_transform.basis.z.normalized()
	var bay := machines("service_bay")
	return -z if not bay.is_empty() and z.dot(bay[0].global_position - door.global_position) > 0.0 else z


func _my_car() -> Vehicle:
	for v in VehicleSystem.find(get_tree()).all():
		if not v is Boat and v.is_complete() and v.fuel > 0.0:
			return v
	return null


func _get_in(car: Vehicle) -> bool:
	for k in 6:
		if p.seat.driving != null:
			return true
		var s := 1.0 if k % 2 == 0 else -1.0
		var door := car.global_transform * Vector3((float(car.def["door"][0]) + 0.4) * s, 0, float(car.def["door"][1]))
		await go_far(door, 0.7)
		await interact_with(car, car.global_transform * Vector3(0, 0.9, float(car.def["door"][1])))
		await wait(30)
	if p.seat.driving == null:
		say("!! 못 탐, 안내 '%s'" % hud.get_prompt_text())
	return p.seat.driving != null


## 길을 따라 몰되, 앞 50m 안은 나무·바위·건물을 비켜 가는 길을 다시 찾아 간다.
func drive_to(car: Vehicle, goal: Vector3, reach: float, limit: float) -> bool:
	var way := route(goal)
	way.append(Vector2(goal.x, goal.z))
	var i := 1
	var sec := 0.0
	var slow := 0.0
	var pulls := 0
	var dist := 0.0
	var plan := PackedVector2Array()
	var plan_at := -9.0
	var last := car.global_position
	say("몰고 가기: 직선 %.0fm, 길 %d점" % [flat(goal), way.size()])
	while sec < limit and p.seat.driving != null:
		var at := Vector2(car.global_position.x, car.global_position.z)
		if at.distance_to(Vector2(goal.x, goal.z)) < reach or car.hp <= 0.0:
			break
		while i < way.size() - 1 and (at.distance_to(way[i]) < 12.0 or at.distance_to(way[i + 1]) < way[i].distance_to(way[i + 1])):
			i += 1
		if sec - plan_at > 1.5:
			plan = _clear_way(car, way, i)
			plan_at = sec
		var aim: Vector2 = way[i]
		for q in plan:
			aim = q
			if at.distance_to(q) > 7.0:
				break
		var f3 := car.global_transform.basis.z
		var err := -Vector2(f3.x, f3.z).angle_to(aim - at)
		var v := car.linear_velocity.length()
		var top := 3.0 if absf(err) > 0.5 else 6.0
		if absf(err) > 1.7:  # 뒤쪽이면 물러나며 돌린다
			hold("move_left", err < 0.0)
			hold("move_right", err > 0.0)
			hold("move_forward", false)
			hold("move_back", v < 3.0)
		else:
			hold("move_left", err > 0.06)
			hold("move_right", err < -0.06)
			hold("move_forward", v < top)
			hold("move_back", v > top + 2.0)
		await wait(4)
		sec += 1.0 / 15.0
		dist += car.global_position.distance_to(last)
		last = car.global_position
		slow = slow + 1.0 / 15.0 if v < 0.5 else 0.0
		if slow > 1.5:
			release_all()
			if car.wedged:
				await act("reload")
				pulls += 1
				await wait(60)
			else:
				hold("move_back" if absf(err) <= 1.7 else "move_forward", true)
				hold("move_left" if err < 0.0 else "move_right", true)
				await wait(80)
				release_all()
			slow = 0.0
			sec += 1.5
			plan_at = -9.0
	release_all()
	var ok := flat(goal) < reach + 2.0
	say("몬 거리 %.0fm, %.0f초, 부딪힘 %d, 끌어내기 %d, 연료 %.1f, 차체 %d%%, 남은 %.0fm" % [dist, sec, car.crashes, pulls, car.fuel, car.hp_percent(), flat(goal)])
	return ok


## 차가 지나갈 틈(반지름 1.6m)이 있는 칸으로만 찾은 길. 못 찾으면 가장 가까이 가는 길.
func _clear_way(car: Vehicle, way: Array, i: int) -> PackedVector2Array:
	const HALF := 50
	var at := Vector2(car.global_position.x, car.global_position.z).round()
	var grid := AStarGrid2D.new()
	grid.region = Rect2i(-HALF, -HALF, HALF * 2 + 1, HALF * 2 + 1)
	grid.offset = at
	grid.diagonal_mode = AStarGrid2D.DIAGONAL_MODE_ONLY_IF_NO_OBSTACLES
	grid.update()
	var ball := SphereShape3D.new()
	ball.radius = 1.6
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = ball
	q.collision_mask = VehicleDrive.MASK
	q.exclude = [car.get_rid(), p.get_rid()]
	var space := car.get_world_3d().direct_space_state
	for x in range(-HALF, HALF + 1):
		for y in range(-HALF, HALF + 1):
			var c := at + Vector2(x, y)
			q.transform.origin = Vector3(c.x, cm.gen.height(c.x, c.y) + 2.2, c.y)
			if cm.gen.water_depth(c.x, c.y) > 0.2 or not space.intersect_shape(q, 1).is_empty():
				grid.set_point_solid(Vector2i(x, y), maxi(absi(x), absi(y)) > 1)
	# 길 위에서 칸 안에 드는 가장 먼 곳까지
	var to: Vector2 = way[i]
	for k in range(i, way.size()):
		if maxf(absf(way[k].x - at.x), absf(way[k].y - at.y)) < HALF - 2:
			to = way[k]
		else:
			break
	var rel := (to - at).limit_length(HALF - 2)
	return grid.get_point_path(Vector2i.ZERO, Vector2i(rel.round()), true)


## 차고 앞에서 줄을 맞추고, 문을 열고, 들어가 세우고 내린다.
func park(car: Vehicle, door: StructurePiece) -> void:
	var y := door.global_transform
	var out := _outside(door)
	var opened := false
	var shut := false
	var hud_seen := ""
	for turn in 5:
		# 곧게 들어갈 만큼 물러나며 줄을 맞춘다
		var sec := 0.0
		while sec < 14.0 and p.seat.driving != null:
			var rel := car.global_position - y.origin
			var ahead := rel.dot(out)  # 문에서 바깥으로
			var back := y.origin + out * (ahead + 5.0) - car.global_position
			var f := car.global_transform.basis.z
			var err := wrapf(atan2(back.x, back.z) - atan2(-f.x, -f.z), -PI, PI)
			if ahead > 12.0 and absf(rel.dot(out.cross(Vector3.UP))) < 0.4 and absf(f.angle_to(-out)) < 0.12 or ahead > 19.0:
				break
			hold("move_left", err < -0.04)
			hold("move_right", err > 0.04)
			hold("move_back", car.linear_velocity.length() < 2.2)
			await wait(4)
			sec += 1.0 / 15.0
		release_all()
		say("줄 맞춤 %d: %s, %.1f초" % [turn + 1, _off(car, y.origin, out), sec])
		await wait(20)
		sec = 0.0
		while sec < 25.0 and p.seat.driving != null:
			var ahead := (car.global_position - y.origin).dot(out)
			var off := (car.global_position - y.origin).dot(out.cross(Vector3.UP))
			var f := car.global_transform.basis.z
			var to := y.origin + out * (ahead - 5.0) - car.global_position
			var err := wrapf(atan2(to.x, to.z) - atan2(f.x, f.z), -PI, PI)
			if ahead < 4.5 and absf(off) > 0.9:
				break
			if not shut and door.is_open and ahead < 9.5 and ahead > 5.0:  # 열려 있으면 닫았다가 다시 연다
				release_all()
				await wait(40)
				await click()
				await wait(60)
				shut = not door.is_open
				say("운전석에서 닫음 %s" % shut)
			if not door.is_open and ahead < 9.5:
				hud_seen = hud.ride._vehicle_text(car).replace("\n", " | ")
				release_all()
				await click()
				await wait(40)
				opened = door.is_open
				if not opened:
					say("!! 운전석에서 문이 안 열림: '%s'" % hud_seen)
					return
			if ahead < -3.0:
				break
			var v := car.linear_velocity.length()
			hold("move_left", err > 0.04)
			hold("move_right", err < -0.04)
			hold("move_forward", v < 2.5)
			hold("move_back", v > 4.0)
			await wait(4)
			sec += 1.0 / 15.0
		release_all()
		say("들어가기 %d: %s, %.1f초" % [turn + 1, _off(car, y.origin, out), sec])
		if (car.global_position - y.origin).dot(out) < -2.0:
			break
	for k in 60:
		if car.linear_velocity.length() < 0.3:
			break
		hold("jump", true)
		await wait(4)
	release_all()
	say("차고 안: 문에서 %.1fm, 부딪힘 %d, 운전석에서 문 열림 %s, 화면 '%s'" % [-(car.global_position - y.origin).dot(out), car.crashes, opened, hud_seen])
	await shot("parked")
	var had := [car.hp_percent(), ceili(car.fuel), car.cargo_count()]
	await act("interact")
	await wait(120)
	say("내린 곳 %s, 차에서 %.1fm, 차체·연료·짐 %s → %s" % [(p.global_position - y.origin).snappedf(0.1), flat(car.global_position), had, [car.hp_percent(), ceili(car.fuel), car.cargo_count()]])
	var bay := machines("service_bay")
	if not bay.is_empty() and await open_at(bay[0]):
		await close()
	await go(y.origin + out * -1.4, 0.9, 15.0)
	await keep_save("parked")


func _off(car: Vehicle, door: Vector3, out: Vector3) -> String:
	var rel := car.global_position - door
	return "문에서 %.1fm, 옆으로 %.1fm, 기운 각 %.0f도" % [rel.dot(out), rel.dot(out.cross(Vector3.UP)), rad_to_deg(car.global_transform.basis.z.angle_to(-out))]


# ---------------------------------------------------------------- 선착장

func try_dock() -> void:
	if flat(base) < 60.0:
		await sleep_night()
	var t := now()
	if not await research("seafaring"):
		return
	var old: Boat = null
	for v in VehicleSystem.find(get_tree()).all():
		if v is Boat and v.is_complete():
			old = v
	var from := old.global_position + (old.global_position - Vector3.ZERO).normalized() if old != null else base
	var piers := machines("pier")
	var spot := _dock_spot(from) if piers.is_empty() else {}
	if spot.is_empty() and piers.is_empty():
		say("!! 선착장 자리를 못 찾음")
		return
	var n := 6
	var first: StructurePiece = null
	if piers.is_empty():
		say("선착장 자리: 기지에서 %.0fm, 배에서 %.0fm" % [spot["stand"].distance_to(base), spot["stand"].distance_to(from)])
	else:  # 짓다 만 선착장을 잇는다
		piers.sort_custom(func(a: StructurePiece, b: StructurePiece) -> bool: return cm.gen.water_depth(a.global_position.x, a.global_position.z) < cm.gen.water_depth(b.global_position.x, b.global_position.z))
		first = piers.back()
		var d0: Vector3 = first.global_position - piers[0].global_position
		spot = {"stand": piers[0].global_position - d0.normalized() * 3.5, "dir": d0.normalized()}
		n = 4
	var dir: Vector3 = spot["dir"]
	var want := bill({"pier": n})
	if old == null and p.inventory.count_item("raft") == 0:
		await need(CraftingDB.get_recipe("raft")["inputs"])
		if not await craft("raft"):
			return
	await need(want)
	say("선착장 %d칸 재료 %s까지 %s" % [n, want, hours(t)])
	if not await go_far(spot["stand"], 1.2):
		say("!! 물가에 못 감")
		return
	spent = {}
	if not await choose_piece("pier"):
		return
	if first == null:
		for d: float in [4.0, 3.0, 5.5, 2.2]:
			look(p.global_position + dir * d + Vector3.UP * 0.2)
			await wait(6)
			if p.build.last_eval.get("ok", false):
				await click()
				await wait(5)
				first = bs.pieces.values().back()
				break
			say("첫 칸 %.1fm: %s" % [d, p.build.last_eval.get("reason", "")])
	if first == null:
		await shot("no_pier")
		return
	await wait(40)
	say("첫 칸에 오름 %s: 상판까지 %.1fm, 높이 차 %.2f" % [await walk_to(first.global_position, 0.6), flat(first.global_position), p.global_position.y - first.global_position.y])
	var fwd := first.global_basis.z
	for a: Vector3 in [first.global_basis.x, -first.global_basis.x, -first.global_basis.z]:
		if a.dot(dir) > fwd.dot(dir):
			fwd = a
	var last := first
	for k in n - 1:
		var q := await fit("pier", last.global_position + fwd * 3.0, [last.global_position + fwd * 0.6, last.global_position - fwd * 0.4], 0.5)
		if q == null:
			break
		last = q
	await act("toggle_build")
	var end := last.global_position
	say("선착장: 끝 물 깊이 %.1fm, 상판 수면 위 %.2fm, 위에 섬 %s, %s" % [cm.gen.water_depth(end.x, end.z), end.y - cm.gen.water_level(end.x, end.z), p.global_position.y > end.y - 0.3, hours(t)])
	await shot("pier")
	await keep_save("pier")
	var side := fwd.cross(Vector3.UP)
	var boat := old
	if boat == null:
		for k in 8:
			await walk_to(end, 0.8)
			look(end + side * 3.0 + Vector3.DOWN * 0.6)
			await wait(6)
			await use_item("raft")
			await wait(30)
			if p.inventory.count_item("raft") == 0:
				break
		for v in VehicleSystem.find(get_tree()).all():
			if v is Boat:
				boat = v
		if boat == null:
			say("!! 선착장에서 뗏목이 안 뜸")
			await shot("raft_no_launch")
			return
		say("선착장에서 띄운 배까지 %.1fm" % flat(boat.global_position))
		for k in 6:
			look(boat.global_position + Vector3.UP * 0.3)
			await wait(8)
			say("뗏목 안내 '%s'" % hud.get_prompt_text())
			if p.get_focused() == boat:
				await act("interact")
				await wait(20)
			if p.seat.driving != null or not is_instance_valid(boat):
				break
			# 배에 가장 가까운 상판 가장자리로
			var way := boat.global_position - end
			var off := Vector3(clampf(way.dot(side), -1.15, 1.15), 0, clampf(way.dot(fwd), -1.15, 1.15))
			await walk_to(end + side * off.x + fwd * off.z, 0.3)
		if p.seat.driving == null:
			say("!! 선착장에서 못 탐, 안내 '%s'" % hud.get_prompt_text())
			await shot("raft_no_board")
			return
	else:
		await sail_out(boat)
		if p.seat.driving == null:
			return
	var far := end + fwd * 40.0 + side * 6.0
	await boat_to(boat, [Vector2(far.x, far.z)] if old == null else _sea_route(Vector2(boat.global_position.x, boat.global_position.z), Vector2(far.x, far.z)), 6.0, 300.0)
	say("바다로 나감: 선착장에서 %.0fm" % flat(end))
	# 돌아와 옆에 댄다
	var mark := end + side * (2.9 if not boat.is_row() else 2.7) - fwd * 0.4
	var line := mark + fwd * 16.0
	await boat_to(boat, [Vector2(line.x, line.z), Vector2(mark.x, mark.z)], 2.4, 90.0)
	hold("jump", true)
	await wait(90)
	release_all()
	say("댐: 끝 칸에서 %.1fm, 부딪힘 %d" % [flat(end), boat.crashes])
	await shot("docked")
	await act("interact")
	await wait(60)
	say("내린 곳: 상판과 높이 차 %.2f, 바닥 %s, 헤엄 %s" % [p.global_position.y - end.y, p.is_on_floor(), p.water.swimming])
	if p.tech.unlocked.has("car_repair"):
		var bay := await fit("service_bay", last.global_position - fwd * 3.0 - side * 0.8, [end - fwd * 1.0, last.global_position - fwd * 4.2], 0.9)
		if bay != null:
			await act("toggle_build")
			await open_at(bay)
			await close()
	var back := on_pier()
	for q: StructurePiece in [last, first]:
		back = await walk_to(q.global_position, 0.8) and back
	back = await walk_to(spot["stand"], 2.0) and back
	say("선착장을 걸어 돌아옴 %s, 든 재료 %s, %s" % [back, spent, hours(t)])
	await keep_save("dock")


## 모래톱에서 바다로 곧게 뻗을 만한 곳: 12m 앞 깊이 1.2~7m.
func _dock_spot(from: Vector3) -> Dictionary:
	var g := cm.gen
	for ring in range(1, 160):
		for k in 32:
			var d := Vector2.from_angle(TAU * k / 32.0)
			var a := Vector2(from.x, from.z) + d * ring * 12.0
			if g.water_depth(a.x, a.y) < 1.2 or g.water_depth(a.x, a.y) > 7.0 or FishingDB.water_at(g, Vector3(a.x, 0, a.y)) == "river":
				continue
			for j in 16:
				var e := Vector2.from_angle(TAU * j / 16.0)
				var s := a - e * 13.0
				var far := a + e * 40.0
				if g.water_depth(s.x, s.y) <= 0.0 and g.height(s.x, s.y) - g.water_level(a.x, a.y) < 1.2 and g.water_depth((s + e * 3.0).x, (s + e * 3.0).y) > 0.0 and g.water_depth(far.x, far.y) > 1.5 \
						and g.atlas.places().all(func(f: Dictionary) -> bool: return s.distance_to(f["center"]) > 45.0) and g.atlas.facility_at(s.x, s.y, 20.0).is_empty():
					return {"stand": Vector3(s.x, g.height(s.x, s.y), s.y), "dir": Vector3(e.x, 0, e.y)}
	return {}


func sail_out(boat: Boat) -> void:
	for k in 12:
		if p.seat.driving != null or p.stats.dead:
			break
		if _threat(9.0) != null:
			await fight()
		var stand := boat._footing(p.get_rid()) if not boat.is_stranded() else Vector3.INF
		await go_far(stand if stand != Vector3.INF else boat.global_transform * Vector3(1.6 if k % 2 == 0 else -1.6, 0, -0.4), 0.9)
		look(boat.global_transform * Vector3(0, 0.5, -0.4))
		await wait(8)
		if p.get_focused() != boat and not boat.is_stranded():
			await walk_to(boat.global_position, 2.3 + 0.2 * (k % 3))
			look(boat.global_transform * Vector3(0, 0.4, -0.4 + 0.4 * (k % 3)))
			await wait(8)
		if p.get_focused() == boat:
			await act("interact")
			await wait(50)
	if p.seat.driving == null:
		say("!! 배에 못 탐, 안내 '%s'" % hud.get_prompt_text())
		await shot("boat_no_board")


func boat_to(boat: Boat, way: Array, reach: float, limit: float) -> void:
	var i := 0
	var sec := 0.0
	var slow := 0.0
	while sec < limit and p.seat.driving != null and i < way.size():
		var to: Vector2 = way[i]
		var last := i == way.size() - 1
		var d := Vector2(boat.global_position.x, boat.global_position.z).distance_to(to)
		if d < (reach if last else maxf(reach, 9.0 if way.size() > 3 else reach)):
			i += 1
			continue
		var f := boat.global_transform.basis.z
		var err := wrapf(atan2(to.x - boat.global_position.x, to.y - boat.global_position.z) - atan2(f.x, f.z), -PI, PI)
		var v := absf(boat.drive.v)
		var top := 2.2 if last and d < 18.0 else 99.0
		hold("move_left", err > 0.08)
		hold("move_right", err < -0.08)
		hold("move_forward", slow < 3.0 and v < top and (absf(err) < 1.0 or v < 1.5))
		hold("move_back", slow >= 3.0 or v > top + 1.5)
		await wait(6)
		sec += 0.1
		slow = slow + 0.1 if v < 0.3 else (0.0 if slow < 3.0 else slow + 0.1)
		if slow > 5.0:
			slow = 0.0
	release_all()


# ---------------------------------------------------------------- 전진 기지

func try_camp() -> void:
	await sleep_night()
	var t := now()
	if not await research("camping"):
		return
	say("원정 야영 연구 %s" % hours(t))
	var list := {"tent": 1, "outpost_flag": 1, "campfire": 1, "storage": 1}
	await need(bill(list))
	say("야영 재료 %s까지 %s" % [bill(list), hours(t)])
	report("재료")
	var ps := PlaceSystem.find(get_tree())
	var goal := {}
	for f: Dictionary in cm.gen.atlas.places():
		var d := Vector2(base.x, base.z).distance_to(f["center"])
		if d > 350.0 and d < 900.0 and f["def"]["where"] != "islet" and not PlaceSystem.is_at_sea(f) and ps.known.get(f["id"], 0) != PlaceSystem.FOUND and (goal.is_empty() or d < Vector2(base.x, base.z).distance_to(goal["center"])):
			goal = f
	var c := Vector3(goal["center"].x, cm.gen.height(goal["center"].x, goal["center"].y), goal["center"].y)
	say("먼 볼거리 %s: 기지에서 %.0fm" % [goal["kind"], c.distance_to(base)])
	for k in 5:
		await _care()
		if await go_far(c, 30.0):
			break
		say("가는 길 %d번째 멈춤, 남은 %.0fm" % [k + 1, flat(c)])
	report("가는 길")
	var at := open_ground(5.0, p.global_position, 0.0, 60.0)
	await go(at, 2.0)
	await clear_ground(at, 5.0)
	spent = {}
	var made := {}
	for e: Array in [["tent", Vector3(-1.7, 0, -1.5)], ["outpost_flag", Vector3(2.0, 0, -1.5)], ["campfire", Vector3(1.2, 0, 1.9)], ["storage", Vector3(-2.0, 0, 2.0)]]:
		if _threat(9.0) != null:
			await fight()
			await _care()
		var spot: Vector3 = at + e[1]
		spot.y = cm.gen.height(spot.x, spot.z)
		made[e[0]] = await fit(e[0], spot, [at, at + Vector3(0, 0, 0.8), at + Vector3(1.0, 0, 0)], 1.2)
	await act("toggle_build")
	say("야영지: %s, 재료 %s, %s" % [made, spent, hours(t)])
	await shot("camp")
	var sys := OutpostSystem.find(get_tree())
	say("깃발: %s | %s" % [sys.flags().map(func(f: StructurePiece) -> String: return sys.name_of(f)), sys.map_text()])
	await act("toggle_map")
	await wait(30)
	await shot("camp_map")
	await act("toggle_map")
	if made["campfire"] != null:
		await need({"wood": 6})
		if await open_at(made["campfire"]):
			await panel_do("insert", "wood")
			await close()
	await keep_save("camp")
	report("세우기")
	var tent: StructurePiece = made["tent"]
	if tent == null:
		return
	for night in 2:
		await camp_night(tent, night)
	await fall_and_wake(tent, 0)
	await fall_and_wake(tent, 1)
	# 집으로 돌아왔다가 다시 야영지로
	await go_home_and_back(tent)


func camp_night(tent: StructurePiece, night: int) -> void:
	# 밤까지 둘레를 뒤지며 지낸다
	var hp := tent.hp
	while not WorldTime.is_night() and not p.stats.dead:
		await _care()
		await loot_until(func() -> bool: return WorldTime.is_night(), 1)
		if _threat(10.0) != null:
			await fight()
		await wait(60)
		if flat(tent.global_position) > 220.0:
			await go_far(tent.global_position, 4.0)
	report("낮 %d" % night)
	for k in 12:
		await _care()
		if not is_instance_valid(tent):
			say("!! 천막이 부서짐")
			return
		await go_far(tent.global_position, 2.2)
		if _threat(12.0) != null:
			await fight()
		var from := WorldTime.format_clock()
		var h := now()
		if await interact_with(tent):
			await wait(30)
			if now() - h > 1.0:
				say("천막 잠 %d밤: %s → %s, 천막 %.0f/%.0f, 추위 %.1f, 둘레 좀비 %d" % [night + 1, from, WorldTime.format_clock(), tent.hp, hp, p.stats.temperature if "temperature" in p.stats else 0.0, _near_count(40.0)])
				await wait(400)
				report("밤 %d" % night)
				return
		say("못 잠 %d: %s, 막는 것 '%s', 안내 '%s'" % [k, from, GameCommands.rest.sleep_blocker(p), hud.get_prompt_text()])
		await wait(240)
	report("밤 %d(못 잠)" % night)


## 싸우지 않고 좀비에게 쓰러진 뒤, 화면의 단추로 일어날 곳을 고른다. which 0 = 천막, 1 = 집.
func fall_and_wake(tent: StructurePiece, which: int) -> void:
	pacifist = true
	var sec := 0
	while not p.stats.dead and sec < 420:
		var z: Zombie = null
		for q: Zombie in cm.get_parent().get_node("ZombieSpawner").get_active():
			if not q.is_dead() and (z == null or flat(q.global_position) < flat(z.global_position)):
				z = q
		if z != null and flat(z.global_position) > 1.4:
			look(Vector3(z.global_position.x, p.get_eye_position().y - 0.2, z.global_position.z))
			hold("move_forward", true)
		else:
			hold("move_forward", z == null)
		await wait(30)
		if sec % 20 == 0:
			await act("jump")
		sec += 1
	release_all()
	pacifist = false
	if not p.stats.dead:
		say("!! %d초 동안 쓰러지지 않음" % (sec / 2))
		return
	var fell := p.global_position
	await click()  # 싸우며 누르던 클릭이 이어지는 셈
	await click()
	say("쓰러지자마자 두 번 클릭: %s" % ("그대로" if p.stats.dead else "!! 저절로 일어남 @%s" % p.global_position))
	await wait(90)
	await shot("wake_choice")
	var names: Array = []
	var pick: Button = null
	for b in hud.death._wake_box.get_children():
		if b is Button:
			names.append((b as Button).text)
			var camp := (b as Button).text.contains(L.t("전진 기지 %s").left(5))
			if camp == (which == 0) and pick == null:
				pick = b
	say("일어날 곳: %s" % [names])
	if pick == null:
		say("!! 고를 단추 없음")
		await act("respawn")
	else:
		await click_at(pick)
	await wait(60)
	var goal: Vector3 = tent.global_position if which == 0 and is_instance_valid(tent) else base
	say("일어남 %s: 고른 곳에서 %.1fm(쓰러진 곳에서 %.0fm), 체력 %.0f, 바닥 %s, 30m 안 좀비 %d" % [not p.stats.dead, flat(goal), flat(fell), p.stats.health, p.is_on_floor(), _near_count(30.0)])
	var hp := p.stats.health
	for k in 30:
		await wait(60)
		if _threat(10.0) != null:
			await fight()
	say("일어난 뒤 30초: 체력 %.0f → %.0f, 쓰러짐 %s" % [hp, p.stats.health, p.stats.dead])
	report("쓰러짐 " + ("천막" if which == 0 else "집"))


func go_home_and_back(tent: StructurePiece) -> void:
	for leg: String in ["집", "야영지"]:
		if not is_instance_valid(tent):
			break
		var to := base + Vector3(0, 0, 5.0) if leg == "집" else tent.global_position
		var ok := false
		var h := now()
		var d := flat(to)
		for k in 6:
			await _care()
			ok = await go_far(to, 3.0)
			if ok:
				break
		say("%s로 %.0fm: %s, %s" % [leg, d, "도착" if ok else "!! 못 감", hours(h)])
		report(leg + "로")
	var sys := OutpostSystem.find(get_tree())
	say("야영지 상태: " + sys.map_text())
	await keep_save("camp_back")

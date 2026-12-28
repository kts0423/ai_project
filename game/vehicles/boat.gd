## 배 한 척. 차와 같은 틀(부품·연료·짐칸·저장)을 쓰되 물에 떠서 움직이고, 열려 있어 탄 채로 손에 든 것을 쓴다.
## 바라보는 곳: 모터보트는 뒤 = 엔진(부품·연료·철판), 앞 = 짐 상자. 뗏목은 앞 = 짐, 뒤 = 고치기·거두기.
class_name Boat
extends Vehicle

const AFLOAT := 0.5  # 떠 있을 때 깊이의 이 비율만큼도 잠기지 않으면 뭍에 있는 것(물결 때문에 여유를 둠)
const LAUNCH_REACH := 60.0
const LAUNCH_BESIDE := 30.0  # 띄울 물을 찾은 뒤에도 이만큼 더 멀리까지 걸어서 탈 수 있는 자리를 찾는다
const CLEAR_AHEAD := 6.0
const STEP_UP := 2.4  # 배에서 한 번에 올라설 수 있는 높이(선착장)
const WADE_IN := 0.9  # 내릴 때 발이 닿는 것으로 보는 물 깊이

var _swim_at := Vector3.INF
var _splash_left := 0.0
var _edge_told := false
var _paddle := 0.0
var _push := 0.0  # 노에 실은 힘(부드럽게 바뀐다)
var _rowed := false  # 노가 사람 손에 있다


func _make_drive() -> VehicleDrive:
	return BoatDrive.new(self)


func is_closed() -> bool:
	return false


func _make_view() -> VehicleView:
	return RaftView.new() if is_row() else super()


func is_row() -> bool:
	return bool(def["row"])


func has_engine() -> bool:
	return not is_row()


func can_run() -> bool:
	return is_complete() and hp > 0.0 and (is_row() or fuel > 0.0)


func refresh_look() -> void:
	view.show_cargo(float(cargo_count()) / float(def["capacity"]))
	view.show_lights(lights_on, false)


func fix_item() -> String:
	return def["fix"][0]


func fix_each() -> float:
	return float(def["fix"][1])


## 노 젓는 배는 연료가 없다.
func _burn(delta: float) -> void:
	if not is_row():
		super(delta)


func why_not() -> String:
	if hp <= 0.0:
		return L.t("배가 망가졌습니다. 밖에서 고치세요(%s)") % ItemDB.get_display_name(fix_item())
	if not is_row() and fuel <= 0.0:
		return L.t("연료가 없습니다. 뒤쪽 엔진에 연료를 넣으세요")
	return ""


# ---------------------------------------------------------------- 바라보고 [E]

func zone_at(p: Vector3) -> String:
	return {"hood": "trunk", "trunk": "hood", "door": "door"}[super(p)]


## 바닥이 잠긴 깊이(물 밖이면 0).
func wet_depth() -> float:
	return maxf((drive as BoatDrive).surface(global_position.x, global_position.z) - global_position.y, 0.0)


func is_stranded() -> bool:
	return not is_driven() and freeze and is_complete() and (_tipped() or wet_depth() < float(def["draft"]) * AFLOAT)


func _tipped() -> bool:
	return global_transform.basis.y.y < 0.45


func zone_for(player: Node) -> String:
	var p := player as Player
	if p != null and p.far_boat == self:
		return zone_at(p.far_point)
	return super(player)


func get_interaction_prompt() -> String:
	var player := Players.viewer()
	var zone := zone_for(player) if player != null else "door"
	var state := L.t("선체 %d%%") % hp_percent() if is_row() else L.t("연료 %d/%d · 선체 %d%%") % [ceili(fuel), int(def["tank"]), hp_percent()]
	if is_driven():
		return ride_along_prompt()
	if _tipped() and is_stranded():
		return L.t("[E] %s 바로 세우기") % display_name()
	if zone == "trunk":
		return L.t("[E] %s 짐칸 (%d/%d)") % [display_name(), cargo_count(), int(def["capacity"])]
	if not is_complete():
		return L.t("[E] %s 고치기: %s") % [display_name(), VehicleDB.missing_text(kind, parts)]
	if zone == "hood":
		if is_row():
			return L.t("[E] 뗏목 거두기 (%s)") % state if hp >= max_hp() and cargo_count() == 0 else L.t("[E] 뗏목 고치기: 나무 (%s)") % state
		return L.t("[E] 엔진: 연료 넣고 철판으로 고치기 (%s)") % state
	if is_stranded():
		return L.t("[E] %s 물에 띄우기") % display_name()
	return L.t("[E] %s 타기 (%s)") % [display_name(), state]


func interact(player: Node) -> void:
	if is_driven():
		GameCommands.rides.request_drive(player, self)
		return
	if _tipped() and is_stranded():
		GameCommands.rides.request_recover_vehicle(player, self)
		return
	var zone := zone_for(player)
	if zone == "trunk":
		GameCommands.rides.request_open_trunk(player, self)
	elif zone == "hood" and is_row() and hp >= max_hp() and cargo_count() == 0:
		GameCommands.rides.request_pack_boat(player, self)
	elif zone == "hood" or not is_complete():
		GameCommands.rides.request_service_vehicle(player, self)
	elif is_stranded():
		GameCommands.rides.request_recover_vehicle(player, self)
	else:
		GameCommands.rides.request_drive(player, self)


# ---------------------------------------------------------------- 타고 내리기

func _board_sound() -> void:
	driver.hear("splash" if is_row() else "car_start", -8.0 if is_row() else 0.0)


## 내려설 곳: 둘레의 선착장·바닷가 가운데 가까운 곳, 없으면 배 옆의 물.
func _landing(p: CollisionObject3D) -> Vector3:
	var stand := _footing(p.get_rid())
	if stand != Vector3.INF:
		return stand
	return _swim_at if _swim_at != Vector3.INF else global_position + Vector3.UP * 1.0


func has_footing(who := RID()) -> bool:
	return _footing(who) != Vector3.INF


## 배 옆에서 발이 닿는 자리. 물 밖(선착장·바닷가)이 얕은 물보다 먼저다. 없으면 INF이고, 헤엄칠 자리를 _swim_at에 적는다.
func _footing(who := RID()) -> Vector3:
	_swim_at = Vector3.INF
	var wade := Vector3.INF
	var space := get_world_3d().direct_space_state
	var shape := CapsuleShape3D.new()
	shape.radius = 0.32
	shape.height = 1.7
	var skip: Array[RID] = [get_rid(), who]
	var top := eye_point() + Vector3.UP * (STEP_UP - 0.6)
	var hx := float(def["hull"][0][3]) * 0.5
	var nose := float(def["float"][1])
	var tail := float(def["float"][2])
	for out: float in [0.7, 1.3, 2.0]:
		for off: Vector3 in [Vector3(hx + out, 0, 0.0), Vector3(-hx - out, 0, 0.0), Vector3(hx + out, 0, nose), Vector3(-hx - out, 0, nose), Vector3(0, 0, nose + 0.9 + out), Vector3(hx + out, 0, tail), Vector3(-hx - out, 0, tail), Vector3(0, 0, tail - 0.8 - out)]:
			var at := global_transform * off
			var over := Vector3(at.x, top.y, at.z)
			if not space.intersect_ray(PhysicsRayQueryParameters3D.create(eye_point(), top, VehicleDrive.MASK, skip)).is_empty():
				over.y = eye_point().y
			if not space.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(eye_point().x, over.y, eye_point().z), over, VehicleDrive.MASK, skip)).is_empty():
				continue
			var level := (drive as BoatDrive).surface(at.x, at.z)
			var down := space.intersect_ray(PhysicsRayQueryParameters3D.create(over, over + Vector3.DOWN * 9.0, VehicleDrive.MASK, skip))
			var floor_y: float = (down["position"] as Vector3).y if not down.is_empty() else -INF
			if floor_y < level - WADE_IN or down.is_empty():
				if _swim_at == Vector3.INF and level > -INF:
					_swim_at = Vector3(at.x, level - WaterSense.FLOAT_DEPTH, at.z)
				continue
			if (down["normal"] as Vector3).y < 0.7:
				continue
			var stand: Vector3 = (down["position"] as Vector3) + Vector3.UP * 0.05
			var q := PhysicsShapeQueryParameters3D.new()
			q.shape = shape
			q.transform = Transform3D(Basis.IDENTITY, stand + Vector3.UP * 0.95)
			q.collision_mask = VehicleDrive.MASK
			q.exclude = [who]
			if not space.intersect_shape(q, 1).is_empty():
				continue
			if stand.y > level:
				return stand
			if wade == Vector3.INF:
				wade = stand
	return wade


# ---------------------------------------------------------------- 물 위에서

## 사람이 내리면 곧 닻을 내린 듯 그 자리에 선다.
func _settle(delta: float) -> void:
	var flat := Vector2(linear_velocity.x, linear_velocity.z).length()
	linear_velocity.x *= 1.0 - minf(delta * 1.5, 1.0)
	linear_velocity.z *= 1.0 - minf(delta * 1.5, 1.0)
	_rest = _rest + delta if flat < 0.3 and absf(linear_velocity.y) < 0.25 and angular_velocity.length() < 0.3 else 0.0
	var cm := _chunks()
	if _rest > REST_SEC or (cm != null and not cm.is_ready_around(global_position)):
		park()


func _check_water() -> void:
	stalled = false
	if _tipped() and is_driven() and not Net.is_guest():
		_all_out()
	if not freeze:
		_turn_back()


## 지도 끝에 다가가면 물살이 섬 쪽으로 민다.
func _turn_back() -> void:
	var g := gen()
	if g == null or g.island == null:
		return
	var m := g.island
	var c: Dictionary = VehicleDB.boat_cfg()["edge"]
	var box := Rect2(m.origin, Vector2.ONE * m.n * m.cell).grow(-float(c["margin"]))
	var p := Vector2(global_position.x, global_position.z)
	var near := p.clamp(box.position, box.end)
	var over := p.distance_to(near)
	if over <= 0.0:
		_edge_told = false
		return
	var dir := (near - p) / over
	apply_central_force(Vector3(dir.x, 0, dir.y) * mass * float(c["push"]) * clampf(over / 40.0, 0.2, 1.5))
	if not _edge_told and driver != null:
		_edge_told = true
		driver.tell_with(func(_p: Player) -> String: return L.t("먼바다의 물살이 섬 쪽으로 밀어냅니다. 더 나갈 수 없습니다"))


func _check_wedged(delta: float) -> void:
	super(delta)
	if drive.grounded == 0 and driver != null:  # 뭍으로 올라탐
		wedged = _stuck > 1.0


## 물 위 가장 가까운 자리로 옮긴다. 자리가 없으면 false.
func recover() -> bool:
	var d := drive as BoatDrive
	var g := gen()
	var y := yaw()
	if g == null:
		place_at(Vector3(global_position.x, d.surface(global_position.x, global_position.z) - float(def["draft"]), global_position.z), y)
		return true
	var here := global_position
	var first := Transform3D()
	var beside := Transform3D()  # 바로 탈 수 있지만 뱃머리 앞이 얕은 자리
	var limit := LAUNCH_REACH
	var r := 0.0
	while r < limit:
		for k in (1 if r == 0.0 else 16):
			var a := TAU * k / 16.0
			for turn: float in [0.0, PI * 0.5]:
				var at := Vector3(here.x + cos(a) * r, 0, here.z + sin(a) * r)
				if not VehicleSystem.boat_fits(self, kind, at, y + turn, [get_rid()]):
					continue
				at.y = d.surface(at.x, at.z) - float(def["draft"])
				place_at(at, _seaward(at, y + turn))
				if _footing() != Vector3.INF:
					if _clear_ahead(g):
						return true
					if beside == Transform3D():
						beside = global_transform
						limit = minf(r + LAUNCH_BESIDE, limit)
				if limit == LAUNCH_REACH and first == Transform3D():
					first = Transform3D(Basis(Vector3.UP, y + turn), at)
					limit = minf(r + LAUNCH_BESIDE, LAUNCH_REACH)
		r += 2.0
	if beside != Transform3D():
		place_at(beside.origin, atan2(-beside.basis.z.x, -beside.basis.z.z))
		return true
	if first == Transform3D():
		return false
	place_at(first.origin, _seaward(first.origin, first.basis.get_euler().y))
	return true


## 뱃머리 앞이 바닥에 닿지 않고 나갈 만큼 깊은가.
func _clear_ahead(g: TerrainGen) -> bool:
	var ahead := global_position + global_transform.basis.z * CLEAR_AHEAD
	return g.water_depth(ahead.x, ahead.z) > float(def["draft"]) * 2.0


## 뱃머리를 앞뒤 가운데 트인 물 쪽으로 돌린 방향. 타자마자 뭍이나 선착장을 들이받지 않게 한다.
func _seaward(at: Vector3, y: float) -> float:
	var open: Array[int] = [0, 0]
	for side in 2:
		var ahead := Basis(Vector3.UP, y + PI * side + PI).z
		for step in 5:
			if not VehicleSystem.boat_fits(self, kind, at + ahead * (step + 1) * 4.0, y, [get_rid()]):
				break
			open[side] += 1
	return y + PI if open[1] > open[0] else y


# ---------------------------------------------------------------- 소리와 물보라

func _start_engine_sound() -> void:
	if not is_row():
		super()


func _process(delta: float) -> void:
	if not is_driven():
		if _rowed:
			_rowed = false
			_paddle = 0.0
			(view as RaftView).lay_paddle()
		return
	if is_row():
		_row(delta)
	else:
		view.pose_motor(drive.steer_angle)


## 노: 한쪽에서 몇 번씩 번갈아 젓는다. 저을 때마다 조금 튀는 물과 소리.
func _row(delta: float) -> void:
	var push := maxf(absf(drive.throttle), absf(drive.steer) * 0.8) if can_run() else 0.0
	var before := _paddle
	_paddle += delta * (maxf(push, 0.8) if RaftView.is_passing(before) else push) * 2.6  # 넘기던 노는 끝까지 넘긴다
	_push = move_toward(_push, push, delta * 4.0)
	(view as RaftView).pose_paddle(_paddle, _push)
	_rowed = true
	if floori(before / PI) != floori(_paddle / PI) and push > 0.1:
		Sfx.play("row", global_position + Vector3.UP * 0.4)


func _sound(delta: float) -> void:
	super(delta)
	_splash_left -= delta
	if _splash_left <= 0.0 and absf(drive.v) > 4.0 and drive.grounded > 0:
		_splash_left = 0.14
		for s: float in [1.0, -1.0]:
			var at := global_transform * Vector3(s * 0.75, 0.3, 0.9)
			Fx.burst("splash", at, (global_transform.basis.x * s + Vector3.UP * 0.8).normalized())

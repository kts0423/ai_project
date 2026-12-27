## 기지 식구의 길: 문 지나기·사다리와 계단·막혔을 때 돌아가기.
class_name SettlerRoute
extends RefCounted

var me: SettlerBody

const TURN_SPEED := 7.0
const STRIDE := 1.5
const DOOR_STAND := 0.9  # 문에서 이만큼 앞에 서서 연다
const DOOR_FAR := 1.8  # 이만큼 지나갔으면 언제나 다 지난 것
const CLIMB_OUT := 1.95  # 나선 계단·해치 가운데에서 걸어 들어오고 나가는 자리까지
const DOOR_CLEAR := 1.5  # 이 안에 아무도 없으면 닫는다
const DOOR_WALK_SEC := 20.0
const SIGHT := 6.0
const WAY_OUT_SEC := 4.0
const TURNS := ["stairs_u", "stairs_l"]
const CLIMB_RATE := 0.75  # 나선 계단·사다리에서 걷는 속도에 곱함
const DOORS_TRIED := 4  # 문을 고를 때 길을 재 보는 수
const FIND_SEC := 0.5  # 문을 다시 찾아보는 간격(못 찾을 때마다 두 배)
const LATE_SEC := 12.0  # 걸어서 걸릴 시간보다 이만큼 늦으면 길이 막힌 것으로 본다
const GIVE_UP_SEC := 10.0
const STUCK_SEC := 0.6
const SIDLE_SEC := 0.8
var goal := Vector3.ZERO
var _reach := 0.7
var late := 0.0
var _nearest := 0.0  # 이번 길에서 목표에 가장 가까웠던 거리
var _least_left := INF  # 이번 길에서 가장 적게 남았던 길이
var _walked := false
var _step_dist := 0.0
var slipped: Array = []  # 끼어서 부딪히지 않기로 한 열린 문짝
var _door_ready := false  # 문 앞에 섰고 열려 있음(이제 지나간다)
var door_left := 0.0
var _find_left := 0.0
var _find_wait := FIND_SEC
var _way_out := Vector3.INF  # 가구 틈에서 빠져나갈 자리
var _way_left := 0.0
var _straight := false  # 길은 끊겼지만 보이는 자리라 곧장 간다
var _door_side := 1.0  # 문의 어느 쪽에서 가는가(±1)
var _opened_doors: Array[StructurePiece] = []  # 내가 열어 두어서 닫아야 하는 문
var _used_doors: Array[StructurePiece] = []  # 이번 길에 지나온 문
var _checked := Vector3.ZERO  # 걸음이 나아가는지 보려고 적어 둔 자리
var _check_left := STUCK_SEC
var _sidle := 0.0  # 남은 비켜 걷기 시간
var _sidle_dir := 1.0


func _init(o: SettlerBody) -> void:
	me = o


# ---------------------------------------------------------------- 걷기

## 걸음의 자리에 닿았는가. 아니면 그쪽으로 걷는다(매 프레임 SettlerSystem이 부른다).
func has_reached(st: Dictionary) -> bool:
	if me._oneshot in ["wave", "death"]:
		return false
	if is_near(st):
		stop_walking()
		return true
	walk_to(st["at"], float(SettlerDB.cfg()["run_speed" if me._hurry else "walk_speed"]), float(st["reach"]))
	return false


func is_near(st: Dictionary) -> bool:
	var to: Vector3 = st["at"] - me.global_position
	var reach := float(st["reach"])
	return Vector2(to.x, to.z).length() <= reach and absf(to.y) < (4.5 if st.get("high", false) else 1.8)


func walk_to(at: Vector3, speed: float, reach := 0.7) -> void:
	_reach = reach
	if at.distance_to(goal) > 0.3 or not _walked:
		goal = at
		_nearest = me.global_position.distance_to(at)
		_least_left = INF
		me._door = null
		_used_doors.clear()
		_straight = false
		if _way_out != Vector3.INF or me._climb_piece != null and me._climb.is_empty():
			me._climb = []
			me._climb_piece = null
		_way_out = Vector3.INF
		_find_left = 0.0
		_find_wait = FIND_SEC
		late = -(me.global_position.distance_to(at) * 1.8 / speed + LATE_SEC)
	_walked = true
	me._speed = speed
	me.nav.set_target(at)


## 길이 목표에 닿는 데까지 이어지지 않는가. 나무나 바위는 발치에 길찾기 바닥이 없으니 손이 닿는 곳까지면 된다.
func is_cut() -> bool:
	if not me.nav.falls_short():
		return false
	var end := me.nav.path[-1]
	return Vector2(end.x - goal.x, end.z - goal.z).length() > _reach or absf(end.y - goal.y) > 1.8


func stop_walking() -> void:
	me._door = null  # 문간에서 싸우거나 멈추면 문을 붙들고 있지 않는다
	_walked = false
	me._speed = 0.0


## 제자리에 바로 선다(막힌 길, 잠에서 깬 뒤, 처음 세울 때). 가장 가까운 걸을 수 있는 자리를 쓴다.
func snap_to(at: Vector3) -> void:
	var map := me.get_world_3d().navigation_map
	var on := at
	if NavigationServer3D.map_get_iteration_id(map) > 0:
		on = NavigationServer3D.map_get_closest_point(map, at)
		if on.distance_to(at) > 4.0:
			on = at
	var q := PhysicsRayQueryParameters3D.create(on + Vector3.UP * 0.4, on + Vector3.DOWN * 1.5, Creature.LAYER_WORLD | Creature.LAYER_STRUCTURE)
	var floor_hit := me.get_world_3d().direct_space_state.intersect_ray(q)  # 길찾기 바닥은 실제 바닥보다 조금 떠 있다
	me.global_position = (floor_hit["position"] if not floor_hit.is_empty() else on) + Vector3.UP * 0.05
	me.velocity = Vector3.ZERO
	me.who.pos = me.global_position
	me.nav.reset()
	me._climb = []
	me._climb_piece = null
	stop_walking()


## 길이 닫힌 문에서 끊겼으면 가장 알맞은 문으로 간다. 이번 길에 이미 지나온 문은 고르지 않는다.
## 두 쪽 가운데 한쪽만 걸어갈 수 있는 문이라야 지금 길을 이어 준다.
func _find_door() -> void:
	var cost := {}
	for p: StructurePiece in me.sys.buildings().pieces.values():
		if not p.is_door() or p.has_ladder() or _used_doors.has(p):
			continue
		var c := door_center(p)
		if c.distance_to(me.global_position) < 30.0:
			cost[p] = c.distance_to(me.global_position) + c.distance_to(goal)
	var near := cost.keys()
	near.sort_custom(func(a: StructurePiece, b: StructurePiece) -> bool: return cost[a] < cost[b])
	for p: StructurePiece in near.slice(0, DOORS_TRIED):
		var front := _can_reach(_door_front(p, 1.0))
		if front != _can_reach(_door_front(p, -1.0)):
			me._door = p
			_door_ready = false
			_door_side = 1.0 if front else -1.0
			door_left = DOOR_WALK_SEC
			late = minf(late, -DOOR_WALK_SEC)  # 돌아가는 만큼 더 기다린다
			return
	_used_doors.clear()  # 남은 문이 없으면 다음에는 지나온 문도 다시 본다


## 가구와 벽 사이의 외딴 길찾기 조각에 들어서 있으면(길이 발밑에서 끝남) 둘레와 이어진 가까운 자리로 곧장 빠져나간다.
func _find_way_out() -> bool:
	var end := me.nav.path[-1]
	if Vector2(end.x - me.global_position.x, end.z - me.global_position.z).length() > 1.0:
		return false
	var widest := me.sys.room_at(me.global_position)
	if widest >= SettlerSystem.ROOMY:
		return false
	widest += 0.7  # 이만큼은 더 넓어야 옮길 만하다
	var map := me.get_world_3d().navigation_map
	for r: float in [0.8, 1.3, 1.8, 2.4, 3.0]:
		for i in 24:  # 침대 사이 틈은 좁아서 촘촘히 봐야 빠지는 쪽이 보인다
			var at := me.global_position + Vector3.FORWARD.rotated(Vector3.UP, i * TAU / 24.0) * r
			var on := NavigationServer3D.map_get_closest_point(map, at)
			if Vector2(on.x - at.x, on.z - at.z).length() < 0.3 and absf(on.y - at.y) < 1.2 and _in_sight(at):
				var room := me.sys.room_at(on)
				if room > widest:
					widest = room
					_way_out = at
					_way_left = WAY_OUT_SEC
		if _way_out != Vector3.INF:
			return true
	return false


static func _door_front(p: StructurePiece, side: float) -> Vector3:
	return door_center(p) + p.global_transform.basis.z.normalized() * side * DOOR_STAND


func _can_reach(at: Vector3) -> bool:
	if _in_sight(at):
		return true
	var path := NavigationServer3D.map_get_path(me.get_world_3d().navigation_map, me.global_position, at, true)
	if path.is_empty():
		return false
	var end := path[-1]
	return Vector2(end.x - at.x, end.z - at.z).length() < 0.5 and absf(end.y - at.y) < 1.5


## 가구 사이 좁은 틈은 길찾기 바닥이 끊겨 있어도, 가까이 훤히 보이면 곧장 갈 수 있다.
func _in_sight(at: Vector3) -> bool:
	if at.distance_to(me.global_position) > SIGHT or absf(at.y - me.global_position.y) > 1.0:
		return false
	for up: float in [0.4, 1.1]:  # 침대처럼 낮은 가구 너머도 막힌 것
		var q := PhysicsRayQueryParameters3D.create(me.global_position + Vector3.UP * up, Vector3(at.x, me.global_position.y + up, at.z), Creature.LAYER_WORLD | Creature.LAYER_STRUCTURE)
		if not me.get_world_3d().direct_space_state.intersect_ray(q).is_empty():
			return false
	return true


static func door_center(p: StructurePiece) -> Vector3:
	return p.global_position if p.type in ["double_door", "garage_door", "outer_gate"] else p.global_transform * Vector3(PieceShapes.DOOR_W * 0.5, 0, 0)


## 다른 층으로 가야 하는데 길이 끊겼으면 가까운 나선 계단이나 사다리로 간다. 거기까지 걸어왔으면 오르내리기 시작한다.
## near > 0이면 그 안에 들머리가 있는 꺾이는 계단만 본다: 길찾기는 두 줄 사이의 틈을 질러가라고 해서 걸리거나 떨어진다.
func _find_climb(near := 0.0) -> bool:
	if absf(goal.y - me.global_position.y) < 1.8:
		return false
	var up := goal.y > me.global_position.y
	var best := PackedVector3Array()
	var cost := 60.0
	for p: StructurePiece in me.sys.buildings().pieces.values():
		if not (p.type in TURNS or near == 0.0 and (p.type == "stairs_spiral" or p.has_ladder())) or _used_doors.has(p) or p.global_position.distance_to(me.global_position) > (30.0 if near == 0.0 else 5.0):
			continue
		for way in climb_ways(p):
			if not up:
				way.reverse()
			var k := way[0].distance_to(me.global_position) + way[-1].distance_to(goal)
			if near > 0.0 and way[0].distance_to(me.global_position) > near:
				continue
			if k < cost and absf(way[0].y - me.global_position.y) < 1.5 and _can_reach(way[0]):
				cost = k
				best = way
				me._climb_piece = p
	if best.is_empty():
		return false
	_way_out = best[0]
	_way_left = best[0].distance_to(me.global_position) * 2.0 / me._speed + 2.0
	me._climb = best
	late = minf(late, -_way_left - LATE_SEC)
	return true


## 이 부품으로 오르는 길들: 아래에서 위까지 디딜 자리(월드 좌표).
static func climb_ways(p: StructurePiece) -> Array[PackedVector3Array]:
	var out: Array[PackedVector3Array] = []
	var xf := p.global_transform
	if p.type == "stairs_spiral":
		var way := PackedVector3Array([Vector3(0, 0, CLIMB_OUT)])
		for i in PieceShapes.STAIR_STEPS:
			var v := Vector2.from_angle(PI * 1.5 + (i + 0.5) * TAU / PieceShapes.STAIR_STEPS) * 0.85
			way.append(PieceShapes.flat() * Vector3(v.x, v.y, (i + 1) * PieceShapes.H / PieceShapes.STAIR_STEPS))
		way.append(Vector3(0, PieceShapes.H, CLIMB_OUT))
		out.append(xf * way)
		return out
	if p.type in TURNS:
		var x := (PieceShapes.G - PieceShapes.FLIGHT_W) * 0.5  # 한 줄의 가운데
		var half := PieceShapes.STAIR_STEPS / 2
		var run := (PieceShapes.G - PieceShapes.FLIGHT_W) / half
		var rise := PieceShapes.H / PieceShapes.STAIR_STEPS
		var from := PieceShapes.FLIGHT_W - PieceShapes.G * 0.5
		var way := PackedVector3Array([Vector3(-x, 0, CLIMB_OUT)])
		for i in half:
			way.append(Vector3(-x, (i + 1) * rise, PieceShapes.G * 0.5 - (i + 0.5) * run))
		way.append(Vector3(-x, half * rise, -x))
		if p.type == "stairs_u":
			way.append(Vector3(x, half * rise, -x))
		for i in half:
			var y := (half + i + 1) * rise
			way.append(Vector3(x, y, from + (i + 0.5) * run) if p.type == "stairs_u" else Vector3(from + (i + 0.5) * run, y, -x))
		way.append(Vector3(x, PieceShapes.H, CLIMB_OUT) if p.type == "stairs_u" else Vector3(CLIMB_OUT, PieceShapes.H, -x))
		out.append(xf * way)
		return out
	for i in 4:  # 해치: 사다리 앞에서 곧장 올라가 네 쪽 가운데 하나로 나간다
		var side := Vector3(0, 0, CLIMB_OUT).rotated(Vector3.UP, i * PI * 0.5)
		out.append(xf * PackedVector3Array([Vector3(0, -PieceShapes.H, 0.5), Vector3(0, -PieceShapes.H, -0.1), Vector3(0, 0, -0.1), side]))
	return out


## 오르내리는 중이면 한 걸음 옮기고 true. 부품이 사라지면 그만둔다(떨어진다).
func _climb_on(delta: float) -> bool:
	if me._climb.is_empty() or _way_out != Vector3.INF:
		return false
	if not is_instance_valid(me._climb_piece) or not me._climb_piece.is_inside_tree():
		me._climb = []
		return false
	if me._climb_piece.has_ladder() and not me._climb_piece.is_open:
		_move_door(true, me._climb_piece)
	if me._climb_piece.has_ladder() and not _opened_doors.has(me._climb_piece):
		_opened_doors.append(me._climb_piece)
	me.velocity = Vector3.ZERO
	var before := me.global_position
	var speed := maxf(me._speed, float(SettlerDB.cfg()["walk_speed"])) * CLIMB_RATE
	me.global_position = before.move_toward(me._climb[0], speed * delta)
	if me.global_position.distance_to(me._climb[0]) < 0.02:
		me._climb.remove_at(0)
		if me._climb.is_empty():
			_used_doors.append(me._climb_piece)
			me._climb_piece = null
			_find_left = FIND_SEC
			late = minf(late, -LATE_SEC)
			me.nav.reset()
	var step := me.global_position - before
	if Vector2(step.x, step.z).length() > 0.001:
		me.rotation.y = rotate_toward(me.rotation.y, atan2(-step.x, -step.z), TURN_SPEED * delta)
	me._animate(delta, speed)
	return true


## 문 앞에 서서 열고, 곧장 지나간 뒤 놓아 준다(닫는 일은 mind_doors). 이번 프레임에 걸을 방향을 돌려준다.
func _through_door(delta: float) -> Vector3:
	door_left -= delta
	if not is_instance_valid(me._door) or not me._door.is_inside_tree() or door_left <= 0.0:
		if is_instance_valid(me._door):
			_used_doors.append(me._door)
		me._door = null
		return Vector3.ZERO
	var c := door_center(me._door)
	var out := me._door.global_transform.basis.z.normalized()
	var off := (me.global_position - c).dot(out)
	var before := _door_front(me._door, _door_side)
	if not me._door.is_open or not _door_ready:
		var to := before - me.global_position
		to.y = 0.0
		if to.length() > 0.45:
			me.nav.set_target(before)
			var step := me.nav.next_position(me.global_position, delta) - me.global_position
			step.y = 0.0
			return to if me.nav.finished or me.nav.falls_short() and _in_sight(before) else step
		if not me._door.is_open:
			_move_door(true)
			_opened_doors.append(me._door)  # 이미 열려 있던 문은 그대로 둔다
		_door_ready = true
		door_left = 6.0
	if off * _door_side < -DOOR_STAND * 0.8 and _is_past(c, out) or off * _door_side < -DOOR_FAR:
		_used_doors.append(me._door)
		me._door = null
		_find_left = FIND_SEC
		_find_wait = FIND_SEC
		me.nav.reset()
		return Vector3.ZERO
	var ahead := c - out * _door_side * (DOOR_FAR + 0.3) - me.global_position
	if off * _door_side > 0.1:  # 문틀에 걸리지 않게 먼저 문간 한가운데로
		ahead = c - me.global_position
	ahead.y = 0.0
	return ahead


## 문을 다 지났는가: 가장 가까운 길찾기 바닥도 문 너머여야 한다. 문 밖이 바로 계단이면 문 안쪽 바닥이 더 가까워 길이 도로 안으로 잡힌다.
func _is_past(c: Vector3, out: Vector3) -> bool:
	var on := NavigationServer3D.map_get_closest_point(me.get_world_3d().navigation_map, me.global_position)
	return (on - c).dot(out) * _door_side < -0.2


## 연 문은 문간이 비면 닫는다.
func mind_doors(all := false) -> void:
	_mind_slipped()
	for p: StructurePiece in _opened_doors.duplicate():
		if not is_instance_valid(p) or not p.is_inside_tree() or not p.is_open:
			_opened_doors.erase(p)
		elif p != me._door and p != me._climb_piece or all:
			var c := door_center(p)
			var who_near: Array[Node3D] = []
			who_near.append_array(Players.all())
			who_near.append_array(SettlerBody.everyone)
			if all or not who_near.any(func(n: Node3D) -> bool: return n != null and n.global_position.distance_to(c) < DOOR_CLEAR):
				_opened_doors.erase(p)
				_move_door(false, p)


func _move_door(open: bool, p := me._door) -> void:
	p.set_open(open, me.global_position)
	EventBus.noise_emitted.emit(p.global_position, 3.0)
	Net.world.sound(p.door_sound(), p.global_position + Vector3.UP)


func move(delta: float) -> void:
	if _climb_on(delta):
		return
	var dir := Vector3.ZERO
	var speed := me._speed if me._oneshot in ["", "swing"] else 0.0
	if speed > 0.0:
		late += delta
		var left := INF if is_cut() else me.nav.remaining(me.global_position)
		if me.global_position.distance_to(goal) < _nearest - 0.5 or left < _least_left - 0.5:
			_nearest = minf(_nearest, me.global_position.distance_to(goal))
			_least_left = minf(_least_left, left)
			late = minf(late, -LATE_SEC)  # 가까워지고 있으면 기다린다
		if me._door != null:
			dir = _through_door(delta)
		if me._door == null:
			var climbing := _way_out != Vector3.INF and not me._climb.is_empty()  # 계단·사다리 앞까지는 길을 따라간다
			me.nav.set_target(_way_out if climbing else goal)
			dir = me.nav.next_position(me.global_position, delta) - me.global_position
			dir.y = 0.0
			_find_left -= delta
			if _find_left <= 0.0 and _way_out == Vector3.INF and is_cut():
				_find_left = _find_wait
				_find_wait = minf(_find_wait * 2.0, 8.0)
				_straight = _in_sight(goal)
				if not _straight:
					if _find_way_out():
						_find_wait = FIND_SEC
					elif not _find_climb():
						_find_door()
			elif _way_out == Vector3.INF and _find_left <= 0.0:
				_find_left = 0.25
				_find_climb(1.6)
			if _way_out != Vector3.INF:
				_way_left -= delta
				if not climbing or Vector2(_way_out.x - me.global_position.x, _way_out.z - me.global_position.z).length() < 0.6:
					dir = _way_out - me.global_position
					dir.y = 0.0
				var there := Vector2(_way_out.x - me.global_position.x, _way_out.z - me.global_position.z).length() < 0.25
				if there or _way_left <= 0.0:
					if not there:
						me._climb = []
						me._climb_piece = null
					_way_out = Vector3.INF
					_find_left = 0.0
					me.nav.reset()
			elif _straight:
				dir = goal - me.global_position
				dir.y = 0.0
			elif me.nav.finished and dir.length() < 0.35:
				dir = goal - me.global_position  # 길이 끝난 곳에서 조금 남은 거리는 곧장
				dir.y = 0.0
		dir = _around(dir.normalized(), delta) if dir.length() > 0.05 else Vector3.ZERO
		if late > 0.0:
			_skip_ahead()
			return
	me.velocity.x = dir.x * speed
	me.velocity.z = dir.z * speed
	var look := dir
	if me._face != Vector3.INF:
		look = me._face - me.global_position
	elif speed == 0.0 and not me.who.steps.is_empty():
		look = me.who.step().get("look", me.who.step()["at"]) - me.global_position
	look.y = 0.0
	if look.length() > 0.1:
		me.rotation.y = rotate_toward(me.rotation.y, atan2(-look.x, -look.z), TURN_SPEED * delta)
	var moving := speed if dir != Vector3.ZERO else 0.0
	me._animate(delta, moving)
	_step_dist += moving * delta
	if _step_dist > STRIDE:
		_step_dist = 0.0
		Sfx.play("step", me.global_position)
	if not me.is_on_floor():
		me.velocity.y -= me._gravity * delta
	elif moving == 0.0 and me.velocity.y <= 0.0:
		return
	me.step_and_slide(moving, delta)


## 상자 모서리 같은 데 걸려 나아가지 못하면 잠깐 옆으로 비켜 걷는다. 그래도 막히면 다음에는 반대쪽으로.
func _around(dir: Vector3, delta: float) -> Vector3:
	_check_left -= delta
	if _check_left <= 0.0:
		_check_left = STUCK_SEC
		if _sidle <= 0.0 and _checked.distance_to(me.global_position) < 0.15:
			_sidle = SIDLE_SEC
			_sidle_dir = -_sidle_dir
			_slip_past_leaf()
		_checked = me.global_position
	if _sidle <= 0.0:
		return dir
	_sidle -= delta
	return (dir * 0.25 + dir.cross(Vector3.UP) * _sidle_dir).normalized()


## 밖으로 열린 문짝과 계단 난간·벽 사이에 끼었으면 그 문짝은 닫힐 때까지 비켜 준 것으로 본다.
## 길찾기 바닥은 문짝 너머에 있어 길이 문짝을 뚫고 시작한다.
func _slip_past_leaf() -> void:
	for i in me.get_slide_collision_count():
		var p := me.get_slide_collision(i).get_collider() as StructurePiece
		if p != null and p.is_door() and p.is_open and not slipped.has(p):
			slipped.append(p)
			me.add_collision_exception_with(p)


func _mind_slipped() -> void:
	for p: Variant in slipped.duplicate():
		if not is_instance_valid(p):
			slipped.erase(p)
		elif not p.is_open:
			slipped.erase(p)
			me.remove_collision_exception_with(p)


## 너무 오래 못 갔다(길이 막힘): 플레이어가 보고 있지 않으면 바로 그 자리에 선다. 보고 있으면 조금 더 기다린다.
func _skip_ahead() -> void:
	if me.foe != null:  # 쫓아가던 것에 닿지 못했다: 한동안 상관하지 않는다
		me._given_up = me.foe
		me._given_up_left = GIVE_UP_SEC
		me.foe = null
		stop_walking()
		return
	if late < 20.0 and _is_watched():
		me.velocity = Vector3(0, me.velocity.y, 0)
		me._animate(me.get_physics_process_delta_time(), 0.0)
		return
	me.warps += 1
	me.last_warp = trace()
	me._door = null
	snap_to(goal)
	late = 0.0


## 어디서 어디로 가려다 막혔는지 한 줄(점검용).
func trace() -> String:
	var at := {"at": me.global_position.snappedf(0.01), "goal": goal.snappedf(0.01), "path": "%d/%d" % [me.nav.index, me.nav.path.size()], "find": snappedf(_find_left, 0.1)}
	if me.nav.has_path():
		at["path_end"] = me.nav.path[-1].snappedf(0.01)
	if is_cut():
		at["cut"] = true
	if is_instance_valid(me._door):
		at["door"] = door_center(me._door).snappedf(0.1)
	if _straight:
		at["straight"] = true
	if _way_out != Vector3.INF:
		at["way_out"] = _way_out
	return str(at)


func _is_watched() -> bool:
	var cam := me.get_viewport().get_camera_3d()
	if cam == null:
		return false
	return cam.global_position.distance_to(me.global_position) < 40.0 and (cam.is_position_in_frustum(me.global_position + Vector3.UP) or cam.is_position_in_frustum(goal + Vector3.UP))

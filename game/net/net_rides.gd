## 탈것: 누가 무엇을 타고 있는지와 달리는 모습.
## 차·배·말은 모는 사람의 컴퓨터가 달리게 하고 모습을 초당 20번 보낸다. 부딪힌 것, 연료, 물, 다친 것은 방장이 그 모습으로 정한다.
## 열차는 노선 위만 달리므로 방장이 달리게 하고, 손님은 손잡이만 보낸다. 부품·짐·멈춰 선 자리는 NetWorld(VEHICLES)로 간다.
class_name NetRides
extends NetPart

const POSE_EVERY := NetMotion.POSE_EVERY
const LOOK_SEC := 0.5
const TRAIN_SEC := 0.1  # 달리는 열차를 알리는 간격
const TRAIN_STILL_SEC := 5.0
const HORSE_SEC := 1.0
const MOST_CRASH := 45.0
const RUN_SPARE := 1.5  # 모는 사람이 보낸 자리는 최고 속도의 이만큼까지 받는다
const RUN_SAVED := 45.0
const STUCK_SEC := 0.6
const SIT_EYE := 1.12  # 앉은 모습에서 발부터 눈까지

var refused := 0  ## 받지 않은 모습 수(점검용)
var _frame := 0
var _riders: Dictionary = {}  # 자리 -> [무엇, 번호, 몇째 자리]. 방장 = 보낸 것, 손님 = 받은 것
var _done: Dictionary = {}  # 손님: 화면에 옮긴 것
var _signs: Dictionary = {}  # 차 번호 -> 알린 상태의 지문
var _was_at: Dictionary = {}  # 차 번호 -> 마지막으로 보낸 자리
var _moving: Dictionary = {}
var _trust: Dictionary = {}  # 손님의 자리 -> [더 갈 수 있는 거리, 마지막으로 받은 때, 받지 않은 시간]
var _look_left := 0.0
var _train_left := 0.0
var _train_said: Array = []
var _train_at := 0.0
var _horse_left := 0.0


func clear() -> void:
	for d: Dictionary in [_riders, _done, _signs, _was_at, _moving, _trust]:
		d.clear()
	_train_said = []


func look_now() -> void:
	_look_left = 0.0


## 번호로 찾기. 없으면 null.
func car(id: int) -> Vehicle:
	var sys := VehicleSystem.find(get_tree())
	return sys.by_id(id) if sys != null else null


## 이 사람이 앉은 자리(발의 자리와 탈것이 향한 쪽). 타고 있지 않으면 null.
func seat_of(p: NetPerson) -> Variant:
	var it: Variant = null
	var place := 0
	if net.role == NetSession.Role.HOST:
		if p.body == null or not p.body.seat.is_mounted():
			return null
		var s := p.body.seat
		it = s.driving if s.driving != null else (s.mount if s.mount != null else s.riding)
		place = s.place
	else:
		it = p.ride
		place = p.ride_place
	if not is_instance_valid(it):
		return null
	if it is Vehicle:
		var xf := (it as Vehicle).global_transform
		return Transform3D(Basis(Vector3.UP, (it as Vehicle).yaw()), (it as Vehicle).eye_point(place) - xf.basis.y * SIT_EYE)
	if it is Animal:
		return Transform3D(Basis(Vector3.UP, (it as Animal).rotation.y), (it as Animal).ride.seat() + Vector3.UP * (Player.EYE_STAND - SIT_EYE - 0.1))
	var m := it as MetroSystem
	return Transform3D(Basis(Vector3.UP, m.train.global_rotation.y + (0.0 if m.way > 0.0 else PI)), m.train.seat(m.way))


# ---------------------------------------------------------------- 매 프레임

func tick(delta: float) -> void:
	if net.role == NetSession.Role.GUEST:
		_settle_riders()
		return
	if net.role != NetSession.Role.HOST or net.guests().is_empty():
		return
	_tell_riders()
	_look_left -= delta
	if _look_left <= 0.0:
		_look_left = LOOK_SEC
		_look_at_cars()
	_tell_train(delta)
	_horse_left -= delta
	if _horse_left <= 0.0:
		_horse_left = HORSE_SEC
		for p in net.guests():
			var horse := p.body.seat.mount
			if horse != null:
				_to(p, _horse_is, [horse.ride.stamina, horse.ride.fed, horse.health])


func _physics_process(_delta: float) -> void:
	if not net.in_world or net.role == NetSession.Role.SOLO or get_tree().paused or Players.me() == null:
		return
	_frame += 1
	if _frame % POSE_EVERY != 0:
		return
	if net.role == NetSession.Role.GUEST:
		_send_mine()
	elif not net.guests().is_empty():
		_send_cars()


# ---------------------------------------------------------------- 달리는 모습

## 손님: 내가 모는 것의 모습을 방장에게.
func _send_mine() -> void:
	var player := _mirror()
	if player == null:
		return
	var s := player.seat
	if s.riding != null:
		_pull.rpc_id(1, clampf(s.riding.throttle, -1.0, 1.0))
		return
	var pose: RidePose = null
	var turn := 0
	if s.mount != null:
		pose = s.mount.ride.pose_now()
	elif s.driving != null and s.place == 0:
		pose = s.driving.pose_now()
		turn = s.driving.turn
	if pose == null:
		return
	var b := PackedByteArray()
	b.resize(5 + RidePose.BYTES)
	b.encode_u32(0, Time.get_ticks_msec())
	b.encode_u8(4, turn)
	pose.write(b, 5)
	_my_ride.rpc_id(1, b)


@rpc("any_peer", "call_remote", "unreliable_ordered", 1)
func _my_ride(b: PackedByteArray) -> void:
	var p := _sender()
	if p == null or not p.here or b.size() != 5 + RidePose.BYTES:
		return
	var pose := RidePose.read(b, 5)
	if pose == null:
		return
	var s := p.body.seat
	var sent := b.decode_u32(0) / 1000.0
	if s.mount != null and s.mount.net_id == pose.id:
		if _may_go(p, s.mount.ride.track, s.mount.global_position, pose, float(s.mount.ride.cfg["gallop"])):
			s.mount.ride.track.add(sent, pose, _now())
	elif s.driving != null and s.place == 0 and s.driving.net_id == pose.id and s.driving.turn == b.decode_u8(4):
		if _may_go(p, s.driving.track, s.driving.global_position, pose, float(s.driving.def["speed"])):
			s.driving.track.add(sent, pose, _now())
		elif float(_trust[p.seat][2]) > STUCK_SEC:
			var at := s.driving
			_trust.erase(p.seat)
			at.place_at(at.global_position + Vector3.UP * 0.2, at.yaw())


## 그 탈것이 갈 수 있는 거리 안인가. 소식이 끊겼다 한꺼번에 와도 되게 조금 모아 둔다.
func _may_go(p: NetPerson, track: RideTrack, from: Vector3, pose: RidePose, top: float) -> bool:
	var t: Array = _trust.get_or_add(p.seat, [RUN_SAVED, _now(), 0.0])
	var gap := _now() - float(t[1])
	t[0] = minf(RUN_SAVED, float(t[0]) + gap * top * RUN_SPARE)
	t[1] = _now()
	var last := track.latest()
	var step := pose.at.distance_to(last.at if last != null else from)
	if step > float(t[0]):
		refused += 1
		t[2] = float(t[2]) + gap
		return false
	t[0] = float(t[0]) - step
	t[2] = 0.0
	return true


## 방장: 움직인 차와 배를 모두에게. 모는 손님은 제 것을 듣지 않는다.
func _send_cars() -> void:
	var sys := VehicleSystem.find(get_tree())
	if sys == null:
		return
	var list: Array[Vehicle] = []
	for v in sys.all():
		var last: Variant = _was_at.get(v.net_id)
		if last != null and v.global_position.distance_squared_to((last as Transform3D).origin) < 0.0001 and v.global_basis.is_equal_approx((last as Transform3D).basis):
			if _moving.erase(v.net_id):  # 막 멈췄다: 선 자리는 빠지지 않는 길로 알린다
				net.world.note(NetWorld.VEHICLES, v.net_id)
			continue
		_was_at[v.net_id] = v.global_transform
		if last != null:
			_moving[v.net_id] = true
			list.append(v)
	if list.is_empty():
		return
	var b := PackedByteArray()
	b.resize(4 + list.size() * RidePose.BYTES)
	b.encode_u32(0, Time.get_ticks_msec())
	for i in list.size():
		list[i].pose_now().write(b, 4 + i * RidePose.BYTES)
	_to_all(_cars, [b])


@rpc("authority", "call_remote", "unreliable_ordered", 1)
func _cars(b: PackedByteArray) -> void:
	if _mirror() == null or b.size() < 4 or (b.size() - 4) % RidePose.BYTES != 0:
		return
	var sent := b.decode_u32(0) / 1000.0
	for i in (b.size() - 4) / RidePose.BYTES:
		var pose := RidePose.read(b, 4 + i * RidePose.BYTES)
		var v := car(pose.id) if pose != null else null
		if v != null and v.driver == null:
			v.track.add(sent, pose, _now())
			if v.still_at != null and v.still_ms / 1000.0 < sent:
				v.still_at = null


## 규칙이 손님이 모는 차를 옮겼다(끌어내기, 되돌리기).
func put(v: Vehicle) -> void:
	v.turn = (v.turn + 1) & 0xff
	v.track.clear()
	var p := _person(v.driver)
	if p != null:
		_trust.erase(p.seat)
		_to(p, _put, [v.net_id, v.turn, v.global_position, v.yaw()])


@rpc("authority", "call_remote", "reliable", 2)
func _put(id: int, turn: int, at: Vector3, yaw: float) -> void:
	var v := car(id) if _mirror() != null else null
	if v != null and at.is_finite() and is_finite(yaw):
		v.turn = turn & 0xff
		v.place_at(at, yaw)


## 손님이 모는 것이 무엇을 쳐서 느려졌다.
func slow(who: Player, lose: float) -> void:
	var p := _person(who)
	if p != null:
		_to(p, _slow, [lose])


@rpc("authority", "call_remote", "reliable", 2)
func _slow(lose: float) -> void:
	var player := _mirror()
	if player == null or not is_finite(lose):
		return
	lose = clampf(lose, 0.0, 1.0)
	if player.seat.mount != null:
		player.seat.mount.ride.slow_by(lose)
	elif player.seat.driving != null and player.seat.place == 0:
		player.seat.driving.slow_by(lose)


## 손님: 내가 모는 차가 부딪혔다.
func crashed(hit: float) -> void:
	_crashed.rpc_id(1, hit)


@rpc("any_peer", "call_remote", "reliable", 2)
func _crashed(hit: float) -> void:
	var p := _sender()
	if p == null or not p.here or not is_finite(hit) or p.body.seat.driving == null or p.body.seat.place != 0 or not p.crashes.spend(_now()):
		return
	var v := p.body.seat.driving
	p.body.in_words(v.take_crash.bind(clampf(hit, 0.0, MOST_CRASH), v.pace().normalized()))


func _person(who: Player) -> NetPerson:
	for p in net.guests():
		if p.body == who:
			return p
	return null


# ---------------------------------------------------------------- 차의 상태

## 부품·연료·차체·짐이 바뀐 차와 없어진 차를 적는다.
func _look_at_cars() -> void:
	var sys := VehicleSystem.find(get_tree())
	if sys == null:
		return
	var here := {}
	for v in sys.all():
		here[v.net_id] = true
		var s := hash([v.kind, v.parts, ceili(v.fuel), v.hp_percent(), v.hold.inputs, v.lights_on, v.stalled, v.is_driven()])
		if _signs.get(v.net_id) != s:
			_signs[v.net_id] = s
			net.world.note(NetWorld.VEHICLES, v.net_id)
	for id: int in _signs.keys():
		if not here.has(id):
			_signs.erase(id)
			_was_at.erase(id)
			_moving.erase(id)
			net.world.note(NetWorld.VEHICLES, id)


## 막 들어온 손님에게: 차는 저장 묶음에 없으므로 모두 새로 알린다.
func welcome(p: NetPerson) -> void:
	var sys := VehicleSystem.find(get_tree())
	for v in sys.all() if sys != null else [] as Array[Vehicle]:
		(p.owed.get_or_add(NetWorld.VEHICLES, {}) as Dictionary)[v.net_id] = NetWorld.GONE
	_to(p, _riders_are, [_riders])
	_train_said = []


# ---------------------------------------------------------------- 누가 무엇을 타고 있나

func _tell_riders() -> void:
	var now := {}
	for p: NetPerson in net.people.values():
		var who := Players.me() if p.seat == 0 else p.body
		if who == null or not who.seat.is_mounted() or p.seat != 0 and not p.here:
			continue
		var s := who.seat
		if s.driving != null:
			now[p.seat] = ["car", s.driving.net_id, s.place]
		elif s.mount != null:
			now[p.seat] = ["horse", s.mount.net_id, 0]
		else:
			now[p.seat] = ["train", int(s.riding.way), 0]
	if now != _riders:
		_riders = now
		_to_all(_riders_are, [now])


@rpc("authority", "call_remote", "reliable", 2)
func _riders_are(d: Dictionary) -> void:
	if _mirror() == null:
		return
	_riders = {}
	for seat: Variant in d:
		var r: Variant = d[seat]
		if seat is int and net.people.has(seat) and r is Array and (r as Array).size() == 3 and r[1] is int and r[2] is int and r[2] >= 0:
			_riders[seat] = r
	for seat: int in _done.keys():
		if _riders.get(seat) != _done[seat]:
			_done.erase(seat)
			_off(seat)
	_settle_riders()


## 받은 대로 앉힌다. 그 차나 말이 아직 이 월드에 없으면(막 만들어졌거나 멀리 있음) 나타날 때까지 기다린다.
func _settle_riders() -> void:
	if _mirror() == null:
		return
	for seat: int in _riders:
		if _done.has(seat) and (seat == net.my_seat or is_instance_valid((net.people[seat] as NetPerson).ride)) or not net.people.has(seat):
			continue
		var r: Array = _riders[seat]
		var it := _ride(r)
		if it != null:
			_done[seat] = r
			_on(seat, it, r)


func _ride(r: Array) -> Node:
	match r[0]:
		"car":
			var v := car(r[1])
			return v if v != null and int(r[2]) < v.crew.size() else null
		"horse":
			var a := net.foes.body_of(r[1]) as Animal
			return a if a != null and a.ride != null and not a.is_dead() else null
		"train":
			var m := MetroSystem.find(get_tree())
			return m if m != null and m.map != null else null
	return null


func _on(seat: int, it: Node, r: Array) -> void:
	if seat == net.my_seat:
		var me := _mirror()
		if me.seat.is_mounted():
			me.seat.off_as_told()
		if it is Vehicle:
			(it as Vehicle).sit(me, r[2])
		elif it is Animal:
			(it as Animal).ride.sit(me)
		else:
			(it as MetroSystem).sit(me, signf(r[1]))
		return
	var p: NetPerson = net.people[seat]
	p.ride = it
	p.ride_place = r[2]
	if it is Animal:
		(it as Animal).ride.other = p
	elif it is MetroSystem:
		(it as MetroSystem).other = p
		(it as MetroSystem).way = signf(r[1])
	_fill_crews()


func _off(seat: int) -> void:
	if seat == net.my_seat:
		_mirror().seat.off_as_told()
		return
	var p: NetPerson = net.people.get(seat)
	if p == null:
		return
	if is_instance_valid(p.ride):
		if p.ride is Animal and (p.ride as Animal).ride != null:
			(p.ride as Animal).ride.other = null
		elif p.ride is MetroSystem:
			(p.ride as MetroSystem).other = null
	p.ride = null
	_fill_crews()


func _fill_crews() -> void:
	var sys := VehicleSystem.find(get_tree())
	for v in sys.all() if sys != null else [] as Array[Vehicle]:
		var who: Array = []
		who.resize(v.crew.size())
		for p in net.others():
			if is_instance_valid(p.ride) and p.ride == v:
				who[p.ride_place] = p
		v.seat_others(who)


# ---------------------------------------------------------------- 말과 열차

## 지구력과 배부름은 손님 화면도 스스로 세지만 방장의 것이 맞다.
@rpc("authority", "call_remote", "reliable", 2)
func _horse_is(stamina: float, fed: float, health: float) -> void:
	var player := _mirror()
	if player != null and player.seat.mount != null:
		var horse := player.seat.mount
		horse.ride.stamina = stamina
		horse.ride.fed = fed
		horse.health = health


func _tell_train(delta: float) -> void:
	var m := MetroSystem.find(get_tree())
	_train_left -= delta
	if m == null or m.map == null or _train_left > 0.0:
		return
	_train_left = TRAIN_SEC
	var now := m.told_state()
	var short := [now[1] == 0.0, ceili(now[2]), now[3], now[4]]
	if m.v != 0.0 or short != _train_said or _now() - _train_at > TRAIN_STILL_SEC:
		_train_at = _now()
		if short != _train_said:
			_train_said = short
			_to_all(_train_is, [now])
		else:
			_to_all(_train_runs, [now])


@rpc("authority", "call_remote", "reliable", 2)
func _train_is(d: Array) -> void:
	_train_runs(d)


@rpc("authority", "call_remote", "unreliable_ordered", 1)
func _train_runs(d: Array) -> void:
	var m := MetroSystem.find(get_tree()) if _mirror() != null else null
	if m == null or d.size() != 6 or not d[3] is String:
		return
	for i: int in [0, 1, 2, 4, 5]:
		if not d[i] is float or not is_finite(d[i]):
			return
	m.follow(d)


@rpc("any_peer", "call_remote", "unreliable_ordered", 1)
func _pull(throttle: float) -> void:
	var p := _sender()
	if p != null and p.here and p.body.seat.riding != null and is_finite(throttle):
		p.body.seat.riding.throttle = clampf(throttle, -1.0, 1.0)

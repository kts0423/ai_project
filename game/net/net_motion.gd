## 사람들의 움직임: 내 모습을 보내고, 받은 모습으로 남을 세워 움직인다. 방장은 모두의 것을 한 묶음으로 나눠 준다.
class_name NetMotion
extends NetPart

const POSE_EVERY := 3  # 물리 프레임 3번마다 = 초당 20번

var turn := 0  ## 방장이 내 자리를 정해 준 횟수(GuestBody.turn)
var _frame := 0


func tick(delta: float) -> void:
	_show_people(delta)


func _physics_process(_delta: float) -> void:
	if not net.in_world or net.role == NetSession.Role.SOLO or get_tree().paused:
		return
	_frame += 1
	if _frame % POSE_EVERY != 0:
		return
	var player := Players.me()
	if player == null:
		return
	var stamp := Time.get_ticks_msec()
	if net.role == NetSession.Role.GUEST:
		var b := PackedByteArray()
		b.resize(5 + PersonPose.BYTES)
		b.encode_u32(0, stamp)
		b.encode_u8(4, turn)
		PersonPose.of(player).write(b, 5)
		_my_pose.rpc_id(1, b)
		return
	var list: Array = [[0, 0, PersonPose.of(player)]]
	for p: NetPerson in net.people.values():
		if p.seat != 0 and p.here:
			list.append([p.seat, clampi(roundi(p.track.age(_now()) * 1000.0), 0, 255) if not p.track.is_empty() else 0, p.body.post.shown()])
	if list.size() < 2:
		return
	var all := PackedByteArray()
	all.resize(4 + list.size() * (2 + PersonPose.BYTES))
	all.encode_u32(0, stamp)
	for i in list.size():
		var o := 4 + i * (2 + PersonPose.BYTES)
		all.encode_u8(o, list[i][0])
		all.encode_u8(o + 1, list[i][1])
		(list[i][2] as PersonPose).write(all, o + 2)
	_to_all(_poses, [all])


@rpc("any_peer", "call_remote", "unreliable_ordered", 1)
func _my_pose(b: PackedByteArray) -> void:
	var p := _sender()
	if p == null or not p.here or b.size() != 5 + PersonPose.BYTES:
		return
	var pose := PersonPose.read(b, 5)
	if pose == null or b.decode_u8(4) != p.body.post.turn:
		return
	p.body.post.take(pose, b.decode_u8(4))
	p.track.add(b.decode_u32(0) / 1000.0, pose, _now())


@rpc("authority", "call_remote", "unreliable_ordered", 1)
func _poses(b: PackedByteArray) -> void:
	var size := 2 + PersonPose.BYTES
	if b.size() < 4 or (b.size() - 4) % size != 0:
		return
	var sent := b.decode_u32(0) / 1000.0
	for i in (b.size() - 4) / size:
		var o := 4 + i * size
		var p: NetPerson = net.people.get(b.decode_u8(o))
		var pose := PersonPose.read(b, o + 2)
		if p != null and pose != null and p.seat != net.my_seat:
			p.track.add(sent - b.decode_u8(o + 1) / 1000.0, pose, _now())


## 방장이 자리를 정해 줌(들어올 때, 부활, 벽을 지났을 때). turn 앞에 보낸 움직임은 방장이 버린다.
@rpc("authority", "call_remote", "reliable", 0)
func place(to_turn: int, at: Vector3, yaw: float) -> void:
	turn = to_turn & 0xff
	var player := _mirror()
	if player != null and at.is_finite():
		if player.global_position.distance_to(at) > 40.0:
			net.chunks().load_around_now(at, 1)
		player.global_position = at
		player.rotation.y = yaw
		player.velocity = Vector3.ZERO


## 세게 맞아 밀려남.
@rpc("authority", "call_remote", "reliable", 0)
func shove(by: Vector3) -> void:
	var player := _mirror()
	if player != null and by.is_finite():
		player.velocity += by.limit_length(30.0)


func landed(speed: float) -> void:
	if net.role == NetSession.Role.GUEST and net.in_world:
		_landed.rpc_id(1, speed)


@rpc("any_peer", "call_remote", "reliable", 0)
func _landed(speed: float) -> void:
	var p := _sender()
	if p != null and p.here and is_finite(speed) and speed > 0.0:
		p.body.in_words(p.body._land.bind(minf(speed, 60.0)))


## 남의 모습을 세우고 움직인다.
func _show_people(delta: float) -> void:
	var player := Players.me()
	if player == null or not net.in_world:
		return
	for p in net.others():
		if not p.here or p.track.is_empty():
			continue
		p.shown = p.track.at(_now())
		if net.role == NetSession.Role.HOST:
			p.shown.held = p.body.equipped_id
			p.shown.flags = p.body.post.shown().flags
		if not is_instance_valid(p.view):
			p.view = PersonView.new(p.name, p.look, p.color())
			player.get_parent().add_child(p.view)
		p.view.show_pose(p.shown, delta)


## 나침반에 보일 동료 [{deg, color, glyph}].
func compass_marks(at: Vector2) -> Array:
	var out: Array = []
	for p in net.others():
		if p.here and p.shown != null:
			out.append(PlaceSystem._mark(at, Vector2(p.shown.at.x, p.shown.at.z), "●", p.color()))
	return out


## 지도에 보일 동료.
func map_markers() -> Array:
	var out: Array = []
	for p in net.others():
		if p.here and p.shown != null:
			out.append({"pos": Vector2(p.shown.at.x, p.shown.at.z), "color": p.color(), "size": 6.0, "yaw": p.shown.yaw, "label": p.name})
	return out

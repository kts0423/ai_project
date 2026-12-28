## 적과 짐승, 기지에 사는 사람: 방장이 손님마다 둘레의 것을 초당 15번 한 묶음으로 알리고, 손님은 같은 몸을 세워 그대로 움직인다.
## 생각과 싸움은 방장의 월드에서만 한다. 손님의 화면은 조금 지난 때를 보이므로, 방장은 1초 동안의 자리를 적어 두었다가
## 손님이 맞혔다는 것을 그때의 자리로 확인한다(NetClaim).
class_name NetFoes
extends NetPart

const EVERY := 1.0 / 15.0
const SEE := 120.0  # 이 안에 들어오면 손님의 화면에 서고
const LOSE := 135.0  # 이만큼 멀어지면 사라진다
const MOST := 96  # 한 묶음에 담는 수(인터넷에서 쪼개지지 않는 크기)
const HEAD := 16
const GRID := 256.0  # 묶음의 가운데는 이 눈금에 맞춘다: 가까운 손님들이 같은 것을 받게
const STILL := 3  # 이만큼 이어서 그대로면
const STILL_EVERY := 8  # 이 번에 한 번만 보낸다
const PAST := 17  # 적어 두는 자리의 수(1초 남짓)
const ONESHOTS := {"attack": FoePose.ATTACK, "hit": FoePose.HIT, "call": FoePose.CALL}
const FORGET := 0.02  # 시계 차이의 기준을 1초에 이만큼(초) 늦춘다(PoseTrack과 같다)
enum Kind {ZOMBIE, ANIMAL, SCIENTIST, SETTLER}

## 방장: 번호 -> Note. 손님: 번호 -> 선 몸
var notes: Dictionary = {}
var shown: Dictionary = {}
var sent_bytes := 0  ## 보낸 묶음의 크기 합(점검용)
var _next := 0
var _left := 0.0
var _tick := 0
var _stamp := 0
var _lost: PackedInt32Array = []  # 이번에 사라진 번호
var _queue: Array[NetPerson] = []  # 이번 모습을 아직 보내지 않은 손님
var _offset := INF  # 받은 시각 - 방장의 시각의 가장 작은 값
var _offset_at := 0.0
var _quiet: ScientistSquad = null


## 방장이 적어 두는 하나. 초당 15번씩 많으면 백여 마리를 적으므로, 새 물건을 만들지 않고 두 모습을 번갈아 쓴다.
class Note:
	var body: Creature
	var kind := 0
	var pose := FoePose.new()
	var still := 0
	var bytes := PackedByteArray()  # 보낼 모습. 가까운 손님들은 같은 것을 받는다
	var bytes_from := Vector3.INF
	var past_ms: PackedInt64Array = []
	var past_at: PackedVector3Array = []
	var _spare := FoePose.new()
	var _count := 0
	var _act := 0
	var _hit := 0.0
	var _attack := 0.0
	var _scream := 0.0
	var _oneshot := ""

	func _init(c: Creature) -> void:
		body = c
		kind = NetFoes.kind_of(c)

	## 지금 모습을 적는다.
	func take(stamp: int) -> void:
		var p := _spare
		p.id = body.net_id
		p.at = body.global_position
		p.yaw = body.rotation.y
		match kind:
			Kind.ZOMBIE:
				var z := body as Zombie
				var f := z.figure
				if f.attack_anim > _attack + 0.01:
					_did(FoePose.ATTACK)
				elif f.hit_anim > _hit + 0.01:
					_did(FoePose.HIT)
				elif f.scream_anim > _scream + 0.01:
					_did(FoePose.CALL)
				_attack = f.attack_anim
				_hit = f.hit_anim
				_scream = f.scream_anim
				p.look = z.look_bits()
				p.lean = ceili(clampf(z.health / z.max_health, 0.0, 1.0) * 255.0)
			Kind.ANIMAL:
				var a := body as Animal
				_watch_oneshot(a._oneshot)
				p.look = a.look_bits()
				p.lean = 128 + roundi(clampf(a._pitch / AnimalFigure.STEEP, -1.0, 1.0) * 127.0)
			Kind.SCIENTIST:
				_watch_oneshot((body as Scientist)._oneshot)
				p.look = (body as Scientist).look_bits()
			Kind.SETTLER:
				var s := body as SettlerBody
				p.look = s.look_bits()
				p.lean = maxi(0, SettlerView.TOOLS.find(s.in_hand_now()))
				if s.is_lying():
					p.at = s.visual.global_position
					p.yaw = s.lying_yaw()
		p.act = _count << 3 | _act
		still = still + 1 if pose.same(p) else 0
		_spare = pose
		pose = p
		bytes_from = Vector3.INF
		past_ms.append(stamp)
		past_at.append(p.at)
		if past_ms.size() > PAST:
			past_ms.remove_at(0)
			past_at.remove_at(0)

	## from을 가운데로 적은 모습(FoePose.BYTES).
	func words(from: Vector3) -> PackedByteArray:
		if bytes_from != from:
			bytes.resize(FoePose.BYTES)
			pose.write(bytes, 0, from)
			bytes_from = from
		return bytes

	func _did(what: int) -> void:
		_count = (_count + 1) & 31
		_act = what

	func _watch_oneshot(now: String) -> void:
		if now != _oneshot:
			_oneshot = now
			if ONESHOTS.has(now):
				_did(ONESHOTS[now])

	## 처음 보는 손님에게 알려 줄 것.
	func card() -> Dictionary:
		var d := {"id": body.net_id, "kind": kind, "type": body.type_id, "model": "", "at": pose.at, "yaw": pose.yaw, "look": pose.look, "lean": pose.lean, "dead": body.is_dead() and not body is SettlerBody}
		if body is Zombie:
			d["model"] = str((body as Zombie).figure.model_index())
		elif body is Animal:
			d["model"] = (body as Animal).model_id
		elif body is SettlerBody:
			d["model"] = (body as SettlerBody).who.character
			d["type"] = (body as SettlerBody).who.key
		return d

	## stamp(ms) 때의 자리.
	func place_at(stamp: int) -> Vector3:
		if past_ms[-1] <= stamp:
			return past_at[-1]
		for i in range(past_ms.size() - 1, 0, -1):
			if past_ms[i - 1] <= stamp:  # 여기서 past_ms[i]는 늘 stamp보다 뒤라 0으로 나누지 않는다
				return past_at[i - 1].lerp(past_at[i], inverse_lerp(float(past_ms[i - 1]), float(past_ms[i]), float(stamp)))
		return past_at[0]


static func kind_of(c: Node) -> int:
	if c is Zombie:
		return Kind.ZOMBIE
	if c is Animal:
		return Kind.ANIMAL
	if c is Scientist:
		return Kind.SCIENTIST
	return Kind.SETTLER if c is SettlerBody else -1


# ---------------------------------------------------------------- 방장

## 모습은 모두 한때에 적고, 보내는 것은 프레임마다 한 손님씩 나눠 한다.
func tick(delta: float) -> void:
	if net.role != NetSession.Role.HOST or net.guests().is_empty():
		return
	_left -= delta
	while not _queue.is_empty():
		var p: NetPerson = _queue.pop_back()
		if p.here and is_instance_valid(p.body):
			_tell(p, _stamp)
			if _left > 0.0:
				break
	if _left > 0.0:
		return
	_left = maxf(_left + EVERY, 0.0)
	_tick += 1
	_stamp = Time.get_ticks_msec()
	_look_around(_stamp)
	_queue.assign(net.guests())


func _look_around(stamp: int) -> void:
	var here := {}
	var spots := net.guests().map(func(p: NetPerson) -> Vector3: return p.body.global_position)
	for n in get_tree().get_nodes_in_group(Creature.GROUP):
		var c := n as Creature
		if c == null or not c.is_active() or not _is_near(c.global_position, spots):
			continue
		var note: Note = notes.get(c.net_id)
		if note == null or note.body != c:
			if kind_of(c) < 0:
				continue
			_next = _next % 0xffff + 1
			while notes.has(_next):
				_next = _next % 0xffff + 1
			c.net_id = _next
			note = Note.new(c)
			notes[_next] = note
		note.take(stamp)
		here[c.net_id] = true
	_lost.clear()
	if here.size() < notes.size():
		for id: int in notes.keys():
			if not here.has(id):
				notes.erase(id)
				_lost.append(id)


static func _is_near(at: Vector3, spots: Array) -> bool:
	for s: Vector3 in spots:
		if at.distance_squared_to(s) < 22500.0:  # LOSE보다 조금 넓게(150m)
			return true
	return false


func _tell(p: NetPerson, stamp: int) -> void:
	var center := p.body.global_position
	var from := center.snapped(Vector3.ONE * GRID)
	var known := p.foes
	var born: Array = []
	var gone := PackedInt32Array()
	var list := PackedByteArray()
	for id in _lost:
		if known.erase(id):
			gone.append(id)
	for id: int in notes:
		var n: Note = notes[id]
		var far := n.pose.at.distance_squared_to(center)
		if known.has(id):
			if far > LOSE * LOSE:
				known.erase(id)
				gone.append(id)
			elif (n.still < STILL or (_tick + id) % STILL_EVERY == 0) and not n.body.is_dead():
				list.append_array(n.words(from))
		elif far <= SEE * SEE:
			known[id] = true
			born.append(n.card())
	if not gone.is_empty():
		_to(p, _gone, [gone])
	if not born.is_empty():
		_to(p, _born, [stamp, born])
	for i in range(0, list.size(), MOST * FoePose.BYTES):
		var b := PackedByteArray()
		b.resize(HEAD)
		b.encode_u32(0, stamp)
		b.encode_float(4, from.x)
		b.encode_float(8, from.y)
		b.encode_float(12, from.z)
		b.append_array(list.slice(i, i + MOST * FoePose.BYTES))
		sent_bytes += b.size()
		_to(p, _frame, [b])


## 쓰러졌다(Creature._die).
func fell(c: Creature) -> void:
	_about(c, _fell, [c.net_id, c._hit_pos, c._hit_impulse])


## 총을 쐈다(ScientistRifle, SettlerArms). dir = 총알이 나간 쪽.
func shot(c: Creature, dir: Vector3) -> void:
	_about(c, _shot, [c.net_id, dir])


## 화살이 박혔다. tip = 촉 끝의 자리와 방향(월드).
func lodged(c: Creature, item: String, tip: Transform3D) -> void:
	var on := c.global_transform.affine_inverse() * tip
	_about(c, _lodged, [c.net_id, item, on.origin, on.basis.orthonormalized().get_rotation_quaternion()])


## 이것을 보고 있는 손님들에게.
func _about(c: Creature, what: Callable, args: Array) -> void:
	if net.role != NetSession.Role.HOST or c.net_id == 0:
		return
	for p in net.guests():
		if p.foes.has(c.net_id):
			_to(p, what, args)


## 번호로 찾기. 없거나 이미 사라졌으면 null. 방장과 손님 모두.
func body_of(id: int) -> Creature:
	if net.role == NetSession.Role.HOST:
		var n: Note = notes.get(id)
		return n.body if n != null and is_instance_valid(n.body) and n.body.net_id == id else null
	return shown.get(id) as Creature if is_instance_valid(shown.get(id)) else null


# ---------------------------------------------------------------- 손님

func clear() -> void:
	notes.clear()
	shown.clear()
	_queue.clear()
	_lost.clear()
	_offset = INF
	_quiet = null


## 지금 화면에 보이는 때(방장의 시각, 초).
func shown_time() -> float:
	return _now() - (_offset if _offset != INF else 0.0) - FoePuppet.DELAY


func heard_at(stamp: int) -> void:
	var gap := _now() - stamp / 1000.0
	if _offset != INF:
		_offset += (_now() - _offset_at) * FORGET
	_offset = minf(_offset, gap)
	_offset_at = _now()


@rpc("authority", "call_remote", "unreliable_ordered", 3)
func _frame(b: PackedByteArray) -> void:
	if _mirror() == null or b.size() < HEAD or (b.size() - HEAD) % FoePose.BYTES != 0:
		return
	var stamp := b.decode_u32(0)
	var from := Vector3(b.decode_float(4), b.decode_float(8), b.decode_float(12))
	if not from.is_finite():
		return
	heard_at(stamp)
	for i in (b.size() - HEAD) / FoePose.BYTES:
		var pose := FoePose.read(b, HEAD + i * FoePose.BYTES, from)
		var it: Variant = shown.get(pose.id)
		if is_instance_valid(it) and it.puppet != null:
			(it.puppet as FoePuppet).add(stamp / 1000.0, pose)


@rpc("authority", "call_remote", "reliable", 4)
func _born(stamp: int, list: Array) -> void:
	if _mirror() == null:
		return
	if _offset == INF:
		heard_at(stamp)
	for d: Variant in list:
		if not NetWords.fits(d, {"id": TYPE_INT, "kind": TYPE_INT, "type": TYPE_STRING, "model": TYPE_STRING, "at": TYPE_VECTOR3, "yaw": TYPE_FLOAT, "look": TYPE_INT, "lean": TYPE_INT, "dead": TYPE_BOOL}) or not (d["at"] as Vector3).is_finite():
			continue
		_let_go(d["id"])
		var it := _stand(d)
		if it == null:
			continue
		shown[d["id"]] = it
		var pose := FoePose.new()
		pose.id = d["id"]
		pose.at = d["at"]
		pose.yaw = d["yaw"]
		pose.look = d["look"]
		pose.lean = d["lean"]
		it.global_position = pose.at
		it.rotation = Vector3(0.0, pose.yaw, 0.0)
		var puppet := FoePuppet.new(it)
		puppet.add(stamp / 1000.0, pose)
		it.set("puppet", puppet)
		if it is Creature:
			(it as Creature).net_id = d["id"]
			if d["dead"]:
				(it as Creature).fall_as_told(true)


## 방장의 월드에 있는 것과 같은 몸을 세운다. 모르는 종류면 null.
func _stand(d: Dictionary) -> Node3D:
	var type: String = d["type"]
	var at: Vector3 = d["at"]
	match int(d["kind"]):
		Kind.ZOMBIE:
			var sp := get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
			if sp != null and not ZombieDB.get_type(type).is_empty():
				return sp.spawn(type, at, int(d["id"]), clampi(int(d["model"]), -1, ModelLibrary.zombie_models(type).size() - 1))
		Kind.ANIMAL:
			var sys := AnimalSystem.find(get_tree())
			if sys != null and not AnimalDB.get_type(type).is_empty():
				return sys.spawn(type, at, 1, int(d["id"]), d["model"])
		Kind.SCIENTIST:
			var sc := ScientistSystem.find(get_tree())
			if sc != null and not ScientistDB.get_type(type).is_empty():
				if _quiet == null:
					_quiet = ScientistSquad.new("", sc.cover)
				return sc.spawn(type, {"key": "", "pos": at, "yaw": d["yaw"]}, _quiet, int(d["id"]))
		Kind.SETTLER:
			if not SurvivorDB.character(d["model"]).is_empty():
				var v := SettlerView.new("", d["model"], Color.WHITE)
				v.key = type
				_mirror().get_parent().add_child(v)
				return v
	return null


@rpc("authority", "call_remote", "reliable", 4)
func _gone(ids: PackedInt32Array) -> void:
	if _mirror() != null:
		for id in ids:
			_let_go(id)


func _let_go(id: int) -> void:
	var it: Variant = shown.get(id)
	shown.erase(id)
	if not is_instance_valid(it):
		return
	if it is Creature:
		it.call("deactivate")
	else:
		(it as Node).queue_free()


@rpc("authority", "call_remote", "reliable", 4)
func _fell(id: int, at: Vector3, impulse: Vector3) -> void:
	var c := body_of(id) if _mirror() != null else null
	if c != null and not c.is_dead() and at.is_finite() and impulse.is_finite():
		c.note_hit(at, impulse.limit_length(3000.0))
		c.fall_as_told(false)


@rpc("authority", "call_remote", "reliable", 4)
func _shot(id: int, dir: Vector3) -> void:
	if _mirror() == null or not dir.is_normalized():
		return
	var by: Variant = shown.get(id)
	if is_instance_valid(by) and by is SettlerView:
		(by as SettlerView).show_shot(dir)
		return
	var s := body_of(id) as Scientist
	if s != null and not s.is_dead():
		s.rifle.show_told(dir)


@rpc("authority", "call_remote", "reliable", 4)
func _lodged(id: int, item: String, at: Vector3, turn: Quaternion) -> void:
	var c := body_of(id) if _mirror() != null else null
	if c != null and not Arrow.spec_of(item).is_empty() and at.is_finite() and turn.is_normalized():
		c.show_lodged(item, c.global_transform * Transform3D(Basis(turn), at))

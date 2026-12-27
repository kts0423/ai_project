## 함께 하는 섬의 바뀐 것: 방장이 건축물·기계·자원·상자·바닥 물건의 지금 상태를 보내고, 손님은 그대로 따른다.
## 무슨 일이 있었는지가 아니라 바뀐 것의 이름을 사람마다 적어 두었다가(NetPerson.owed) 보낼 때의 상태를 보낸다.
## 그래서 여러 번 바뀌어도 한 번이면 되고, 섬을 만드는 중이던 사람은 들어온 뒤에 밀린 것을 한꺼번에 받는다.
class_name NetWorld
extends NetPart

const EVERY := 0.05
const MOST := 250  # 한 번에 보내는 것의 수
const PIECES := "pieces"  # 건축물 번호 -> 저장 상태. 없어졌으면 어떻게 없어졌는지(GONE, BROKEN, FELL)
const LINKS := "links"  # 컨베이어 번호 -> 저장 상태(없으면 null)
const MACHINES := "machines"  # 기계 번호 -> 저장 상태
const THINGS := "things"  # "청크/번호" -> 자원·상자의 상태(처음 그대로면 null)
const PICKUPS := "pickups"  # 바닥 물건 번호 -> 저장 상태(없으면 null)
const BAGS := "bags"  # 쓰러진 자리의 가방 모두
const VEHICLES := "vehicles"  # 차·배 번호 -> 상태(없으면 null). 달리는 동안의 자리는 NetRides가 따로 보낸다
const ORDER := [PIECES, LINKS, MACHINES, THINGS, PICKUPS, BAGS, VEHICLES]  # 기계는 건축물 다음, 컨베이어 다음
enum {GONE, BROKEN, FELL}

const SCAN_SEC := 1.0  # 기계를 한 바퀴 살피는 시간
const NEAR := 48.0
const NEAR_SEC := 5.0  # 도는 기계는 손님 화면이 스스로 셈하므로, 바뀐 것이 없어도 이만큼마다 바로잡는다
const FAR_SEC := 30.0
const CHECK_SEC := 8.0  # 지문을 하나씩 견주는 간격
const BURST_RANGE := 60.0

var healed := 0  ## 지문이 달라 통째로 다시 받은 횟수(점검용)
var _left := 0.0
var _scan := 0.0
var _scan_list: Array = []
var _signs: Dictionary = {}  # [갈래, 번호] -> 마지막으로 보낸 상태의 지문
var _sent_at: Dictionary = {}
var _check_left := CHECK_SEC
var _check_next := 0


# ---------------------------------------------------------------- 방장: 바뀐 것 적기

## 이것이 바뀌었다. 방장의 월드에서만 쓰이고, 손님이 없으면 아무 일도 하지 않는다.
func note(kind: String, id: Variant, how: Variant = GONE) -> void:
	if net.role != NetSession.Role.HOST or net.people.size() < 2:
		return
	for p: NetPerson in net.people.values():
		if p.seat != 0:
			(p.owed.get_or_add(kind, {}) as Dictionary)[id] = how


func tick(delta: float) -> void:
	if net.role != NetSession.Role.HOST or net.people.size() < 2:
		return
	_watch_machines(delta)
	_left -= delta
	if _left > 0.0:
		return
	_left = EVERY
	var kept := {}
	for p in net.guests():
		if not p.owed.is_empty():
			_pay(p, kept)
	_check_left -= EVERY
	if _check_left <= 0.0:
		_check_left = CHECK_SEC
		_send_print()


## 밀린 것의 지금 상태를 보낸다. kept = 이번에 이미 적어 본 상태(여러 손님에게 같은 것).
func _pay(p: NetPerson, kept: Dictionary) -> void:
	var out := {}
	var room := MOST
	for kind: String in ORDER:
		var names: Dictionary = p.owed.get(kind, {})
		if names.is_empty():
			continue
		var part := {}
		for id: Variant in names.keys():
			if room <= 0:
				break
			var key := [kind, id]
			if not kept.has(key):
				kept[key] = _state(kind, id, names[id])
			part[id] = kept[key]
			names.erase(id)
			room -= 1
		out[kind] = part
		if names.is_empty():
			p.owed.erase(kind)
		if room <= 0:
			break
	_to(p, _changes, [out])


func _state(kind: String, id: Variant, how: Variant) -> Variant:
	var fs := _factory()
	match kind:
		PIECES:
			var piece := _buildings().get_piece(id)
			return piece.save_state() if piece != null else how
		LINKS:
			var l: FactorySim.Link = fs.sim.links.get(id) if fs != null else null
			return FactorySave.link_state(l) if l != null else null
		MACHINES:
			var m := fs.sim.get_machine(id) if fs != null else null
			return FactorySave.machine_state(fs.sim, m) if m != null else null
		THINGS:
			return net.chunks().thing_state(id)
		PICKUPS:
			return _pickups().state_of(_pickups().find(id))
		BAGS:
			return DeathBags.find(get_tree()).save_state()
		VEHICLES:
			return _vehicles().told_state(id) if _vehicles() != null else null
	return null


# ---------------------------------------------------------------- 방장: 기계 살피기

## 기계와 컨베이어는 스스로 바뀌므로 돌아가며 살핀다: 손님 화면이 셈할 수 없는 변화가 있거나, 바로잡을 때가 되면 적는다.
func _watch_machines(delta: float) -> void:
	var fs := _factory()
	if fs == null:
		return
	if _scan_list.is_empty():
		_scan -= delta
		if _scan > 0.0:
			return
		_scan = SCAN_SEC * 0.5
		_scan_list = fs.sim.machines.keys().map(func(id: int) -> Array: return [MACHINES, id])
		_scan_list.append_array(fs.sim.links.keys().map(func(id: int) -> Array: return [LINKS, id]))
	for i in maxi(1, ceili((fs.sim.machines.size() + fs.sim.links.size()) * delta / (SCAN_SEC * 0.5))):
		if _scan_list.is_empty():
			return
		_look_at(fs, _scan_list.pop_back())


func _look_at(fs: FactorySystem, key: Array) -> void:
	var state: Variant = _state(key[0], key[1], null)
	if state == null:
		_signs.erase(key)
		_sent_at.erase(key)
		return
	var m := fs.sim.get_machine(key[1] if key[0] == MACHINES else (fs.sim.links[key[1]] as FactorySim.Link).from_id)
	var s := _sign(state)
	var wait := INF
	if key[0] == LINKS or is_running(m):
		wait = NEAR_SEC if net.guests().any(func(p: NetPerson) -> bool: return p.body.global_position.distance_to(m.pos) < NEAR) else FAR_SEC
	if _signs.get(key) != s or _now() - float(_sent_at.get(key, -INF)) > wait:
		_signs[key] = s
		_sent_at[key] = _now()
		note(key[0], key[1])


## 가만히 두어도 안의 것이 바뀌는 기계인가. 컨베이어가 닿지 않은 보관함·가구는 아니다.
static func is_running(m: FactorySim.Machine) -> bool:
	return m.linked or m.job or m.fuel_left > 0.0 or m.def.has("garden") or m.def.has("rain") or m.def.has("battery") or not MachineDB.recipes_for(m.type).is_empty() or m.def.has("trees") or m.def.has("vein") or m.def.has("river")


## 바뀐 것을 가려내는 값: 늘 흐르는 수(진행, 연료, 충전)는 굵게 보거나 뺀다.
static func _sign(state: Dictionary) -> int:
	var d := state.duplicate()
	for k: String in ["progress", "debt", "items"]:
		d.erase(k)
	d["fuel_left"] = float(d.get("fuel_left", 0.0)) > 0.0
	if d.has("charge"):
		d["charge"] = roundi(float(d["charge"]) / 25.0)
	if d.has("site"):
		d["site"] = snappedf(float(d["site"]), 0.1)
	return d.hash()


## at 둘레의 기계를 바로 살핀다: 누가 만진 결과가 다음 바퀴를 기다리지 않게.
func look_around(at: Vector3) -> void:
	var fs := _factory()
	if fs == null or net.role != NetSession.Role.HOST:
		return
	for m: FactorySim.Machine in fs.sim.machines.values():
		if m.pos.distance_to(at) < NEAR:
			_look_at(fs, [MACHINES, m.id])


# ---------------------------------------------------------------- 방장: 소리와 조각

## 월드에서 난 소리를 이 화면에서 내고, 들릴 만한 손님에게도 보낸다.
## besides = 이미 제 화면에서 먼저 낸 사람(쏜 손님).
func sound(id: String, at: Vector3, db := 0.0, besides: NetPerson = null) -> void:
	Sfx.play(id, at, db)
	_to_near(at, float(Sfx.sound_cfg(id).get("max_distance", 30.0)), _sound, [id, at, db], besides)


func burst(kind: String, at: Vector3, normal := Vector3.UP, besides: NetPerson = null) -> void:
	Fx.burst(kind, at, normal)
	_to_near(at, BURST_RANGE, _burst, [kind, at, normal], besides)


## 나무가 dir 쪽으로 쓰러지기 시작했다(남은 양은 상태로 따로 간다).
func tree_felled(key: String, at: Vector3, dir: Vector3) -> void:
	_to_near(at, 160.0, _felled, [key, dir])


func _to_near(at: Vector3, reach: float, what: Callable, args: Array, besides: NetPerson = null) -> void:
	if net.role != NetSession.Role.HOST or net.people.size() < 2:
		return
	for p in net.guests():
		if p != besides and p.body.global_position.distance_to(at) <= reach:
			_to(p, what, args)


@rpc("authority", "call_remote", "reliable", 2)
func _sound(id: String, at: Vector3, db: float) -> void:
	if _mirror() != null and Sfx.has_sound(id):
		Sfx.play(id, at, clampf(db, -40.0, 6.0))


@rpc("authority", "call_remote", "reliable", 2)
func _burst(kind: String, at: Vector3, normal: Vector3) -> void:
	if _mirror() != null and Fx.KINDS.has(kind):
		Fx.burst(kind, at, normal)


@rpc("authority", "call_remote", "reliable", 2)
func _felled(key: String, dir: Vector3) -> void:
	var tree := net.chunks().find_thing(key) as ResourceNode if _mirror() != null else null
	if tree != null and tree.remaining > 0:
		tree.felled.emit(tree, dir)


# ---------------------------------------------------------------- 손님: 따르기

@rpc("authority", "call_remote", "reliable", 2)
func _changes(d: Dictionary) -> void:
	if _mirror() == null or not net.in_world:
		return
	for kind: String in ORDER:
		if d.get(kind) is Dictionary:
			_follow(kind, d[kind])


func _follow(kind: String, part: Dictionary) -> void:
	match kind:
		PIECES:
			_buildings().follow(part)
		LINKS:
			_factory().follow_links(part)
		MACHINES:
			_factory().follow_machines(part)
		THINGS:
			net.chunks().follow(part)
		PICKUPS:
			_pickups().follow(part)
		BAGS:
			for s: Variant in part.values():
				if s is Dictionary:
					DeathBags.find(get_tree()).load_state(s)
		VEHICLES:
			if _vehicles() != null:
				_vehicles().follow(part)


# ---------------------------------------------------------------- 지문: 어긋난 것을 알아채고 고친다

## 갈래 하나의 지금 모습을 한 수로.
func print_of(kind: String) -> int:
	return hash(lines_of(kind))


## 갈래 하나의 지금 모습을 한 줄씩, 차례대로. 양쪽이 같은 월드면 같다. 늘 도는 기계의 속은 시시각각 달라 뺀다.
func lines_of(kind: String) -> Array:
	var out: Array = []
	match kind:
		PIECES:
			for p: StructurePiece in _buildings().pieces.values():
				var o := p.global_position
				out.append("%d %s %s %d %d %s %s %d %d %d %d" % [p.piece_id, p.type, p.tier, roundi(p.hp), int(p.is_open), p.finish, p.color, p.mark, roundi(o.x * 20.0), roundi(o.y * 20.0), roundi(o.z * 20.0)])
		LINKS:
			for l: FactorySim.Link in _factory().sim.links.values():
				out.append("%d %d %d %s" % [l.id, l.from_id, l.to_id, JSON.stringify(l.picks)])
		MACHINES:
			for m: FactorySim.Machine in _factory().sim.machines.values():
				out.append("%d %s %s %s %s" % [m.id, m.type, m.enabled, m.recipe, "" if is_running(m) else JSON.stringify([m.inputs, m.outputs, m.keeps])])
		THINGS:
			out = net.chunks().things_print()
		PICKUPS:
			for p: Pickup in _pickups().get_children():
				if p.quantity > 0:
					out.append("%s %s %d %d" % [p.pickup_id, p.item_id, p.quantity, p.durability])
		BAGS:
			var sea := SeaSystem.find(get_tree())
			var ship := sea.ship if sea != null else null  # 배와 함께 가는 가방은 자리가 늘 다르다
			for b in DeathBags.find(get_tree()).bags():
				var at := "ship" if ship != null and ship.holds(b.global_position) else "%d %d" % [roundi(b.position.x * 10.0), roundi(b.position.z * 10.0)]
				out.append("%s %d" % [at, b.items.size()])
		VEHICLES:
			for v in _vehicles().all() if _vehicles() != null else [] as Array[Vehicle]:
				out.append("%d %s %s %s" % [v.net_id, v.kind, v.wreck_id, JSON.stringify([v.parts, v.hold.inputs, v.lights_on])])
	out.sort()
	return out


## 밀린 것이 없는 손님에게 갈래 하나씩 돌아가며 지문을 보낸다. 앞의 상태와 같은 길로 가므로 도착할 때의 손님 월드가 이 지문과 같아야 한다.
func _send_print() -> void:
	var ready := net.guests().filter(func(p: NetPerson) -> bool: return p.owed.is_empty())
	if ready.is_empty():
		return
	var kind: String = ORDER[_check_next]
	_check_next = (_check_next + 1) % ORDER.size()
	var print := print_of(kind)
	for p: NetPerson in ready:
		_to(p, _compare, [kind, print])


@rpc("authority", "call_remote", "reliable", 2)
func _compare(kind: String, theirs: int) -> void:
	if _mirror() == null or not net.in_world or not ORDER.has(kind) or print_of(kind) == theirs:
		return
	healed += 1
	push_warning("함께 하기: %s이(가) 방장과 달라 다시 받음" % kind)
	_differs.rpc_id(1, kind)


@rpc("any_peer", "call_remote", "reliable", 2)
func _differs(kind: String) -> void:
	var p := _sender()
	if p != null and p.here and ORDER.has(kind) and p.repairs.spend(_now()):
		_send_whole(p, [PIECES, MACHINES] if kind in [PIECES, LINKS, MACHINES] else [kind])


## 저장 칸 그대로: 건축물을 새로 세우면 기계도 새로 채워야 하므로 함께 보낸다.
func _send_whole(p: NetPerson, kinds: Array) -> void:
	var out := {}
	for kind: String in kinds:
		if _keeper(kind) == null:
			continue
		out[kind] = _keeper(kind).save_state() if kind != VEHICLES else _vehicles().told_states()
		p.owed.erase(kind)
		if kind == MACHINES:
			p.owed.erase(LINKS)
	var raw := var_to_bytes(out)
	_to(p, _whole, [raw.compress(FileAccess.COMPRESSION_ZSTD), raw.size()])


@rpc("authority", "call_remote", "reliable", 2)
func _whole(bytes: PackedByteArray, size: int) -> void:
	if _mirror() == null or not net.in_world or size <= 0 or size > NetSession.MOST_BYTES:
		return
	var d: Variant = NetWords.read(bytes.decompress(size, FileAccess.COMPRESSION_ZSTD))
	for kind: String in ORDER:
		if d is Dictionary and d.get(kind) is Dictionary and _keeper(kind) != null:
			_keeper(kind).load_state(d[kind])


func _keeper(kind: String) -> Node:
	match kind:
		PIECES:
			return _buildings()
		MACHINES:
			return _factory()
		THINGS:
			return net.chunks()
		PICKUPS:
			return _pickups()
		BAGS:
			return DeathBags.find(get_tree())
		VEHICLES:
			return _vehicles()
	return null


func _vehicles() -> VehicleSystem:
	return VehicleSystem.find(get_tree())


func _buildings() -> BuildingSystem:
	return get_tree().get_first_node_in_group("building_system") as BuildingSystem


func _factory() -> FactorySystem:
	return get_tree().get_first_node_in_group("factory_system") as FactorySystem


func _pickups() -> Node:
	return get_tree().get_first_node_in_group("dynamic_pickups_root")

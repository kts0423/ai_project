## 물 위를 다니는 화물선 한 척(SeaSystem이 띄우고 move_to로 옮긴다). 모양은 ShipShapes.
## 배는 순간이동하는 고정 물체이고, 갑판에 있는 것(플레이어·지키는 이·바닥 물건·쓰러진 자리의 가방·대어 놓은 배)을 같은 변환으로 함께 옮긴다.
## 그래서 배 위에서는 땅에서와 똑같이 걷고 싸운다. 길찾기 지도와 엄폐 지도는 배 기준 좌표로 따로 가진다.
class_name CargoShip
extends Node3D

const SHAPE_SEED := 4107
const TOW_REACH := 5.0
const NUDGE := 0.12  # 앞을 막은 빈 배를 한 프레임에 옆으로 미는 거리(m)
const HUM_LOW := 0.75

static var _data: Dictionary = {}
static var _nav_mesh: NavigationMesh
static var _data_lock := Mutex.new()

var nav_map: RID
var cover: CoverMap
var site := ""
var containers: Array[LootContainer] = []
## 함께 끌고 가는 빈 배들
var towed: Array[Vehicle] = []
## 지금 속도(m/s, 월드)
var speed := Vector3.ZERO
var _region: RID
var _nav_ready := false
var _was_aboard: Array[Player] = []
var _hum: AudioStreamPlayer3D


## 모양과 길찾기 메시를 미리 만든다(작업 스레드에서 불러도 됨).
static func prepare() -> void:
	_data_lock.lock()
	if _data.is_empty():
		var d := ShipShapes.build("ship", SHAPE_SEED)
		d["far"] = true
		var nm := NavigationMesh.new()  # 걷는 기준은 땅의 청크와 같다(ChunkManager)
		nm.agent_radius = 0.5
		nm.agent_max_slope = 40.0
		nm.agent_max_climb = 0.5
		nm.edge_max_error = 1.0
		var src := TerrainChunk.nav_source_base({"nav_faces": PackedVector3Array(), "objects": [], "building": d})
		NavigationServer3D.bake_from_source_geometry_data(nm, src)
		_nav_mesh = nm
		_data = d
	_data_lock.unlock()


func setup(p_site: String, at: Transform3D, states: Dictionary) -> void:
	prepare()
	site = p_site
	name = "CargoShip"
	transform = at
	var d := _data.duplicate()
	d["nodes"] = (_data["nodes"] as Array).map(func(n: Dictionary) -> Dictionary: return n.merged({"facility": site}, true))
	var hull := Node3D.new()
	hull.name = "Hull"
	add_child(hull)
	containers = TerrainChunk.raise_building(hull, d, states)


func _ready() -> void:
	nav_map = NavigationServer3D.map_create()
	NavigationServer3D.map_set_cell_size(nav_map, _nav_mesh.cell_size)
	NavigationServer3D.map_set_cell_height(nav_map, _nav_mesh.cell_height)
	NavigationServer3D.map_set_active(nav_map, true)
	_region = NavigationServer3D.region_create()
	NavigationServer3D.region_set_map(_region, nav_map)
	NavigationServer3D.region_set_navigation_mesh(_region, _nav_mesh)
	cover = CoverMap.new(get_tree(), self)
	_hum = Sfx.loop_at("ship_engine", self)
	_hum.position = Vector3(0, 2.0, -24.0)
	_hum.pitch_scale = HUM_LOW
	if _hum.stream != null and Sfx.enabled:
		_hum.play()


func _exit_tree() -> void:
	if _region.is_valid():
		NavigationServer3D.free_rid(_region)
		NavigationServer3D.free_rid(nav_map)
		_region = RID()
		nav_map = RID()


func is_nav_ready() -> bool:
	if not _nav_ready:
		_nav_ready = nav_map.is_valid() and NavigationServer3D.map_get_iteration_id(nav_map) > 1
	return _nav_ready


## 갑판·선실·화물창·승선 발판 위인가(발의 자리로 본다).
func holds(p: Vector3) -> bool:
	var q := global_transform.affine_inverse() * p
	return absf(q.x) < ShipShapes.HALF_W + 0.2 and q.z > ShipShapes.STERN - 5.2 and q.z < ShipShapes.BOW + 0.5 and q.y > 0.1 and q.y < 24.0


func has_aboard(p: Player) -> bool:
	if p == null or p.seat.is_mounted():
		return false
	return holds(p.global_position) or (p.ladder.on and is_instance_valid(p.ladder.ladder) and is_ancestor_of(p.ladder.ladder))


## 배를 옮기고 위에 있는 것을 함께 옮긴다. last = 섬을 아주 떠나는 길(대어 놓은 배와 가방은 두고 간다).
func move_to(to: Transform3D, delta: float, last := false) -> void:
	var from := global_transform
	var aboard := Players.all().filter(func(p: Player) -> bool: return p.is_local and has_aboard(p))  # 손님의 몸은 스스로 갑판을 따라간다(GuestBody)
	var was := speed
	speed = (to.origin - from.origin) / maxf(delta, 0.0001)
	if speed.length() > 40.0:  # 잠자는 동안 멀리 간 것
		speed = Vector3.ZERO
	_sound(delta)
	for p in _was_aboard:
		if is_instance_valid(p) and not aboard.has(p) and not p.seat.is_mounted():
			p.velocity += was  # 뛰어내리면 배의 빠르기를 지닌다
	_was_aboard = aboard
	if to.is_equal_approx(from):
		towed.clear()
		return
	if Net.is_guest():  # 끌려가는 배의 자리는 방장이 알려 준다
		towed.clear()
	elif towed.is_empty() and not last:
		_tie_boats()
	elif last:
		towed.clear()
	var d := to * from.affine_inverse()
	var riders := _riders(last)
	global_transform = to
	for p: Player in aboard:
		p.global_position = d * p.global_position
		p.rotation.y += d.basis.get_euler().y
		p.velocity = d.basis * p.velocity
	for n: Node3D in riders:
		if n is Creature:
			(n as Creature).carry(d)
		elif n is Pickup and (n as Pickup).toss != null:
			var t := (n as Pickup).toss
			t.global_transform = d * t.global_transform
			t.linear_velocity = d.basis * t.linear_velocity
		else:
			n.global_transform = d * n.global_transform
	var sc := ScientistSystem.find(get_tree())
	if sc != null and sc.squads.has(site):
		(sc.squads[site] as ScientistSquad).carry(d)
	if not Net.is_guest():
		_push_boats()


func _riders(last: bool) -> Array[Node3D]:
	var out: Array[Node3D] = []
	for n: Node in get_tree().get_nodes_in_group(Creature.GROUP) if not Net.is_guest() else [] as Array[Node]:  # 손님의 화면에서는 방장이 알려 준 자리에 선다
		var c := n as Creature
		if c != null and c.is_active() and holds(c.global_position):
			out.append(c)
	for n: Node in get_tree().get_nodes_in_group("pickups"):
		if n is Pickup and holds((n as Pickup).global_position):
			out.append(n)
	var bags := DeathBags.find(get_tree())
	for b: DropBag in bags.bags() if bags != null and not last else []:
		if holds(b.global_position):
			out.append(b)
	for v in towed:
		if is_instance_valid(v) and not v.is_driven() and v.freeze:
			out.append(v)
	for v in _parked_helis():
		out.append(v)
	return out


# ---------------------------------------------------------------- 곁의 배

## 갑판에 세워 둔 헬기.
func _parked_helis() -> Array[Heli]:
	var out: Array[Heli] = []
	for n: Node in get_tree().get_nodes_in_group(Vehicle.GROUP):
		var v := n as Heli
		if v != null and v.freeze and not v.is_driven() and holds(v.global_position + Vector3.UP * 0.4):
			out.append(v)
	return out


func _side_gap(v: Node3D) -> float:
	var q := to_local(v.global_position)
	return Vector2(maxf(absf(q.x) - ShipShapes.HALF_W, 0.0), maxf(maxf(q.z - ShipShapes.BOW, ShipShapes.STERN - 4.6 - q.z), 0.0)).length()


func _tie_boats() -> void:
	for n: Node in get_tree().get_nodes_in_group(Vehicle.GROUP):
		var v := n as Boat
		if v != null and not v.is_driven() and _side_gap(v) < TOW_REACH:
			if not v.freeze:
				v.park()
			towed.append(v)


## 묶이지 않은 빈 배가 뱃전에 닿으면 옆으로 밀어낸다.
func _push_boats() -> void:
	for n: Node in get_tree().get_nodes_in_group(Vehicle.GROUP):
		var v := n as Boat
		if v == null or v.is_driven() or towed.has(v) or _side_gap(v) > 1.6:
			continue
		if not v.freeze:
			v.park()
		v.global_position += global_basis.x * (NUDGE if to_local(v.global_position).x >= 0.0 else -NUDGE)


## 떠나기 전에 쓰러진 자리의 가방을 물 위로 내려놓는다(배와 함께 사라지지 않게).
func leave_bags() -> void:
	var bags := DeathBags.find(get_tree())
	for b: DropBag in bags.bags() if bags != null else []:
		if holds(b.global_position):
			var q := to_local(b.global_position)
			b.global_position = to_global(Vector3((ShipShapes.HALF_W + 4.0) * (1.0 if q.x >= 0.0 else -1.0), -0.12, q.z))
			Net.world.note(NetWorld.BAGS, 0)
	for h in _parked_helis():  # 헬기는 가장 가까운 물가로
		if h.recover() and is_instance_valid(h.last_driver):
			h.last_driver.tell(L.t("화물선이 떠나며 헬기를 가까운 물가에 내려놓았습니다"))


## 배와 함께 떠난 바닥 물건을 지운다.
func drop_riders() -> void:
	for n in _riders(true):
		if n is Pickup:
			n.queue_free()


func horn() -> void:
	Net.world.sound("ship_horn", to_global(Vector3(0, 13.0, -24.0)))


## 멈춰 있으면 낮게 웅웅거리고 달리면 높아진다.
func _sound(delta: float) -> void:
	var goal := lerpf(HUM_LOW, 1.0, clampf(speed.length() / 6.0, 0.0, 1.0))
	var now := move_toward(_hum.pitch_scale, goal, delta * 0.05)
	if absf(now - _hum.pitch_scale) > 0.002:
		_hum.pitch_scale = now

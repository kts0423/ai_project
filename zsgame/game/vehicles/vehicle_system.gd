## 플레이어가 고친 차들(열린 월드의 "Vehicles" 노드, 저장됨). 버려진 차에 첫 부품을 달면 그 자리에 차를 세우고 잔해를 지운다.
class_name VehicleSystem
extends Node3D

const GROUP := "vehicle_system"
const PERSIST_KEY := "vehicles"

var _next_id := 1


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	TerrainChunk.taken_vehicles = {}
	VehicleView.preload_models()
	EventBus.vehicle_parked.connect(_on_parked)


func _exit_tree() -> void:
	TerrainChunk.taken_vehicles = {}


static func find(tree: SceneTree) -> VehicleSystem:
	return tree.get_first_node_in_group(GROUP) as VehicleSystem


func all() -> Array[Vehicle]:
	var out: Array[Vehicle] = []
	for n in get_children():
		if n is Vehicle and not n.is_queued_for_deletion():
			out.append(n)
	return out


## 차나 배가 있는 곳(지도 표시).
func markers(boats := false) -> Array[Vector3]:
	var out: Array[Vector3] = []
	for v in all():
		if (v is Boat) == boats:
			out.append(v.global_position)
	return out


## 번호로 찾기. 없으면 null.
func by_id(id: int) -> Vehicle:
	for v in all():
		if v.net_id == id:
			return v
	return null


func add_vehicle(kind: String, xf: Transform3D) -> Vehicle:
	var v: Vehicle = Boat.new() if VehicleDB.is_boat(kind) else Vehicle.new()
	v.setup(kind)
	v.transform = global_transform.affine_inverse() * xf if is_inside_tree() else xf
	v.net_id = _next_id
	_next_id = _next_id % 0xffff + 1
	add_child(v, true)
	return v


## 이 자리 물 위에 배를 띄울 수 있는가: 네 귀퉁이가 다 물이고 부딪히는 것이 없음.
static func boat_fits(node: Node3D, kind: String, at: Vector3, yaw: float, skip: Array[RID] = []) -> bool:
	var cm := node.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null or not cm.is_ready_around(at):
		return false
	var g := cm.gen
	var d := VehicleDB.get_def(kind)
	var deep := float(VehicleDB.boat_cfg()["launch"]["depth"])
	var b := Basis(Vector3.UP, yaw + PI)
	var f: Array = d["float"]
	for off: Vector3 in [Vector3.ZERO, Vector3(f[0], 0, f[1]), Vector3(-f[0], 0, f[1]), Vector3(f[0], 0, f[2]), Vector3(-f[0], 0, f[2])]:
		var p := at + b * off
		if g.water_depth(p.x, p.z) < deep or not g.atlas.basement_at(p).is_empty():
			return false
	var box := BoxShape3D.new()
	box.size = Vector3(2.7, 1.6, 2.0 * _half_length(d) + 0.5)
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = box
	q.transform = Transform3D(b, Vector3(at.x, g.water_level(at.x, at.z) + 0.75, at.z))
	q.collision_mask = VehicleDrive.MASK
	q.exclude = skip
	return node.get_world_3d().direct_space_state.intersect_shape(q, 1).is_empty()


## 배의 가운데에서 뱃머리나 뱃고물까지 더 먼 쪽(m).
static func _half_length(d: Dictionary) -> float:
	var far := 0.0
	for h: Array in d["hull"]:
		far = maxf(far, absf(h[2]) + h[5] * 0.5)
	return far


## 앞의 물에 새 배를 띄운다. 선착장 끝에서도 바로 탈 수 있게 되도록 가까이. 물이 없으면 null.
func launch(kind: String, from: Vector3, yaw: float) -> Boat:
	var c: Dictionary = VehicleDB.boat_cfg()["launch"]
	var g := (get_tree().get_first_node_in_group("chunk_manager") as ChunkManager).gen
	for turn: float in [0.0, 0.5, -0.5, 1.0, -1.0]:
		var dir := Vector3(-sin(yaw + turn), 0, -cos(yaw + turn))
		var r := float(c["near"])
		while r <= float(c["far"]):
			var at := from + dir * r
			if boat_fits(self, kind, at, yaw):
				at.y = g.water_level(at.x, at.z) - float(VehicleDB.get_def(kind)["draft"])
				var v := add_vehicle(kind, Transform3D(Basis(Vector3.UP, yaw + PI), at)) as Boat
				v.parts = (v.def["parts"] as Dictionary).duplicate()
				v.refresh_look()
				return v
			r += 0.25
	return null


## 타고 와서 세우면 곁의 켜 둔 정비대가 손보고 짐을 내린다.
func _on_parked(node: Node) -> void:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var car := node as Vehicle
	if fs == null or car == null or car.get_parent() != self or Net.is_guest():
		return
	var bay := ServiceBay.bay_for(fs, car)
	if bay != null:
		GameCommands.rides.auto_service(car.last_driver if is_instance_valid(car.last_driver) else Players.nearest(car.global_position), bay, car)


## 버려진 차를 고칠 수 있는 차로 바꾼다(부품은 남아 있던 것만).
func take_wreck(wreck: LootContainer) -> Vehicle:
	var v := add_vehicle(wreck.kind, wreck.global_transform)
	v.wreck_id = wreck.node_id
	v.parts = VehicleDB.found_parts(wreck.kind, wreck.loot_seed)
	v.fuel = VehicleDB.found_fuel(wreck.kind, wreck.loot_seed)
	v.hp = v.max_hp() * float(v.def["start_hp"])
	v.refresh_look()
	_mark_taken()
	return v


## 차가 된 잔해는 숨기고, 길찾기에서도 뺀다.
func _mark_taken() -> void:
	var gone := {}
	for v in all():
		if not v.wreck_id.is_empty():
			gone[v.wreck_id] = true
	var before := TerrainChunk.taken_vehicles
	TerrainChunk.taken_vehicles = gone  # 작업 스레드도 읽으므로 고치지 않고 통째로 바꾼다
	for n in get_tree().get_nodes_in_group("vehicles"):
		var lc := n as LootContainer
		if lc != null and gone.has(lc.node_id) != before.has(lc.node_id):
			lc.set_gone(gone.has(lc.node_id))
			var at := lc.global_position
			EventBus.structure_nav_changed.emit(Rect2(at.x - 3.0, at.z - 3.0, 6.0, 6.0))


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"list": all().map(func(v: Vehicle) -> Dictionary: return v.save_state())}


## 차가 없던 때(v0.70 이전)의 저장.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	if Net.is_guest():
		_follow_all(d)
		return
	for v in all():
		for p: Variant in v.crew.duplicate():
			if p is Player:
				v.leave_seat(p)
		v.free()
	var list: Variant = d.get("list")
	for e: Variant in list if list is Array else []:
		var xf: Variant = _place_of(e)
		if xf == null:
			continue
		var v := add_vehicle(e["kind"], xf)
		v.load_state(e)
		v.refresh_look()
		if bool(e.get("driven", false)):
			_reboard.call_deferred(v)
	_mark_taken()


## 저장된 차의 자리. 읽을 수 없으면 null.
static func _place_of(e: Variant) -> Variant:
	if not e is Dictionary or not VehicleDB.has(str(e.get("kind", ""))):
		return null
	var p: Variant = e.get("position")
	var q: Variant = e.get("rotation")
	if not p is Array or (p as Array).size() != 3 or not q is Array or (q as Array).size() != 4:
		return null
	var turn := Quaternion(q[0], q[1], q[2], q[3])
	return Transform3D(Basis(turn.normalized()), Vector3(p[0], p[1], p[2])) if turn.length_squared() >= 0.5 else null


# ---------------------------------------------------------------- 함께 하기

## 손님에게 알릴 상태. 없어진 차면 null.
func told_state(id: int) -> Variant:
	var v := by_id(id)
	if v == null:
		return null
	var d := v.save_state()
	d.erase("driven")
	d["id"] = id
	d["ms"] = Time.get_ticks_msec()
	d["still"] = v.freeze and not v.is_told()
	d["turn"] = v.turn
	d["stalled"] = v.stalled
	return d


func told_states() -> Dictionary:
	return {"list": all().map(func(v: Vehicle) -> Dictionary: return told_state(v.net_id))}


## 손님: 바뀐 차들을 방장이 알려 준 대로. 번호 -> 상태(없어졌으면 null).
func follow(part: Dictionary) -> void:
	for id: Variant in part:
		if id is int:
			_follow_one(id, part[id])
	_mark_taken()


func _follow_all(d: Dictionary) -> void:
	var part := {}
	for v in all():
		part[v.net_id] = null
	var list: Variant = d.get("list")
	for e: Variant in list if list is Array else []:
		if e is Dictionary and e.get("id") is int:
			part[e["id"]] = e
	follow(part)


func _follow_one(id: int, d: Variant) -> void:
	var v := by_id(id)
	if d == null:
		if v != null:
			v.queue_free()
		return
	var xf: Variant = _place_of(d)
	if xf == null:
		return
	if v == null or v.kind != d["kind"]:
		if v != null:
			v.queue_free()
		v = add_vehicle(d["kind"], xf)
		v.net_id = id
	v.load_state(d)
	v.turn = int(d.get("turn", 0))
	v.stalled = bool(d.get("stalled", false))
	if v.driver == null and bool(d.get("still", false)) and float(d.get("ms", 0)) / 1000.0 >= v.track.last_sent():
		v.still_at = xf
		v.still_ms = int(d.get("ms", 0))
	v.refresh_look()


## 탄 채로 저장했으면 모두 불러온 다음 다시 태운다.
func _reboard(v: Vehicle) -> void:
	var player := Players.me()
	if player != null and is_instance_valid(v) and player.global_position.distance_to(v.global_position) < 6.0:
		v.board(player)

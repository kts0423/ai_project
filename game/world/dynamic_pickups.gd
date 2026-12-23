## 실행 중에 생기는 바닥 아이템(좀비 전리품 등)을 담고 저장한다.
extends Node3D

const PICKUP_SCENE := preload("res://game/world/pickup.tscn")
const PERSIST_KEY := "dynamic_pickups"

const STUCK_CHECK_SEC := 1.0
const STUCK_CHECK_RANGE := 60.0
## 줍지 않은 전리품은 플레이어가 LOOT_FAR(m)보다 멀리 있는 시간이 LOOT_SEC(초)를 넘으면 없어진다.
## 아니면 오래 돌아다닐수록 물건과 저장 파일이 끝없이 늘어난다. 곁에 있는 동안은 줄지 않는다.
const LOOT_SEC := 1800.0
const LOOT_FAR := 60.0

var _next_id := 1
var _stuck_left := STUCK_CHECK_SEC


func _ready() -> void:
	add_to_group("dynamic_pickups_root")
	EventBus.structure_nav_changed.connect(_on_structures_changed)
	add_to_group("persist")


## dur = 닳은 무기·도구의 내구도(-1 = 새것).
func spawn(item_id: String, qty: int, pos: Vector3, id := "", dur := -1) -> Pickup:
	if not ItemDB.has_item(item_id) or qty <= 0:
		return null
	var p: Pickup = PICKUP_SCENE.instantiate()
	p.pickup_id = id
	if id.is_empty():
		p.pickup_id = "dyn_%d" % _next_id
		_next_id += 1
	p.item_id = item_id
	p.quantity = qty
	p.durability = mini(dur, ItemDB.get_max_durability(item_id)) if dur > 0 and ItemDB.has_durability(item_id) else -1
	add_child(p)
	p.global_position = pos
	return p


## 물건을 만들어 velocity로 던진다(버리기·전리품). 손을 떠난 물건은 튀고 굴러서 멈춘다.
func toss(item_id: String, qty: int, pos: Vector3, velocity: Vector3, dur := -1) -> Pickup:
	var p := spawn(item_id, qty, pos, "", dur)
	if p != null:
		p.throw_with(velocity, Vector3(randf_range(-4, 4), randf_range(-3, 3), randf_range(-4, 4)))
	return p


## 화살이나 던진 창이 박힌 채로 남는다. xf = 촉 끝의 자리와 방향.
func stick(item_id: String, xf: Transform3D, id := "", dur := -1) -> Pickup:
	var p := spawn(item_id, 1, xf.origin, id, dur)
	if p != null:
		p.stick_at(xf)
	return p


## 다 주운 것과 오래 버려진 전리품을 지운다. 박혀 있던 것(벽·나무)이 없어지면 화살이 떨어진다. 멀리 있는 것은 청크가 없을 수 있어 가까운 것만 본다.
func _physics_process(delta: float) -> void:
	_stuck_left -= delta
	if _stuck_left > 0.0:
		return
	_stuck_left = STUCK_CHECK_SEC
	var player := get_tree().get_first_node_in_group("player") as Node3D
	if player == null:
		return
	for p: Pickup in get_children():
		if p.quantity <= 0:  # 다 주운 것
			p.queue_free()
			continue
		var d := p.global_position.distance_to(player.global_position)
		if p.stuck and d < STUCK_CHECK_RANGE and not p.is_held_fast():
			p.throw_with(Vector3.ZERO)
		elif p.left_sec >= 0.0 and d > LOOT_FAR:
			p.left_sec -= STUCK_CHECK_SEC
			if p.left_sec < 0.0:
				p.queue_free()


## 건축물이 바뀐 곳에 놓여 있던 물건은 다시 떨어진다(바닥이 무너지면 같이 내려간다).
func _on_structures_changed(area: Rect2) -> void:
	if area.size == Vector2.ZERO:
		return
	var zone := area.grow(0.5)
	for p: Pickup in get_children():
		if p.quantity > 0 and not p.stuck and not p.is_moving() and zone.has_point(Vector2(p.global_position.x, p.global_position.z)):
			p.throw_with(Vector3.ZERO)


func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var list: Array = []
	for p: Pickup in get_children():
		if p.quantity > 0:
			var v := p.global_position
			var e := {"id": p.pickup_id, "item": p.item_id, "qty": p.quantity, "pos": [v.x, v.y, v.z]}
			if p.durability > 0:
				e["dur"] = p.durability
			if p.left_sec >= 0.0:
				e["left"] = roundi(p.left_sec)
			if p.stuck:
				var q := p.global_basis.get_rotation_quaternion()
				e["stuck"] = [q.x, q.y, q.z, q.w]
			list.append(e)
	return {"next_id": _next_id, "pickups": list}


func load_state(d: Dictionary) -> void:
	for c in get_children():
		remove_child(c)
		c.queue_free()
	_next_id = int(d.get("next_id", 1))
	for e: Variant in d.get("pickups", []):
		if typeof(e) == TYPE_DICTIONARY and typeof(e.get("pos")) == TYPE_ARRAY and e["pos"].size() == 3:
			var at := Vector3(float(e["pos"][0]), float(e["pos"][1]), float(e["pos"][2]))
			var q: Variant = e.get("stuck")
			if q is Array and (q as Array).size() == 4:
				stick(str(e.get("item", "")), Transform3D(Basis(Quaternion(float(q[0]), float(q[1]), float(q[2]), float(q[3])).normalized()), at), str(e.get("id", "")), int(e.get("dur", -1)))
			else:
				var p := spawn(str(e.get("item", "")), int(e.get("qty", 0)), at, str(e.get("id", "")), int(e.get("dur", -1)))
				if p != null:
					p.left_sec = float(e.get("left", -1.0))

## 실행 중에 생기는 바닥 아이템(좀비 전리품 등)을 담고 저장한다.
extends Node3D

const PICKUP_SCENE := preload("res://game/world/pickup.tscn")
const PERSIST_KEY := "dynamic_pickups"

var _next_id := 1


func _ready() -> void:
	add_to_group("dynamic_pickups_root")
	add_to_group("persist")


## dur = 닳은 무기·도구의 내구도(-1 = 새것).
func spawn(item_id: String, qty: int, pos: Vector3, id := "", dur := -1) -> Pickup:
	if not ItemDB.has_item(item_id) or qty <= 0:
		return null
	var p: Pickup = PICKUP_SCENE.instantiate()
	p.pickup_id = id if not id.is_empty() else "dyn_%d" % _next_id
	_next_id += 1
	p.item_id = item_id
	p.quantity = qty
	p.durability = mini(dur, ItemDB.get_max_durability(item_id)) if dur > 0 and ItemDB.has_durability(item_id) else -1
	add_child(p)
	p.global_position = pos
	return p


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
			list.append(e)
	return {"next_id": _next_id, "pickups": list}


func load_state(d: Dictionary) -> void:
	for c in get_children():
		remove_child(c)
		c.queue_free()
	_next_id = int(d.get("next_id", 1))
	for e: Variant in d.get("pickups", []):
		if typeof(e) == TYPE_DICTIONARY and typeof(e.get("pos")) == TYPE_ARRAY and e["pos"].size() == 3:
			spawn(str(e.get("item", "")), int(e.get("qty", 0)), Vector3(float(e["pos"][0]), float(e["pos"][1]), float(e["pos"][2])), str(e.get("id", "")), int(e.get("dur", -1)))

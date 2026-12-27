## 쓰러졌을 때 물건(열린 월드의 "DeathBags" 노드, 저장됨). 새 게임에서 고른 규칙을 기억한다.
## - 기본: 모두 지닌 채 일어난다.
## - drop_on_death: 가방에 든 것이 모두 쓰러진 자리의 가방에 남는다(입은 것은 그대로). 되찾을 때까지 사라지지 않고, 지도와 나침반에 보인다.
class_name DeathBags
extends Node3D

const PERSIST_KEY := "death_bags"
const GROUP := "death_bags"
const COLOR := Color(0.95, 0.85, 0.55)
## 이보다 많이 쌓이면 가장 오래된 가방부터 사라진다
const MAX_BAGS := 8

var drop_on_death := false
var _bags: Array[DropBag] = []


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	EventBus.person_died.connect(_on_person_died)


static func find(tree: SceneTree) -> DeathBags:
	return tree.get_first_node_in_group(GROUP) as DeathBags


func bags() -> Array[DropBag]:
	return _bags


func _on_person_died(player: Player) -> void:
	if player.unnoticed or player.mirror or not drop_on_death:
		return
	for gun: String in player.arms.kit.fitted.keys():  # 총에 단 것도 함께 가방에 남는다
		GameCommands.combat.keep_parts(player, gun)
	if not player.inventory.is_empty():
		drop(player.inventory, resting_place(player.global_position))


## 가방이 놓일 곳: 바로 아래의 땅, 물이면 물 위.
func resting_place(from: Vector3) -> Vector3:
	var at := from
	var q := PhysicsRayQueryParameters3D.create(from + Vector3.UP * 1.0, from + Vector3.DOWN * 60.0, 1 | 16)
	var hit := get_world_3d().direct_space_state.intersect_ray(q)
	if not hit.is_empty():
		at = hit["position"]
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null and cm.gen != null and cm.gen.water_depth(at.x, at.z) > 0.0 and cm.gen.atlas.basement_at(at).is_empty():
		at.y = maxf(at.y, cm.gen.water_level(at.x, at.z) - 0.12)
	return at


## 인벤토리를 비워 가방 하나에 담는다.
func drop(inv: Inventory, at: Vector3) -> DropBag:
	var items: Array = (inv.to_dict()["slots"] as Array).filter(func(s: Variant) -> bool: return s != null)
	inv.clear()
	return leave(items, at)


## 물건들을 가방 하나에 담아 놓는다.
func leave(items: Array, at: Vector3) -> DropBag:
	if _bags.size() >= MAX_BAGS:
		_bags.pop_front().queue_free()
	Net.world.sound("bag_drop", at)
	return _add(items, at, randf() * TAU)


func _add(items: Array, at: Vector3, yaw: float) -> DropBag:
	var b := DropBag.new()
	b.items = items
	b.position = at
	b.rotation.y = yaw
	add_child(b)
	_bags.append(b)
	Net.world.note(NetWorld.BAGS, 0)
	return b


func remove(b: DropBag) -> void:
	_bags.erase(b)
	b.queue_free()
	Net.world.note(NetWorld.BAGS, 0)


func map_markers() -> Array:
	return _bags.map(func(b: DropBag) -> Dictionary:
		return {"pos": Vector2(b.position.x, b.position.z), "color": COLOR, "size": 6.0, "glyph": "◆", "label": L.t("떨어뜨린 가방")})


func compass_marks(from: Vector2) -> Array:
	return map_markers().map(func(m: Dictionary) -> Dictionary: return PlaceSystem._mark(from, m["pos"], m["glyph"], m["color"]))


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"drop": drop_on_death, "bags": _bags.map(func(b: DropBag) -> Dictionary:
		return {"at": [b.position.x, b.position.y, b.position.z], "yaw": b.rotation.y, "items": b.items.duplicate(true)})}


## 고를 수 없던 때의 저장: 지닌 채 일어난다.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	for b in _bags:
		b.queue_free()
	_bags.clear()
	drop_on_death = bool(d.get("drop", false))
	var list: Variant = d.get("bags")
	for e: Variant in list if list is Array else []:
		if e is Dictionary and e.get("at") is Array and (e["at"] as Array).size() == 3 and e.get("items") is Array:
			var items: Array = (e["items"] as Array).filter(func(s: Variant) -> bool:
				return s is Dictionary and int(s.get("count", 0)) > 0 and ItemDB.has_item(str(s.get("id", ""))))
			if not items.is_empty():
				_add(items, Vector3(e["at"][0], e["at"][1], e["at"][2]), float(e.get("yaw", 0.0)))

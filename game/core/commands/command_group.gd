## 요청 묶음의 공통 부분: 살아 있는지·손이 닿는지, 재료가 있는지 보고 내주는 일.
class_name CommandGroup
extends Node

const MAX_INTERACT_DISTANCE := 3.5
const LAYER_WORLD := 1
const LAYER_ZOMBIE := 8
const LAYER_STRUCTURE := 16
const MAX_BUILD_DISTANCE := 7.0
const BUILD_NOISE := 8.0


# --- 건축 ---

func _factory() -> FactorySystem:
	return get_tree().get_first_node_in_group("factory_system") as FactorySystem


func _building_system() -> BuildingSystem:
	return get_tree().get_first_node_in_group("building_system") as BuildingSystem


func _has_all(player: Node, c: Dictionary) -> bool:
	for k: String in c:
		if player.inventory.count_item(k) < int(c[k]):
			return false
	return true


## 모자란 재료만 "가진 수/필요한 수"로.
func lack_text(player: Node, c: Dictionary) -> String:
	var out: PackedStringArray = []
	for item: String in c:
		var have: int = player.inventory.count_item(item)
		if have < int(c[item]):
			out.append("%s %d/%d" % [ItemDB.get_display_name(item), have, int(c[item])])
	return ", ".join(out)


func _take_all(player: Node, c: Dictionary) -> void:
	for k: String in c:
		player.inventory.remove_item(k, int(c[k]))


## 인벤토리에 넣고, 넘치면 바닥에 떨어뜨린다. wear = 닳은 무기·도구의 내구도(아이템 -> [내구도, ...]).
func _give_or_drop(player: Node, items: Dictionary, pos: Vector3, wear: Dictionary = {}) -> void:
	for k: String in items:
		var worn: Array = wear.get(k, [])
		var left: int = player.inventory.add_item(k, int(items[k]), worn)
		if left > 0:
			var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
			if root == null:
				continue
			if ItemDB.has_durability(k):
				var rest := worn.slice(int(items[k]) - left)  # 인벤토리에 들어간 만큼 앞에서 썼음
				for j in left:
					root.toss(k, 1, pos, _scatter(), int(rest[j]) if j < rest.size() else -1)
			else:
				root.toss(k, left, pos, _scatter())


func _scatter() -> Vector3:
	return Vector3(randf_range(-1.2, 1.2), 2.0, randf_range(-1.2, 1.2))


# --- 자동화 ---

func _machine_ok(player: Node, piece: Node, reach := MAX_INTERACT_DISTANCE + 1.0) -> FactorySim.Machine:
	if not _alive(player) or not is_instance_valid(piece) or not piece is StructurePiece or not piece.is_machine():
		return null
	var fs := _factory()
	if fs == null or fs.machine_piece(piece.piece_id) != piece:
		return null
	var center: Vector3 = piece.global_position + Vector3.UP * (MachineDB.size_of(piece.type).y * 0.5)
	if player.get_eye_position().distance_to(center) > reach:
		return null
	return fs.sim.get_machine(piece.piece_id)


func _alive(player: Node) -> bool:
	return is_instance_valid(player) and not player.stats.dead


func _in_reach(player: Node, target: Node3D) -> bool:
	var eye: Vector3 = player.get_eye_position()
	var p := target.global_position
	if target.has_method("closest_point"):
		p = target.closest_point(eye)  # 차량처럼 큰 상자는 가장 가까운 면까지
	return eye.distance_to(p) <= MAX_INTERACT_DISTANCE

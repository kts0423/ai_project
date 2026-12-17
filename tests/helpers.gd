## 테스트용 장면 조립 도우미.
class_name TestHelpers
extends RefCounted

const PLAYER_SCENE := "res://game/player/player.tscn"
const PICKUP_SCENE := "res://game/world/pickup.tscn"


static func make_box_body(size: Vector3, pos: Vector3, layer := 1) -> StaticBody3D:
	var body := StaticBody3D.new()
	body.collision_layer = layer
	body.collision_mask = 0
	var shape := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = size
	shape.shape = box
	body.add_child(shape)
	body.position = pos
	return body


## 60x60 바닥만 있는 시험장. 플레이어는 장치 입력을 끈 상태로 넣는다.
static func make_arena(parent: Node) -> Dictionary:
	var root := Node3D.new()
	root.name = "Arena"
	parent.add_child(root)
	root.add_child(make_box_body(Vector3(60, 1, 60), Vector3(0, -0.5, 0)))
	var player: Player = load(PLAYER_SCENE).instantiate()
	player.use_device_input = false
	player.position = Vector3(0, 0.3, 0)
	root.add_child(player)
	return {"root": root, "player": player}


static func make_pickup(parent: Node, pid: String, item: String, qty: int, pos: Vector3) -> Pickup:
	var p: Pickup = load(PICKUP_SCENE).instantiate()
	p.pickup_id = pid
	p.item_id = item
	p.quantity = qty
	p.position = pos
	parent.add_child(p)
	return p

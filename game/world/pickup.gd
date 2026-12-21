## 바닥에 놓인 아이템. 줍기는 GameCommands를 거쳐 검증된 뒤에만 반영된다.
## 다 주우면 삭제하지 않고 숨긴다(불러오기로 되살릴 수 있게).
class_name Pickup
extends StaticBody3D

const INTERACT_LAYER := 2

## 월드 안에서 유일해야 하는 저장용 id.
@export var pickup_id := ""
@export var item_id := "wood"
@export var quantity := 1
## 닳은 무기·도구의 남은 내구도(-1 = 새것 또는 내구도 없는 물건)
var durability := -1

@onready var _mesh: MeshInstance3D = $Mesh


func _ready() -> void:
	add_to_group("pickups")
	if ItemDB.has_item(item_id):
		var mat := StandardMaterial3D.new()
		mat.albedo_color = ItemDB.get_color(item_id)
		mat.emission_enabled = true
		mat.emission = ItemDB.get_color(item_id) * 0.25
		_mesh.material_override = mat
	else:
		push_error("Pickup '%s': 알 수 없는 아이템 '%s'" % [pickup_id, item_id])
	set_remaining(quantity)


func can_interact() -> bool:
	return quantity > 0


func get_interaction_prompt() -> String:
	return L.t("[E] %s x%d 줍기") % [ItemDB.get_display_name(item_id), quantity]


func interact(player: Node) -> void:
	GameCommands.request_pickup(player, self)


## 남은 수량을 정한다. 0이면 숨기고 충돌을 끈다.
func set_remaining(q: int) -> void:
	quantity = maxi(0, q)
	var active := quantity > 0
	visible = active
	collision_layer = INTERACT_LAYER if active else 0

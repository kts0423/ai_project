## 쓰러진 자리에 남은 가방. 다시 챙기면 들어가는 만큼 돌려받는다(내구도 그대로).
class_name DropBag
extends StaticBody3D

const SIZE := Vector3(0.84, 0.44, 0.46)

## 남은 물건 [{id, count, dur}]
var items: Array = []


func _ready() -> void:
	name = "DropBag"
	collision_layer = 2  # 바라볼 수만 있고 걸리지 않는다
	collision_mask = 0
	var m := MeshInstance3D.new()
	m.mesh = load(ModelLibrary.MESH_PATH % "drop/drop_bag")
	m.visibility_range_end = 120.0
	add_child(m)
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = SIZE
	cs.shape = b
	cs.position.y = SIZE.y * 0.5
	add_child(cs)


func can_interact() -> bool:
	return not items.is_empty()


func get_interaction_prompt() -> String:
	return L.t("[E] 떨어뜨린 가방 챙기기 (%d칸)") % items.size()


func interact(player: Node) -> void:
	GameCommands.gather.request_take_bag(player, self)

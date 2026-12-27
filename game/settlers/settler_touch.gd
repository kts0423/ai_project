## 기지에 사는 생존자에게 말을 거는 판정(바라보고 [E]). 서 있을 때는 몸을, 누웠을 때는 침대 위를 덮는다.
class_name SettlerTouch
extends StaticBody3D

const LAYER_INTERACT := 2

var body: Node3D  # SettlerBody, 손님의 화면에서는 SettlerView


func _init(p_body: Node3D) -> void:
	body = p_body
	name = "Touch"
	collision_layer = LAYER_INTERACT
	collision_mask = 0
	var col := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.34
	cap.height = 1.75
	col.shape = cap
	add_child(col)


func get_interaction_prompt() -> String:
	return body.get_interaction_prompt()


func interact(player: Node) -> void:
	body.interact(player)

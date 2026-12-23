## 동물의 가로로 긴 몸통 판정: 총알·화살이 맞고, 말과 시체는 바라보고 [E]를 누를 수 있다.
## 걸을 때 부딪히는 캡슐(Animal의 충돌)보다 길어서 따로 둔다.
class_name AnimalBody
extends ZombieHitbox

const LAYER_INTERACT := 2

var animal: Animal


func _init(p_animal: Animal, hit: Dictionary) -> void:
	super(p_animal, float(hit["y"]), float(hit["radius"]))
	animal = p_animal
	name = "BodyHitbox"
	var col := get_child(0) as CollisionShape3D
	var cap := CapsuleShape3D.new()
	cap.radius = float(hit["radius"])
	cap.height = maxf(float(hit["length"]), cap.radius * 2.0)
	col.shape = cap
	col.rotation.x = PI / 2.0


func set_layers(shot: bool, touch: bool) -> void:
	collision_layer = (LAYER if shot else 0) | (LAYER_INTERACT if touch else 0)


func can_interact() -> bool:
	return animal.can_interact()


func get_interaction_prompt() -> String:
	return animal.get_interaction_prompt()


func interact(player: Node) -> void:
	animal.interact(player)


## 큰 몸은 가장 가까운 곳까지의 거리로 손이 닿는지 본다.
func closest_point(from: Vector3) -> Vector3:
	var cap := (get_child(0) as CollisionShape3D).shape as CapsuleShape3D
	var axis := global_transform.basis.z * (cap.height * 0.5 - cap.radius)
	var on_axis := Geometry3D.get_closest_point_to_segment(from, global_position - axis, global_position + axis)
	return on_axis.move_toward(from, cap.radius)

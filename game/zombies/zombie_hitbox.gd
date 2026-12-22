## 몸 충돌 캡슐 위로 나온 큰 머리의 총알 판정(data/zombies.json "head_hitbox").
## 몸 캡슐을 머리까지 키우면 문을 못 지나가므로, 아무와도 부딪히지 않고 광선에만 맞는 몸체를 따로 둔다.
class_name ZombieHitbox
extends StaticBody3D

const LAYER := 32

var zombie: Creature


func _init(p_zombie: Creature, height: float, radius: float) -> void:
	zombie = p_zombie
	name = "HeadHitbox"
	collision_layer = LAYER
	collision_mask = 0
	var shape := CollisionShape3D.new()
	var sphere := SphereShape3D.new()
	sphere.radius = radius
	shape.shape = sphere
	add_child(shape)
	position = Vector3(0, height, 0)


## 광선에 맞은 물체의 주인(머리 판정이면 그 좀비, 아니면 그대로).
static func owner_of(collider: Object) -> Object:
	return (collider as ZombieHitbox).zombie if collider is ZombieHitbox else collider

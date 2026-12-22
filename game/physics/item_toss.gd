## 바닥 물건을 던지거나 떨어뜨리는 동안만 붙는 강체. 물건(Pickup)이 이 몸을 따라가고, 멈추면 지워진다.
class_name ItemToss
extends RigidBody3D

const MAX_SEC := 6.0
const SIZE := Vector3(0.3, 0.24, 0.3)

var age := 0.0
var _pickup: Pickup
var _knocked := false


static func start(pickup: Pickup, velocity: Vector3, spin := Vector3.ZERO) -> ItemToss:
	pickup.stop_toss()
	var t := ItemToss.new()
	t._pickup = pickup
	t.name = "Toss"
	t.top_level = true
	t.collision_layer = LooseChunk.LAYER
	t.collision_mask = LooseChunk.MASK
	t.continuous_cd = true
	t.contact_monitor = true
	t.max_contacts_reported = 1
	t.mass = clampf(float(ItemDB.get_item(pickup.item_id).get("weight", 1.0)) * sqrt(float(maxi(pickup.quantity, 1))), 0.4, 20.0)
	t.angular_damp = 1.5
	t.linear_damp = 0.1
	var pm := PhysicsMaterial.new()
	pm.friction = 0.9
	pm.bounce = 0.15
	t.physics_material_override = pm
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = pickup.solid_size()
	cs.shape = box
	t.add_child(cs)
	pickup.add_child(t)
	t.global_transform = pickup.global_transform.orthonormalized()
	t.linear_velocity = velocity
	t.angular_velocity = spin
	t.body_entered.connect(t._on_knock)
	return t


func _on_knock(_other: Node) -> void:
	if _knocked:
		return
	_knocked = true
	Sfx.play("step", global_position, 2.0)


func _physics_process(delta: float) -> void:
	age += delta
	_pickup.global_transform = global_transform
	if (sleeping or age >= MAX_SEC or (age > 0.4 and linear_velocity.length() < 0.05 and angular_velocity.length() < 0.1)):
		_pickup.stop_toss()

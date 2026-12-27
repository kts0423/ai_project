## 던진 사제 폭탄: 튀고 구르다가 심지가 다 타면 터진다(data/items.json "throw"). 저장하지 않는다.
class_name ThrownBomb
extends RigidBody3D

const MASK := 1 | 8 | 16  # 땅·건물, 좀비 몸, 건축물에 튕긴다
const SPARK_SEC := 0.12

var spec: Dictionary = {}
var fuse_left := 3.0
var thrower: Player = null
var bounces := 0
var only_shown := false  # 손님의 화면: 심지가 타면 사라지고, 터지는 것은 방장이 알린다
var _spark_left := 0.0
var _tip := Vector3.ZERO


static func throw(parent: Node, item_id: String, from: Vector3, velocity: Vector3, by: PhysicsBody3D = null) -> ThrownBomb:
	var b: ThrownBomb
	if bool(ItemDB.get_throwable(item_id).get("signal", false)):
		b = SmokeSignal.new()
		(b as SmokeSignal).item_id = item_id
	else:
		b = ThrownBomb.new()
	b.spec = ItemDB.get_throwable(item_id)
	b.fuse_left = float(b.spec.get("fuse", 3.0))
	b.mass = maxf(float(ItemDB.get_item(item_id).get("weight", 0.8)), 0.2)
	b.collision_layer = LooseChunk.LAYER
	b.collision_mask = MASK
	b.continuous_cd = true  # 작고 빨라서 얇은 벽을 지나칠 수 있다
	b.contact_monitor = true
	b.max_contacts_reported = 2
	b.angular_damp = 1.2
	var pm := PhysicsMaterial.new()
	pm.friction = 0.8
	pm.bounce = 0.32
	b.physics_material_override = pm
	for part: Dictionary in ModelLibrary.held_parts(item_id):
		var mi := MeshInstance3D.new()
		mi.mesh = part["mesh"]
		mi.material_override = part.get("material")
		mi.transform = part["xform"]
		b.add_child(mi)
	var box := ModelLibrary.parts_aabb(ModelLibrary.held_parts(item_id))
	b._tip = Vector3(0, 0, box.position.z)
	var cs := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.05
	cap.height = 0.24
	cs.shape = cap
	cs.rotation.x = PI / 2
	b.add_child(cs)
	parent.add_child(b)
	b.global_position = from
	if by != null:
		b.add_collision_exception_with(by)
		b.thrower = by as Player
	b.linear_velocity = velocity
	b.angular_velocity = Vector3(randf_range(-9, 9), randf_range(-3, 3), randf_range(-9, 9))
	b.body_entered.connect(b._on_bounce)
	Sfx.play("fuse", from)
	return b


func _on_bounce(_other: Node) -> void:
	bounces += 1
	if bounces <= 3:
		Sfx.play("hit_metal", global_position, -6.0 - bounces * 3.0)
		EventBus.noise_emitted.emit(global_position, 7.0)  # 소리로 좀비를 꾈 수 있다


func _physics_process(delta: float) -> void:
	fuse_left -= delta
	_spark_left -= delta
	if _spark_left <= 0.0:
		_spark_left = SPARK_SEC
		Fx.burst("muzzle", global_transform * _tip)
	if fuse_left <= 0.0:
		set_physics_process(false)
		if only_shown:
			queue_free()
		else:
			_burn_out()


## 심지가 다 탔을 때.
func _burn_out() -> void:
	collision_layer = 0  # 자기 폭발에 밀리지 않게
	Blast.explode(self, global_position + Vector3.UP * 0.15, spec, null, thrower if is_instance_valid(thrower) else null)
	queue_free()

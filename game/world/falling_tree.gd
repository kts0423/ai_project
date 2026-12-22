## 베인 나무의 윗부분: 밑동을 축으로 물리 엔진(강체)이 쓰러뜨린다. 땅에 닿으면 큰 소리·먼지가 나고
## 밑에 있던 좀비·플레이어가 다친다. 잠시 뒤 땅속으로 가라앉으며 사라진다.
class_name FallingTree
extends RigidBody3D

signal landed

const LAYER_WORLD := 1
const LAYER_STRUCTURE := 16
const START_SPEED := 0.4  # 처음 미는 회전 속도(rad/s)
const RELEASE_ANGLE := deg_to_rad(68.0)  # 이만큼 기울면 밑동에서 떨어져 나간다
const LAND_ANGLE := deg_to_rad(35.0)  # 이보다 덜 기운 채 닿은 것은 착지로 치지 않는다
const LIE_SEC := 5.0
const SINK_SEC := 1.6
const MAX_SEC := 14.0
const CRUSH_RADIUS := 1.1
const CRUSH_ZOMBIE := 90.0
const CRUSH_PLAYER := 30.0
const NOISE := 28.0

var height := 6.0
var has_landed := false
var _hinge: HingeJoint3D
var _age := 0.0
var _land_age := -1.0
var _sinking := false


## parent 아래에 at(그루터기 윗면, 월드)에서 dir(수평)로 쓰러지는 나무를 만든다. mesh = 자른 윗부분, xform = 나무의 회전·크기.
static func spawn(parent: Node, mesh: Mesh, at: Vector3, basis_: Basis, dir: Vector3) -> FallingTree:
	var t := FallingTree.new()
	var scl := basis_.get_scale().x
	var mi := MeshInstance3D.new()
	mi.name = "Mesh"
	mi.mesh = mesh
	mi.scale = Vector3.ONE * scl
	t.add_child(mi)
	var box := mesh.get_aabb()
	t.height = box.end.y * scl
	t._add_shapes(scl)
	t.collision_layer = 0
	t.collision_mask = LAYER_WORLD | LAYER_STRUCTURE
	t.mass = 260.0
	t.center_of_mass_mode = RigidBody3D.CENTER_OF_MASS_MODE_CUSTOM
	t.center_of_mass = Vector3(0, t.height * 0.4, 0)
	t.angular_damp = 0.15
	t.linear_damp = 0.05
	t.contact_monitor = true
	t.max_contacts_reported = 6
	var pm := PhysicsMaterial.new()
	pm.friction = 0.9
	pm.bounce = 0.05
	t.physics_material_override = pm
	parent.add_child(t)
	t.global_transform = Transform3D(basis_.orthonormalized(), at)
	t._ignore_neighbours()
	t._pin(at, dir)
	t.body_entered.connect(t._on_body_entered)
	Sfx.play("tree_creak", at + Vector3.UP)
	return t


func _add_shapes(scl: float) -> void:
	var trunk := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.16 * scl
	cap.height = maxf(height * 0.85 - 0.5, cap.radius * 2.0 + 0.1)
	trunk.shape = cap
	trunk.position.y = 0.4 + cap.height * 0.5
	add_child(trunk)
	var crown := CollisionShape3D.new()
	var ball := SphereShape3D.new()
	ball.radius = clampf(height * 0.11, 0.4, 0.9)
	crown.shape = ball
	crown.position.y = height * 0.68
	add_child(crown)


## 옆 나무·바위에 걸려 공중에 멈추지 않게 자원 충돌은 무시한다.
func _ignore_neighbours() -> void:
	for n in get_tree().get_nodes_in_group("resource_nodes"):
		var r := n as ResourceNode
		if r != null and r.global_position.distance_to(global_position) < height + 3.0:
			add_collision_exception_with(r)


func _pin(at: Vector3, dir: Vector3) -> void:
	var axis := Vector3.UP.cross(dir).normalized()
	_hinge = HingeJoint3D.new()
	get_parent().add_child(_hinge)
	# 경첩 축은 관절의 Z
	_hinge.global_transform = Transform3D(Basis(dir.normalized(), Vector3.UP, dir.normalized().cross(Vector3.UP)).orthonormalized(), at)
	_hinge.node_a = _hinge.get_path_to(self)
	angular_velocity = axis * START_SPEED
	sleeping = false


## 곧게 선 방향에서 기운 각도(rad).
func tilt() -> float:
	return global_transform.basis.y.normalized().angle_to(Vector3.UP)


func _release() -> void:
	if _hinge != null:
		_hinge.queue_free()
		_hinge = null


func _physics_process(delta: float) -> void:
	_age += delta
	if _hinge != null and tilt() >= RELEASE_ANGLE:
		_release()
	if has_landed:
		_land_age += delta
	if not _sinking and (_land_age >= LIE_SEC or _age >= MAX_SEC):
		_sinking = true
		_release()
		freeze = true
		collision_mask = 0
		var tw := create_tween()
		tw.tween_property(self, "global_position:y", global_position.y - 1.6, SINK_SEC).set_ease(Tween.EASE_IN).set_trans(Tween.TRANS_QUAD)
		tw.tween_callback(queue_free)


func _exit_tree() -> void:
	if _hinge != null and is_instance_valid(_hinge):
		_hinge.queue_free()


func _on_body_entered(_body: Node) -> void:
	if has_landed or tilt() < LAND_ANGLE:
		return
	has_landed = true
	_land_age = 0.0
	_release()
	var up := global_transform.basis.y.normalized()
	for i in 3:
		Fx.burst("dust", global_position + up * height * (0.3 + 0.25 * i))
	Fx.burst("leaves", global_position + up * height * 0.7)
	Sfx.play("tree_thud", global_position + up * height * 0.5)
	EventBus.noise_emitted.emit(global_position + up * height * 0.5, NOISE)
	_crush.call_deferred()
	landed.emit()


## 줄기 밑에 깔린 몸(좀비·과학자)과 플레이어에게 피해.
func _crush() -> void:
	if not is_inside_tree():
		return
	var a := global_position
	var b := a + global_transform.basis.y.normalized() * height * 0.9
	for g: String in [Creature.GROUP, "player"]:
		for n in get_tree().get_nodes_in_group(g):
			var body := n as Node3D
			if body == null or not body.is_inside_tree():
				continue
			var c := body.global_position + Vector3.UP * 0.9
			var near := Geometry3D.get_closest_point_to_segment(c, a, b)
			if Vector2(near.x - c.x, near.z - c.z).length() > CRUSH_RADIUS or absf(near.y - c.y) > 1.6:
				continue
			if g == "player" and body.has_method("apply_damage"):
				body.apply_damage(CRUSH_PLAYER, false, false, "crush")
			elif g == Creature.GROUP and body.has_method("take_damage"):
				body.take_damage(CRUSH_ZOMBIE, null)

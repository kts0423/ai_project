## 쓰러지는 좀비의 물리 몸: 뼈대를 11개의 강체(몸통·머리·팔다리)로 바꿔 맞은 쪽으로 넘어지게 한다.
## 엔진의 PhysicalBone은 크기가 다른 뼈대(모델 배율)에서 어긋나므로, 강체는 월드에 따로 두고 매 프레임 뼈 자세만 옮겨 적는다.
## 멈추면 강체를 지우고 자세만 남긴다(시체는 더 이상 비용이 없다).
class_name Ragdoll
extends Node3D

const MASS := 70.0
const MAX_ACTIVE := 10
const MAX_ACTIVE_LOW := 5
const RANGE := 38.0  # 플레이어에서 이보다 멀면 쓰러지는 애니메이션으로 대신한다
const LIFE_SEC := 6.0
const SETTLE_SPEED := 0.12
const SETTLE_SEC := 0.5

## [뼈, 끝을 정하는 뼈("" = 머리처럼 위로), 부모(없으면 ""), 굵기(키 대비), 무게 몫, 꺾이는 각도(도)]
const PARTS := [
	["Body", "Torso", "", 0.115, 0.24, 0.0],
	["Torso", "Neck", "Body", 0.125, 0.22, 24.0],
	["Head", "", "Torso", 0.13, 0.1, 32.0],
	["UpperArm.L", "LowerArm.L", "Torso", 0.045, 0.045, 75.0],
	["LowerArm.L", "Middle1.L", "UpperArm.L", 0.04, 0.035, 50.0],
	["UpperArm.R", "LowerArm.R", "Torso", 0.045, 0.045, 75.0],
	["LowerArm.R", "Middle1.R", "UpperArm.R", 0.04, 0.035, 50.0],
	["UpperLeg.L", "LowerLeg.L", "Body", 0.06, 0.09, 50.0],
	["LowerLeg.L", "Foot.L", "UpperLeg.L", 0.05, 0.05, 45.0],
	["UpperLeg.R", "LowerLeg.R", "Body", 0.06, 0.09, 50.0],
	["LowerLeg.R", "Foot.R", "UpperLeg.R", 0.05, 0.05, 45.0],
]
## 뼈대에서 다른 뼈에 딸려 있지 않은 발(걷기 계산용)을 정강이에 붙인다
const FOLLOW := {"Foot.L": "LowerLeg.L", "Foot.R": "LowerLeg.R"}

static var enabled := true
static var active: Array[Ragdoll] = []

var skel: Skeleton3D
var bodies: Dictionary = {}  # 뼈 이름 -> RigidBody3D
var age := 0.0
var settled := false
var _bones: Dictionary = {}  # 뼈 이름 -> 번호
var _offsets: Dictionary = {}  # 뼈 이름 -> 강체 기준 뼈 자세
var _still := 0.0


static func limit() -> int:
	return MAX_ACTIVE_LOW if Settings.quality() == "low" else MAX_ACTIVE


## 지금 자세 그대로 강체로 바꾼다. 못 만들면(뼈대가 다름·자리 없음) null.
static func start(parent: Node, p_skel: Skeleton3D, height: float, velocity: Vector3, hit_pos: Vector3, impulse: Vector3) -> Ragdoll:
	if not enabled or active.size() >= limit() or not p_skel.is_inside_tree():
		return null
	for p: Array in PARTS:
		if p_skel.find_bone(p[0]) < 0 or (p[1] != "" and p_skel.find_bone(p[1]) < 0):
			return null
	var r := Ragdoll.new()
	r.skel = p_skel
	r.name = "Ragdoll"
	r.top_level = true
	parent.add_child(r)
	r.global_transform = Transform3D.IDENTITY
	r._build(height, velocity)
	r._hit(hit_pos, impulse)
	active.append(r)
	return r


func _build(height: float, velocity: Vector3) -> void:
	var to_world := skel.global_transform
	for p: Array in PARTS:
		var bname: String = p[0]
		var bone := skel.find_bone(bname)
		_bones[bname] = bone
		var bone_w := to_world * skel.get_bone_global_pose(bone)
		var a := bone_w.origin
		var b := a + bone_w.basis.y.normalized() * height * 0.2
		if p[1] != "":
			b = to_world * skel.get_bone_global_pose(skel.find_bone(p[1])).origin
		var radius: float = maxf(float(p[3]) * height, 0.03)
		var length := maxf(a.distance_to(b), radius)
		var y := (b - a).normalized() if a.distance_to(b) > 0.01 else Vector3.UP
		var x := y.cross(Vector3.FORWARD if absf(y.dot(Vector3.FORWARD)) < 0.9 else Vector3.RIGHT).normalized()
		var body := RigidBody3D.new()
		body.name = bname.replace(".", "_")
		body.collision_layer = Blast.LAYER_RAGDOLL
		body.collision_mask = 1 | 16
		body.mass = MASS * float(p[4]) * pow(height / 1.8, 2.0)
		body.linear_damp = 0.1
		body.angular_damp = 2.2
		body.continuous_cd = false
		var pm := PhysicsMaterial.new()
		pm.friction = 0.95
		body.physics_material_override = pm
		var cs := CollisionShape3D.new()
		if bname == "Head":
			var ball := SphereShape3D.new()
			ball.radius = radius
			cs.shape = ball
		else:
			var cap := CapsuleShape3D.new()
			cap.radius = radius
			cap.height = maxf(length + radius * 0.8, radius * 2.0 + 0.01)
			cs.shape = cap
		body.add_child(cs)
		add_child(body)
		body.global_transform = Transform3D(Basis(x, y, x.cross(y)), a + y * length * 0.5)
		body.linear_velocity = velocity
		bodies[bname] = body
		_offsets[bname] = body.global_transform.affine_inverse() * bone_w
		if p[2] != "":
			_join(bodies[p[2]], body, a, y, float(p[5]))
	for f: String in FOLLOW:
		var i := skel.find_bone(f)
		if i >= 0:
			_bones[f] = i
			_offsets[f] = (bodies[FOLLOW[f]] as RigidBody3D).global_transform.affine_inverse() * (to_world * skel.get_bone_global_pose(i))


func _join(a: RigidBody3D, b: RigidBody3D, at: Vector3, along: Vector3, swing_deg: float) -> void:
	var j := ConeTwistJoint3D.new()
	add_child(j)
	# 원뿔 축은 관절의 X
	var side := along.cross(Vector3.FORWARD if absf(along.dot(Vector3.FORWARD)) < 0.9 else Vector3.RIGHT).normalized()
	j.global_transform = Transform3D(Basis(along, side, along.cross(side)), at)
	j.set_param(ConeTwistJoint3D.PARAM_SWING_SPAN, deg_to_rad(swing_deg))
	j.set_param(ConeTwistJoint3D.PARAM_TWIST_SPAN, deg_to_rad(18.0))
	j.node_a = j.get_path_to(a)
	j.node_b = j.get_path_to(b)
	j.exclude_nodes_from_collision = true


## 맞은 곳에서 가장 가까운 부위에 충격을 준다. 몸 전체도 조금 같이 밀려 뼈마디만 튕기지 않는다.
func _hit(pos: Vector3, impulse: Vector3) -> void:
	if impulse.length() < 0.01:
		return
	var best: RigidBody3D = null
	var total := 0.0
	for n: String in bodies:
		var b: RigidBody3D = bodies[n]
		total += b.mass
		if best == null or b.global_position.distance_to(pos) < best.global_position.distance_to(pos):
			best = b
	for n: String in bodies:
		var b: RigidBody3D = bodies[n]
		b.apply_central_impulse(impulse * 0.75 * b.mass / total)
	best.apply_impulse(impulse * 0.25, (pos - best.global_position).limit_length(0.3))


func _physics_process(delta: float) -> void:
	if settled:
		return
	age += delta
	write_pose()
	var fastest := 0.0
	for n: String in bodies:
		fastest = maxf(fastest, (bodies[n] as RigidBody3D).linear_velocity.length())
	_still = _still + delta if fastest < SETTLE_SPEED else 0.0
	if age >= LIFE_SEC or (age > 0.8 and _still >= SETTLE_SEC):
		settle()


## 강체 자세를 뼈대에 옮겨 적는다(부모 뼈부터).
func write_pose() -> void:
	if skel == null or not is_instance_valid(skel) or not skel.is_inside_tree():
		return
	var inv := skel.global_transform.affine_inverse()
	for p: Array in PARTS:
		var n: String = p[0]
		skel.set_bone_global_pose(_bones[n], inv * ((bodies[n] as RigidBody3D).global_transform * (_offsets[n] as Transform3D)))
	for f: String in FOLLOW:
		if _bones.has(f):
			skel.set_bone_global_pose(_bones[f], inv * ((bodies[FOLLOW[f]] as RigidBody3D).global_transform * (_offsets[f] as Transform3D)))


## 지금 자세로 굳히고 강체를 지운다.
func settle() -> void:
	if settled:
		return
	write_pose()
	settled = true
	active.erase(self)
	for c in get_children():
		c.queue_free()
	bodies.clear()
	set_physics_process(false)


func center() -> Vector3:
	return (bodies["Body"] as RigidBody3D).global_position if bodies.has("Body") else skel.global_transform * skel.get_bone_global_pose(_bones["Body"]).origin


func _exit_tree() -> void:
	active.erase(self)

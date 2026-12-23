## 거대 굴착기의 버킷 바퀴: 시설이 도는 동안 돌며 흙을 퍼 올린다. 도는 바퀴에 닿으면 크게 다친다(좀비도).
## 원점 = 바퀴 가운데, 도는 축 = Z. 먼 풍경에서도 같은 노드가 돈다(그때는 충돌·소리 없음).
class_name BucketWheel
extends Node3D

const SPEED := 0.62  # 라디안/초
const RAMP := 0.35
const BUCKETS := 12
const HALF_W := 0.95
const HURT_SEC := 0.4
const HURT := 26.0

var facility := ""
var radius := 4.4
var speed := 0.0
var _wheel: MeshInstance3D
var _loop: AudioStreamPlayer3D
var _hurt_left := 0.0
var _near := false  # 땅 조각에 붙은 진짜 바퀴인가(먼 풍경이 아니라)

static var _meshes: Dictionary = {}


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	radius = float(spec["radius"])


func _ready() -> void:
	name = "BucketWheel"
	_near = not str(get_parent().name).begins_with("Landmark")
	_wheel = MeshInstance3D.new()
	_wheel.mesh = _mesh(radius)
	add_child(_wheel)
	if _near:
		var body := StaticBody3D.new()
		body.collision_layer = 1
		body.collision_mask = 0
		body.add_to_group("no_build")
		var cs := CollisionShape3D.new()
		var c := CylinderShape3D.new()
		c.radius = radius - 0.15
		c.height = HALF_W * 2.0
		cs.shape = c
		cs.rotation.x = PI * 0.5
		body.add_child(cs)
		add_child(body)
	EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
		if id == facility or id.is_empty():
			refresh())
	refresh()
	if running():
		speed = SPEED


func running() -> bool:
	var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
	return sys != null and sys.power(facility) != FacilitySystem.POWER_OFF


func refresh() -> void:
	var on := running()
	if on:
		set_process(true)
	elif speed <= 0.0:
		set_process(false)
	if not _near:
		return
	if on and _loop == null:
		_loop = Sfx.loop_at("excavator_dig", self)
		_loop.play()
	elif not on and _loop != null:
		_loop.queue_free()
		_loop = null


func _process(delta: float) -> void:
	speed = move_toward(speed, SPEED if running() else 0.0, RAMP * delta)
	if speed <= 0.0:
		set_process(false)
		return
	_wheel.rotation.z = fposmod(_wheel.rotation.z + speed * delta, TAU)
	_hurt_left -= delta
	if _near and _hurt_left <= 0.0 and speed > SPEED * 0.3:
		_hurt_left = HURT_SEC
		_grind()


## 바퀴에 닿은 플레이어와 좀비를 다치게 한다.
func _grind() -> void:
	var player := get_tree().get_first_node_in_group("player") as Player
	if player != null and not player.stats.dead and touches(player.global_position):
		player.apply_damage(HURT, true, false, "wheel")
	var sp := get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
	if sp == null or player == null or player.global_position.distance_to(global_position) > 90.0:
		return
	for z: Zombie in sp.get_active():
		if not z.is_dead() and touches(z.global_position):
			z.take_damage(HURT * 4.0, null)


## 발이 p에 있는 몸(키 1.8m)이 도는 바퀴에 닿는지.
func touches(p: Vector3) -> bool:
	var l := global_transform.affine_inverse() * p
	if absf(l.z) > HALF_W + 0.75:
		return false
	return Vector2(l.x, clampf(0.0, l.y, l.y + 1.8)).length() < radius + 0.65


## 바퀴 모양(테 둘, 살, 안쪽 원판, 버킷 12개): 정점 색 재질 하나.
static func _mesh(r: float) -> ArrayMesh:
	if _meshes.has(r):
		return _meshes[r]
	var s := FacilityShapes.new()
	var paint := MineShapes.PAINT
	var steel := Color(0.3, 0.29, 0.28)
	var turn := Basis(Vector3.RIGHT, PI * 0.5)  # 돌린 모양의 축을 Z로
	var rim := r - 1.05
	for e: float in [-1.0, 1.0]:
		var at := Transform3D(turn, Vector3(0, 0, e * (HALF_W - 0.22)))
		PlantShapes.lathe(s, at, [Vector2(rim - 0.45, -0.1), Vector2(rim, -0.1), Vector2(rim, 0.1), Vector2(rim - 0.45, 0.1), Vector2(rim - 0.45, -0.1)], 30, paint)
		PlantShapes.lathe(s, at, [Vector2(0, -0.12), Vector2(1.15, -0.12), Vector2(1.15, 0.12), Vector2(0, 0.12)], 16, paint.darkened(0.25))
	PlantShapes.drum(s, Transform3D(turn, Vector3(0, 0, -HALF_W - 0.2)), 0.6, HALF_W * 2.0 + 0.4, 14, steel)
	PlantShapes.lathe(s, Transform3D(turn, Vector3.ZERO), [Vector2(rim - 0.3, -HALF_W + 0.25), Vector2(rim - 0.05, 0), Vector2(rim - 0.3, HALF_W - 0.25)], 30, steel.darkened(0.2))
	for k in BUCKETS:
		var a := TAU * k / BUCKETS
		var out := Vector3(sin(a), cos(a), 0)
		var b := Basis(Vector3.BACK, -a)  # 버킷 기준: Y = 바깥, X = 도는 쪽
		for e: float in [-1.0, 1.0]:
			s._beam(out * 1.0 + Vector3(0, 0, e * (HALF_W - 0.22)), out * (rim - 0.2) + Vector3(0, 0, e * (HALF_W - 0.22)), 0.2, paint.darkened(0.1))
		var c := out * (r - 0.62)
		# 버킷: 뒤판·바닥·옆판과 이빨. 입은 도는 쪽(-X, 바퀴가 +Z 둘레로 돌 때 앞)으로 열린다
		s.deco(Vector3(0.14, 1.1, HALF_W * 2.0 - 0.1), c + b * Vector3(0.62, 0.0, 0), paint, b * Basis(Vector3.BACK, 0.22))
		s.deco(Vector3(1.25, 0.12, HALF_W * 2.0 - 0.1), c + b * Vector3(0.05, -0.45, 0), paint.darkened(0.15), b)
		s.deco(Vector3(0.9, 0.1, HALF_W * 2.0 - 0.1), c + b * Vector3(0.2, 0.5, 0), paint.darkened(0.08), b * Basis(Vector3.BACK, 0.3))
		for e: float in [-1.0, 1.0]:
			s.deco(Vector3(1.1, 1.0, 0.1), c + b * Vector3(0.1, 0.0, e * (HALF_W - 0.06)), paint.darkened(0.05), b)
		for i in 5:
			s.deco(Vector3(0.42, 0.12, 0.13), c + b * Vector3(-0.42, 0.52, (i - 2) * 0.38), steel.lightened(0.2), b * Basis(Vector3.BACK, 0.35))
	var data := s.finish("bucket_wheel", Transform3D())
	_meshes[r] = TerrainChunk.building_mesh(data)
	return _meshes[r]

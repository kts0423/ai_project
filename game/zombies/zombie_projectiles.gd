## 좀비가 던진 것(산성 침·돌)과 바닥에 남는 산성 웅덩이. ZombieSpawner가 하나 갖고, 노드는 재사용한다.
## 물리 몸체 없이 프레임마다 지나간 선분만 광선으로 확인한다. 날아가는 것이 없으면 처리도 멈춘다.
## 짧게 끝나는 것이라 저장하지 않는다.
class_name ZombieProjectiles
extends Node3D

const MASK := 1 | 4 | 16  # 지형·플레이어·건축물(다른 좀비는 지나간다)
const MAX_SHOTS := 16
const MAX_POOLS := 10
const MAX_FLIGHT_SEC := 4.0
const POOL_TICK_SEC := 0.5
const POOL_REACH_UP := 1.0  # 웅덩이에서 발이 이만큼 안에 있어야 닿은 것
const POOL_FADE_SEC := 0.8
const ACID := Color(0.55, 0.95, 0.15)
const PUDDLE := Color(0.3, 0.52, 0.08, 0.7)
const ROCK := Color(0.42, 0.39, 0.35)


class Shot:
	var node: MeshInstance3D
	var velocity := Vector3.ZERO
	var spec: Dictionary = {}
	var left := 0.0


class Pool:
	var node: MeshInstance3D
	var radius := 1.0
	var dps := 0.0
	var left := 0.0
	var base := Transform3D()


var _shots: Array[Shot] = []
var _pools: Array[Pool] = []
var _tick_left := 0.0
var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)
static var _materials: Dictionary = {}
static var _meshes: Dictionary = {}


func _ready() -> void:
	set_physics_process(false)


## from에서 target에 떨어지도록 던진다. 던진 속도, 자리가 모두 차서 던지지 않았으면 0.
func launch(from: Vector3, target: Vector3, spec: Dictionary) -> Vector3:
	var v := arc_velocity(from, target, float(spec.get("speed", 15.0)), _gravity)
	return v if send(from, v, spec) else Vector3.ZERO


## 이 속도로 던진다(손님의 화면은 방장이 알려 준 대로).
func send(from: Vector3, velocity: Vector3, spec: Dictionary) -> bool:
	var s := _free_shot()
	if s == null:
		return false
	s.spec = spec
	s.velocity = velocity
	s.left = MAX_FLIGHT_SEC
	var rock := str(spec.get("kind", "acid")) == "rock"
	s.node.mesh = _mesh("rock" if rock else "acid")
	s.node.material_override = _material(ROCK, 0.0) if rock else _material(ACID, 0.6)
	s.node.visible = true
	s.node.global_position = from
	set_physics_process(true)
	return true


## 옆으로 speed로 날아 target에 닿는 처음 속도.
static func arc_velocity(from: Vector3, target: Vector3, speed: float, gravity: float) -> Vector3:
	var to := target - from
	var flat := Vector3(to.x, 0.0, to.z)
	var t := maxf(flat.length() / maxf(speed, 0.1), 0.05)
	return flat / t + Vector3.UP * (to.y / t + 0.5 * gravity * t)


func shot_count() -> int:
	return _shots.filter(func(s: Shot) -> bool: return s.left > 0.0).size()


func pool_count() -> int:
	return _pools.filter(func(p: Pool) -> bool: return p.left > 0.0).size()


func clear() -> void:
	for s in _shots:
		_end_shot(s)
	for p in _pools:
		p.left = 0.0
		p.node.visible = false


func _physics_process(delta: float) -> void:
	var busy := false
	for s in _shots:
		if s.left > 0.0:
			busy = true
			_move_shot(s, delta)
	_tick_left -= delta
	var tick := _tick_left <= 0.0
	if tick:
		_tick_left = POOL_TICK_SEC
	var burnt := {}  # 웅덩이에 선 사람 -> 초당 피해. 겹친 웅덩이는 센 것 하나만
	for p in _pools:
		if p.left <= 0.0:
			continue
		busy = true
		p.left -= delta
		p.node.visible = p.left > 0.0
		if p.left < POOL_FADE_SEC and p.left > 0.0:  # 마르면서 줄어든다
			p.node.global_transform = p.base.scaled_local(Vector3.ONE * maxf(p.left / POOL_FADE_SEC, 0.05))
		for who in Players.all() if tick else []:
			if _stands_in(p, who):
				burnt[who] = maxf(burnt.get(who, 0.0), p.dps)
	for who: Player in burnt:
		if burnt[who] > 0.0:
			who.apply_damage(burnt[who] * POOL_TICK_SEC, false, false, "acid_pool")
	if not busy:
		set_physics_process(false)


func _move_shot(s: Shot, delta: float) -> void:
	s.left -= delta
	var from := s.node.global_position
	s.velocity.y -= _gravity * delta
	var to := from + s.velocity * delta
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, to, MASK))
	if not hit.is_empty():
		_impact(s, hit)
		_end_shot(s)
		return
	s.node.global_position = to
	if str(s.spec.get("kind", "acid")) == "rock":
		s.node.rotate_x(8.0 * delta)
	if s.left <= 0.0:
		_end_shot(s)


func _end_shot(s: Shot) -> void:
	s.left = 0.0
	s.node.visible = false


func _impact(s: Shot, hit: Dictionary) -> void:
	var spec := s.spec
	var normal: Vector3 = hit["normal"]
	var at: Vector3 = hit["position"] + normal * 0.1  # 맞은 면 바로 앞(벽 뒤 플레이어는 가려진다)
	var radius := float(spec.get("radius", 1.5))
	var rock := str(spec.get("kind", "acid")) == "rock"
	Sfx.play(str(spec.get("hit_sound", "hit_stone")), at)
	Fx.burst("debris" if rock else "acid", at, normal)
	if rock:
		Fx.burst("dust", at, normal)
	for who in Players.all():
		if hit["collider"] == who:
			who.apply_damage(float(spec.get("damage", 10.0)), false, false, "rock" if rock else "acid")  # 바로 맞으면 거리와 상관없이 온전히
		else:
			AreaHit.damage_player(who, at, radius, float(spec.get("damage", 10.0)), "rock" if rock else "acid")
	AreaHit.damage_structures(get_world_3d().direct_space_state, at, radius, float(spec.get("structure_damage", 0.0)))
	if spec.has("pool"):
		_spill(at, spec["pool"])


## 맞은 곳 바로 아래 땅·바닥에 웅덩이를 만든다.
func _spill(at: Vector3, spec: Dictionary) -> void:
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(at, at + Vector3.DOWN * 3.0, 1 | 16))
	if hit.is_empty() or hit["normal"].y < 0.5:
		return
	var p := _next_pool()
	p.radius = float(spec.get("radius", 1.5))
	p.dps = float(spec.get("dps", 5.0))
	p.left = float(spec.get("seconds", 4.0))
	var up: Vector3 = hit["normal"]
	var side := up.cross(Vector3.FORWARD).normalized()
	p.base = Transform3D(Basis(side * p.radius, up, side.cross(up) * p.radius), hit["position"] + up * 0.03)
	p.node.global_transform = p.base
	p.node.visible = true


func _stands_in(p: Pool, pl: Player) -> bool:
	if p.left <= 0.0:
		return false
	var to := pl.global_position - p.node.global_position
	return absf(to.y) <= POOL_REACH_UP and Vector2(to.x, to.z).length() <= p.radius


func _free_shot() -> Shot:
	for s in _shots:
		if s.left <= 0.0:
			return s
	if _shots.size() >= MAX_SHOTS:
		return null
	var s := Shot.new()
	s.node = _make_node()
	_shots.append(s)
	return s


## 빈 웅덩이, 없으면 새로, 다 찼으면 가장 먼저 마를 것.
func _next_pool() -> Pool:
	var oldest: Pool = null
	for p in _pools:
		if p.left <= 0.0:
			return p
		if oldest == null or p.left < oldest.left:
			oldest = p
	if _pools.size() >= MAX_POOLS:
		return oldest
	var p := Pool.new()
	p.node = _make_node()
	p.node.mesh = _mesh("pool")
	p.node.material_override = _material(PUDDLE, 0.25)
	_pools.append(p)
	return p


func _make_node() -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.top_level = true
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.visible = false
	add_child(mi)
	return mi


static func _mesh(kind: String) -> Mesh:
	if _meshes.has(kind):
		return _meshes[kind]
	var m: Mesh
	if kind == "pool":
		var c := CylinderMesh.new()
		c.top_radius = 1.0
		c.bottom_radius = 1.0
		c.height = 0.03
		c.radial_segments = 14
		c.rings = 1
		m = c
	else:
		var s := SphereMesh.new()
		s.radius = 0.32 if kind == "rock" else 0.14
		s.height = s.radius * (1.7 if kind == "rock" else 2.0)
		s.radial_segments = 6 if kind == "rock" else 8
		s.rings = 3 if kind == "rock" else 4
		m = s
	_meshes[kind] = m
	return m


static func _material(c: Color, glow: float) -> StandardMaterial3D:
	var key := c.to_html()
	if not _materials.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.roughness = 0.9
		if c.a < 1.0:
			m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		if glow > 0.0:
			m.emission_enabled = true
			m.emission = Color(c, 1.0)
			m.emission_energy_multiplier = glow
		_materials[key] = m
	return _materials[key]

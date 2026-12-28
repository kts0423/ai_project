## 날아가는 총알. 방아쇠 한 번에 나간 것(산탄이면 여러 발)을 함께 날린다.
## 강체 없이 물리 프레임마다 지나간 선분만 광선으로 보고, 무게로 떨어진다. 첫 프레임 몫은 쏘는 순간 바로 가므로 코앞의 것은 바로 맞는다.
## 무엇에 닿는지(trace)와 닿으면 어떻게 되는지(land)는 쏜 쪽이 정한다: 사람 CombatCommands, 과학자 ScientistRifle, 동료 SettlerArms.
## 총알의 빠르기는 data/items.json gun.speed(초속 m).
class_name BulletFlight
extends Node

const TICK := 1.0 / 60.0
const SHOW_MASK := 1 | 8 | 16 | ZombieHitbox.LAYER  # 보이기만 하는 총알이 멈추는 것
const SEEN_FROM := 2.5  # 총구 앞 이만큼부터 빛줄기가 보인다(m)
const JOIN := 25.0  # 총구에서 나온 빛줄기가 눈에서 나간 탄길과 이만큼 가서 만난다(m)
const MOST_SEEN := 4  # 산탄은 이만큼만 그린다
const WIDTH := 0.018
const PIXELS := 2.6  # 멀어도 화면에서 이만큼은 굵다

## 지금까지 쏜 수(점검용)
static var fired := 0
static var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)
static var _look: BoxMesh

var at: PackedVector3Array = []
var velocity: PackedVector3Array = []
var gone: PackedFloat32Array = []  # 날아간 거리. 끝난 것은 INF
var reach := 0.0
var shooter: Node3D
var _trace: Callable
var _land: Callable
var _aside := Vector3.ZERO  # 눈에서 총구까지
var _streaks: Array[MeshInstance3D] = []


## by가 쏜다. dirs = 탄마다 가는 쪽, trace(from, to) -> 맞은 것(없으면 {}), land(맞은 것들) = 한 프레임에 닿은 것을 모아 한 번.
static func fire(by: Node3D, from: Vector3, dirs: Array, speed: float, p_reach: float, muzzle: Vector3, trace: Callable, land: Callable) -> BulletFlight:
	var f := BulletFlight.new()
	f.shooter = by
	f.reach = p_reach
	f._trace = trace
	f._land = land
	f._aside = muzzle - from
	var carry := carried(by)
	for d: Vector3 in dirs:
		f.at.append(from)
		f.velocity.append(d * speed + carry)
		f.gone.append(0.0)
	fired += 1
	by.get_parent().add_child(f)
	f.step(TICK)
	return f


## 다른 컴퓨터에서 정해진 한 발을 보이기만 한다.
static func show(by: Node3D, from: Vector3, dir: Vector3, gun: Dictionary, p_reach: float, muzzle: Vector3) -> void:
	var skip: Array[RID] = []
	if by is CollisionObject3D:
		skip.append((by as CollisionObject3D).get_rid())
	var trace := func(a: Vector3, b: Vector3) -> Dictionary:
		return by.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(a, b, SHOW_MASK, skip))
	fire(by, from, [dir], float(gun["speed"]), p_reach, muzzle, trace, func(_hits: Array) -> void: pass)


func _physics_process(delta: float) -> void:
	step(delta)


func step(delta: float) -> void:
	if not is_instance_valid(shooter) or not shooter.is_inside_tree():
		_end()
		return
	var hits: Array = []
	var flying := false
	for i in at.size():
		if gone[i] == INF:
			_draw(i, Vector3.ZERO, 0.0)
			continue
		var way := velocity[i] * delta + Vector3.DOWN * 0.5 * _gravity * delta * delta
		var far := minf(way.length(), reach - gone[i])
		var from := at[i]
		var to := from + way.normalized() * far
		var hit: Dictionary = _trace.call(from, to)
		if not hit.is_empty():
			to = hit["position"]
			hits.append(hit)
		_draw(i, to, gone[i])
		at[i] = to
		velocity[i] += Vector3.DOWN * _gravity * delta
		gone[i] += far
		if not hit.is_empty() or gone[i] >= reach - 0.001:
			gone[i] = INF
		else:
			flying = true
	if not hits.is_empty():
		_land.call(hits)
	if not flying and not _streaks.any(func(s: MeshInstance3D) -> bool: return s.visible):
		_end()


func _end() -> void:
	set_physics_process(false)
	queue_free()


## 모두 닿았거나 다 날아갔는가.
func is_over() -> bool:
	return Array(gone).all(func(g: float) -> bool: return g == INF)


# ---------------------------------------------------------------- 겨냥 보정(사람이 아닌 것이 쏠 때)

## 떨어질 만큼 위를, 움직이는 만큼 앞을 겨눈 자리. pace = 쏘는 사람이 보기에 표적이 움직이는 빠르기.
static func lead(from: Vector3, mark: Vector3, pace: Vector3, speed: float) -> Vector3:
	var t := from.distance_to(mark) / speed
	for i in 2:
		t = from.distance_to(mark + pace * t) / speed
	return mark + pace * floorf(t / TICK) * TICK + Vector3.UP * 0.5 * _gravity * t * t


## 탄 것이나 움직이는 바닥(화물선·열차)의 빠르기. 총알이 물려받는다.
static func carried(body: Node3D) -> Vector3:
	if body is Player and ((body as Player).seat.mount != null or (body as Player).seat.driving != null):
		return (body as Player).seat.pace()
	return MovingFloor.pace_at(body.get_tree(), body.global_position)


## 표적의 빠르기. 뛰어오르내리는 것은 내다보지 않는다.
static func pace_of(body: Node3D) -> Vector3:
	var on := carried(body)
	if not body is CharacterBody3D or body is Player and (body as Player).seat.is_mounted():
		return on
	var own := (body as CharacterBody3D).velocity
	return on + Vector3(own.x, 0.0, own.z)


# ---------------------------------------------------------------- 모습

## 이번 프레임에 지나간 만큼의 빛줄기. to = 닿은 곳, before = 그 전까지 간 거리.
func _draw(i: int, to: Vector3, before: float) -> void:
	if i >= MOST_SEEN or not Fx.enabled:
		return
	if gone[i] == INF:
		if i < _streaks.size():
			_streaks[i].visible = false
		return
	while _streaks.size() <= i:
		_streaks.append(make_streak())
		add_child(_streaks.back())
	var len := at[i].distance_to(to)
	var dir := (to - at[i]) / maxf(len, 0.001)
	var from := at[i] + dir * clampf(SEEN_FROM - before, 0.0, len)
	from += _aside * maxf(0.0, 1.0 - maxf(before, SEEN_FROM) / JOIN)
	to += _aside * maxf(0.0, 1.0 - (before + len) / JOIN)
	place_streak(_streaks[i], from, to)


static func make_streak() -> MeshInstance3D:
	if _look == null:
		_look = BoxMesh.new()
		_look.size = Vector3.ONE
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.albedo_color = Color(1.0, 0.7, 0.3, 0.95)
		m.disable_fog = true  # 멀리 가도 안개에 묻히지 않게
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		_look.material = m
	var s := MeshInstance3D.new()
	s.mesh = _look
	s.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	s.visible = false
	return s


## 가까우면 제 굵기로, 멀면 화면에서 PIXELS만큼 굵게.
static func place_streak(s: MeshInstance3D, from: Vector3, to: Vector3) -> void:
	var len := from.distance_to(to)
	s.visible = len > 0.05
	if not s.visible:
		return
	var dir := (to - from) / len
	var width := WIDTH
	var cam := s.get_viewport().get_camera_3d()
	if cam != null:
		width = maxf(width, cam.global_position.distance_to(to) * tan(deg_to_rad(cam.fov) * 0.5) * 2.0 / s.get_viewport().get_visible_rect().size.y * PIXELS)
	s.global_transform = Transform3D(Basis.looking_at(dir, Vector3.UP if absf(dir.y) < 0.99 else Vector3.RIGHT).scaled_local(Vector3(width, width, len)), (from + to) * 0.5)

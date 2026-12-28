## 시점의 느낌: 걸음에 따른 흔들림·착지·충격·확대와 발소리.
class_name PlayerSight
extends RefCounted

var player: Player

## x = 오른쪽(+)/왼쪽(-), y = 앞(+)/뒤(-)
## 발소리 보폭(m)·착지 소리 기준 체공 시간
const STRIDE_WALK := 1.45
const STRIDE_SPRINT := 2.2
const LAND_SOUND_AIR_SEC := 0.35
var footsteps := 0
var _step_dist := 0.0
var air_time := 0.0
var base_fov := 75.0
const BOW_ZOOM := 0.8  # 다 당겼을 때 시야각 비율
var _was_scoped := false
var _stroke_left := 0.0
## 걸을 때 시점이 살짝 오르내림(설정에서 끌 수 있음). 무기도 함께 흔들린다.
var view_bob := true
const BOB_WALK := 0.024  # 걸음마다 눈높이가 내려갔다 오르는 폭(m)
const BOB_RUN := 0.055
const RUN_FOV := 1.06  # 전력으로 달릴 때 시야각 비율
var bob_offset := 0.0
var _bob := Vector2.ZERO  # 부드럽게 따라가는 걸음 흔들림(좌우, 위아래)
var _roll := 0.0
var _run := 0.0  # 달리는 정도 0~1
var jolt := HandSway.Spring.new(170.0, 16.0)  ## 휘두르고 맞히고 쏠 때 시점이 받는 힘(라디안)
var land_dip := 0.0  # 착지 때 시점이 내려앉은 정도(m)
var shake := 0.0  # 폭발 등의 흔들림 1 → 0


func _init(p: Player) -> void:
	player = p


## 가까운 폭발에 시점이 흔들린다.
func feel_blast(center: Vector3, r: float) -> void:
	shake = maxf(shake, clampf(1.3 - player.global_position.distance_to(center) / (r * 4.0), 0.0, 1.0))


## 발소리: 걸은 거리만큼(달리면 보폭이 넓고 소리가 크다), 높이서 떨어지면 착지 소리.
func update_footsteps(delta: float) -> void:
	if player.water.swimming:
		air_time = 0.0
		if Vector2(player.velocity.x, player.velocity.z).length() > 0.6:
			_stroke_left -= delta
			if _stroke_left <= 0.0:
				_stroke_left = 0.7 if player.is_sprinting else 1.05
				player.hear("swim", 1.0 if player.is_sprinting else -2.0)
		return
	if player.ladder.on:
		air_time = 0.0
		return
	if not player.is_on_floor():
		air_time += delta
		return
	if air_time > LAND_SOUND_AIR_SEC:
		player.hear(Footing.sound(player), 4.0)
		footsteps += 1
	air_time = 0.0
	var hv := Vector2(player.velocity.x, player.velocity.z).length()
	if hv < 0.5:
		return
	_step_dist += hv * delta
	var stride := STRIDE_SPRINT if player.is_sprinting else STRIDE_WALK
	if _step_dist >= stride:
		_step_dist = fmod(_step_dist, stride)
		player.hear(Footing.sound(player), 3.0 if player.is_sprinting else (-9.0 if player.is_crouching else 0.0))
		footsteps += 1


## 지금 걸음의 위상(걸음 수): 정수 = 발이 땅에 닿고 발소리가 난 순간. 짝수·홀수로 왼발과 오른발을 가른다.
func stride() -> float:
	return float(footsteps % 2) + clampf(_step_dist / (STRIDE_SPRINT if player.is_sprinting else STRIDE_WALK), 0.0, 1.0)


## 시점 흔들림: 발이 닿을 때 가장 낮고 두 걸음에 한 번 좌우로 오간다. 멈추면 제자리로 부드럽게. 손도 같은 걸음을 따른다.
func update_view_bob(delta: float) -> void:
	var on_foot := player.is_on_floor() or player.water.swimming
	var hv := Vector2(player.velocity.x, player.velocity.z).length() if player.is_on_floor() else 0.0
	_run = lerpf(_run, 1.0 if player.is_sprinting and hv > 3.0 else 0.0, 1.0 - exp(-7.0 * delta))
	var at := stride()
	var goal := Vector2.ZERO
	var roll := 0.0
	if view_bob and hv > 0.5:
		var size := lerpf(BOB_WALK, BOB_RUN, _run) * clampf(hv / player.walk_speed, 0.0, 1.0)
		goal = Vector2(sin(at * PI) * size * 0.4, -(0.5 + 0.5 * cos(at * TAU)) * size)
		roll = -sin(at * PI) * lerpf(0.0025, 0.008, _run)
	var follow := 1.0 - exp(-(26.0 if hv > 0.5 else 9.0) * delta)
	_bob = _bob.lerp(goal, follow)
	_roll = lerpf(_roll, roll, follow)
	if goal == Vector2.ZERO and _bob.length() < 0.0002:
		_bob = Vector2.ZERO
		_roll = 0.0
	bob_offset = _bob.y
	land_dip = move_toward(land_dip, 0.0, delta * (0.5 + land_dip * 5.0))
	shake = move_toward(shake, 0.0, delta * 1.6)
	jolt.step(delta)
	var dip := land_dip if view_bob else 0.0
	player.camera.position = player.camera_base + Vector3(_bob.x, bob_offset - dip, 0)
	var k := shake * shake * 0.09 if view_bob else 0.0
	player.camera.h_offset = randf_range(-k, k)
	player.camera.v_offset = randf_range(-k, k)
	_move_hands(hv, at, on_foot)


## 손에 걸음과 몸의 움직임을 알린다(ViewModel이 매 프레임 흔들림으로 바꾼다).
func _move_hands(speed: float, at: float, on_foot: bool) -> void:
	var vm := player.view_model
	vm.set_bob(Vector3.ZERO)
	vm.pace = speed if not player.is_crouching else speed * 0.8
	vm.sprinting = player.is_sprinting and speed > 3.0
	vm.sway.stride = at
	vm.sway.amount = float(view_bob)
	vm.sway.breath = float(player.use_device_input)
	vm.side_pace = player.velocity.dot(player.global_basis.x) if on_foot else 0.0
	vm.rise = player.velocity.y if not on_foot and not player.ladder.on else 0.0


## 활을 당기거나 총을 겨눈 만큼 시야각을 좁히고, 손떨림만큼 시점을 흔든다. 조준경은 눈을 대고 뗄 때 바로 바뀐다.
func update_zoom(delta: float) -> void:
	var goal := lerpf(1.0, BOW_ZOOM, smoothstep(0.3, 1.0, player.arms.bow_draw)) * base_fov
	if player.aiming.amount > 0.0:
		goal = player.aiming.fov(base_fov, player.arms.aim_spec())
	elif view_bob:
		goal *= lerpf(1.0, RUN_FOV, _run)
	var scoped := is_scoped()
	player.camera.fov = goal if scoped or _was_scoped else lerpf(player.camera.fov, goal, 1.0 - exp(-12.0 * delta))
	_was_scoped = scoped
	var hit := jolt.x if view_bob else Vector3.ZERO
	player.camera.rotation = Vector3(player.aiming.sway.y + hit.x, player.aiming.sway.x + hit.y, _roll + hit.z)
	if player.seat.driving != null:  # 비탈에서는 차와 함께 시야도 기운다
		var seat := player.head.global_transform.basis.orthonormalized()
		player.camera.basis = seat.inverse() * player.seat.driving.tilt() * seat


## 조준경을 들여다보고 있는가.
func is_scoped() -> bool:
	return player.aiming.is_scoped(player.arms.aim_spec())


## 확대해 볼 때는 같은 손놀림에 화면이 같은 만큼 움직이게 시점을 천천히 돌린다.
func look_scale() -> float:
	return tan(deg_to_rad(player.camera.fov) * 0.5) / tan(deg_to_rad(base_fov) * 0.5) if player.aiming.amount > 0.0 else 1.0


## 휘두른 것이 닿은 느낌: 맞으면 시점이 짧게 튄다. 헛치면 휘두른 쪽으로 살짝 쏠린다.
func feel_strike(hit: bool) -> void:
	var way := -1.0 if player.view_model.swing.turn % 2 == 1 else 1.0
	jolt.push(Vector3(-0.16, randf_range(-0.05, 0.05), 0.22 * way) if hit else Vector3(-0.05, 0.05 * way, 0.16 * way))


## 화면 흔들기(0~1, 이미 더 세게 흔들리면 그대로).
func add_shake(amount: float) -> void:
	shake = maxf(shake, amount)

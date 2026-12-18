## 1인칭 플레이어. 이동·달리기·점프·시점·상호작용·근접 공격·생존 수치.
## 테스트와 향후 네트워크 입력을 위해 장치 입력을 끄고 move_input 등으로 직접 조종할 수 있다.
class_name Player
extends CharacterBody3D

const PERSIST_KEY := "player"
const FALL_RESPAWN_Y := -50.0
const PITCH_LIMIT := deg_to_rad(89.0)
## 이 높이까지의 턱(토대 가장자리, 계단 한 칸)은 걸어서 오른다.
const STEP_HEIGHT := 0.45
const STEP_FORWARD := 0.3
const FISTS := {"damage": 8.0, "range": 1.7, "cooldown": 0.5, "stamina": 5.0, "noise": 3.0}

@export var walk_speed := 4.5
@export var sprint_speed := 7.5
@export var jump_velocity := 4.8
@export var ground_accel := 14.0
@export var air_accel := 3.0
const BASE_MOUSE_SENSITIVITY := 0.0025
@export var mouse_sensitivity := BASE_MOUSE_SENSITIVITY
@export var inventory_slots := 24

## false면 키보드·마우스를 읽지 않고 아래 값만 쓴다(테스트, 원격 입력용).
@export var use_device_input := true
## x = 오른쪽(+)/왼쪽(-), y = 앞(+)/뒤(-)
## 발소리 보폭(m)·착지 소리 기준 체공 시간
const STRIDE_WALK := 2.0
const STRIDE_SPRINT := 2.8
const LAND_SOUND_AIR_SEC := 0.35
var footsteps := 0
var _step_dist := 0.0
var _air_time := 0.0
var move_input := Vector2.ZERO
var sprint_input := false

var inventory: Inventory
var stats: SurvivalStats
var spawn_position := Vector3.ZERO
var build: BuildMode
## 장착한 무기·도구 아이템 id. 빈 문자열이면 맨손.
var equipped_id := ""
var attack_cooldown_left := 0.0
var is_sprinting := false

var _jump_requested := false
var _ui_blocking := false
var _focused: Variant = null
var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)

@onready var head: Node3D = $Head
@onready var camera: Camera3D = $Head/Camera3D
@onready var interact_ray: RayCast3D = $Head/Camera3D/InteractRay
@onready var weapon_view: MeshInstance3D = $Head/Camera3D/WeaponView
var _weapon_box_mesh: Mesh = null  # 모델이 없는 무기용 기본 막대

## 걸을 때 시점이 살짝 오르내림(설정에서 끌 수 있음). 무기도 함께 흔들린다.
var view_bob := true
const BOB_AMOUNT := 0.035
var bob_offset := 0.0
var _bob_phase := 0.0
var _camera_base: Vector3
var _weapon_base: Transform3D


func _ready() -> void:
	add_to_group("player")
	add_to_group("persist")
	spawn_position = global_position
	inventory = Inventory.new(inventory_slots, ItemDB)
	inventory.changed.connect(_on_inventory_changed)
	stats = SurvivalStats.new()
	stats.died.connect(_on_died)
	interact_ray.add_exception(self)
	EventBus.ui_blocking_changed.connect(func(b: bool) -> void: _ui_blocking = b)
	build = BuildMode.new()
	build.name = "BuildMode"
	add_child(build)
	_camera_base = camera.position
	Settings.changed.connect(apply_settings)
	apply_settings()
	_weapon_base = weapon_view.transform if weapon_view != null else Transform3D()
	_update_weapon_view()


func _unhandled_input(event: InputEvent) -> void:
	if not use_device_input:
		return
	if event.is_action_pressed("respawn") and stats.dead:
		respawn_after_death()
		return
	if _ui_blocking or stats.dead:
		return
	if event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		var rel: Vector2 = event.screen_relative
		rotate_look(-rel.x * mouse_sensitivity, -rel.y * mouse_sensitivity)
	elif event.is_action_pressed("interact"):
		try_interact()
	elif event.is_action_pressed("attack") and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED and not build.active:
		try_attack()


func _physics_process(delta: float) -> void:
	var input_dir := move_input
	var sprint_wanted := sprint_input
	if use_device_input:
		if _ui_blocking or stats.dead:
			input_dir = Vector2.ZERO
			sprint_wanted = false
		else:
			input_dir = Input.get_vector("move_left", "move_right", "move_back", "move_forward")
			sprint_wanted = Input.is_action_pressed("sprint")
			if Input.is_action_just_pressed("jump"):
				_jump_requested = true
	if stats.dead:
		input_dir = Vector2.ZERO
		sprint_wanted = false
		_jump_requested = false

	attack_cooldown_left = maxf(0.0, attack_cooldown_left - delta)

	if not is_on_floor():
		velocity.y -= _gravity * delta
	if _jump_requested and is_on_floor() and stats.spend_stamina(stats.jump_cost()):
		velocity.y = jump_velocity
	_jump_requested = false

	# 달리기: 앞으로 갈 때만, 시작에는 최소 스태미나 필요, 0이 되면 멈춤
	var forward := input_dir.y > 0.0
	if sprint_wanted and forward:
		is_sprinting = stats.can_keep_sprinting() if is_sprinting else stats.can_start_sprint()
	else:
		is_sprinting = false

	var dir := (transform.basis * Vector3(input_dir.x, 0.0, -input_dir.y))
	dir.y = 0.0
	if dir.length() > 1.0:
		dir = dir.normalized()
	var speed := (sprint_speed if is_sprinting else walk_speed) * stats.speed_multiplier()
	var accel := ground_accel if is_on_floor() else air_accel
	var t := clampf(accel * delta, 0.0, 1.0)
	velocity.x = lerpf(velocity.x, dir.x * speed, t)
	velocity.z = lerpf(velocity.z, dir.z * speed, t)

	if is_on_floor() and dir.length() > 0.1:
		try_step_up(Vector3(velocity.x, 0.0, velocity.z) * delta)
	move_and_slide()
	_update_footsteps(delta)
	_update_view_bob(delta)

	var moving := Vector2(velocity.x, velocity.z).length() > 0.5
	stats.tick(delta, is_sprinting and moving, WorldTime.ambient_temperature(), WorldTime.is_wet() and not is_sheltered())

	if global_position.y < FALL_RESPAWN_Y:
		respawn()
	_update_focus()


## 발소리: 걸은 거리만큼(달리면 보폭이 넓고 소리가 크다), 높이서 떨어지면 착지 소리.
func _update_footsteps(delta: float) -> void:
	if not is_on_floor():
		_air_time += delta
		return
	if _air_time > LAND_SOUND_AIR_SEC:
		Sfx.play_ui("step", 4.0)
		footsteps += 1
	_air_time = 0.0
	var hv := Vector2(velocity.x, velocity.z).length()
	if hv < 0.5:
		return
	_step_dist += hv * delta
	var stride := STRIDE_SPRINT if is_sprinting else STRIDE_WALK
	if _step_dist >= stride:
		_step_dist -= stride
		Sfx.play_ui("step", 3.0 if is_sprinting else 0.0)
		footsteps += 1


## 설정 반영: 마우스 감도(기본값 × 배율), 시점 흔들림.
func apply_settings() -> void:
	mouse_sensitivity = BASE_MOUSE_SENSITIVITY * float(Settings.get_value("mouse_sensitivity"))
	view_bob = bool(Settings.get_value("view_bob"))


## 시점 흔들림: 걸음마다 한 번 내려갔다 올라온다. 멈추면 제자리로 부드럽게.
func _update_view_bob(delta: float) -> void:
	var hv := Vector2(velocity.x, velocity.z).length() if is_on_floor() else 0.0
	var target := 0.0
	if view_bob and hv > 0.5:
		_bob_phase = fmod(_bob_phase + hv * delta * PI / STRIDE_WALK, TAU)
		target = -absf(sin(_bob_phase)) * BOB_AMOUNT * clampf(hv / walk_speed, 0.0, 1.5)
	else:
		_bob_phase = 0.0
	bob_offset = target if target != 0.0 else move_toward(bob_offset, 0.0, delta * 0.3)
	camera.position = _camera_base + Vector3(0, bob_offset, 0)
	if weapon_view != null:
		weapon_view.transform.origin = _weapon_base.origin + Vector3(sin(_bob_phase) * 0.012 * float(view_bob), bob_offset * 0.5, 0)


## 앞이 낮은 턱으로 막혀 있으면 그 위로 올라선다. 올라섰으면 true.
## 순서: 앞으로 막히는지 → 턱 높이만큼 올려도 막히는지 → 올린 채 앞으로 간 뒤 아래로 내려 디딜 곳 찾기.
func try_step_up(motion: Vector3) -> bool:
	if motion.length() < 0.0001:
		return false
	var xf := global_transform
	var block := KinematicCollision3D.new()
	if not test_move(xf, motion, block):
		return false
	# 걸을 수 있는 경사면에 닿은 것이면 턱이 아니다(경사는 move_and_slide가 처리)
	if block.get_normal().y >= cos(floor_max_angle) - 0.01:
		return false
	var up := Vector3.UP * STEP_HEIGHT
	if test_move(xf, up):
		return false
	var raised := xf.translated(up)
	# 캡슐 밑면이 둥글어서 턱 모서리에 걸치지 않도록 최소 0.3m는 앞으로 옮겨 디딘다
	var fwd := motion if motion.length() >= STEP_FORWARD else motion.normalized() * STEP_FORWARD
	if test_move(raised, fwd):
		return false
	var ahead := raised.translated(fwd)
	var col := KinematicCollision3D.new()
	if not test_move(ahead, -up, col):
		return false
	if col.get_normal().y < cos(floor_max_angle):
		return false
	var landing := ahead.origin + col.get_travel()
	if landing.y - xf.origin.y < 0.02:
		return false
	global_position = landing
	return true


## 다음 물리 프레임에 바닥에 있으면 점프한다(스태미나 필요).
func request_jump() -> void:
	_jump_requested = true


## yaw는 몸통(좌우), pitch는 머리(상하). 단위는 라디안.
func rotate_look(yaw_delta: float, pitch_delta: float) -> void:
	rotate_y(yaw_delta)
	head.rotation.x = clampf(head.rotation.x + pitch_delta, -PITCH_LIMIT, PITCH_LIMIT)


func get_eye_position() -> Vector3:
	return camera.global_position


func get_aim_direction() -> Vector3:
	return -camera.global_transform.basis.z


func get_focused() -> Object:
	if _focused != null and is_instance_valid(_focused):
		return _focused
	return null


## 바라보는 대상과 상호작용. 대상이 있었으면 true.
func try_interact() -> bool:
	if stats.dead:
		return false
	var target := get_focused()
	if target == null:
		return false
	target.interact(self)
	interact_ray.force_raycast_update()
	_update_focus()
	return true


## 근접 공격. 결과 Dictionary(attacked, hit, target, damage).
func try_attack() -> Dictionary:
	var result := GameCommands.request_melee(self)
	if result.get("attacked", false):
		_play_swing()
		Sfx.play_ui("swing")
	return result


func get_weapon_stats() -> Dictionary:
	var w := ItemDB.get_weapon(equipped_id) if not equipped_id.is_empty() else {}
	return w if not w.is_empty() else FISTS


func get_harvest_multiplier() -> int:
	if equipped_id.is_empty():
		return 1
	return int(ItemDB.get_tool(equipped_id).get("harvest_multiplier", 1))


## 장착 상태 직접 설정(검증은 GameCommands.request_equip에서).
func set_equipped(item_id: String) -> void:
	if equipped_id == item_id:
		return
	equipped_id = item_id
	_update_weapon_view()
	EventBus.equipped_changed.emit(equipped_id)


## 받은 피해 처리. bleed = 출혈 유발 여부(확률 판정은 공격자 쪽).
func apply_damage(amount: float, bleed := false) -> void:
	if stats.dead:
		return
	stats.take_damage(amount, bleed)
	EventBus.player_damaged.emit(amount)


## 머리 위에 막는 것이 있으면 비를 피한다(Phase 4 건축 지붕도 같은 방식으로 인정).
func is_sheltered() -> bool:
	var from := global_position + Vector3.UP * 1.0
	var q := PhysicsRayQueryParameters3D.create(from, from + Vector3.UP * 30.0, 1 | 16, [get_rid()])
	return not get_world_3d().direct_space_state.intersect_ray(q).is_empty()


func respawn() -> void:
	global_position = spawn_position
	velocity = Vector3.ZERO


## 사망 후 부활: 시작 위치에서 수치 초기화. 인벤토리는 유지(Phase 2 기준, 이후 규칙 결정).
func respawn_after_death() -> void:
	stats.reset()
	respawn()
	EventBus.player_respawned.emit()


func _on_died() -> void:
	is_sprinting = false
	EventBus.player_died.emit()


func _on_inventory_changed() -> void:
	if not equipped_id.is_empty() and inventory.count_item(equipped_id) == 0:
		set_equipped("")
	EventBus.inventory_changed.emit(inventory)


func _update_weapon_view() -> void:
	if weapon_view == null:
		return
	weapon_view.visible = not equipped_id.is_empty()
	if _weapon_box_mesh == null:
		_weapon_box_mesh = weapon_view.mesh
	for c in weapon_view.get_children():
		if c.name.begins_with("Held"):
			c.free()
	if not weapon_view.visible:
		return
	var parts := ModelLibrary.held_parts(equipped_id)
	if parts.is_empty():
		# 모델이 없는 물건은 색칠한 막대로 표시
		weapon_view.mesh = _weapon_box_mesh
		var mat := StandardMaterial3D.new()
		mat.albedo_color = ItemDB.get_color(equipped_id)
		weapon_view.material_override = mat
		return
	weapon_view.mesh = null
	weapon_view.material_override = null
	for i in parts.size():
		var mi := MeshInstance3D.new()
		mi.name = "Held%d" % i
		mi.mesh = parts[i]["mesh"]
		mi.material_override = parts[i].get("material")
		mi.transform = parts[i]["xform"]
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		weapon_view.add_child(mi)


func _play_swing() -> void:
	if weapon_view == null or not weapon_view.visible:
		return
	var tw := create_tween()
	tw.tween_property(weapon_view, "rotation:x", -1.1, 0.08)
	tw.tween_property(weapon_view, "rotation:x", 0.0, 0.18)


func _update_focus() -> void:
	var target: Object = null
	if interact_ray.is_colliding():
		var c := interact_ray.get_collider()
		if c != null and c.has_method("interact") and c.has_method("get_interaction_prompt"):
			if not c.has_method("can_interact") or c.can_interact():
				target = c
	var prev := get_focused()
	if target != prev or (_focused != null and prev == null):
		_focused = target
		EventBus.interaction_focus_changed.emit(target.get_interaction_prompt() if target != null else "")


# --- 저장 ---
func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var p := global_position
	return {
		"position": [p.x, p.y, p.z],
		"yaw": rotation.y,
		"pitch": head.rotation.x,
		"inventory": inventory.to_dict(),
		"stats": stats.to_dict(),
		"equipped": equipped_id,
	}


func load_state(data: Dictionary) -> void:
	var pos: Variant = data.get("position")
	if typeof(pos) == TYPE_ARRAY and pos.size() == 3:
		global_position = Vector3(float(pos[0]), float(pos[1]), float(pos[2]))
	rotation.y = float(data.get("yaw", rotation.y))
	head.rotation.x = clampf(float(data.get("pitch", 0.0)), -PITCH_LIMIT, PITCH_LIMIT)
	velocity = Vector3.ZERO
	if typeof(data.get("inventory")) == TYPE_DICTIONARY:
		var dropped := inventory.from_dict(data["inventory"])
		if dropped > 0:
			push_warning("세이브의 아이템 %d건을 복원하지 못함(정의 없음 또는 한도 초과)" % dropped)
	if typeof(data.get("stats")) == TYPE_DICTIONARY:
		stats.from_dict(data["stats"])
	else:
		stats.reset()
	var eq := str(data.get("equipped", ""))
	set_equipped(eq if inventory.count_item(eq) > 0 else "")
	_update_focus()

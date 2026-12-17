## 1인칭 플레이어. 이동·달리기·점프·시점·상호작용.
## 테스트와 향후 네트워크 입력을 위해 장치 입력을 끄고 move_input 등으로 직접 조종할 수 있다.
class_name Player
extends CharacterBody3D

const PERSIST_KEY := "player"
const FALL_RESPAWN_Y := -50.0
const PITCH_LIMIT := deg_to_rad(89.0)

@export var walk_speed := 4.5
@export var sprint_speed := 7.5
@export var jump_velocity := 4.8
@export var ground_accel := 14.0
@export var air_accel := 3.0
@export var mouse_sensitivity := 0.0025
@export var inventory_slots := 24

## false면 키보드·마우스를 읽지 않고 아래 값만 쓴다(테스트, 원격 입력용).
@export var use_device_input := true
## x = 오른쪽(+)/왼쪽(-), y = 앞(+)/뒤(-)
var move_input := Vector2.ZERO
var sprint_input := false

var inventory: Inventory
var spawn_position := Vector3.ZERO

var _jump_requested := false
var _ui_blocking := false
var _focused: Variant = null
var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)

@onready var head: Node3D = $Head
@onready var camera: Camera3D = $Head/Camera3D
@onready var interact_ray: RayCast3D = $Head/Camera3D/InteractRay


func _ready() -> void:
	add_to_group("player")
	add_to_group("persist")
	spawn_position = global_position
	inventory = Inventory.new(inventory_slots, ItemDB)
	inventory.changed.connect(func() -> void: EventBus.inventory_changed.emit(inventory))
	interact_ray.add_exception(self)
	EventBus.ui_blocking_changed.connect(func(b: bool) -> void: _ui_blocking = b)


func _unhandled_input(event: InputEvent) -> void:
	if not use_device_input or _ui_blocking:
		return
	if event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		var rel: Vector2 = event.screen_relative
		rotate_look(-rel.x * mouse_sensitivity, -rel.y * mouse_sensitivity)
	elif event.is_action_pressed("interact"):
		try_interact()


func _physics_process(delta: float) -> void:
	var input_dir := move_input
	var sprinting := sprint_input
	if use_device_input:
		if _ui_blocking:
			input_dir = Vector2.ZERO
			sprinting = false
		else:
			input_dir = Input.get_vector("move_left", "move_right", "move_back", "move_forward")
			sprinting = Input.is_action_pressed("sprint")
			if Input.is_action_just_pressed("jump"):
				_jump_requested = true

	if not is_on_floor():
		velocity.y -= _gravity * delta
	if _jump_requested and is_on_floor():
		velocity.y = jump_velocity
	_jump_requested = false

	var dir := (transform.basis * Vector3(input_dir.x, 0.0, -input_dir.y))
	dir.y = 0.0
	if dir.length() > 1.0:
		dir = dir.normalized()
	var speed := sprint_speed if (sprinting and input_dir.y > 0.0) else walk_speed
	var accel := ground_accel if is_on_floor() else air_accel
	var t := clampf(accel * delta, 0.0, 1.0)
	velocity.x = lerpf(velocity.x, dir.x * speed, t)
	velocity.z = lerpf(velocity.z, dir.z * speed, t)

	move_and_slide()

	if global_position.y < FALL_RESPAWN_Y:
		respawn()
	_update_focus()


## 다음 물리 프레임에 바닥에 있으면 점프한다.
func request_jump() -> void:
	_jump_requested = true


## yaw는 몸통(좌우), pitch는 머리(상하). 단위는 라디안.
func rotate_look(yaw_delta: float, pitch_delta: float) -> void:
	rotate_y(yaw_delta)
	head.rotation.x = clampf(head.rotation.x + pitch_delta, -PITCH_LIMIT, PITCH_LIMIT)


func get_eye_position() -> Vector3:
	return camera.global_position


func get_focused() -> Object:
	if _focused != null and is_instance_valid(_focused):
		return _focused
	return null


## 바라보는 대상과 상호작용. 대상이 있었으면 true.
func try_interact() -> bool:
	var target := get_focused()
	if target == null:
		return false
	target.interact(self)
	interact_ray.force_raycast_update()
	_update_focus()
	return true


func respawn() -> void:
	global_position = spawn_position
	velocity = Vector3.ZERO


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
	_update_focus()

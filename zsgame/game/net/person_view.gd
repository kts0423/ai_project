## 다른 사람의 모습: 사람 모델에 이름표·든 물건·발소리·손전등 빛. 규칙은 없고 PersonPose가 시키는 대로만 보인다.
class_name PersonView
extends Node3D

const ANIM_DISTANCE := 75.0
const SHADOW_DISTANCE := 22.0
const WALK_REF := 1.5  # 동작 1배속일 때의 속도(m/s)
const RUN_REF := 3.6
const STRIDE_WALK := 1.7
const STRIDE_RUN := 2.4
const NAME_NEAR := 25.0  # 여기부터 이름표가 옅어지기 시작해
const NAME_FAR := 90.0  # 여기서 사라진다

var person_name := ""
var speed := 0.0
var swings := 0  ## 휘두르거나 쏜 것을 보인 수(점검용)
var steps := 0

var _look := ""
var _color := Color.WHITE
var _model: Node3D
var _mesh: MeshInstance3D
var _anim: AnimationPlayer
var _skel: Skeleton3D
var _label := Label3D.new()
var _lamp := SpotLight3D.new()
var _flash := OmniLight3D.new()
var _flash_left := 0.0
var _held: Dictionary = {}  # 물건 -> 손에 든 모델(없으면 null)
var _in_hand := ""
var _act := -1
var _pitch := 0.0
var _layer: BodyLayer
var _dead := false
var _was := Vector3.INF
var _step_left := STRIDE_WALK
var _dt := 0.0
var _tick := 0


func _init(p_name: String, look: String, color: Color) -> void:
	person_name = p_name
	name = "PersonView"
	_look = look
	_color = color


func _ready() -> void:
	var ch := SurvivorDB.character(_look)
	var m := People.make(str(ch.get("model", "")), float(ch.get("height", 1.8)))
	if not m.is_empty():
		_model = m["root"]
		add_child(_model)
		_mesh = m["mesh"]
		_anim = m["player"]
		_skel = m["skeleton"]
		_layer = BodyLayer.new(_skel)
		_anim.play("work_idle")
	_label.text = person_name
	_label.font_size = 48
	_label.outline_size = 9
	_label.modulate = _color
	_label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	_label.fixed_size = true
	_label.pixel_size = 0.001
	_label.position.y = 1.98
	_label.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_label)
	_lamp.light_color = Color(1.0, 0.95, 0.84)
	_lamp.light_energy = 5.0
	_lamp.light_volumetric_fog_energy = 0.0
	_lamp.spot_range = Flashlight.RANGE
	_lamp.spot_angle = 31.0
	_lamp.position = Vector3(0.2, 1.45, -0.35)
	_lamp.visible = false
	add_child(_lamp)
	_flash.light_color = Color(1.0, 0.8, 0.45)
	_flash.light_energy = 3.0
	_flash.omni_range = 5.0
	_flash.position = Vector3(0.1, 1.4, -0.8)
	_flash.visible = false
	add_child(_flash)


## 쥐는 법: 긴 총은 "rifle", 짧은 총은 "pistol", 나머지는 자루를 쥔다.
static func hold_of(item: String) -> String:
	if not ItemDB.is_gun(item):
		return "tool"
	return "pistol" if item == "pistol" else "rifle"


## 이 모습에 맞는 동작 이름.
static func action_of(pose: PersonPose, at_speed: float) -> String:
	if pose.lying:
		return "work_lie"
	if pose.has(PersonPose.SEATED):
		return "work_low"
	var kind := "work"
	if ItemDB.is_gun(pose.held):
		kind = hold_of(pose.held)
	if pose.has(PersonPose.CROUCH) and at_speed < 0.3:
		return ("pistol" if kind == "work" else kind) + "_crouch"
	if at_speed > 3.2 and not pose.has(PersonPose.SWIM):
		return kind + "_run"
	return kind + ("_walk" if at_speed > 0.3 else "_idle")


func show_pose(pose: PersonPose, delta: float) -> void:
	var moved := pose.at.distance_to(_was) if _was != Vector3.INF else 0.0
	var flat := Vector2(pose.at.x - _was.x, pose.at.z - _was.z).length() if _was != Vector3.INF else 0.0
	_was = pose.at
	global_position = pose.at
	rotation = Vector3(0.0, pose.yaw, 0.0)
	if pose.lying:
		var b := global_basis
		global_basis = Basis(b.x, b.z, -b.y)
	speed = 0.0 if moved > 4.0 else lerpf(speed, flat / maxf(delta, 0.001), minf(1.0, delta * 10.0))
	_flash_left -= delta
	if _flash_left <= 0.0:
		_flash.visible = false
	_show_hand(pose.held)
	_lamp.visible = pose.has(PersonPose.LIGHT) and not pose.has(PersonPose.DEAD)
	_lamp.rotation.x = pose.pitch
	_pitch = pose.pitch
	if _act >= 0 and pose.act != _act and not pose.has(PersonPose.DEAD):
		_show_act(pose.held)
	_act = pose.act
	_footsteps(pose, flat if moved < 4.0 else 0.0)
	var cam := get_viewport().get_camera_3d()
	var far := cam.global_position.distance_to(global_position) if cam != null else 0.0
	_label.modulate.a = clampf(remap(far, NAME_NEAR, NAME_FAR, 1.0, 0.0), 0.0, 1.0)
	_label.visible = _label.modulate.a > 0.02
	_animate(pose, delta, far)


func _footsteps(pose: PersonPose, flat: float) -> void:
	if pose.flags & (PersonPose.AIR | PersonPose.SWIM | PersonPose.DEAD | PersonPose.SEATED) != 0 or speed < 0.5:
		return
	_step_left -= flat
	if _step_left <= 0.0:
		var running := pose.has(PersonPose.SPRINT)
		_step_left = STRIDE_RUN if running else STRIDE_WALK
		steps += 1
		Sfx.play(Footing.under(self), global_position, 2.0 if running else (-10.0 if pose.has(PersonPose.CROUCH) else -2.0))


## 휘두르거나 쏘는 것을 한 번 보인다.
func _show_act(item: String) -> void:
	swings += 1
	var hand := global_position + Vector3.UP * 1.4
	if ItemDB.is_gun(item):
		var gun := ItemDB.get_gun(item)
		Sfx.play(str(gun.get("sound", "pistol_shot")), hand)
		_flash.visible = gun.has("damage")
		_flash_left = 0.06
		if _layer != null:
			_layer.kick()
		if gun.has("damage"):
			var eye := global_position + Vector3.UP * 1.6
			BulletFlight.show(self, eye, global_basis * Basis(Vector3.RIGHT, _pitch) * Vector3.FORWARD, gun, float(gun["range"]), eye + global_basis * Vector3(0.1, -0.2, -0.8))
		return
	Sfx.play("swing", hand)
	if _layer != null:
		_layer.swing(BodyLayer.swing_of(item))


func _show_hand(item: String) -> void:
	if item == _in_hand or _skel == null:
		return
	if _held.get(_in_hand) != null:
		(_held[_in_hand] as Node3D).visible = false
	_in_hand = item
	if item.is_empty():
		return
	if not _held.has(item):
		_held[item] = People.give(_skel, item, hold_of(item))
	if _held[item] != null:
		(_held[item] as Node3D).visible = true


## 멀리 있으면 몇 프레임에 한 번만 뼈대를 움직인다.
func _animate(pose: PersonPose, delta: float, far: float) -> void:
	if _anim == null:
		return
	_dt += delta
	_tick += 1
	if far > ANIM_DISTANCE or _tick % (1 if far < 18.0 else (2 if far < 40.0 else 4)) != 0:
		return
	var dt := _dt
	_dt = 0.0
	_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if far < SHADOW_DISTANCE else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if pose.has(PersonPose.DEAD):
		if not _dead:
			_dead = true
			_layer.stop()
			_anim.speed_scale = 1.0
			_anim.play("death", 0.12)
		if _anim.is_playing():
			_anim.advance(dt)
		return
	_dead = false
	var want := action_of(pose, speed)
	if String(_anim.current_animation) != want or not _anim.is_playing():
		_anim.play(want, 0.18)
	_anim.speed_scale = 1.0
	if want.ends_with("_walk"):
		_anim.speed_scale = clampf(speed / WALK_REF, 0.6, 1.8)
	elif want.ends_with("_run"):
		_anim.speed_scale = clampf(speed / RUN_REF, 0.7, 1.7)
	_anim.advance(dt)
	_layer.apply(dt, speed)


func current_action() -> String:
	return String(_anim.current_animation) if _anim != null else ""


## 지금 손에 보이는 물건.
func in_hand() -> String:
	return _in_hand if _held.get(_in_hand) != null else ""

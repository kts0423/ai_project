## 사람 몸에 한 겹 더 얹는 동작: 걷거나 뛰는 다리는 그대로 두고 윗몸만 휘두르거나, 총의 반동으로 어깨가 밀린다.
## 바탕 동작(AnimationPlayer.advance) 바로 뒤에 부른다. 바탕이 매번 모든 뼈를 다시 놓으므로 쌓이지 않는다.
class_name BodyLayer
extends RefCounted

const LEGS := ["Body", "UpperLeg.L", "LowerLeg.L", "Foot.L", "UpperLeg.R", "LowerLeg.R", "Foot.R"]
const EASE_IN := 0.07
const EASE_OUT := 0.2
const KICK_SEC := 0.22
## 휘두르는 모양(models.json held의 swing) -> 동작
const SWINGS := {"bash": "hit_bash", "stab": "hit_jab", "thrust": "hit_jab"}

var _skel: Skeleton3D
var _clip: Animation
var _at := -1.0  # 휘두르기 시작한 뒤의 시간, 음수 = 아님
var _planted := 0.0  # 발까지 이 동작을 따르는 정도(서 있으면 1, 걸으면 0)
var _kick := 0.0


func _init(skel: Skeleton3D) -> void:
	_skel = skel


## 든 물건에 맞게 휘두르는 동작 이름.
static func swing_of(item: String) -> String:
	return "hit_jab" if item.is_empty() else str(SWINGS.get(ModelLibrary.held_swing(item), "hit_chop"))


func swing(clip: String) -> void:
	_clip = People.library().get_animation(clip)
	_at = 0.0


## 총을 쐈다: 어깨가 뒤로 밀렸다 돌아온다.
func kick() -> void:
	_kick = 1.0


func stop() -> void:
	_at = -1.0
	_kick = 0.0


func is_swinging() -> bool:
	return _at >= 0.0


func apply(delta: float, speed: float) -> void:
	if _at >= 0.0:
		_planted = move_toward(1.0 if _at == 0.0 and speed < 0.5 else _planted, 1.0 if speed < 0.5 else 0.0, delta * 6.0)
		_at += delta
		if _at >= _clip.length:
			_at = -1.0
		else:
			_lay(minf(_at / EASE_IN, 1.0) * minf((_clip.length - _at) / EASE_OUT, 1.0))
	if _kick > 0.0:
		var k := _kick * _kick
		_turn("Torso", -0.13 * k)
		_turn("Head", 0.09 * k)
		_kick = maxf(0.0, _kick - delta / KICK_SEC)


func _lay(weight: float) -> void:
	for t in _clip.get_track_count():
		var bone := String(_clip.track_get_path(t).get_concatenated_subnames())
		var w := weight * (_planted if bone in LEGS else 1.0)
		var i := _skel.find_bone(bone)
		if w <= 0.0 or i < 0:
			continue
		if _clip.track_get_type(t) == Animation.TYPE_ROTATION_3D:
			_skel.set_bone_pose_rotation(i, _skel.get_bone_pose_rotation(i).slerp(_clip.rotation_track_interpolate(t, _at), w))
		elif _clip.track_get_type(t) == Animation.TYPE_POSITION_3D:
			_skel.set_bone_pose_position(i, _skel.get_bone_pose_position(i).lerp(_clip.position_track_interpolate(t, _at), w))


## 뼈를 몸의 옆축으로 돌린다(+ = 앞으로 숙임).
func _turn(bone: String, angle: float) -> void:
	var i := _skel.find_bone(bone)
	var up := _skel.get_bone_global_pose(_skel.get_bone_parent(i)).basis.orthonormalized()
	_skel.set_bone_pose_rotation(i, Quaternion((up.inverse() * Vector3.RIGHT).normalized(), angle) * _skel.get_bone_pose_rotation(i))

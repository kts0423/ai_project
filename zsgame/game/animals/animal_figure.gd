## 짐승의 겉모습: 모델·동작·걸음새·기울기.
class_name AnimalFigure
extends RefCounted

var me: Animal

const ANIM_DISTANCE := 90.0
const STEEP := 0.6  # 가장 크게 기우는 각도(라디안)
var _model: Node3D
var _mesh: MeshInstance3D
var made_model := ""
var _anim_accum := 0.0
var _anim_tick := 0
var _shadow_on := false
var _fur_on := ""


func _init(o: Animal) -> void:
	me = o


## 모델을 맞춘다. 말은 안장을 얹으면 안장 있는 모델로 바뀐다.
func refresh_model() -> void:
	var want := me.model_id + (str(me.cfg["saddled_suffix"]) if me.ride != null and me.ride.saddled else "")
	if want != made_model:
		me._clear_arrows()
		if _model != null:
			me.visual.remove_child(_model)
			_model.free()
		_model = null
		me._anim = null
		me._skel = null
		var m := Beasts.make(want, float(me.cfg.get("size", 1.0)))
		if m.is_empty():
			return
		made_model = want
		_model = m["root"]
		me.visual.add_child(_model)
		_mesh = m["mesh"]
		me._anim = m["player"]
		me._skel = m["skeleton"]
		me._head_bone = me._skel.find_bone("Head")
		_shadow_on = false
		_fur_on = ""
	if me._anim != null:
		me._anim.stop()
		_play("idle", 0.0)
		me._anim.seek(me._rng.randf() * 2.0, true)


## 그림자와 털은 가까운 몇 마리만(AnimalSystem이 정한다). fur = 품질 단계, 빈 문자열이면 끔.
func set_detail(shadow: bool, fur: String) -> void:
	if _mesh == null:
		return
	if shadow != _shadow_on:
		_shadow_on = shadow
		_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if shadow else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if fur != _fur_on:
		_fur_on = fur
		_mesh.material_overlay = Beasts.fur_material(me.model_id, fur) if fur != "" else null


## 비탈에서는 몸을 땅의 기울기에 맞춘다.
func tilt(delta: float) -> void:
	var want := 0.0
	if me.is_on_floor() and me._dist < ANIM_DISTANCE:
		var n := me.get_floor_normal()
		want = clampf(atan2(me.global_transform.basis.z.dot(n), n.y), -STEEP, STEEP)
	me._pitch = lerpf(me._pitch, want, 1.0 - exp(-9.0 * delta))
	lean()


func lean() -> void:
	me.visual.rotation.x = me._pitch
	me.visual.position.y = -absf(tan(me._pitch)) * float(me.cfg["body"].get("front", 0.0))


func _play(action: String, blend := 0.2) -> bool:
	if me._anim == null or not me._anim.has_animation(action):
		return false
	if String(me._anim.current_animation) != action or not me._anim.is_playing():
		me._anim.play(action, blend)
	return true


func start_oneshot(action: String) -> void:
	if me._oneshot == "death" or (action == "hit" and me._oneshot != ""):
		return
	if me._anim == null or not me._anim.has_animation(action):
		return
	me._oneshot = action
	me._anim.stop(true)
	me._anim.speed_scale = 1.0
	me._anim.play(action, 0.12)


## 지금 재생 중인 동작(시험용).
func current_action() -> String:
	return me._oneshot if me._oneshot != "" else (String(me._anim.assigned_animation) if me._anim != null else "")


## 속도에 맞는 걸음을 고른다. 멀수록 드물게 갱신한다.
func animate(delta: float, pace: float) -> void:
	if me._anim == null:
		return
	if me._oneshot != "":
		if not me._anim.is_playing():
			if me._oneshot == "death":
				return
			me._oneshot = ""
	_anim_accum += delta
	_anim_tick += 1
	var every := 1 if me._dist < 16.0 else (2 if me._dist < 35.0 else (4 if me._dist < ANIM_DISTANCE else 12))
	if (_anim_tick + me.get_index()) % every != 0 and me._oneshot != "death":
		return
	if me._oneshot == "":
		var gait := _gait(absf(pace))
		_play(gait, 0.25)
		me._anim.speed_scale = 1.0
		if gait not in ["idle", "eat"]:
			me._anim.speed_scale = clampf(absf(pace) / float(me.cfg[gait + "_ref"]), 0.5, 2.2) * (-1.0 if pace < 0.0 else 1.0)
	me._anim.advance(_anim_accum)
	_anim_accum = 0.0


func _gait(pace: float) -> String:
	if pace < 0.12:
		return "eat" if me.state == Animal.State.REST and me._eating else "idle"
	var walk := float(me.cfg["walk_ref"])
	var run := float(me.cfg["run_ref"])
	if not me.cfg.has("trot_ref"):
		return "walk" if pace < (walk + run) * 0.45 else "run"
	var trot := float(me.cfg["trot_ref"])
	if pace < (walk + trot) * 0.5:
		return "walk"
	return "trot" if pace < trot + (run - trot) * 0.36 else "run"

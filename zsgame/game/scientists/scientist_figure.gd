## 과학자의 겉모습: 모델·동작·발소리·조준경 반짝임.
class_name ScientistFigure
extends RefCounted

var me: Scientist

const ANIM_DISTANCE := 75.0
const SHADOW_DISTANCE := 22.0
const STRIDE := 1.9
var _anims: Dictionary = {}
var _model_type := ""
var _model: Node3D = null
var _mesh: MeshInstance3D = null
var _glint: MeshInstance3D = null
var layer: BodyLayer  ## 총을 쏠 때 밀리는 어깨
var _step_dist := 0.0
var _anim_accum := 0.0
var _anim_tick := 0


func _init(o: Scientist) -> void:
	me = o


func ensure_model() -> void:
	if _model_type == me.type_id and _model != null:
		me._skel.reset_bone_poses()
		me._anim.stop()
		play("idle", 0.0)
		return
	if _model != null:
		me.visual.remove_child(_model)
		_model.free()
	_model = null
	var m := ModelLibrary.make_scientist_model(me.type_id)
	if m.is_empty():
		return
	_model_type = me.type_id
	_model = m["root"]
	me.visual.add_child(_model)
	_mesh = m["mesh"]
	me._anim = m["player"]
	_anims = m["anims"]
	me._skel = m["skeleton"]
	layer = BodyLayer.new(me._skel)
	me._head_bone = me._skel.find_bone(str(ScientistDB.cfg()["model"]["head_bone"]))
	me._flash = OmniLight3D.new()
	me._flash.light_color = Color(1.0, 0.8, 0.45)
	me._flash.light_energy = 3.0
	me._flash.omni_range = 5.0
	me._flash.visible = false
	me.add_child(me._flash)
	me._flash.position = Vector3(0.1, 1.35, -0.8)
	_glint = null
	if me.cfg.has("glint"):
		_glint = MeshInstance3D.new()
		var q := QuadMesh.new()
		q.size = Vector2(0.7, 0.7)
		var mat := StandardMaterial3D.new()
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		mat.billboard_mode = BaseMaterial3D.BILLBOARD_ENABLED
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
		mat.albedo_color = Color(0.75, 0.9, 1.0)
		mat.albedo_texture = Fx.soft_dot()
		mat.disable_fog = true
		q.material = mat
		_glint.mesh = q
		_glint.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_glint.position = Vector3(0.1, 1.45, -0.6)
		_glint.visible = false
		me.add_child(_glint)
	play("idle", 0.0)


func has_model() -> bool:
	return me._anim != null


# ---------------------------------------------------------------- 모습

func show_glint(on: bool) -> void:
	if _glint != null:
		_glint.visible = on
		if on:
			_glint.scale = Vector3.ONE * (0.7 + 0.5 * absf(sin(me._aim_time * 9.0)))


func is_glinting() -> bool:
	return _glint != null and _glint.visible


func play(action: String, blend := 0.18) -> bool:
	if me._anim == null or not _anims.has(action):
		return false
	if String(me._anim.current_animation) != str(_anims[action]) or not me._anim.is_playing():
		me._anim.play(_anims[action], blend)
	return true


## 멀리 있으면 몇 프레임에 한 번만 뼈대를 움직인다.
func animate(delta: float, speed: float) -> void:
	if me._anim == null:
		return
	var cam := me.get_viewport().get_camera_3d()
	var far := cam.global_position.distance_to(me.global_position) if cam != null else 0.0
	_anim_accum += delta
	_anim_tick += 1
	if far > ANIM_DISTANCE or (_anim_tick + int(me.get_instance_id() % 4)) % (1 if far < 18.0 else (2 if far < 40.0 else 4)) != 0:
		return
	var dt := _anim_accum
	_anim_accum = 0.0
	_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if far < SHADOW_DISTANCE else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if me._oneshot != "":
		if me._anim.is_playing():
			me._anim.advance(dt)
			return
		me._oneshot = ""
	var m: Dictionary = ScientistDB.cfg()["model"]
	me._anim.speed_scale = 1.0
	if speed > 2.6:
		play("run")
		me._anim.speed_scale = clampf(speed / float(m["run_ref"]), 0.7, 1.5)
	elif speed > 0.1:
		play("walk")
		me._anim.speed_scale = clampf(speed / float(m["walk_ref"]), 0.7, 1.8)
	elif me.crouched:
		play("crouch")
	else:
		play("idle")
	me._anim.advance(dt)
	layer.apply(dt, speed)


func footsteps(delta: float, speed: float) -> void:
	_step_dist += speed * delta
	if _step_dist >= STRIDE:
		_step_dist = 0.0
		Sfx.play("step", me.global_position, 2.0 if speed > 2.6 else -3.0)
		if speed > 2.6:
			Sfx.say("guard_run", me.global_position)

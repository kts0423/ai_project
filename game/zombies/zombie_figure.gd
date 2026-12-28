## 좀비의 겉모습: 모델·동작·색·갑옷·그림자.
class_name ZombieFigure
extends RefCounted

var me: Zombie

## 모델에 붙인 장식(방어판·산 주머니 등, data/models.json "attach")
var attachments: Array[Node3D] = []
static var _shared_mats: Dictionary = {}
const SMASH := "z_smash"
const HIT_GLOW := Color(0.6, 0.0, 0.0)
const ANIM_FULL_RATE_DISTANCE := 12.0  # 이 안은 매 프레임, 25m까지 2프레임, 그 밖은 4프레임마다 뼈대 갱신
const ANIM_HALF_RATE_DISTANCE := 25.0
## 뼈대 모델 그림자: 스포너가 가까운 몇 마리만 켠다(set_shadow). 그림자 그리기는 LOD가 잘 안 내려가 삼각형이 많다.
var _shadow_on := false
## 뼈대 모델(data/models.json "zombie", 종류마다 다른 모델). 없으면 도형 몸을 쓴다.
var model_root: Node3D = null
var model_key := ""
var armor_mesh: MeshInstance3D = null  # 부서지는 방어판(철갑꾼)
var walk_phase := 0.0
var attack_anim := 0.0
var hit_anim := 0.0
var scream_anim := 0.0
var view_dist := 0.0  # 플레이어까지 거리(애니메이션 갱신 빈도용)
var stagger := 0
var _ways: Array = []  # 때리는 동작들의 이름
var _swings := 0
var _oneshot := ""  # 한 번 재생 중인 동작(공격·맞음·죽음). 끝나면 걷기·서기로 돌아간다.
var _last_attack_anim := 0.0
var _last_hit_anim := 0.0
var _model_to_skel := Basis()  # 모델 공간(+Z 앞, +Y 위) → 뼈대 공간 방향 변환
var _anim_accum := 0.0
var _anim_tick := 0


func _init(o: Zombie) -> void:
	me = o


func flash_color(c: Color, sec: float) -> void:
	set_look(c)
	var tw := me.create_tween()
	tw.tween_interval(sec)
	tw.tween_callback(refresh_look)


## 지금 상태에 맞는 빛으로(심지가 타는 중이면 노란 빛, 기술 준비·격분이면 그 빛, 아니면 없음).
func refresh_look() -> void:
	set_look(Zombie.FUSE_GLOW if me.fuse_left >= 0.0 and not me.exploded else me.skills.glow())


## 종류에 맞는 뼈대 모델을 붙인다(풀에서 다른 종류로 다시 쓰면 모델을 바꾼다). 모델이 없으면 도형 몸.
## 도형 팔·머리 노드는 숨긴 채 가까이(ANIM_FULL_RATE_DISTANCE)에서만 계산한다(도형 모드와 같은 시험이 돌도록).
## model = 정해진 모습의 번호(방장의 월드와 같은 모습으로 세울 때).
func ensure_model(pick := 0, model := -1) -> void:
	var variant := absi(hash(pick)) if pick != 0 else me.get_index()
	var kept := model_index()
	if model >= 0:
		variant = model
	elif kept >= 0 and me._anim != null:  # 풀에서 같은 종류로 다시 쓰면 모습도 그대로(모델을 새로 만들지 않는다)
		variant = kept
	var ms := ModelLibrary.zombie_model_spec(me.type_id, variant)
	var key := str(ms.get("key", ""))
	for a in attachments:
		a.free()
	attachments.clear()
	_swap_model(ms, key, variant)
	if me._anim != null:
		attachments.assign(ModelLibrary.attach_zombie_parts(me.type_id, model_root, me._meshes[0], me._skel))


## 지금 모습의 번호(없으면 -1).
func model_index() -> int:
	return ModelLibrary.zombie_models(me.type_id).find(model_key)


## 방어판 모양을 보이거나 숨긴다(부서지면 떨어져 나간다).
func show_armor(on: bool) -> void:
	if armor_mesh != null:
		armor_mesh.visible = on


func _swap_model(ms: Dictionary, key: String, variant: int) -> void:
	if key == model_key and (key == "" or me._anim != null):
		return
	if model_root != null:
		me.visual.remove_child(model_root)
		model_root.free()
	model_root = null
	armor_mesh = null
	me._anim = null
	me._skel = null
	model_key = ""
	me._meshes.assign(me._prim_meshes)
	for m in me._prim_meshes:
		m.visible = true
	if key == "":
		return
	var model := ModelLibrary.make_zombie_model(me.type_id, variant)
	if model.is_empty():
		return
	model_root = model["root"]
	me.visual.add_child(model_root)
	for m in me._prim_meshes:
		m.visible = false
	me._meshes.clear()
	me._meshes.append(model["mesh"])
	armor_mesh = model["armor"]
	me._anim = model["player"]
	me._skel = model["skeleton"]
	me._anim_names = model["anims"]
	_ways = model["attacks"]
	model_key = key
	me._model_spec = ms
	_shadow_on = false
	var spec := ModelLibrary.zombie_spec()
	me._head_bone = me._skel.find_bone(str(spec.get("head_bone", "")))
	# 모델 루트 → 뼈대까지의 회전(FBX는 Z 위 → Y 위 변환이 들어 있을 수 있다)
	var b := Basis()
	var n: Node = me._skel
	while n != null and n != model_root:
		if n is Node3D:
			b = (n as Node3D).transform.basis.orthonormalized() * b
		n = n.get_parent()
	_model_to_skel = b.inverse()  # 모델 공간 = 캐릭터가 +Z를 보는 공간(Model 노드의 회전 전)


## 몸 크기: scale(전체 배율) × model_width(뼈대 모델일 때 옆으로 넓힘, 지금은 쓰는 종류 없음).
func base_visual_scale() -> Vector3:
	var sc := float(me.cfg.get("scale", 1.0))
	var w := float(me.cfg.get("model_width", 1.0)) if me._anim != null else 1.0
	return Vector3(sc * w, sc, sc * w)


func has_model() -> bool:
	return me._anim != null


## 지금 재생 중인 동작 이름(idle, walk, run, attack, attack_move, hit, death). 모델이 없으면 "". 시험용.
func current_action() -> String:
	if me._anim == null:
		return ""
	if _oneshot != "":
		return _oneshot
	var cur := String(me._anim.assigned_animation)
	for action: String in me._anim_names:
		if me._anim_names[action] == cur:
			return action
	return ""


func _play_action(action: String, blend := 0.2) -> bool:
	var nm := str(me._anim_names.get(action, ""))
	if nm == "":
		return false
	if String(me._anim.current_animation) != nm or not me._anim.is_playing():
		me._anim.play(nm, blend)
	return true


## 이번에 때리는 모양: 종류마다 정해진 것을 돌아가며 쓰고(좀비마다 시작이 다름), 건축물은 두 팔로 내리찍는다.
func _next_swing() -> String:
	if me.bash_target != null:
		return SMASH
	_swings += 1 + (hash(_swings + stagger) & 1)
	return str(_ways[(_swings + stagger) % _ways.size()])


## 공격·맞음·죽음 동작을 한 번 재생한다(죽음은 끝 자세로 멈춤).
func start_oneshot(action: String) -> void:
	if me._anim == null or _oneshot == "death":
		return
	var nm := _next_swing() if action == "attack" else str(me._anim_names.get(action, ""))
	if nm == "":
		return
	_oneshot = action
	me._anim.stop()
	me._anim.play(nm, 0.1)
	me._anim.speed_scale = 1.0


## 뼈대 모델 애니메이션: 속도로 서기·걷기·뛰기를 고르고, 공격·맞음은 한 번 재생한 뒤 돌아간다. 비명 때 고개를 젖힌다.
## 멀리 있거나 서 있는 좀비는 2~4프레임마다 한 번만 갱신한다(좀비마다 갱신 프레임을 엇갈리게 해 부하를 고르게).
func animate_model(delta: float, move_speed: float, lunge: float) -> void:
	# 공격·맞음 시작은 매 프레임 확인(갱신을 건너뛰는 프레임에도 놓치지 않게)
	if attack_anim > _last_attack_anim + 0.01:
		start_oneshot("attack_move" if move_speed > 0.5 else "attack")
	elif hit_anim > _last_hit_anim + 0.01 and not _oneshot.begins_with("attack"):
		start_oneshot("hit")
	_last_attack_anim = attack_anim
	_last_hit_anim = hit_anim
	_anim_accum += delta
	_anim_tick += 1
	var every := 1 if view_dist < ANIM_FULL_RATE_DISTANCE else (2 if view_dist < ANIM_HALF_RATE_DISTANCE else 4)
	if move_speed <= 0.1 and lunge <= 0.0 and scream_anim <= 0.0 and _oneshot == "":
		every = maxi(every, 4)  # 가만히 서 있으면 움직임이 작아 4프레임마다로 충분
	if (_anim_tick + stagger) % every != 0:
		return
	var dt := _anim_accum
	_anim_accum = 0.0
	if _oneshot != "" and _oneshot != "death" and not me._anim.is_playing():
		_oneshot = ""  # 한 번 재생이 끝남
	if _oneshot == "":
		# 재생 속도 = 이동 속도 / (모델 기준 속도 × 몸 크기): 발이 땅에서 미끄러지는 것을 줄인다
		var spec := ModelLibrary.zombie_spec()
		var size := maxf(me.visual.scale.y, 0.1)
		if move_speed <= 0.1:
			_play_action("idle")
			me._anim.speed_scale = 1.0
		elif move_speed < float(spec.get("run_from", 2.2)) or not me._anim_names.has("run"):
			_play_action("walk")
			me._anim.speed_scale = clampf(move_speed / (float(me._model_spec.get("walk_ref", spec.get("walk_ref", 1.0))) * size), 0.6, 2.0)
		else:
			_play_action("run")
			me._anim.speed_scale = clampf(move_speed / (float(me._model_spec.get("run_ref", spec.get("run_ref", 3.5))) * size), 0.6, 1.6)
	# 덮어쓸 뼈(머리)는 먼저 쉬는 자세로(애니메이션에 키가 없으면 회전이 쌓이지 않게)
	if me._head_bone >= 0:
		me._skel.reset_bone_pose(me._head_bone)
	me._anim.advance(dt)
	if me._head_bone >= 0 and scream_anim > 0.0:
		var axis := (_parent_basis(me._head_bone).inverse() * (_model_to_skel * Vector3.RIGHT)).normalized()
		me._skel.set_bone_pose_rotation(me._head_bone, Quaternion(axis, -0.6 * scream_anim) * me._skel.get_bone_pose_rotation(me._head_bone))


## 그림자 켜기·끄기(뼈대 모델만. 도형 몸은 늘 그림자). 바뀔 때만 렌더러에 알린다.
func set_shadow(on: bool) -> void:
	if me._anim == null or on == _shadow_on:
		return
	_shadow_on = on
	for mi in me._meshes:
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if on else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


func has_shadow() -> bool:
	return _shadow_on if me._anim != null else true


## 뼈 b의 부모 뼈 전역 회전(뼈대 공간).
func _parent_basis(b: int) -> Basis:
	var parent := me._skel.get_bone_parent(b)
	return me._skel.get_bone_global_pose(parent).basis.orthonormalized() if parent >= 0 else Basis()


## 머리 앞 방향(모델 공간). 시험용.
func head_forward() -> Vector3:
	if me._head_bone < 0:
		return Vector3.ZERO
	var rest_fwd := me._skel.get_bone_global_rest(me._head_bone).basis.orthonormalized().inverse() * (_model_to_skel * Vector3(0, 0, 1))
	return (_model_to_skel.inverse() * (me._skel.get_bone_global_pose(me._head_bone).basis.orthonormalized() * rest_fwd)).normalized()


func set_look(glow: Color) -> void:
	if me._anim != null:
		var mm := ModelLibrary.zombie_material(me.type_id, model_key, glow)
		for mi in me._meshes:
			mi.material_override = mm
		return
	var key := me._base_color.to_html() + glow.to_html()
	var m: StandardMaterial3D = _shared_mats.get(key)
	if m == null:
		m = StandardMaterial3D.new()
		m.albedo_color = me._base_color
		if glow.a > 0.0:
			m.emission_enabled = true
			m.emission = glow
		_shared_mats[key] = m
	for mi in me._meshes:
		mi.material_override = m


## 지금 몸에 입힌 재질(시험용).
func current_material() -> StandardMaterial3D:
	return me._meshes[0].material_override as StandardMaterial3D if not me._meshes.is_empty() else null


func flash() -> void:
	flash_color(HIT_GLOW, 0.12)


func animate(delta: float, move_speed: float) -> void:
	attack_anim = maxf(0.0, attack_anim - delta * 3.5)
	hit_anim = maxf(0.0, hit_anim - delta * 5.0)
	scream_anim = maxf(0.0, scream_anim - delta * 1.2)
	walk_phase = fmod(walk_phase + move_speed * delta * 1.6, TAU)
	var amp := clampf(move_speed / 2.0, 0.0, 1.0)
	var s := sin(walk_phase * 2.0)
	var lunge := sin(attack_anim * PI) if attack_anim > 0.0 else 0.0
	if me._anim != null and view_dist >= ANIM_FULL_RATE_DISTANCE:
		# 뼈대 모델이 있으면 도형 팔·머리는 숨겨져 있다. 멀리서는 계산하지 않는다.
		animate_model(delta, move_speed, lunge)
		return
	var swing := s * 0.3 * amp
	me._arm_l.transform = me._arm_l_base.translated_local(Vector3(0, 0, -0.3 * lunge)).rotated_local(Vector3.RIGHT, swing + 0.5 * lunge)
	me._arm_r.transform = me._arm_r_base.translated_local(Vector3(0, 0, -0.3 * lunge)).rotated_local(Vector3.RIGHT, -swing + 0.5 * lunge)
	me._head.transform = me._head_base.rotated_local(Vector3.RIGHT, 0.6 * scream_anim + 0.05 * sin(walk_phase * 4.0) * amp)
	if me._anim != null:
		# 뼈대 모델은 걷기 흔들림·맞음 젖힘이 애니메이션에 들어 있다
		animate_model(delta, move_speed, lunge)
		return
	me.visual.position.y = absf(sin(walk_phase * 2.0)) * 0.06 * amp
	me.visual.rotation.z = sin(walk_phase * 2.0) * 0.07 * amp
	me.visual.rotation.x = -0.3 * hit_anim


func reset_pose() -> void:
	attack_anim = 0.0
	hit_anim = 0.0
	scream_anim = 0.0
	me.visual.position = Vector3.ZERO
	me.visual.rotation.z = 0.0
	me.visual.rotation.x = 0.0
	me._arm_l.transform = me._arm_l_base
	me._arm_r.transform = me._arm_r_base
	me._head.transform = me._head_base
	_oneshot = ""
	_last_attack_anim = 0.0
	_last_hit_anim = 0.0
	if me._anim != null:
		me._skel.reset_bone_poses()  # 비명·죽음 자세가 남지 않게
		_anim_accum = 0.0
		me._anim.stop()
		me._anim.speed_scale = 1.0
		if _play_action("idle", 0.0):
			me._anim.seek(0.0, true)

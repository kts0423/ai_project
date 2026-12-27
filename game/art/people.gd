## 사람·좀비 모델(assets/models/people): 뼈대 하나와 동작 파일 하나(anims.glb)를 모두가 함께 쓴다.
## 만드는 법은 tools/art/people(원본: Microsoft Rocketbox, MIT / Quaternius 동작, CC0). 일하는 동작 work_*은 make_work_anims.py가 덧붙인다.
class_name People
extends RefCounted

const DIR := "res://assets/models/people/%s"
## 이 거리(m) 밖에서는 그리지 않는다
const SEEN := 110.0
const HAIR_SEEN := 35.0
const LOOPS := ["z_idle", "z_walk", "z_walk_b", "z_run", "rifle_idle", "rifle_walk", "rifle_run", "rifle_crouch", "pistol_idle", "pistol_walk", "pistol_run", "pistol_crouch", "stand",
	"work_idle", "work_walk", "work_run", "work_carry", "work_chop", "work_low", "work_busy", "work_hammer", "work_lie", "work_sweep", "work_water", "work_sit", "work_downed"]

static var _scenes: Dictionary = {}  # 이름 -> PackedScene(계속 들고 있어야 다시 읽지 않는다)
static var _library: AnimationLibrary = null
static var _mats: Dictionary = {}


static func exists(id: String) -> bool:
	return id != "" and ResourceLoader.exists(DIR % (id + ".glb"))


static func preload_model(id: String) -> void:
	if exists(id) and not _scenes.has(id):
		_scenes[id] = load(DIR % (id + ".glb"))
		material(id)
	library()


## 모두가 함께 쓰는 동작.
static func library() -> AnimationLibrary:
	if _library == null:
		var root := (load(DIR % "anims.glb") as PackedScene).instantiate()
		var ap := root.find_child("AnimationPlayer", true, false) as AnimationPlayer
		_library = ap.get_animation_library("")
		for id in _library.get_animation_list():
			_library.get_animation(id).loop_mode = Animation.LOOP_LINEAR if LOOPS.has(String(id)) else Animation.LOOP_NONE
		root.free()
	return _library


## 모델 하나: {root, mesh, hair, armor, skeleton, player}. root는 발이 원점, 앞이 -Z, 키가 height(m). 없으면 {}.
## 동작 진행은 수동(쓰는 쪽이 거리별 빈도로 advance).
static func make(id: String, height: float) -> Dictionary:
	if not exists(id):
		return {}
	preload_model(id)
	var inst: Node3D = (_scenes[id] as PackedScene).instantiate()
	var skel := inst.find_child("Skeleton3D", true, false) as Skeleton3D
	var out := {"skeleton": skel, "hair": null, "armor": null}
	for n in inst.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF  # 가까운 몇 명만 쓰는 쪽이 켠다
		mi.visibility_range_end = SEEN
		match String(mi.name):
			"Hair":
				out["hair"] = mi
				mi.visibility_range_end = HAIR_SEEN
				mi.material_override = hair_material(id)
			"Armor":
				out["armor"] = mi
				mi.material_override = material(id)
			_:
				out["mesh"] = mi
				mi.material_override = material(id)
	var ap := AnimationPlayer.new()
	ap.name = "AnimationPlayer"
	inst.add_child(ap)
	ap.add_animation_library("", library())
	ap.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	out["player"] = ap
	var wrapper := Node3D.new()
	wrapper.name = "Model"
	var s := height / maxf((out["mesh"] as MeshInstance3D).mesh.get_aabb().size.y, 0.01)
	wrapper.transform = Transform3D(Basis(Vector3.UP, PI).scaled(Vector3.ONE * s), Vector3.ZERO)
	wrapper.add_child(inst)
	out["root"] = wrapper
	return out


## 오른손에 든 물건(손에 드는 모델과 같은 것). hold = "rifle"이나 "pistol"(make_anims.py가 적은 쥔 자리), "tool"(도끼·망치).
static func give(skel: Skeleton3D, item_id: String, hold: String) -> MeshInstance3D:
	var parts := ModelLibrary.held_parts(item_id)
	if parts.is_empty():
		return null
	var bone := BoneAttachment3D.new()
	bone.name = "Hand"
	bone.bone_name = "Hand.R"
	skel.add_child(bone)
	var first: MeshInstance3D = null
	for part: Dictionary in parts:
		var mi := MeshInstance3D.new()
		mi.mesh = part["mesh"]
		mi.material_override = part["material"]
		mi.visibility_range_end = 60.0
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		if first == null:
			first = mi
			mi.name = item_id
			mi.transform = _grip(hold) * (part["xform"] as Transform3D)
			bone.add_child(mi)
		else:
			mi.transform = (parts[0]["xform"] as Transform3D).affine_inverse() * (part["xform"] as Transform3D)
			first.add_child(mi)
	return first


static var _grips: Dictionary = {}
## 자루가 있는 도구: 자루(모델의 -Z가 머리 쪽)가 주먹을 가로지른다. work_chop·work_hammer의 손과 맞춘 값.
const TOOL_GRIP := Transform3D(Basis(Vector3(0, 0, -1), Vector3(0, 1, 0), Vector3(1, 0, 0)), Vector3(0.0, 0.085, 0.0))


static func _grip(hold: String) -> Transform3D:
	if _grips.is_empty():
		_grips = JSON.parse_string(FileAccess.get_file_as_string(DIR % "grips.json"))
	if hold == "tool":
		return TOOL_GRIP
	var g: Array = _grips[hold]
	return Transform3D(Vector3(g[0], g[1], g[2]), Vector3(g[3], g[4], g[5]), Vector3(g[6], g[7], g[8]), Vector3(g[9], g[10], g[11]))


## 몸 재질. 같은 모델·색·빛은 하나를 함께 쓴다.
static func material(id: String, tint := Color.WHITE, glow := Color(0, 0, 0, 0)) -> StandardMaterial3D:
	var key := "%s|%s|%s" % [id, tint.to_html(), glow.to_html()]
	if not _mats.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_texture = load(DIR % (id + ".webp"))
		m.albedo_color = tint
		m.normal_enabled = true
		m.normal_texture = load(DIR % (id + "_n.webp"))
		m.roughness = 0.82
		m.metallic_specular = 0.35
		if glow.a > 0.0:
			m.emission_enabled = true
			m.emission = glow
		_mats[key] = m
	return _mats[key]


static func hair_material(id: String) -> StandardMaterial3D:
	var key := id + "|hair"
	if not _mats.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_texture = load(DIR % (id + "_hair.webp"))
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
		m.alpha_scissor_threshold = 0.4
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
		m.roughness = 0.7
		_mats[key] = m
	return _mats[key]

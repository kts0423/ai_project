## 동물 모델(assets/models/animals): 종류마다 뼈대와 동작이 한 파일에 들어 있다.
## 만드는 법은 tools/art/animals(원본: Microsoft Rocketbox, MIT. 늑대와 곰은 개를 고쳐 만듦).
class_name Beasts
extends RefCounted

const DIR := "res://assets/models/animals/%s"
const LOOPS := ["idle", "walk", "trot", "run", "eat"]

const FUR := {"wolf": {"length": 0.03, "density": 330.0}, "bear": {"length": 0.045, "density": 300.0}}
## 품질 단계별 털 겹 수(0 = 안 그림). 겹마다 몸을 한 번 더 그린다.
const FUR_LAYERS := {"low": 0, "medium": 5, "custom": 5, "high": 8}

static var _scenes: Dictionary = {}  # 이름 -> PackedScene(계속 들고 있어야 다시 읽지 않는다)
static var _mats: Dictionary = {}  # 이름 -> Material


static func exists(id: String) -> bool:
	return id != "" and ResourceLoader.exists(DIR % (id + ".glb"))


static func preload_model(id: String) -> void:
	if not exists(id) or _scenes.has(id):
		return
	var scene: PackedScene = load(DIR % (id + ".glb"))
	_scenes[id] = scene
	var root := scene.instantiate()
	var lib := (root.find_child("AnimationPlayer", true, false) as AnimationPlayer).get_animation_library("")
	for a in lib.get_animation_list():
		lib.get_animation(a).loop_mode = Animation.LOOP_LINEAR if LOOPS.has(String(a)) else Animation.LOOP_NONE
	root.free()
	material(id)


## 모델 하나: {root, mesh, skeleton, player}. root는 발이 원점, 앞이 -Z. 없으면 {}. 동작 진행은 수동(advance).
static func make(id: String, size := 1.0, seen := 160.0) -> Dictionary:
	if not exists(id):
		return {}
	preload_model(id)
	var inst: Node3D = (_scenes[id] as PackedScene).instantiate()
	var mi := inst.find_children("*", "MeshInstance3D", true, false)[0] as MeshInstance3D
	mi.material_override = material(id)
	mi.visibility_range_end = seen
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF  # 가까운 몇 마리만 쓰는 쪽이 켠다
	var ap := inst.find_child("AnimationPlayer", true, false) as AnimationPlayer
	ap.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	var wrapper := Node3D.new()
	wrapper.name = "Model"
	wrapper.transform = Transform3D(Basis(Vector3.UP, PI).scaled(Vector3.ONE * size), Vector3.ZERO)
	wrapper.add_child(inst)
	return {"root": wrapper, "mesh": mi, "skeleton": inst.find_child("Skeleton3D", true, false), "player": ap}


static func material(id: String) -> StandardMaterial3D:
	if not _mats.has(id):
		var m := StandardMaterial3D.new()
		m.albedo_texture = load(DIR % (id + ".webp"))
		m.normal_enabled = true
		m.normal_texture = load(DIR % (id + "_n.webp"))
		m.roughness = 0.88
		m.metallic_specular = 0.28
		_mats[id] = m
	return _mats[id]


## 겹쳐 그리는 털(늑대·곰). 털이 없는 동물이거나 낮은 품질이면 null. 가까운 몇 마리의 material_overlay에 넣는다.
static func fur_material(id: String, quality: String) -> ShaderMaterial:
	var count := int(FUR_LAYERS.get(quality, FUR_LAYERS["high"]))
	if not FUR.has(id) or count == 0:
		return null
	var key := "%s|fur|%s" % [id, quality]
	if not _mats.has(key):
		var next: ShaderMaterial = null
		for i in range(count, 0, -1):
			var m := ShaderMaterial.new()
			m.shader = preload("res://game/art/fur.gdshader")
			m.set_shader_parameter("albedo_tex", load(DIR % (id + ".webp")))
			m.set_shader_parameter("layer", float(i) / count)
			m.set_shader_parameter("fur_length", float(FUR[id]["length"]))
			m.set_shader_parameter("density", float(FUR[id]["density"]))
			m.next_pass = next
			next = m
		_mats[key] = next
	return _mats[key]

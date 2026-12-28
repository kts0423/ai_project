## 1인칭 팔 메시: 자세마다 만들어 둔 팔(tools/art/make_player_arms.py)에 살·옷·장갑 재질을 입힌다.
## 팔 모델 좌표: 원점 = 쥔 곳, +Y = 엄지 쪽, +Z = 팔꿈치 쪽. 정점 색 rgb = 살색, a = 그늘. UV.x = 손톱, UV.y = 손목에서 잰 거리(m).
class_name ArmMesh
extends RefCounted

const FILE := "res://assets/models/player_arms/arm_%s_%s.glb"
const SKIN_BUMP := preload("res://assets/textures/hands/skin_nor.png")
const SKIN := preload("res://game/art/skin.gdshader")
const SKIN_MAP := preload("res://assets/textures/hands/skin.png")
const CLOTH := preload("res://assets/textures/hands/cloth.jpg")
const CLOTH_BUMP := preload("res://assets/textures/hands/cloth_nor.jpg")
const LEATHER := preload("res://assets/textures/hands/leather.jpg")
const LEATHER_BUMP := preload("res://assets/textures/hands/leather_nor.jpg")
const PHOTO_GAIN := 1.0 / 0.477  # 회색 천·가죽 사진의 평균 밝기(sRGB 0.72)를 되돌리는 배율
const ROLLED_SLEEVE := Color(0.36, 0.34, 0.26)
const GLOVE_END := 0.012  # 장갑이 끝나는 곳(손목에서 팔꿈치 쪽 m)
const GLOVE_THICKNESS := 0.0016
const CUFF := -0.008  # 긴 소매가 시작하는 곳
const SLEEVE_THICKNESS := 0.006

## 관절(팔 모델 좌표): 손목에서 팔꿈치 쪽으로 뻗은 축과 아래팔 길이. 살갗은 관절 앞뒤 BEND 구간에서 부드럽게 나뉜다.
const AXIS := Vector3(0, -0.208, 0.978)
const FOREARM := 0.27
const WRIST_BEND := Vector2(-0.03, 0.03)
const ELBOW_BEND := Vector2(0.2, 0.34)

static var _cache: Dictionary = {}  # "쪽/자세/입은 색" -> ArrayMesh
static var _mats: Dictionary = {}
static var _wrists: Dictionary = {}  # 원본 메시 -> 손목 자리


## side = right/left, pose = grip·fist·trigger·support(없는 자세는 grip).
## look = 입은 것의 색: glove(손을 덮는 장갑), sleeve(손목까지 내려오는 소매). 비면 맨손에 걷은 소매.
static func mesh_for(side: String, pose: String, look: Dictionary = {}) -> ArrayMesh:
	if not ResourceLoader.exists(FILE % [side, pose]):
		pose = "grip"
	var key := "%s/%s/%s" % [side, pose, look]
	if not _cache.has(key):
		var root := (load(FILE % [side, pose]) as PackedScene).instantiate()
		var src: Mesh = (root.find_children("*", "MeshInstance3D", true, false)[0] as MeshInstance3D).mesh if not root is MeshInstance3D else (root as MeshInstance3D).mesh
		_cache[key] = _dress(src, look)
		_wrists[_cache[key]] = wrist_of(src)
		root.free()
	return _cache[key]


static func _dress(src: Mesh, look: Dictionary) -> ArrayMesh:
	var out := ArrayMesh.new()
	var a := src.surface_get_arrays(0)
	var pos: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
	var nor: PackedVector3Array = a[Mesh.ARRAY_NORMAL]
	var uv: PackedVector2Array = a[Mesh.ARRAY_TEX_UV]
	var col: PackedColorArray = a[Mesh.ARRAY_COLOR]
	var ix: PackedInt32Array = a[Mesh.ARRAY_INDEX]
	var wrist := wrist_of(src)
	var groups := {"skin": PackedInt32Array(), "glove": PackedInt32Array(), "sleeve": PackedInt32Array()}
	for t in range(0, ix.size(), 3):
		var at := maxf(uv[ix[t]].y, maxf(uv[ix[t + 1]].y, uv[ix[t + 2]].y))
		var g := "skin"
		if look.has("glove") and at < GLOVE_END:
			if uv[ix[t]].x > 0.5:
				continue  # 장갑 속 손톱
			g = "glove"
		elif look.has("sleeve") and at >= CUFF:
			g = "sleeve"
		groups[g].append_array([ix[t], ix[t + 1], ix[t + 2]])
	for g: String in groups:
		if (groups[g] as PackedInt32Array).is_empty():
			continue
		var p := pos.duplicate()
		var c := col.duplicate()
		var thick := {"skin": 0.0, "glove": GLOVE_THICKNESS, "sleeve": SLEEVE_THICKNESS}[g] as float
		for i in p.size():
			p[i] += nor[i] * thick
			c[i] = Color(c[i], 1.0) if g == "skin" else tinted(look[g], c[i].a)
		var arrays := []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = p
		arrays[Mesh.ARRAY_NORMAL] = nor
		arrays[Mesh.ARRAY_COLOR] = c
		arrays[Mesh.ARRAY_INDEX] = groups[g]
		_weigh(arrays, wrist)
		out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
		out.surface_set_material(out.get_surface_count() - 1, material({"skin": "skin", "glove": "leather", "sleeve": "cloth"}[g]))
	var s := src.surface_get_arrays(1)  # 걷은 소매(팔꿈치 쪽)
	var shade: PackedColorArray = s[Mesh.ARRAY_COLOR]
	var cloth := PackedColorArray()
	for c in shade:
		cloth.append(tinted(look.get("sleeve", ROLLED_SLEEVE), c.r))
	s[Mesh.ARRAY_COLOR] = cloth
	s[Mesh.ARRAY_TEX_UV] = null
	s[Mesh.ARRAY_TANGENT] = null
	_weigh(s, wrist)
	out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, s)
	out.surface_set_material(out.get_surface_count() - 1, material("cloth"))
	return out


## 손목의 자리(팔 모델 좌표): UV.y = 0인 고리의 가운데.
static func wrist_of(src: Mesh) -> Vector3:
	if not _wrists.has(src):
		var a := src.surface_get_arrays(0)
		var pos: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var uv: PackedVector2Array = a[Mesh.ARRAY_TEX_UV]
		var box := AABB()
		for i in pos.size():
			if absf(uv[i].y) < 0.004:
				box = AABB(pos[i], Vector3.ZERO) if box.position == Vector3.ZERO else box.expand(pos[i])
		_wrists[src] = box.get_center()
	return _wrists[src]


## 점마다 손(0)·아래팔(1)·위팔(2) 뼈에 매인 정도. 뼈대 없이 그리면(운전대를 쥔 손) 원래 모양 그대로다.
static func _weigh(arrays: Array, wrist: Vector3) -> void:
	var pos: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var bones := PackedInt32Array()
	var weights := PackedFloat32Array()
	bones.resize(pos.size() * 4)
	weights.resize(pos.size() * 4)
	for i in pos.size():
		var along := (pos[i] - wrist).dot(AXIS)
		var fore := smoothstep(WRIST_BEND.x, WRIST_BEND.y, along)
		var upper := smoothstep(ELBOW_BEND.x, ELBOW_BEND.y, along)
		bones[i * 4 + 1] = 1
		bones[i * 4 + 2] = 2
		weights[i * 4] = 1.0 - fore
		weights[i * 4 + 1] = fore - upper
		weights[i * 4 + 2] = upper
	arrays[Mesh.ARRAY_BONES] = bones
	arrays[Mesh.ARRAY_WEIGHTS] = weights


## 회색 사진에 곱해 color가 되는 정점 색.
static func tinted(color: Color, shade: float) -> Color:
	var c := color.srgb_to_linear() * PHOTO_GAIN * shade
	return Color(minf(c.r, 1.0), minf(c.g, 1.0), minf(c.b, 1.0)).linear_to_srgb()


## kind = skin·cloth·leather. 벽에 바짝 붙어도 파묻히지 않는 1인칭 화면용.
static func material(kind: String) -> Material:
	if not _mats.has(kind) and kind == "skin":
		var skin := ShaderMaterial.new()
		skin.shader = SKIN
		skin.set_shader_parameter("skin_map", SKIN_MAP)
		skin.set_shader_parameter("bump", SKIN_BUMP)
		_mats[kind] = skin
	elif not _mats.has(kind):
		var m := StandardMaterial3D.new()
		m.vertex_color_use_as_albedo = true
		m.vertex_color_is_srgb = true
		m.uv1_triplanar = true
		m.normal_enabled = true
		match kind:
			"cloth":
				m.albedo_texture = CLOTH
				m.normal_texture = CLOTH_BUMP
				m.uv1_scale = Vector3.ONE * 9.0
				m.roughness = 0.95
				m.metallic_specular = 0.2
			"leather":
				m.albedo_texture = LEATHER
				m.normal_texture = LEATHER_BUMP
				m.uv1_scale = Vector3.ONE * 8.0
				m.roughness = 0.7
		_mats[kind] = ModelLibrary.view_material(m)
	return _mats[kind]

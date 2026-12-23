## 텍스처 표면 재질(data/materials.json). 같은 표면·밝기는 재질 하나를 공유한다.
## 메시에 UV가 없어도 되도록 물체 기준 삼면 투영(triplanar)을 쓴다.
class_name SurfaceMaterials
extends RefCounted

const CONFIG_PATH := "res://data/materials.json"

static var cfg: Dictionary = {}
static var load_errors: PackedStringArray = []
static var _cache: Dictionary = {}
static var _terrain: ShaderMaterial = null
static var _road: StandardMaterial3D = null
static var _road_mark: StandardMaterial3D = null


static func _ensure() -> void:
	if not cfg.is_empty():
		return
	var f := FileAccess.open(CONFIG_PATH, FileAccess.READ)
	if f == null:
		load_errors.append("열 수 없음: " + CONFIG_PATH)
		cfg = {"surfaces": {}}
		return
	var parsed: Variant = JSON.parse_string(f.get_as_text())
	if not (parsed is Dictionary) or not parsed.has("surfaces"):
		load_errors.append("형식 오류: " + CONFIG_PATH)
		cfg = {"surfaces": {}}
		return
	cfg = parsed


static func has_surface(key: String) -> bool:
	_ensure()
	return cfg["surfaces"].has(key)


## 표면이 쓰는 그림 파일.
static func file_of(key: String) -> String:
	_ensure()
	return str(cfg["surfaces"].get(key, {}).get("file", ""))


static var _painted: Dictionary = {}  # "표면|밝기|색" -> 재질


## 색을 칠한 표면(DecorDB의 색). 무늬와 요철은 그대로 두고 색만 바꾼다. 같은 것은 하나를 공유한다.
static func painted(key: String, darken: float, color_id: String) -> StandardMaterial3D:
	var step := int(round(clampf(darken, 0.0, 1.0) * 20.0))
	var ck := "%s|%d|%s" % [key, step, color_id]
	if not _painted.has(ck):
		var base := get_material(key)
		var m: StandardMaterial3D = base.duplicate()
		var file := DecorDB.paint_file(key)
		m.albedo_texture = load(file)
		m.albedo_color = DecorDB.paint_tint(color_id, file).darkened(step / 20.0)
		m.roughness = 0.8
		if m.normal_texture != null:
			_relief_mats.append(m)
		_painted[ck] = m
	return _painted[ck]


## 문제 목록(비어 있으면 정상): 파일이 있고 텍스처로 읽히는지.
static func validate() -> PackedStringArray:
	_ensure()
	var out := load_errors.duplicate()
	var entries: Dictionary = cfg["surfaces"].duplicate()
	if cfg.has("road"):
		entries["road"] = cfg["road"]
	for key: String in entries:
		var e: Dictionary = entries[key]
		var path := str(e.get("file", ""))
		if not ResourceLoader.exists(path):
			out.append("%s: 파일 없음 %s" % [key, path])
		elif not (load(path) is Texture2D):
			out.append("%s: 텍스처 아님 %s" % [key, path])
		if float(e.get("meters", 0.0)) <= 0.0:
			out.append("%s: meters는 0보다 커야 함" % key)
	for key: String in ["color", "shape"]:
		var path := str(cfg.get("ground_layers", {}).get(key, ""))
		if not (ResourceLoader.exists(path) and load(path) is TextureLayered and (load(path) as TextureLayered).get_layers() == 7):
			out.append("ground_layers.%s: 일곱 장짜리 그림이 아님 %s" % [key, path])
	return out


## 표면 재질. darken(0~1)은 부서진 정도 표시 등에 쓴다. tint는 표면 기본 색에 곱한다(건물 벽 색 변화).
## 없는 표면이면 null.
static func get_material(key: String, darken := 0.0, tint := Color.WHITE) -> StandardMaterial3D:
	_ensure()
	if not cfg["surfaces"].has(key):
		return null
	var step := int(round(clampf(darken, 0.0, 1.0) * 20.0))
	var ck := "%s|%d|%s" % [key, step, tint.to_html(false)]
	if _cache.has(ck):
		return _cache[ck]
	var e: Dictionary = cfg["surfaces"][key]
	var m := StandardMaterial3D.new()
	m.albedo_texture = load(str(e["file"]))
	m.albedo_color = (Color.from_string(str(e.get("tint", "#ffffff")), Color.WHITE) * tint).darkened(step / 20.0)
	if e.has("boost"):
		var bst := float(e["boost"])
		var c := m.albedo_color
		m.albedo_color = Color(c.r * bst, c.g * bst, c.b * bst, c.a)
	if bool(e.get("vertex_color", false)):
		# 정점 색(건물 장식 색)을 텍스처에 곱한다. 정점 색은 sRGB로 적는다.
		m.vertex_color_use_as_albedo = true
		m.vertex_color_is_srgb = true
	m.roughness = 0.92
	_apply_triplanar(m, float(e["meters"]), false)
	m.uv1_triplanar_sharpness = 4.0
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	_add_relief(m, str(e["file"]))
	_cache[ck] = m
	return m


# ---------------------------------------------------------------- 요철과 칠

## 색을 곱해 쓰는 겉면: [그림(가운데 밝기 0.8의 회색), 그림 한 장의 크기(m)]
const COATS := {
	"paint": ["res://assets/textures/polyhaven/paint.jpg", 2.2],  # 칠한 금속: 긁힌 자국과 녹
	"timber": ["res://assets/textures/polyhaven/timber.jpg", 1.6],  # 나무 판자
	"cloth": ["res://assets/textures/hands/cloth.jpg", 0.5],  # 천
}
const COAT_GAIN := 1.25  # 재질 색이 그림의 평균 밝기만큼 어두워지지 않게

static var _relief_on := true
static var _relief_mats: Array[StandardMaterial3D] = []  # 요철 그림이 있는 재질
static var _coated: Dictionary = {}  # "겉면|색|금속|거칠기" -> 재질


## 같은 이름의 요철(_nor) 그림이 있으면 쓴다. 거칠기 그림은 쓰지 않는다(실내 바닥에 하늘빛이 비쳐 파랗게 보임).
static func _add_relief(m: StandardMaterial3D, file: String) -> void:
	var base := file.replace("_diff_1k.jpg", "").trim_suffix(".jpg")
	if not ResourceLoader.exists(base + "_nor.jpg"):
		return
	m.normal_texture = load(base + "_nor.jpg")
	m.normal_enabled = _relief_on
	_relief_mats.append(m)


## 따로 만든 재질(모델 파일의 재질과 그 복사본)도 요철 설정을 따르게 한다. 여러 번 불러도 한 번만 넣는다.
static func follow_relief(m: StandardMaterial3D) -> void:
	if m == null or m.normal_texture == null or _relief_mats.has(m):
		return
	m.normal_enabled = _relief_on
	_relief_mats.append(m)


## 설정 "effects"가 0이면 벽·기계의 요철을 끈다(그림을 덜 읽어 빠름).
static func set_relief(on: bool) -> void:
	if on == _relief_on:
		return
	_relief_on = on
	if _cave != null:
		_cave.set_shader_parameter("relief", 0.9 if on else 0.0)
	for m in _relief_mats:
		m.normal_enabled = on


## 색을 입힌 겉면 재질(기계·가구·시설 장치). 같은 색은 하나를 공유하므로 받은 쪽에서 고치지 말 것.
static func coated(kind: String, color: Color, metallic := 0.0, roughness := 0.8) -> StandardMaterial3D:
	var key := "%s|%s|%.2f|%.2f" % [kind, color.to_html(), metallic, roughness]
	if not _coated.has(key):
		var coat: Array = COATS[kind]
		var m := StandardMaterial3D.new()
		m.albedo_texture = load(coat[0])
		m.albedo_color = Color(color.r * COAT_GAIN, color.g * COAT_GAIN, color.b * COAT_GAIN, color.a)
		m.metallic = metallic
		m.roughness = roughness
		_apply_triplanar(m, coat[1], false)
		m.uv1_triplanar_sharpness = 4.0
		m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
		_add_relief(m, coat[0])
		_coated[key] = m
	return _coated[key]


## coated와 같지만 색을 정점 색에서 읽는다: 색이 다른 조각을 메시 하나로 합쳐 그릴 때.
static func coated_by_vertex(kind: String, metallic := 0.0, roughness := 0.8) -> StandardMaterial3D:
	var key := "%s|vertex|%.2f|%.2f" % [kind, metallic, roughness]
	if not _coated.has(key):
		var m: StandardMaterial3D = coated(kind, Color.WHITE, metallic, roughness).duplicate()
		m.vertex_color_use_as_albedo = true
		m.vertex_color_is_srgb = true
		follow_relief(m)
		_coated[key] = m
	return _coated[key]


## 색 칸·정점 색으로 칠한 모델(차량·소품)에 긁힌 칠과 녹 자국을 덧입힌다(두 번째 UV 자리, 세상 기준 투영).
static func weather(m: StandardMaterial3D) -> void:
	m.detail_enabled = true
	m.detail_blend_mode = BaseMaterial3D.BLEND_MODE_MUL
	m.detail_uv_layer = BaseMaterial3D.DETAIL_UV_2
	m.detail_albedo = load("res://assets/textures/polyhaven/paint_soft.jpg")
	m.uv2_triplanar = true
	m.uv2_world_triplanar = true
	m.uv2_scale = Vector3.ONE / float(COATS["paint"][1])
	m.albedo_color = Color(COAT_GAIN, COAT_GAIN, COAT_GAIN)
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC


## 지면 메시의 재질 비중(숲, 모래, 흙자갈, 눈)을 담는 정점 칸 형식
const MIX_FORMAT := Mesh.ARRAY_CUSTOM_RGBA_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT


## 비중 색 배열 → 정점 CUSTOM0.
static func pack_mix(mix: PackedColorArray) -> PackedFloat32Array:
	return mix.to_byte_array().to_float32_array()


## 지면 재질: 정점 색(바이옴)에 사진 재질 여섯 장의 무늬를 곱한다. 월드 기준 투영이라 청크 경계가 이어진다.
static func terrain_material() -> ShaderMaterial:
	if _terrain == null:
		_terrain = ShaderMaterial.new()
		_terrain.shader = preload("res://game/world/terrain.gdshader")
		set_ground_layers(_terrain)
	return _terrain


static func set_ground_layers(m: ShaderMaterial) -> void:
	_ensure()
	var g: Dictionary = cfg.get("ground_layers", {})
	m.set_shader_parameter("ground_color", load(str(g.get("color", ""))))
	m.set_shader_parameter("ground_shape", load(str(g.get("shape", ""))))


static var _facades: Array[ShaderMaterial] = [null, null]


## 대도시 외벽 재질(온 도시가 함께 씀). cut = 뚫린 창 자리에 붙이는 창틀 그림(유리 자리는 비워 그림).
static func facade(cut := false) -> ShaderMaterial:
	if _facades[int(cut)] == null:
		var m := ShaderMaterial.new()
		m.shader = preload("res://game/world/facade_cut.gdshader") if cut else preload("res://game/world/facade.gdshader")
		m.set_shader_parameter("wall_color", load("res://assets/textures/city/facade_color.jpg"))
		m.set_shader_parameter("wall_nor", load("res://assets/textures/city/facade_nor.jpg"))
		_facades[int(cut)] = m
	return _facades[int(cut)]


static var _cave: ShaderMaterial


## 동굴 벽·바닥 재질(지면과 같은 사진을 쓴다).
static func cave_material() -> ShaderMaterial:
	if _cave == null:
		_cave = ShaderMaterial.new()
		_cave.shader = preload("res://game/art/cave.gdshader")
		_cave.set_shader_parameter("relief", 0.9 if _relief_on else 0.0)
		set_ground_layers(_cave)
	return _cave


static var _water: ShaderMaterial


## 바다·강 공용 물 재질.
static func water_material() -> ShaderMaterial:
	if _water == null:
		_water = ShaderMaterial.new()
		_water.shader = preload("res://game/world/water.gdshader")
	return _water


## 도로 재질: 정점 색(아스팔트 명암)에 아스팔트 사진을 곱한다. 월드 기준 투영이라 청크 경계가 이어진다.
static func road_material() -> StandardMaterial3D:
	_ensure()
	if _road != null:
		return _road
	var m := StandardMaterial3D.new()
	m.vertex_color_use_as_albedo = true
	m.vertex_color_is_srgb = true
	m.roughness = 0.95
	var rd: Dictionary = cfg.get("road", {})
	var path := str(rd.get("file", ""))
	if path != "" and ResourceLoader.exists(path):
		m.albedo_texture = load(path)
		var boost := float(rd.get("boost", 1.0))
		m.albedo_color = Color(boost, boost, boost)
		_apply_triplanar(m, float(rd.get("meters", 2.0)), true)
		m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
		_add_relief(m, path)
	_road = m
	return m


## 도로 중앙선 재질(단색).
static func road_mark_material() -> StandardMaterial3D:
	_ensure()
	if _road_mark != null:
		return _road_mark
	var m := StandardMaterial3D.new()
	m.albedo_color = Color.from_string(str(cfg.get("road", {}).get("mark_color", "#9c8a4a")), Color.YELLOW)
	m.roughness = 0.9
	_road_mark = m
	return m


static func _apply_triplanar(m: StandardMaterial3D, meters: float, world: bool) -> void:
	m.uv1_triplanar = true
	m.uv1_world_triplanar = world
	m.uv1_scale = Vector3.ONE / maxf(meters, 0.01)

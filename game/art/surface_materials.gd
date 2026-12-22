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
		if not (ResourceLoader.exists(path) and load(path) is TextureLayered and (load(path) as TextureLayered).get_layers() == 6):
			out.append("ground_layers.%s: 여섯 장짜리 그림이 아님 %s" % [key, path])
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
	_cache[ck] = m
	return m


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

## 3D 모델 목록(data/models.json): glb를 읽어 (메시, 변환) 조각 배열로 만들어 둔다.
## 같은 파일은 한 번만 읽고, 팔레트 텍스처 재질은 팩마다 하나를 공유한다(그리기 호출·재질 수 절약).
class_name ModelLibrary
extends RefCounted

const CONFIG_PATH := "res://data/models.json"
const MODEL_DIR := "res://assets/models/"

static var cfg: Dictionary = {}
static var load_errors: PackedStringArray = []
static var _file_parts: Dictionary = {}  # 파일 -> Array[{mesh, xform}]
static var _variants: Dictionary = {}  # "resources/tree" -> Array[Array[{mesh, xform}]]
static var _palette_mats: Dictionary = {}  # 팩 이름 -> StandardMaterial3D


static func _ensure() -> void:
	if not cfg.is_empty():
		return
	var f := FileAccess.open(CONFIG_PATH, FileAccess.READ)
	var parsed: Variant = JSON.parse_string(f.get_as_text()) if f != null else null
	if not (parsed is Dictionary):
		load_errors.append("읽을 수 없음: " + CONFIG_PATH)
		cfg = {"resources": {}, "held": {}, "palettes": {}}
		return
	cfg = parsed


## 팩(파일 경로의 첫 폴더)이 쓰는 공유 팔레트 재질. 팔레트가 없으면 null(원래 재질 유지).
static func palette_material(pack: String) -> StandardMaterial3D:
	_ensure()
	if _palette_mats.has(pack):
		return _palette_mats[pack]
	var m: StandardMaterial3D = null
	var path := str(cfg.get("palettes", {}).get(pack, ""))
	if path != "" and ResourceLoader.exists(path):
		m = StandardMaterial3D.new()
		m.albedo_texture = load(path)
		m.roughness = 0.95
		m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST_WITH_MIPMAPS  # 색 칸 팔레트라 번지지 않게
	_palette_mats[pack] = m
	return m


## glb 하나의 메시 조각들(루트 기준 변환 포함). 없거나 못 읽으면 [].
static func file_parts(file: String) -> Array:
	if _file_parts.has(file):
		return _file_parts[file]
	var parts: Array = []
	var path := MODEL_DIR + file
	var scene: PackedScene = load(path) if ResourceLoader.exists(path) else null
	if scene != null:
		var root := scene.instantiate()
		var mat := palette_material(file.get_slice("/", 0))
		_collect(root, Transform3D.IDENTITY, parts, mat, true)
		root.free()
	_file_parts[file] = parts
	return parts


static func _collect(n: Node, parent_xf: Transform3D, out: Array, mat: Material, is_root: bool) -> void:
	var xf := parent_xf
	if n is Node3D and not is_root:
		xf = parent_xf * (n as Node3D).transform
	if n is MeshInstance3D and (n as MeshInstance3D).mesh != null:
		var mesh: Mesh = (n as MeshInstance3D).mesh
		if mat != null:
			mesh = mesh.duplicate()
			for i in mesh.get_surface_count():
				mesh.surface_set_material(i, mat)
		out.append({"mesh": mesh, "xform": xf})
	for c in n.get_children():
		_collect(c, xf, out, mat, false)


## 설정 한 항목({parts, height|scale})을 조각 배열로. 바닥 가운데가 원점(0,0,0)에 오게 맞춘다.
static func build(spec: Dictionary) -> Array:
	var raw: Array = []
	for p: Dictionary in spec.get("parts", []):
		var rot: Array = p.get("rot_deg", [0, 0, 0])
		var pos: Array = p.get("pos", [0, 0, 0])
		var local := Transform3D(Basis.from_euler(Vector3(deg_to_rad(rot[0]), deg_to_rad(rot[1]), deg_to_rad(rot[2]))), Vector3(pos[0], pos[1], pos[2]))
		for fp: Dictionary in file_parts(str(p.get("file", ""))):
			raw.append({"mesh": fp["mesh"], "xform": local * fp["xform"]})
	if raw.is_empty():
		return []
	var box := parts_aabb(raw)
	var s := Vector3.ONE
	if spec.has("height") and box.size.y > 0.001:
		s = Vector3.ONE * (float(spec["height"]) / box.size.y)
	elif spec.get("scale") is Array:
		var a: Array = spec["scale"]
		s = Vector3(a[0], a[1], a[2])
	elif spec.has("scale"):
		s = Vector3.ONE * float(spec["scale"])
	var center := Vector3(box.get_center().x, box.position.y, box.get_center().z)
	var fit := Transform3D(Basis().scaled(s), -center * s)
	var out: Array = []
	for r: Dictionary in raw:
		out.append({"mesh": r["mesh"], "xform": fit * r["xform"]})
	return out


static func parts_aabb(parts: Array) -> AABB:
	var box := AABB()
	var first := true
	for p: Dictionary in parts:
		var b: AABB = p["xform"] * (p["mesh"] as Mesh).get_aabb()
		box = b if first else box.merge(b)
		first = false
	return box


## 자원 종류의 모양 후보들(각각 조각 배열). 설정이 없으면 [].
static func resource_variants(kind: String) -> Array:
	_ensure()
	var key := "resources/" + kind
	if _variants.has(key):
		return _variants[key]
	var out: Array = []
	for spec: Dictionary in cfg.get("resources", {}).get(kind, []):
		var parts := build(spec)
		if not parts.is_empty():
			out.append(parts)
	_variants[key] = out
	return out


## 손에 든 물건 모델(조각 배열). 없으면 [].
static func held_parts(item_id: String) -> Array:
	_ensure()
	var key := "held/" + item_id
	if not _variants.has(key):
		var spec: Dictionary = cfg.get("held", {}).get(item_id, {})
		_variants[key] = build(spec) if not spec.is_empty() else []
	return _variants[key]


## 같은 id는 항상 같은 후보를 고른다(저장·재생성해도 모양 유지).
static func variant_index(node_id: String, count: int) -> int:
	if count <= 1:
		return 0
	return int(absi(hash(node_id)) % count)


## 문제 목록(비어 있으면 정상).
static func validate() -> PackedStringArray:
	_ensure()
	var out := load_errors.duplicate()
	for pack: String in cfg.get("palettes", {}):
		if not ResourceLoader.exists(str(cfg["palettes"][pack])):
			out.append("팔레트 없음: %s" % cfg["palettes"][pack])
	for group: String in ["resources", "held"]:
		var g: Dictionary = cfg.get(group, {})
		for key: String in g:
			var specs: Array = g[key] if g[key] is Array else [g[key]]
			for spec: Dictionary in specs:
				for p: Dictionary in spec.get("parts", []):
					var file := str(p.get("file", ""))
					if file_parts(file).is_empty():
						out.append("%s/%s: 모델을 읽을 수 없음 %s" % [group, key, file])
	return out

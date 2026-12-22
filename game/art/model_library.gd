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
static var _vc_mat: StandardMaterial3D = null
static var _view_mats: Dictionary = {}  # 원래 재질 -> 1인칭 화면용 재질
const VIEW_CLIP_SCALE := 0.25
static var _dressed_arms: Dictionary = {}  # "쪽|입은 색" -> 옷 입은 팔 메시
## 1인칭 팔 모델에서 살과 장갑·소매를 가르는 값(정점 색의 빨강, 손목 위치 m)과 옷 두께(m)
const ARM_SKIN_RED := 0.5
const ARM_WRIST_Z := 0.065
const GLOVE_THICKNESS := 0.0025
const SLEEVE_THICKNESS := 0.009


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


## 정점 색 재질(모든 다시 칠한 모델이 하나를 공유).
static func vertex_color_material() -> StandardMaterial3D:
	if _vc_mat == null:
		_vc_mat = StandardMaterial3D.new()
		_vc_mat.vertex_color_use_as_albedo = true
		_vc_mat.vertex_color_is_srgb = true  # 색 표는 sRGB(html) 값
		_vc_mat.roughness = 0.95
	return _vc_mat


## 팩의 재질 이름 → 색 표(data/models.json "recolor"). 없으면 {}.
static func recolor_map(pack: String) -> Dictionary:
	_ensure()
	return cfg.get("recolor", {}).get(pack, {})


## glb 하나의 메시 조각들 [{mesh, xform, material}]. 없거나 못 읽으면 [].
## 메시는 복사하지 않고 원본을 공유한다(실행 중 메시를 읽거나 복사하면 Vulkan에서 GPU 읽기 대기로 수백 ms씩 멈춤).
## material: 팔레트 팩은 공유 팔레트 재질, recolor 팩은 정점 색 재질(가져올 때 tools/import/recolor_post_import.gd가 색을 구움),
## 그 밖은 null(모델 자체 재질). 쓰는 쪽은 material_override로 입힌다.
static func file_parts(file: String) -> Array:
	if _file_parts.has(file):
		return _file_parts[file]
	var parts: Array = []
	var path := MODEL_DIR + file
	var scene: PackedScene = load(path) if ResourceLoader.exists(path) else null
	if scene != null:
		var root := scene.instantiate()
		var pack := file.get_slice("/", 0)
		var mat: Material = palette_material(pack)
		if mat == null and not recolor_map(pack).is_empty():
			mat = vertex_color_material()
		_collect(root, Transform3D.IDENTITY, parts, mat, true)
		root.free()
	_file_parts[file] = parts
	return parts


static func _collect(n: Node, parent_xf: Transform3D, out: Array, mat: Material, is_root: bool) -> void:
	var xf := parent_xf
	if n is Node3D and not is_root:
		xf = parent_xf * (n as Node3D).transform
	if n is MeshInstance3D and (n as MeshInstance3D).mesh != null:
		out.append({"mesh": (n as MeshInstance3D).mesh, "xform": xf, "material": mat})
	for c in n.get_children():
		_collect(c, xf, out, mat, false)


## 설정 한 항목({parts, height|scale})을 조각 배열로. 바닥 가운데가 원점(0,0,0)에 오게 맞춘다.
static func build(spec: Dictionary) -> Array:
	var raw: Array = []
	for p: Dictionary in spec.get("parts", []):
		var rot: Array = p.get("rot_deg", [0, 0, 0])
		var pos: Array = p.get("pos", [0, 0, 0])
		var local := Transform3D(Basis.from_euler(Vector3(deg_to_rad(rot[0]), deg_to_rad(rot[1]), deg_to_rad(rot[2]))) * float(p.get("scale", 1.0)), Vector3(pos[0], pos[1], pos[2]))
		if p.has("primitive"):  # 기본 도형으로 만든 조각(관물대·금고 등)
			for fp: Dictionary in primitive_parts(p["primitive"]):
				raw.append({"mesh": fp["mesh"], "xform": local * fp["xform"], "material": fp["material"]})
			continue
		for fp: Dictionary in file_parts(str(p.get("file", ""))):
			raw.append({"mesh": fp["mesh"], "xform": local * fp["xform"], "material": fp["material"]})
	if raw.is_empty():
		return []
	var box := parts_aabb(raw)
	var s := Vector3.ONE
	if spec.get("fit") is Vector3:
		var fit_size: Vector3 = spec["fit"]
		s = Vector3(fit_size.x / maxf(box.size.x, 0.001), fit_size.y / maxf(box.size.y, 0.001), fit_size.z / maxf(box.size.z, 0.001))
	elif spec.has("height") and box.size.y > 0.001:
		s = Vector3.ONE * (float(spec["height"]) / box.size.y)
	elif spec.get("scale") is Array:
		var a: Array = spec["scale"]
		s = Vector3(a[0], a[1], a[2])
	elif spec.has("scale"):
		s = Vector3.ONE * float(spec["scale"])
	var center := Vector3(box.get_center().x, box.position.y, box.get_center().z)
	if spec.get("keep_origin", false):
		center = Vector3(0, box.position.y, 0)  # 원점(나무줄기)을 그대로: 가지가 한쪽으로 뻗은 나무도 줄기가 충돌 모양에 맞게
	var fit := Transform3D(Basis().scaled(s), -center * s)
	var out: Array = []
	for r: Dictionary in raw:
		out.append({"mesh": r["mesh"], "xform": fit * r["xform"], "material": r["material"]})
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
		var parts := TreeMesh.parts(spec) if spec.has("tree") else OreMesh.rock_parts(spec) if spec.has("rock") else build(spec)
		if not parts.is_empty():
			out.append(parts)
	_variants[key] = out
	return out


## 나무 모양 후보 vi를 멀리서 대신 그리는 그림 카드 메시. 나무가 아니면 null.
static func resource_far(kind: String, vi: int) -> ArrayMesh:
	var key := "far/%s/%d" % [kind, vi]
	if not _variants.has(key):
		var specs: Array = cfg.get("resources", {}).get(kind, [])
		var tall: bool = kind == "tree" and vi < specs.size() and (specs[vi] as Dictionary).has("tree")
		_variants[key] = [TreeMesh.far_mesh(vi, TreeMesh.far_side(resource_variants(kind)[vi]))] if tall else [null]
	return _variants[key][0]


## 손에 든 물건 모델(조각 배열). 없으면 [].
static func held_parts(item_id: String) -> Array:
	_ensure()
	var key := "held/" + item_id
	if not _variants.has(key):
		var spec: Dictionary = cfg.get("held", {}).get(item_id, {})
		if bool(spec.get("bow", false)):
			_variants[key] = BowView.parts()
		elif spec.has("primitive"):
			_variants[key] = primitive_parts(spec["primitive"])
		else:
			_variants[key] = build(spec) if not spec.is_empty() else []
		if spec.has("extra"):  # 모델에 덧붙인 조각(조준경 등). 크기를 맞춘 뒤의 자리
			_variants[key].append_array(primitive_parts(spec["extra"]))
	return _variants[key]


## 기계 모델(data/models.json "machines", 작업대·모닥불). 설정이 없으면 [](상자 모양 그대로).
static func machine_parts(type: String) -> Array:
	_ensure()
	var key := "machines/" + type
	if not _variants.has(key):
		var spec: Dictionary = cfg.get("machines", {}).get(type, {})
		_variants[key] = build(spec) if not spec.is_empty() else []
	return _variants[key]


## 모델 파일이 없는 손 물건용 단순 도형. 하나(Dictionary)면 앞(-Z)으로 뻗은 원기둥(top 쪽이 앞),
## 목록이면 도형마다 pos·rot_deg로 놓는다. 모르는 모양이 있으면 [].
static func primitive_parts(p: Variant) -> Array:
	var out: Array = []
	for d: Dictionary in (p if p is Array else [p]):
		var mesh := _primitive_mesh(d)
		if mesh == null:
			return []
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color.from_string(str(d.get("color", "#808080")), Color.GRAY)
		mat.metallic = float(d.get("metallic", 0.0))
		mat.roughness = float(d.get("roughness", 0.8))
		if d.has("glow"):
			mat.emission_enabled = true
			mat.emission = mat.albedo_color
			mat.emission_energy_multiplier = float(d["glow"])
		var rot := _vec(d["rot_deg"]) * (PI / 180.0) if p is Array and d.has("rot_deg") else (Vector3.ZERO if p is Array else Vector3(-PI / 2, 0, 0))
		out.append({"mesh": mesh, "xform": Transform3D(Basis.from_euler(rot), _vec(d.get("pos"))), "material": mat})
	return out


static func _primitive_mesh(d: Dictionary) -> Mesh:
	match str(d.get("shape", "")):
		"cylinder":
			var m := CylinderMesh.new()
			m.top_radius = float(d.get("top_radius", 0.03))
			m.bottom_radius = float(d.get("bottom_radius", m.top_radius))
			m.height = float(d.get("height", 0.8))
			m.radial_segments = 8 if m.height > 0.5 else 12  # 기본값(64)은 삼각형이 너무 많다
			m.rings = 1
			return m
		"box":
			var b := BoxMesh.new()
			b.size = _vec(d.get("size"))
			return b
	return null


## 손에 든 물건의 화면 자세(카메라 기준 WeaponView 변환). view의 pos = 물건 원점 위치, grip_at = 쥔 곳(held.grip)의 위치.
## view가 없으면 근접 무기 기본 자세(models.json hands.view).
## 겨눌 때 자세가 따로 있는 물건(활)은 pose = "aim".
static func held_view(item_id: String, pose := "view") -> Transform3D:
	_ensure()
	var spec: Dictionary = cfg.get("held", {}).get(item_id, {})
	var v: Dictionary = spec.get(pose, spec.get("view", cfg.get("hands", {}).get("view", {})))
	var t := Transform3D(Basis.from_euler(_vec(v.get("rot_deg")) * (PI / 180.0)), Vector3.ZERO)
	if v.has("grip_at"):
		t.origin = _vec(v["grip_at"]) - t.basis * _vec(spec.get("grip"))
	else:
		t.origin = _vec(v.get("pos"))
	return t


const SIGHT_GAP := 0.012  # 겨눌 때 총 윗면이 화면 가운데보다 이만큼 아래에 온다
const SIGHT_FORWARD := 0.04


## 겨눈 자세. "aim"이 없는 총은 총 윗면이 화면 가운데 바로 아래에 곧게 오게 한다.
static func held_aim(item_id: String) -> Transform3D:
	_ensure()
	if cfg.get("held", {}).get(item_id, {}).has("aim") or ItemDB.get_gun(item_id).is_empty():
		return held_view(item_id, "aim")
	var parts := held_parts(item_id)
	if parts.is_empty():
		return held_view(item_id)
	var box := parts_aabb(parts)
	return Transform3D(Basis.IDENTITY, Vector3(-box.get_center().x, -box.end.y - SIGHT_GAP, held_view(item_id).origin.z + SIGHT_FORWARD))


## 쥐는 손 {"right"/"left": {at, thumb, elbow}}(Vector3). at·thumb는 든 물건 기준(맨손이면 카메라 기준), elbow는 카메라 기준.
static func held_hands(item_id: String) -> Dictionary:
	_ensure()
	var spec: Dictionary = cfg.get("hands", {}).get("fists", {})
	if not item_id.is_empty():
		var held: Dictionary = cfg.get("held", {}).get(item_id, {})
		spec = held.get("hands", {"right": {"at": held.get("grip", [0, 0, 0])}})
	var out := {}
	for side: String in ["right", "left"]:
		if spec.has(side):
			out[side] = _hand(side, spec[side])
	return out


## 재장전 때 탄창을 잡는 왼손. 설정이 없으면 원래 잡던 자리.
static func held_magazine_hand(item_id: String) -> Dictionary:
	_ensure()
	var spec: Dictionary = cfg.get("held", {}).get(item_id, {}).get("hands", {})
	return _hand("left", spec.get("magazine", spec.get("left", {})))


static func _hand(side: String, spec: Dictionary) -> Dictionary:
	var elbows: Dictionary = cfg.get("hands", {}).get("elbow", {})
	return {"at": _vec(spec.get("at")), "thumb": _vec(spec.get("thumb", [0, 0, -1])).normalized(), "elbow": _vec(spec.get("elbow", elbows.get(side, [0, -1, 1])))}


## 손을 물건(카메라 기준 변환 held)에 쥐인 팔 변환. 팔 모델 좌표: 원점 = 쥔 곳, +Y = 엄지 쪽, +Z = 팔꿈치 쪽.
## 물건이 어떻게 돌아도 손은 자루를 축으로만 돌아 elbow(카메라 기준 방향)에 팔꿈치를 가장 가깝게 둔다.
static func arm_transform(hand: Dictionary, held: Transform3D, elbow: Vector3) -> Transform3D:
	var y := (held.basis * (hand["thumb"] as Vector3)).normalized()
	var z := (elbow - y * elbow.dot(y)).normalized()
	return Transform3D(Basis(y.cross(z), y, z), held * (hand["at"] as Vector3))


## 휘두르는 방식(ViewModel.SWINGS의 이름).
static func held_swing(item_id: String) -> String:
	_ensure()
	return str(cfg.get("held", {}).get(item_id, {}).get("swing", "chop"))


static func _vec(v: Variant) -> Vector3:
	return Vector3(v[0], v[1], v[2]) if v is Array and (v as Array).size() == 3 else Vector3.ZERO


## 1인칭 팔 모델 조각({mesh, xform, material}). side = right/left.
## look = 입은 것의 색: glove(손을 덮는 장갑), sleeve(손목까지 내려오는 소매).
static func arm_part(side: String, look: Dictionary = {}) -> Dictionary:
	_ensure()
	var parts := file_parts(str(cfg.get("hands", {}).get("models", {}).get(side, "")))
	if parts.is_empty():
		return {}
	var mesh: Mesh = parts[0]["mesh"]
	if not look.is_empty():
		var key := "%s|%s" % [side, look]
		if not _dressed_arms.has(key):
			_dressed_arms[key] = _dress_arm(mesh, look)
		mesh = _dressed_arms[key]
	return {"mesh": mesh, "xform": parts[0]["xform"], "material": vertex_color_material()}


## 팔 메시의 살·장갑·소매를 정점 색으로 구분해 입은 것의 색으로 바꾸고 옷 두께만큼 부풀린다. 원점 = 손, +Z = 팔꿈치 쪽.
static func _dress_arm(mesh: Mesh, look: Dictionary) -> ArrayMesh:
	var arrays := mesh.surface_get_arrays(0)
	var pos: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var nor: PackedVector3Array = arrays[Mesh.ARRAY_NORMAL]
	var col: PackedColorArray = arrays[Mesh.ARRAY_COLOR]
	for i in pos.size():
		var skin := col[i].r > ARM_SKIN_RED
		var old_sleeve := col[i].g > col[i].r
		var on_hand := not old_sleeve and (not skin or pos[i].z < ARM_WRIST_Z)
		if on_hand and look.has("glove"):
			col[i] = (look["glove"] as Color) * (1.0 if skin else 0.72)  # 손등 덧댐은 더 어둡게
			pos[i] += nor[i] * GLOVE_THICKNESS
		elif not on_hand and look.has("sleeve"):
			col[i] = look["sleeve"]
			pos[i] += nor[i] * (SLEEVE_THICKNESS if not old_sleeve else 0.002)
		col[i].a = 1.0
	arrays[Mesh.ARRAY_VERTEX] = pos
	arrays[Mesh.ARRAY_COLOR] = col
	var out := ArrayMesh.new()
	out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return out


## 1인칭 화면용 재질(손·든 물건): 깊이를 앞으로 당겨 벽에 바짝 붙어도 벽 속으로 파묻히지 않는다. 원래 재질마다 하나를 공유.
static func view_material(source: Material) -> Material:
	var base := source as BaseMaterial3D
	if base == null:
		return source
	if not _view_mats.has(base):
		var m: BaseMaterial3D = base.duplicate()
		m.use_z_clip_scale = true
		m.z_clip_scale = VIEW_CLIP_SCALE
		_view_mats[base] = m
	return _view_mats[base]


## 총구 위치(WeaponView 기준). 설정 muzzle = 모델 상자 안 비율 [왼→오른쪽, 아래→위, 앞→뒤], 없으면 [0.5, 0.8, 0](앞 끝 위쪽).
static func held_muzzle(item_id: String) -> Vector3:
	_ensure()
	var parts := held_parts(item_id)
	if parts.is_empty():
		return Vector3(0, 0.05, -0.3)
	var f := Vector3(0.5, 0.8, 0.0)
	var m: Variant = cfg.get("held", {}).get(item_id, {}).get("muzzle")
	if m is Array and (m as Array).size() == 3:
		f = Vector3(m[0], m[1], m[2])
	var box := parts_aabb(parts)
	return box.position + box.size * f


## 파밍 상자 모델(조각 배열): 상자 크기(size)에 맞춰 늘이고 줄인다. empty면 어둡게 칠한 판(다 뒤진 상자). 설정이 없으면 [].
static func container_parts(kind: String, size: Vector3, empty := false) -> Array:
	_ensure()
	var key := "containers/%s/%s" % [kind, size]
	if not _variants.has(key):
		var spec: Dictionary = cfg.get("containers", {}).get(kind, {}).duplicate()
		if spec.is_empty():
			_variants[key] = []
			_variants[key + "/empty"] = []
		else:
			if not spec.get("natural", false):
				spec["fit"] = size  # natural(차량)은 원래 크기 그대로
			var parts := build(spec)
			_variants[key] = parts
			_variants[key + "/empty"] = darkened_parts(parts, float(cfg.get("container_empty_darken", 0.55)))
	return _variants[key + "/empty"] if empty else _variants[key]


## 마을·길가 소품 모델(data/models.json "props"). 없으면 [].
static func prop_parts(model: String) -> Array:
	_ensure()
	var key := "props/" + model
	if not _variants.has(key):
		var spec: Dictionary = prop_def(model)
		_variants[key] = build(spec) if not spec.is_empty() else []
	return _variants[key]


## 소품 설정({parts, collide, collide_pos, …}). 없으면 {}.
static func prop_def(model: String) -> Dictionary:
	_ensure()
	if model.begins_with("_"):
		return {}
	return cfg.get("props", {}).get(model, {})


## 소품 충돌 상자 {size, pos}(모델 원점 기준). 통과하는 소품이면 {}.
static func prop_collider(model: String) -> Dictionary:
	var d := prop_def(model)
	var c: Variant = d.get("collide")
	if not (c is Array) or (c as Array).size() != 3:
		return {}
	var p: Array = d.get("collide_pos", [0, float(c[1]) * 0.5, 0])
	return {"size": Vector3(c[0], c[1], c[2]), "pos": Vector3(p[0], p[1], p[2])}


## 밤에 켜지는 소품(가로등)의 전구 {part, surface, bulb}. part = 전구 갓이 든 조각 번호, surface = 그 메시의 갓 면,
## bulb = 소품 원점 기준 갓 아래 가운데(조각 변환 적용). 설정이 없거나 맞지 않으면 {}.
static func prop_lamp(model: String) -> Dictionary:
	var l: Variant = prop_def(model).get("lamp")
	if not (l is Dictionary):
		return {}
	var parts := prop_parts(model)
	var pi := int((l as Dictionary).get("part", 0))
	if pi < 0 or pi >= parts.size():
		return {}
	var si := int((l as Dictionary).get("surface", 0))
	if si < 0 or si >= (parts[pi]["mesh"] as Mesh).get_surface_count():
		return {}
	var b: Array = (l as Dictionary).get("bulb", [0, 0, 0])
	return {"part": pi, "surface": si, "bulb": (parts[pi]["xform"] as Transform3D) * Vector3(b[0], b[1], b[2])}


static var _dark_mats: Dictionary = {}  # "재질 id|정도" -> 재질


## 조각들의 재질을 어둡게 바꾼 판(메시는 그대로 공유, 재질은 원본마다 하나씩 공유). 재질이 없는 조각은 그대로.
static func darkened_parts(parts: Array, amount: float) -> Array:
	var out: Array = []
	for p: Dictionary in parts:
		var q := p.duplicate()
		var src := p.get("material") as StandardMaterial3D
		if src != null:
			var k := "%d|%.2f" % [src.get_instance_id(), amount]
			if not _dark_mats.has(k):
				var d := src.duplicate() as StandardMaterial3D
				d.albedo_color = src.albedo_color.darkened(amount)
				_dark_mats[k] = d
			q["material"] = _dark_mats[k]
		out.append(q)
	return out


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
	for group: String in ["resources", "held", "containers", "machines", "props"]:
		var g: Dictionary = cfg.get(group, {})
		for key: String in g:
			if key.begins_with("_"):
				continue
			var specs: Array = g[key] if g[key] is Array else [g[key]]
			for spec: Dictionary in specs:
				if spec.has("primitive") and primitive_parts(spec["primitive"]).is_empty():
					out.append("%s/%s: 모르는 기본 모양" % [group, key])
				for p: Dictionary in spec.get("parts", []):
					if p.has("primitive"):
						if primitive_parts(p["primitive"]).is_empty():
							out.append("%s/%s: 모르는 기본 모양" % [group, key])
						continue
					var file := str(p.get("file", ""))
					if file_parts(file).is_empty():
						out.append("%s/%s: 모델을 읽을 수 없음 %s" % [group, key, file])
	for pack: String in cfg.get("recolor", {}):
		for mat_name: String in cfg["recolor"][pack]:
			if not Color.html_is_valid(str(cfg["recolor"][pack][mat_name])):
				out.append("recolor/%s/%s: 색이 아님" % [pack, mat_name])
	var z: Dictionary = cfg.get("zombie", {})
	for key: String in z.get("models", {}):
		var f := str(z["models"][key].get("scene", ""))
		if not ResourceLoader.exists(MODEL_DIR + f):
			out.append("zombie/models/%s: 파일 없음 %s" % [key, f])
	for t: String in z.get("types", {}):
		var td: Dictionary = z["types"][t]
		if not z.get("models", {}).has(str(td.get("model", ""))):
			out.append("zombie/types/%s: 모델 설정 없음 %s" % [t, td.get("model", "")])
		if not Color.html_is_valid(str(td.get("tint", "#ffffff"))):
			out.append("zombie/types/%s: 색이 아님" % t)
		var tex := str(td.get("texture", ""))
		if tex != "" and not ResourceLoader.exists(MODEL_DIR + tex):
			out.append("zombie/types/%s: 텍스처 없음 %s" % [t, tex])
		for a: Dictionary in td.get("attach", []):
			if not Color.html_is_valid(str(a.get("color", "#ffffff"))) or not (a.has("size") or a.has("radius")):
				out.append("zombie/types/%s: attach 모양·색이 잘못됨" % t)
	return out


# --- 좀비(뼈대 애니메이션) ---
# data/models.json "zombie": models(모델 파일·높이), types(좀비 종류 → 모델·색), anims(동작 → 모델 안 애니메이션 이름 후보), loop(반복 동작)

static var _zombie_mats: Dictionary = {}
static var _zombie_scenes: Dictionary = {}  # 모델 키 -> PackedScene. 계속 들고 있어야 좀비가 모두 사라져도 다시 읽지 않는다(애니메이션 반복 설정도 유지).


static func zombie_spec() -> Dictionary:
	_ensure()
	return cfg.get("zombie", {})


## 좀비 종류가 쓰는 모델 설정 {key, scene, height, tint}. 없으면 {}.
static func zombie_model_spec(type_id: String) -> Dictionary:
	var spec := zombie_spec()
	var types: Dictionary = spec.get("types", {})
	var t: Dictionary = types.get(type_id, types.get("default", {}))
	var key := str(t.get("model", ""))
	var m: Dictionary = spec.get("models", {}).get(key, {})
	if m.is_empty() or not ResourceLoader.exists(MODEL_DIR + str(m.get("scene", ""))):
		return {}
	var out := m.duplicate()
	out["key"] = key
	out["tint"] = str(t.get("tint", "#ffffff"))
	out["texture"] = str(t.get("texture", ""))
	return out


static func has_zombie_model(type_id := "walker") -> bool:
	return not zombie_model_spec(type_id).is_empty()


## 좀비 모델 파일을 미리 읽어 둔다(게임 시작 때). 이미 읽었으면 아무것도 안 한다.
static func preload_zombie_models() -> void:
	var models: Dictionary = zombie_spec().get("models", {})
	for key: String in models:
		var f := MODEL_DIR + str(models[key].get("scene", ""))
		if not _zombie_scenes.has(key) and ResourceLoader.exists(f):
			_zombie_scenes[key] = load(f)


## 좀비 모델 하나를 만든다: {root, mesh, skeleton, player, anims(동작 → 애니메이션 이름)}. 모델이 없으면 {}.
## 애니메이션은 모델 파일에 든 것을 그대로 쓴다(같은 모델끼리 공유). 진행은 수동(Zombie가 거리별 빈도로 advance).
static func make_zombie_model(type_id: String) -> Dictionary:
	var ms := zombie_model_spec(type_id)
	if ms.is_empty():
		return {}
	var spec := zombie_spec()
	var key := str(ms["key"])
	if not _zombie_scenes.has(key):
		_zombie_scenes[key] = load(MODEL_DIR + str(ms["scene"]))
	var inst: Node3D = (_zombie_scenes[key] as PackedScene).instantiate()
	var skel := inst.find_child("Skeleton3D", true, false) as Skeleton3D
	var ap := inst.find_child("AnimationPlayer", true, false) as AnimationPlayer
	var mesh: MeshInstance3D = null
	for n in inst.find_children("*", "MeshInstance3D", true, false):
		mesh = n
		break
	if skel == null or mesh == null or ap == null:
		inst.free()
		return {}
	# 반복 동작 설정(애니메이션 리소스는 같은 모델의 모든 인스턴스가 공유한다. 값만 바꾸므로 매번 해도 싸다)
	var loops: Array = spec.get("loop", [])
	for an in ap.get_animation_list():
		ap.get_animation(an).loop_mode = Animation.LOOP_LINEAR if loops.has(_action_of(an, spec)) else Animation.LOOP_NONE
	var wrapper := Node3D.new()
	wrapper.name = "Model"
	var s := float(ms.get("height", 1.75)) / maxf(mesh.mesh.get_aabb().size.y, 0.01)
	wrapper.transform = Transform3D(Basis(Vector3.UP, deg_to_rad(float(spec.get("yaw_deg", 180.0)))).scaled(Vector3.ONE * s), Vector3.ZERO)
	wrapper.add_child(inst)
	ap.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	mesh.visibility_range_end = 110.0
	mesh.lod_bias = float(spec.get("lod_bias", 1.0))
	mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF  # 그림자는 Zombie가 가까울 때만 켠다(그림자 그리기는 LOD가 잘 안 내려가 삼각형이 많다)
	var names := {}
	var candidates: Dictionary = spec.get("anims", {})
	for action: String in candidates:
		for an in candidates[action]:
			if ap.has_animation(str(an)):
				names[action] = str(an)
				break
	return {"root": wrapper, "mesh": mesh, "skeleton": skel, "player": ap, "anims": names, "model": key}


## 좀비 종류의 장식(data/models.json zombie.types.*.attach: 방어판·산 주머니 등)을 뼈에 붙인다. 붙인 노드들.
## 위치·크기는 메시 원본 자세에서 잰 값이다(발이 원점, 앞 = -Z, 키 = 모델 height, m). 뼈 하나·재질 하나마다 메시 하나로 합친다.
static func attach_zombie_parts(type_id: String, model_root: Node3D, mesh: MeshInstance3D, skel: Skeleton3D) -> Array[Node3D]:
	return _attach_parts(type_id, zombie_spec().get("types", {}).get(type_id, {}).get("attach", []), model_root, mesh, skel)


static func _attach_parts(type_id: String, specs: Array, model_root: Node3D, mesh: MeshInstance3D, skel: Skeleton3D) -> Array[Node3D]:
	var out: Array[Node3D] = []
	if specs.is_empty():
		return out
	var body_to_mesh := _transform_between(model_root, mesh).affine_inverse()
	var groups := {}  # "뼈|색|빛|방어판" -> 장식 설정들
	for a: Dictionary in specs:
		var key := "%s|%s|%s|%s" % [a["bone"], a.get("color", ""), a.get("glow", 0.0), a.get("armor", false)]
		if not groups.has(key):
			groups[key] = []
		groups[key].append(a)
	for key: String in groups:
		var first: Dictionary = groups[key][0]
		# 메시 원본 자세 → 뼈 공간. 뼈대의 쉬는 자세는 메시 원본 자세와 달라서 스킨에 적힌 값을 써야 몸에 붙는다
		var to_bone: Variant = _bind_pose(mesh.skin, skel, str(first["bone"]))
		if to_bone == null:
			push_error("ModelLibrary: %s에 없는 뼈 %s" % [type_id, first["bone"]])
			continue
		var node := BoneAttachment3D.new()
		node.bone_name = str(first["bone"])
		skel.add_child(node)
		var mi := MeshInstance3D.new()
		mi.mesh = _attach_mesh(type_id + "|" + key, groups[key], to_bone * body_to_mesh)
		mi.material_override = _attach_material(first)
		mi.visibility_range_end = 60.0
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		node.add_child(mi)
		if bool(first.get("armor", false)):
			node.set_meta("armor", true)
		out.append(node)
	return out


static func _bind_pose(skin: Skin, skel: Skeleton3D, bone: String) -> Variant:
	for i in skin.get_bind_count():
		var bone_name := skin.get_bind_name(i)
		if String(bone_name) == bone or (bone_name.is_empty() and skin.get_bind_bone(i) == skel.find_bone(bone)):
			return skin.get_bind_pose(i)
	return null


static var _attach_meshes: Dictionary = {}
static var _attach_mats: Dictionary = {}


static func _attach_mesh(key: String, specs: Array, to_bone: Transform3D) -> Mesh:
	if _attach_meshes.has(key):
		return _attach_meshes[key]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for a: Dictionary in specs:
		var shape: PrimitiveMesh
		if a.has("radius"):
			var s := SphereMesh.new()
			s.radius = float(a["radius"])
			s.height = s.radius * 2.0
			s.radial_segments = 14 if a.has("scale") else 10
			s.rings = 7 if a.has("scale") else 5
			shape = s
		else:
			var b := BoxMesh.new()
			b.size = Vector3(a["size"][0], a["size"][1], a["size"][2])
			shape = b
		var rot: Array = a.get("rot_deg", [0, 0, 0])
		var pos: Array = a.get("pos", [0, 0, 0])
		var basis := Basis.from_euler(Vector3(deg_to_rad(rot[0]), deg_to_rad(rot[1]), deg_to_rad(rot[2])))
		if a.has("scale"):  # 납작한 공(철모)
			basis = basis.scaled_local(Vector3(a["scale"][0], a["scale"][1], a["scale"][2]))
		st.append_from(shape, 0, to_bone * Transform3D(basis, Vector3(pos[0], pos[1], pos[2])))
	_attach_meshes[key] = st.commit()
	return _attach_meshes[key]


static func _attach_material(a: Dictionary) -> StandardMaterial3D:
	var glow := float(a.get("glow", 0.0))
	var key := "%s|%s" % [a.get("color", "#ffffff"), glow]
	if not _attach_mats.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = Color.html(str(a.get("color", "#ffffff")))
		m.metallic = float(a.get("metallic", 0.0))
		m.roughness = float(a.get("roughness", 0.8))
		if glow > 0.0:
			m.emission_enabled = true
			m.emission = m.albedo_color
			m.emission_energy_multiplier = glow
		_attach_mats[key] = m
	return _attach_mats[key]


## 좀비 몸 공간(root의 부모)에서 본 node의 변환. 트리에 들어 있지 않아도 된다.
static func _transform_between(root: Node3D, node: Node3D) -> Transform3D:
	var t := Transform3D.IDENTITY
	var n: Node = node
	while n != null:
		if n is Node3D:
			t = (n as Node3D).transform * t
		if n == root:
			break
		n = n.get_parent()
	return t


static func preload_survivor_models() -> void:
	for id: String in SurvivorDB.characters():
		var f := MODEL_DIR + str(SurvivorDB.character(id).get("scene", ""))
		if not _person_scenes.has("survivor/" + id) and ResourceLoader.exists(f):
			_person_scenes["survivor/" + id] = load(f)


## 생존자 모델 하나: {root, mesh, skeleton, player, anims, weapon}. 손 무기는 data의 weapon 하나만 남긴다. 없으면 {}.
## 애니메이션 진행은 수동(Survivor가 가까울 때만 advance).
static func make_survivor_model(character: String) -> Dictionary:
	var ch := SurvivorDB.character(character)
	if ch.is_empty():
		return {}
	return _make_person("survivor/" + character, {
		"scene": ch.get("scene", ""), "height": ch.get("height", 1.75), "yaw_deg": SurvivorDB.value("yaw_deg", 180.0),
		"anims": SurvivorDB.value("anims", {}), "loop": SurvivorDB.value("loop", []),
	}, str(SurvivorDB.value("weapon", "Pistol")))


## 무장 과학자 모델 하나(형식은 생존자와 같다). 옷 텍스처와 장비를 입힌다.
static func make_scientist_model(type_id: String) -> Dictionary:
	var t := ScientistDB.get_type(type_id)
	var m := _make_person("scientist", ScientistDB.cfg()["model"], str(t["gun"]["model"]))
	if m.is_empty():
		return {}
	var mesh: MeshInstance3D = m["mesh"]
	mesh.material_override = _outfit_material(ScientistDB.outfit_path(type_id), mesh.mesh.surface_get_material(0))
	mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF  # 가까울 때만 켠다(Scientist)
	_attach_parts("scientist/" + type_id, t.get("attach", []), m["root"], mesh, m["skeleton"])
	return m


static func preload_scientist_models() -> void:
	for id: String in ScientistDB.types():
		var m := make_scientist_model(id)
		if not m.is_empty():
			(m["root"] as Node).free()


static var _outfit_mats: Dictionary = {}


static func _outfit_material(texture: String, source: Material) -> StandardMaterial3D:
	if not _outfit_mats.has(texture):
		var m: StandardMaterial3D = (source as StandardMaterial3D).duplicate() if source is StandardMaterial3D else StandardMaterial3D.new()
		m.albedo_texture = load(texture)
		m.roughness = 0.85
		m.metallic = 0.0
		_outfit_mats[texture] = m
	return _outfit_mats[texture]


static var _person_scenes: Dictionary = {}  # 구분 이름 -> PackedScene(계속 들고 있어야 반복 설정이 유지된다)


static func _make_person(key: String, spec: Dictionary, keep: String) -> Dictionary:
	if not _person_scenes.has(key):
		var f := MODEL_DIR + str(spec.get("scene", ""))
		if not ResourceLoader.exists(f):
			return {}
		_person_scenes[key] = load(f)
	var inst: Node3D = (_person_scenes[key] as PackedScene).instantiate()
	var skel := inst.find_child("Skeleton3D", true, false) as Skeleton3D
	var ap := inst.find_child("AnimationPlayer", true, false) as AnimationPlayer
	var body: MeshInstance3D = null
	var weapon: MeshInstance3D = null
	for n in inst.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.skin != null or mi.get_parent() is Skeleton3D:
			body = mi
		elif mi.name == keep:
			weapon = mi
		else:
			mi.visible = false
		mi.visibility_range_end = 110.0
	if skel == null or body == null or ap == null:
		inst.free()
		return {}
	var loops: Array = spec.get("loop", [])
	var candidates: Dictionary = spec.get("anims", {})
	var names := {}
	for action: String in candidates:
		for an in candidates[action]:
			if ap.has_animation(str(an)):
				names[action] = str(an)
				ap.get_animation(str(an)).loop_mode = Animation.LOOP_LINEAR if loops.has(action) else Animation.LOOP_NONE
				break
	var wrapper := Node3D.new()
	wrapper.name = "Model"
	var s := float(spec.get("height", 1.75)) / maxf(body.get_aabb().size.y, 0.01)
	wrapper.transform = Transform3D(Basis(Vector3.UP, deg_to_rad(float(spec.get("yaw_deg", 180.0)))).scaled(Vector3.ONE * s), Vector3.ZERO)
	wrapper.add_child(inst)
	ap.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	return {"root": wrapper, "mesh": body, "skeleton": skel, "player": ap, "anims": names, "weapon": weapon}


## 애니메이션 이름이 어떤 동작(idle, walk, run...)의 후보인지. 없으면 "".
static func _action_of(anim_name: String, spec: Dictionary) -> String:
	var candidates: Dictionary = spec.get("anims", {})
	for action: String in candidates:
		if (candidates[action] as Array).has(anim_name):
			return action
	return ""


## 좀비 종류의 몸 재질: 모델 원래 텍스처 × 종류 색(tint), 빛남(glow). 같은 조합은 공유.
static func zombie_material(type_id: String, source: Material, glow: Color) -> StandardMaterial3D:
	var ms := zombie_model_spec(type_id)
	var key := "%s|%s|%s|%s" % [ms.get("key", ""), ms.get("tint", ""), ms.get("texture", ""), glow.to_html()]
	if _zombie_mats.has(key):
		return _zombie_mats[key]
	var m: StandardMaterial3D = (source as StandardMaterial3D).duplicate() if source is StandardMaterial3D else StandardMaterial3D.new()
	m.albedo_color = Color.html(str(ms.get("tint", "#ffffff")))
	var tex := str(ms.get("texture", ""))
	if tex != "" and ResourceLoader.exists(MODEL_DIR + tex):
		m.albedo_texture = load(MODEL_DIR + tex)
	m.roughness = 0.9
	m.metallic = 0.0
	if glow.a > 0.0:
		m.emission_enabled = true
		m.emission = glow
	_zombie_mats[key] = m
	return m

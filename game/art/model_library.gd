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


## 재질 이름별 색을 정점 색으로 굽고 면을 하나로 합친다(텍스처 없는 팩: 그리기 호출이 면 수만큼 늘지 않게).
static func _merge_recolored(mesh: Mesh, recolor: Dictionary) -> ArrayMesh:
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var cols := PackedColorArray()
	var idxs := PackedInt32Array()
	for i in mesh.get_surface_count():
		if mesh.surface_get_primitive_type(i) != Mesh.PRIMITIVE_TRIANGLES:
			continue
		var src := mesh.surface_get_material(i)
		var mat_name := src.resource_name if src != null else ""
		var c := Color.html(str(recolor.get(mat_name, recolor.get("default", "#808080"))))
		var a := mesh.surface_get_arrays(i)
		var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var n: PackedVector3Array = a[Mesh.ARRAY_NORMAL]
		var base := verts.size()
		verts.append_array(v)
		if n.size() == v.size():
			norms.append_array(n)
		else:
			norms.resize(verts.size())  # 법선이 없으면 0(드묾)
		for k in v.size():
			cols.append(c)
		var ix: PackedInt32Array = a[Mesh.ARRAY_INDEX] if a[Mesh.ARRAY_INDEX] != null else PackedInt32Array()
		if ix.is_empty():
			for k in v.size():
				idxs.append(base + k)
		else:
			for k in ix:
				idxs.append(base + k)
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_COLOR] = cols
	arrays[Mesh.ARRAY_INDEX] = idxs
	var out := ArrayMesh.new()
	if not verts.is_empty():
		out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
		out.surface_set_material(0, vertex_color_material())
	return out


## 팩의 재질 이름 → 색 표(data/models.json "recolor"). 없으면 {}.
static func recolor_map(pack: String) -> Dictionary:
	_ensure()
	return cfg.get("recolor", {}).get(pack, {})


## glb 하나의 메시 조각들(루트 기준 변환 포함). 없거나 못 읽으면 [].
static func file_parts(file: String) -> Array:
	if _file_parts.has(file):
		return _file_parts[file]
	var parts: Array = []
	var path := MODEL_DIR + file
	var scene: PackedScene = load(path) if ResourceLoader.exists(path) else null
	if scene != null:
		var root := scene.instantiate()
		var pack := file.get_slice("/", 0)
		_collect(root, Transform3D.IDENTITY, parts, palette_material(pack), recolor_map(pack), true)
		root.free()
	_file_parts[file] = parts
	return parts


static func _collect(n: Node, parent_xf: Transform3D, out: Array, mat: Material, recolor: Dictionary, is_root: bool) -> void:
	var xf := parent_xf
	if n is Node3D and not is_root:
		xf = parent_xf * (n as Node3D).transform
	if n is MeshInstance3D and (n as MeshInstance3D).mesh != null:
		var mesh: Mesh = (n as MeshInstance3D).mesh
		if mat != null:
			mesh = mesh.duplicate()
			for i in mesh.get_surface_count():
				mesh.surface_set_material(i, mat)
		elif not recolor.is_empty():
			mesh = _merge_recolored(mesh, recolor)
		out.append({"mesh": mesh, "xform": xf})
	for c in n.get_children():
		_collect(c, xf, out, mat, recolor, false)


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
			spec["fit"] = size
			var parts := build(spec)
			_variants[key] = parts
			_variants[key + "/empty"] = darkened_parts(parts, float(cfg.get("container_empty_darken", 0.55)))
	return _variants[key + "/empty"] if empty else _variants[key]


static var _dark_mats: Dictionary = {}  # "재질 id|정도" -> 재질


## 조각들의 재질을 어둡게 바꾼 복사본(재질은 원본마다 하나씩 공유).
static func darkened_parts(parts: Array, amount: float) -> Array:
	var out: Array = []
	for p: Dictionary in parts:
		var mesh: Mesh = (p["mesh"] as Mesh).duplicate()
		for i in mesh.get_surface_count():
			var src := mesh.surface_get_material(i) as StandardMaterial3D
			if src == null:
				continue
			var k := "%d|%.2f" % [src.get_instance_id(), amount]
			if not _dark_mats.has(k):
				var d := src.duplicate() as StandardMaterial3D
				d.albedo_color = src.albedo_color.darkened(amount)
				_dark_mats[k] = d
			mesh.surface_set_material(i, _dark_mats[k])
		out.append({"mesh": mesh, "xform": p["xform"]})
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
	for group: String in ["resources", "held", "containers"]:
		var g: Dictionary = cfg.get(group, {})
		for key: String in g:
			if key.begins_with("_"):
				continue
			var specs: Array = g[key] if g[key] is Array else [g[key]]
			for spec: Dictionary in specs:
				for p: Dictionary in spec.get("parts", []):
					var file := str(p.get("file", ""))
					if file_parts(file).is_empty():
						out.append("%s/%s: 모델을 읽을 수 없음 %s" % [group, key, file])
	for pack: String in cfg.get("recolor", {}):
		for mat_name: String in cfg["recolor"][pack]:
			if not Color.html_is_valid(str(cfg["recolor"][pack][mat_name])):
				out.append("recolor/%s/%s: 색이 아님" % [pack, mat_name])
	var z: Dictionary = cfg.get("zombie", {})
	if not z.is_empty():
		var files: Array = [str(z.get("scene", ""))]
		for a: String in z.get("anims", {}):
			files.append(str(z["anims"][a].get("file", "")))
		for s: String in z.get("skins", {}):
			files.append(str(z["skins"][s]))
		for f: String in files:
			if not ResourceLoader.exists(MODEL_DIR + f):
				out.append("zombie: 파일 없음 %s" % f)
	return out


# --- 좀비(뼈대 애니메이션) ---

static var _zombie_lib: AnimationLibrary = null
static var _zombie_mats: Dictionary = {}


static func zombie_spec() -> Dictionary:
	_ensure()
	return cfg.get("zombie", {})


static func has_zombie_model() -> bool:
	var s := zombie_spec()
	return not s.is_empty() and ResourceLoader.exists(MODEL_DIR + str(s.get("scene", "")))


## 좀비 애니메이션 묶음(idle, move). 모든 좀비가 하나를 공유한다.
static func zombie_animations() -> AnimationLibrary:
	if _zombie_lib != null:
		return _zombie_lib
	var lib := AnimationLibrary.new()
	var anims: Dictionary = zombie_spec().get("anims", {})
	for key: String in anims:
		var path := MODEL_DIR + str(anims[key].get("file", ""))
		if not ResourceLoader.exists(path):
			load_errors.append("좀비 애니메이션 없음: " + path)
			continue
		var inst := (load(path) as PackedScene).instantiate()
		var ap := inst.find_child("AnimationPlayer", true, false) as AnimationPlayer
		var found: Animation = null
		if ap != null:
			for name in ap.get_animation_list():
				var a := ap.get_animation(name)
				# 모델 파일마다 붙어 있는 짧은 자세 클립(Targeting Pose)은 건너뛴다
				if found == null or a.length > found.length:
					found = a
		if found != null:
			var a2: Animation = found.duplicate()
			a2.loop_mode = Animation.LOOP_LINEAR
			lib.add_animation(key, a2)
		inst.free()
	_zombie_lib = lib
	return lib


## 좀비 모델 하나를 만든다: {root, mesh, skeleton, player}. 모델이 없으면 {}.
static func make_zombie_model() -> Dictionary:
	if not has_zombie_model():
		return {}
	var spec := zombie_spec()
	var inst: Node3D = (load(MODEL_DIR + str(spec["scene"])) as PackedScene).instantiate()
	var skel := inst.find_child("Skeleton3D", true, false) as Skeleton3D
	var mesh: MeshInstance3D = null
	for n in inst.find_children("*", "MeshInstance3D", true, false):
		mesh = n
		break
	if skel == null or mesh == null:
		inst.free()
		return {}
	# 쉬는 자세의 머리 끝 높이로 크기를 맞춘다
	var top := 0.0
	var root_xf := Transform3D.IDENTITY
	var p := skel.get_parent()
	while p != null and p != inst:
		if p is Node3D:
			root_xf = (p as Node3D).transform * root_xf
		p = p.get_parent()
	for i in skel.get_bone_count():
		top = maxf(top, (root_xf * skel.get_bone_global_rest(i)).origin.y)
	var wrapper := Node3D.new()
	wrapper.name = "Model"
	var s := float(spec.get("height", 1.75)) / maxf(top, 0.01)
	wrapper.transform = Transform3D(Basis(Vector3.UP, deg_to_rad(float(spec.get("yaw_deg", 0.0)))).scaled(Vector3.ONE * s), Vector3.ZERO)
	wrapper.add_child(inst)
	var ap := AnimationPlayer.new()
	ap.name = "Anim"
	inst.add_child(ap)  # root_node 기본값 ".." = 모델 루트, 트랙 경로 "Root/Skeleton3D:뼈"
	ap.add_animation_library("", zombie_animations())
	ap.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	mesh.visibility_range_end = 110.0
	return {"root": wrapper, "mesh": mesh, "skeleton": skel, "player": ap}


## 좀비 종류의 몸 재질(피부 텍스처 × 종류 색, 빛남). 같은 조합은 공유.
static func zombie_material(type_id: String, base_color: Color, glow: Color) -> StandardMaterial3D:
	var spec := zombie_spec()
	var skins: Dictionary = spec.get("skins", {})
	var skin := str(skins.get(type_id, skins.get("default", "")))
	var key := "%s|%s|%s" % [skin, base_color.to_html(), glow.to_html()]
	if _zombie_mats.has(key):
		return _zombie_mats[key]
	var m := StandardMaterial3D.new()
	if skin != "" and ResourceLoader.exists(MODEL_DIR + skin):
		m.albedo_texture = load(MODEL_DIR + skin)
		m.albedo_color = Color.WHITE.lerp(base_color, float(spec.get("tint", 0.35)))
	else:
		m.albedo_color = base_color
	m.roughness = 0.9
	if glow.a > 0.0:
		m.emission_enabled = true
		m.emission = glow
	_zombie_mats[key] = m
	return m

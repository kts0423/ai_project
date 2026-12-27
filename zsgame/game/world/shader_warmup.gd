## 게임 중에 처음 보는 모양이 나올 때마다 드라이버가 셰이더를 준비하느라 화면이 멈추지 않게,
## 월드를 여는 동안(불러오는 화면 뒤) 알려진 모양을 작은 조각으로 한 번씩 그려 둔다.
## 모양 = 재질의 셰이더 조건 + 메시의 점 형식. 목록은 tools/probe_pipes.tscn 이 섬을 돌며 모은다(data/shader_looks.json).
class_name ShaderWarmup
extends Node3D

const PATH := "res://data/shader_looks.json"
const FRAMES := 3  # 이만큼 그린 뒤 조각을 치운다
const SIZE := 0.01

static var _kept: Array[Material] = []  # 재질이 사라지면 준비한 셰이더도 버려지므로 들고 있는다
static var _defaults := {}

var _left := FRAMES


static func looks() -> Array:
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(PATH))
	return data["looks"] if data is Dictionary else []


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS  # 불러오는 동안 게임은 멈춰 있다
	_kept.clear()
	for look: Dictionary in looks():
		var piece := make(look)
		if piece != null:
			add_child(piece)
			_kept.append(piece.material_override)


func _process(_delta: float) -> void:
	# 카메라 바로 앞에 두어 그 화면에서 준비가 끝나게 한다
	var cam := get_viewport().get_camera_3d()
	if cam != null:
		global_position = cam.global_position - cam.global_basis.z * 2.0
	_left -= 1
	if _left < 0:
		queue_free()


## 물건 하나가 쓰는 모양들.
static func looks_of(g: GeometryInstance3D) -> Array[Dictionary]:
	var out: Array[Dictionary] = []
	var mesh: Mesh = null
	if g is MeshInstance3D:
		mesh = (g as MeshInstance3D).mesh
	elif g is MultiMeshInstance3D and (g as MultiMeshInstance3D).multimesh != null:
		mesh = (g as MultiMeshInstance3D).multimesh.mesh
	if mesh == null:
		return out
	for i in mesh.get_surface_count():
		var mat := g.material_override
		if mat == null and g is MeshInstance3D:
			mat = (g as MeshInstance3D).get_active_material(i)
		if mat == null:
			mat = mesh.surface_get_material(i)
		var form := int(mesh.surface_get_format(i)) if mesh is ArrayMesh else 0
		for m: Material in [mat, g.material_overlay]:
			while m != null:
				var look := _material_look(m)
				if not look.is_empty():
					look["form"] = form
					out.append(look)
				m = m.next_pass
	return out


static func _material_look(m: Material) -> Dictionary:
	if m is ShaderMaterial:
		var sh := (m as ShaderMaterial).shader
		return {"shader": sh.resource_path} if sh != null and sh.resource_path.ends_with(".gdshader") else {}
	if not m is StandardMaterial3D:
		return {}
	if _defaults.is_empty():
		var plain := StandardMaterial3D.new()
		for p in plain.get_property_list():
			var name: String = p["name"]
			if not name.begins_with("resource_") and (p["type"] == TYPE_BOOL or (p["type"] == TYPE_INT and p["hint"] == PROPERTY_HINT_ENUM)):
				_defaults[name] = int(plain.get(name))
	var set_to := {}
	for name: String in _defaults:
		var v := int(m.get(name))
		if v != int(_defaults[name]):
			set_to[name] = v
	return {"set": set_to}


## 모양 하나를 그리는 작은 조각. 셰이더 파일이 없어졌으면 null.
static func make(look: Dictionary) -> MeshInstance3D:
	var mat: Material
	if look.has("shader"):
		if not ResourceLoader.exists(look["shader"]):
			return null
		mat = ShaderMaterial.new()
		(mat as ShaderMaterial).shader = load(look["shader"])
	else:
		mat = StandardMaterial3D.new()
		for name: String in look["set"]:
			mat.set(name, int(look["set"][name]))
	var piece := MeshInstance3D.new()
	piece.mesh = _triangle(int(look["form"]))
	piece.material_override = mat
	return piece


## 점 형식이 form 과 같은 작은 세모. 0이면 기본 도형(상자·공)과 같은 형식.
static func _triangle(form: int) -> Mesh:
	if form == 0:
		var box := BoxMesh.new()
		box.size = Vector3.ONE * SIZE
		return box
	var a := []
	a.resize(Mesh.ARRAY_MAX)
	a[Mesh.ARRAY_VERTEX] = PackedVector3Array([Vector3.ZERO, Vector3(SIZE, 0, 0), Vector3(0, SIZE, 0)])
	if form & Mesh.ARRAY_FORMAT_NORMAL:
		a[Mesh.ARRAY_NORMAL] = PackedVector3Array([Vector3.BACK, Vector3.BACK, Vector3.BACK])
	if form & Mesh.ARRAY_FORMAT_TANGENT:
		a[Mesh.ARRAY_TANGENT] = PackedFloat32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1])
	if form & Mesh.ARRAY_FORMAT_COLOR:
		a[Mesh.ARRAY_COLOR] = PackedColorArray([Color.WHITE, Color.WHITE, Color.WHITE])
	if form & Mesh.ARRAY_FORMAT_TEX_UV:
		a[Mesh.ARRAY_TEX_UV] = PackedVector2Array([Vector2.ZERO, Vector2.RIGHT, Vector2.DOWN])
	if form & Mesh.ARRAY_FORMAT_TEX_UV2:
		a[Mesh.ARRAY_TEX_UV2] = PackedVector2Array([Vector2.ZERO, Vector2.RIGHT, Vector2.DOWN])
	for i in 4:
		if form & (Mesh.ARRAY_FORMAT_CUSTOM0 << i):
			var kind := (form >> (Mesh.ARRAY_FORMAT_CUSTOM_BASE + i * Mesh.ARRAY_FORMAT_CUSTOM_BITS)) & Mesh.ARRAY_FORMAT_CUSTOM_MASK
			a[Mesh.ARRAY_CUSTOM0 + i] = _custom(kind)
	var many := 8 if form & Mesh.ARRAY_FLAG_USE_8_BONE_WEIGHTS else 4
	if form & Mesh.ARRAY_FORMAT_BONES:
		var bones := PackedInt32Array()
		bones.resize(3 * many)
		a[Mesh.ARRAY_BONES] = bones
	if form & Mesh.ARRAY_FORMAT_WEIGHTS:
		var weights := PackedFloat32Array()
		weights.resize(3 * many)
		for i in 3:
			weights[i * many] = 1.0
		a[Mesh.ARRAY_WEIGHTS] = weights
	if form & Mesh.ARRAY_FORMAT_INDEX:
		a[Mesh.ARRAY_INDEX] = PackedInt32Array([0, 1, 2])
	var m := ArrayMesh.new()
	const ARRAYS := (1 << Mesh.ARRAY_MAX) - 1
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a, [], {}, (form & ~ARRAYS) & 0xffffffff)
	return m


static func _custom(kind: int) -> Variant:
	if kind <= Mesh.ARRAY_CUSTOM_RGBA_HALF:
		var bytes := PackedByteArray()
		bytes.resize(3 * [4, 4, 4, 8][kind])
		return bytes
	var floats := PackedFloat32Array()
	floats.resize(3 * (kind - Mesh.ARRAY_CUSTOM_R_FLOAT + 1))
	return floats

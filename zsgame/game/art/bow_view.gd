## 손에 든 활: 당긴 만큼 활대가 휘고 시위가 꺾인다. 활대 모양은 단계별로 한 번만 만들어 모든 활이 함께 쓴다.
## 좌표: 원점 = 화살이 지나는 높이의 활 몸통, +Y = 위쪽 활대, -Z = 화살이 나가는 쪽, 시위는 +Z 쪽. 손은 그 아래(GRIP_Y)를 쥔다.
class_name BowView
extends Node3D

const STEPS := 10  # 휜 정도의 단계 수
const LIMB := 0.66  # 활대 한쪽 길이(m)
const RINGS := 9
const SIDES := 6
const REST_BEND := [0.06, 0.42]  # 활대가 뿌리와 끝에서 기운 각도(라디안), 놓았을 때
const FULL_BEND := [0.09, 0.66]  # 다 당겼을 때. 당긴 손이 눈 옆으로 사라지지 않을 만큼만
const GRIP_Y := -0.048  # 가죽을 감은 손잡이의 가운데
const REST := Vector3(-0.025, 0.004, 0.0)  # 화살이 얹히는 곳: 활의 왼쪽, 쥔 손의 검지 위
const WOOD := Color(0.98, 0.72, 0.5)
const GRIP := Color(0.30, 0.20, 0.13)
const STRING := Color(0.86, 0.82, 0.7)
const GRAIN := preload("res://assets/textures/held/raw_wood_diff.jpg")
const GRAIN_BUMP := preload("res://assets/textures/held/raw_wood_nor.jpg")
const LEATHER := preload("res://assets/textures/hands/leather.jpg")
const LEATHER_BUMP := preload("res://assets/textures/hands/leather_nor.jpg")

static var _limbs: Array = []  # 단계 -> ArrayMesh
static var _string: CylinderMesh
static var _mats: Dictionary = {}

var draw := -1.0
var arrow: Node3D  # 시위에 건 화살(없으면 숨김)
var _limb_node: MeshInstance3D
var _strings: Array[MeshInstance3D] = []
var _arrow_id := ""


func _init() -> void:
	_limb_node = _node(null, _wood())
	_node(_grip_mesh(), _leather()).position.y = GRIP_Y
	for i in 2:
		_strings.append(_node(_string_mesh(), _cord()))
	arrow = Node3D.new()
	add_child(arrow)
	set_draw(0.0)


func _node(mesh: Mesh, mat: Material) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.layers = ViewModel.NEAR_LAYER
	mi.mesh = mesh
	mi.material_override = ModelLibrary.view_material(mat)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)
	return mi


## 0 = 놓음, 1 = 다 당김.
func set_draw(k: float) -> void:
	k = clampf(k, 0.0, 1.0)
	if is_equal_approx(k, draw):
		return
	draw = k
	var step := roundi(k * STEPS)
	_limb_node.mesh = limb_mesh(step)
	for i in 2:
		_strings[i].transform = _string_xf(float(step) / STEPS, k, 1.0 if i == 0 else -1.0)
	arrow.transform = nocked(k)


## 시위에 걸 화살. ""이면 없음.
func set_arrow(id: String) -> void:
	arrow.visible = not id.is_empty()
	if id == _arrow_id or id.is_empty():
		return
	_arrow_id = id
	for c in arrow.get_children():
		c.free()
	for part: Dictionary in ModelLibrary.held_parts(id):
		var mi := MeshInstance3D.new()
		mi.layers = ViewModel.NEAR_LAYER
		mi.mesh = part["mesh"]
		mi.material_override = ModelLibrary.view_material(part["material"])
		mi.transform = part["xform"]
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		arrow.add_child(mi)


# ---------------------------------------------------------------- 모양

## 바닥에 놓이거나 그림으로 보일 때의 활(조각 배열, ModelLibrary.held_parts).
static func parts() -> Array:
	return [
		{"mesh": limb_mesh(0), "xform": Transform3D.IDENTITY, "material": _wood()},
		{"mesh": _grip_mesh(), "xform": Transform3D(Basis.IDENTITY, Vector3(0, GRIP_Y, 0)), "material": _leather()},
		{"mesh": _string_mesh(), "xform": _string_xf(0.0, 0.0, 1.0), "material": _cord()},
		{"mesh": _string_mesh(), "xform": _string_xf(0.0, 0.0, -1.0), "material": _cord()},
	]


## 시위에서 화살이 걸리는 곳.
static func nock(k: float) -> Vector3:
	var tip := limb_point(1.0, k)
	return Vector3(0, 0, tip.z + sqrt(maxf(0.0, pow(limb_point(1.0, 0.0).y, 2) - tip.y * tip.y)))


## 시위에 걸려 활에 얹힌 화살의 자세(화살은 원점에서 -Z로 뻗음).
static func nocked(k: float) -> Transform3D:
	var from := nock(k)
	return Transform3D(Basis.looking_at(REST - from), from)


## 위쪽 활대 가운데 줄에서 뿌리부터 t(0~1)만큼 간 점.
static func limb_point(t: float, k: float) -> Vector3:
	var a := lerpf(REST_BEND[0], FULL_BEND[0], k)
	var b := lerpf(REST_BEND[1], FULL_BEND[1], k) - a
	# 기울기가 a + b·s인 곡선을 따라간 거리: ∫cos, ∫sin
	return Vector3(0, (sin(a + b * t) - sin(a)) / b, (cos(a) - cos(a + b * t)) / b) * LIMB


static func limb_mesh(step: int) -> ArrayMesh:
	if _limbs.is_empty():
		_limbs.resize(STEPS + 1)
	if _limbs[step] != null:
		return _limbs[step]
	var k := float(step) / STEPS
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for side: float in [1.0, -1.0]:
		var rings: Array = []
		for i in RINGS:
			var t := i / float(RINGS - 1)
			var c := limb_point(t, k)
			var ahead := limb_point(minf(t + 0.02, 1.02), k) - c
			var out := Vector3(0, -ahead.z, ahead.y).normalized()  # 활대의 앞뒤 방향
			var wide := lerpf(0.02, 0.01, t)
			var thick := lerpf(0.019, 0.009, t)
			var ring: Array[Vector3] = []
			for j in SIDES:
				var a := TAU * j / SIDES
				var p := c + Vector3.RIGHT * cos(a) * wide + out * sin(a) * thick
				ring.append(Vector3(p.x, p.y * side, p.z))
			rings.append(ring)
		for i in RINGS - 1:
			for j in SIDES:
				var q: Array = [rings[i][j], rings[i][(j + 1) % SIDES], rings[i + 1][(j + 1) % SIDES], rings[i + 1][j]]
				for v: int in ([0, 1, 2, 0, 2, 3] if side > 0.0 else [0, 2, 1, 0, 3, 2]):
					st.add_vertex(q[v])
	st.index()
	st.generate_normals()
	_limbs[step] = st.commit()
	return _limbs[step]


static func _grip_mesh() -> CylinderMesh:
	var m := CylinderMesh.new()
	m.top_radius = 0.023
	m.bottom_radius = 0.023
	m.height = 0.13
	m.radial_segments = 10
	m.rings = 1
	return m


static func _string_mesh() -> CylinderMesh:
	if _string == null:
		_string = CylinderMesh.new()
		_string.top_radius = 0.0022
		_string.bottom_radius = 0.0022
		_string.height = 1.0
		_string.radial_segments = 5
		_string.rings = 1
	return _string


## 활대 끝에서 화살 거는 곳까지 뻗은 시위 한쪽. 활대는 단계로 휘지만(limb) 시위는 당긴 손을 그대로 따라간다(k).
static func _string_xf(limb: float, k: float, side: float) -> Transform3D:
	var tip := limb_point(1.0, limb) * Vector3(1, side, 1)
	var to := nock(k) - tip
	var y := to.normalized()
	return Transform3D(Basis(Vector3.RIGHT, y, Vector3.RIGHT.cross(y)) * Basis.from_scale(Vector3(1, to.length(), 1)), tip + to * 0.5)


static func _wood() -> Material:
	return _photo("wood", GRAIN, GRAIN_BUMP, WOOD, 0.85, 0.35)


static func _leather() -> Material:
	return _photo("leather", LEATHER, LEATHER_BUMP, GRIP, 0.75, 0.13)


static func _cord() -> Material:
	return _photo("cord", LEATHER, LEATHER_BUMP, STRING, 0.95, 0.05)


## 사진을 입힌 재질. meters = 사진 한 장의 크기.
static func _photo(key: String, map: Texture2D, bump: Texture2D, tint: Color, rough: float, meters: float) -> Material:
	if not _mats.has(key):
		var m := SurfaceMat.new()
		m.albedo_texture = map
		m.normal_texture = bump
		m.albedo_color = tint
		m.roughness = rough
		m.meters = meters
		_mats[key] = m
	return _mats[key]

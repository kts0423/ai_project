## 컨베이어 하나의 모양: 띠, 화살표, 위를 지나가는 물건(MultiMesh). 계산은 FactorySim이 한다.
class_name ConveyorView
extends Node3D

const WIDTH := 0.45
const THICK := 0.08
const ITEM_SIZE := 0.24
const LAYER_INTERACT := 2

static var _belt_mat: StandardMaterial3D
static var _arrow_mat: StandardMaterial3D
static var _item_mat: StandardMaterial3D

var link_id := 0
var start := Vector3.ZERO
var end := Vector3.ZERO
var length := 1.0
var body: ConveyorBody
var _mm: MultiMesh


func setup(p_link_id: int, a: Vector3, b: Vector3, spacing: float) -> void:
	link_id = p_link_id
	start = a
	end = b
	length = maxf(0.1, a.distance_to(b))
	name = "Conveyor_%d" % link_id
	_make_materials()
	var mid := (a + b) * 0.5
	var basis := _basis_along(b - a)
	# 띠
	var belt := BoxMesh.new()
	belt.size = Vector3(WIDTH, THICK, length)
	var mi := MeshInstance3D.new()
	mi.mesh = belt
	mi.material_override = _belt_mat
	mi.transform = Transform3D(basis, mid - basis.y * (THICK * 0.5))
	add_child(mi)
	# 흐르는 방향 표시(1.5m마다 작은 막대)
	var arrow := BoxMesh.new()
	arrow.size = Vector3(WIDTH * 0.7, 0.02, 0.06)
	var n := maxi(1, floori(length / 1.5))
	for i in n:
		var t := (i + 0.5) / n
		var am := MeshInstance3D.new()
		am.mesh = arrow
		am.material_override = _arrow_mat
		am.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		am.transform = Transform3D(basis, a.lerp(b, t) + basis.y * 0.005)
		add_child(am)
	# 조준·철거용 충돌체(플레이어·좀비와는 부딪히지 않음)
	body = ConveyorBody.new()
	body.link_id = link_id
	body.collision_layer = LAYER_INTERACT
	body.collision_mask = 0
	var cs := CollisionShape3D.new()
	var shape := BoxShape3D.new()
	shape.size = Vector3(WIDTH, 0.25, length)
	cs.shape = shape
	cs.transform = Transform3D(basis, mid)
	body.add_child(cs)
	add_child(body)
	# 물건
	_mm = MultiMesh.new()
	_mm.transform_format = MultiMesh.TRANSFORM_3D
	_mm.use_colors = true
	var cube := BoxMesh.new()
	cube.size = Vector3.ONE * ITEM_SIZE
	_mm.mesh = cube
	_mm.instance_count = floori(length / spacing) + 2
	_mm.visible_instance_count = 0
	var mmi := MultiMeshInstance3D.new()
	mmi.multimesh = _mm
	mmi.material_override = _item_mat
	mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mmi)


## 출발점→도착점 방향을 -Z로 하는 회전(위는 대체로 +Y).
static func _basis_along(dir: Vector3) -> Basis:
	var fwd := dir.normalized()
	if fwd.length() < 0.001:
		return Basis()
	var up := Vector3.UP if absf(fwd.dot(Vector3.UP)) < 0.98 else Vector3.FORWARD
	var right := up.cross(-fwd).normalized()
	var real_up := (-fwd).cross(right).normalized()
	return Basis(right, real_up, -fwd)


## items = [[아이템, 거리], ...]
func update_items(items: Array) -> void:
	var n := mini(items.size(), _mm.instance_count)
	var dir := (end - start) / length
	var lift := Vector3.UP * (ITEM_SIZE * 0.5)
	for i in n:
		var e: Array = items[i]
		var p := start + dir * clampf(float(e[1]), 0.0, length) + lift
		_mm.set_instance_transform(i, Transform3D(Basis(), p))
		_mm.set_instance_color(i, ItemDB.get_color(str(e[0])))
	_mm.visible_instance_count = n


static func _make_materials() -> void:
	if _belt_mat != null:
		return
	_belt_mat = StandardMaterial3D.new()
	_belt_mat.albedo_color = Color(0.13, 0.13, 0.14)
	_belt_mat.roughness = 0.9
	_arrow_mat = StandardMaterial3D.new()
	_arrow_mat.albedo_color = Color(0.85, 0.7, 0.2)
	_arrow_mat.roughness = 0.7
	_item_mat = StandardMaterial3D.new()
	_item_mat.vertex_color_use_as_albedo = true
	_item_mat.vertex_color_is_srgb = true
	_item_mat.roughness = 0.8

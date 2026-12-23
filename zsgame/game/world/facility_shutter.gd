## 시설 셔터: 시설이 돌면(step이 있으면 그 준비를 마치면) 위로 말려 올라가고 그 뒤로는 계속 열려 있다.
## stay = 시설이 다시 멈춰도 닫히지 않음(한 번 연 금고).
class_name FacilityShutter
extends StaticBody3D

const OPEN_SEC := 5.0

var facility := ""
var size := Vector3(2.8, 2.6, 0.1)
## 이 준비를 마치면 열린다(비면 시설이 도는 동안)
var step := ""
var stay := false
var hint := "잠긴 셔터: 비상 발전기를 돌려야 열립니다"
var open := 0.0  # 0 닫힘 ~ 1 다 열림
var _slats := Node3D.new()
var _shape := CollisionShape3D.new()


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	size = spec["size"]
	step = str(spec.get("step", ""))
	stay = bool(spec.get("stay", false))
	hint = str(spec.get("hint", hint))


func _ready() -> void:
	name = "Shutter"
	add_to_group("no_build")
	collision_layer = 1 | 2
	collision_mask = 0
	var b := BoxShape3D.new()
	b.size = size
	_shape.shape = b
	_shape.position.y = size.y * 0.5
	add_child(_shape)
	add_child(_slats)
	var steel := SurfaceMaterials.get_material("steel_plate")
	var dark := SurfaceMaterials.get_material("steel_frame")
	var n := 12
	for i in n:
		var h := size.y / n
		_slats.add_child(FacilityNodes.box_mesh(Vector3(size.x, h - 0.02, size.z * (1.0 if i % 2 == 0 else 0.7)), Vector3(0, h * (i + 0.5), 0), steel if i > 0 else dark))
	EventBus.facility_power_changed.connect(_on_power)
	if _unlocked():
		open = 1.0
	set_physics_process(false)
	_apply()


func _unlocked() -> bool:
	var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
	if sys == null:
		return false
	if not step.is_empty():
		return sys.has_step(facility, step)
	return sys.power(facility) == FacilitySystem.POWER_ON or (stay and sys.has_run(facility))


func _on_power(id: String, _state: String) -> void:
	if id != facility and not id.is_empty():
		return
	if _unlocked():
		if open <= 0.0 and is_inside_tree():
			Sfx.play("door", global_position + Vector3.UP * 2.0)
		set_physics_process(true)
	else:
		open = 0.0
		set_physics_process(false)
		_apply()


func _physics_process(delta: float) -> void:
	open = minf(open + delta / OPEN_SEC, 1.0)
	_apply()
	if open >= 1.0:
		set_physics_process(false)


## 열린 만큼 판을 문틀 위로 올리고(위 틀에 가려진 판은 숨김) 충돌도 줄인다.
func _apply() -> void:
	var up := open * size.y
	for m: MeshInstance3D in _slats.get_children():
		m.visible = m.position.y + up < size.y
	_slats.position.y = up
	var left := size.y - up
	_shape.disabled = left < 0.3
	(_shape.shape as BoxShape3D).size.y = maxf(left, 0.1)
	_shape.position.y = up + left * 0.5


func is_open() -> bool:
	return open >= 1.0


func can_interact() -> bool:
	return open <= 0.0


func get_interaction_prompt() -> String:
	return L.t(hint)


func interact(_player: Node) -> void:
	Sfx.play("dry_fire", global_position + Vector3.UP * 1.2)


func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	return global_transform * Vector3(clampf(local.x, -size.x * 0.5, size.x * 0.5), clampf(local.y, 0.0, size.y), clampf(local.z, -0.05, 0.05))

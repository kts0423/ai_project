## 입자 효과(autoload "Fx"): 피·파편·먼지·폭발. 모든 렌더러에서 돌도록 CPUParticles3D를 쓴다.
## 종류마다 몇 개씩 재사용하고(모두 쓰는 중이면 가장 오래된 것을 다시 씀), 카메라에서 멀면 만들지 않는다.
extends Node

const MAX_DISTANCE := 60.0
const POOL_PER_KIND := 6

## amount, lifetime, color, speed[min,max], spread(도), gravity, size, unshaded
const KINDS := {
	"blood": {"amount": 14, "lifetime": 0.45, "color": Color(0.35, 0.02, 0.02), "speed": [1.5, 3.5], "spread": 55.0, "gravity": -9.8, "size": 0.05},
	"chips_wood": {"amount": 10, "lifetime": 0.6, "color": Color(0.55, 0.38, 0.2), "speed": [2.0, 4.0], "spread": 60.0, "gravity": -9.8, "size": 0.06},
	"chips_stone": {"amount": 10, "lifetime": 0.5, "color": Color(0.55, 0.55, 0.52), "speed": [2.0, 4.5], "spread": 60.0, "gravity": -9.8, "size": 0.05},
	"chips_metal": {"amount": 8, "lifetime": 0.4, "color": Color(1.0, 0.8, 0.4), "speed": [3.0, 6.0], "spread": 70.0, "gravity": -9.8, "size": 0.03, "unshaded": true},
	"leaves": {"amount": 10, "lifetime": 0.9, "color": Color(0.24, 0.38, 0.2), "speed": [0.8, 2.0], "spread": 80.0, "gravity": -2.0, "size": 0.06},
	"dust": {"amount": 18, "lifetime": 0.8, "color": Color(0.6, 0.55, 0.48, 0.7), "speed": [0.8, 2.0], "spread": 85.0, "gravity": -0.5, "size": 0.18},
	"debris": {"amount": 24, "lifetime": 1.0, "color": Color(0.45, 0.4, 0.35), "speed": [2.0, 5.0], "spread": 70.0, "gravity": -9.8, "size": 0.12},
	"explosion": {"amount": 40, "lifetime": 0.9, "color": Color(1.0, 0.55, 0.15), "speed": [3.0, 9.0], "spread": 180.0, "gravity": -2.0, "size": 0.22, "unshaded": true},
	"muzzle": {"amount": 8, "lifetime": 0.07, "color": Color(1.0, 0.8, 0.4), "speed": [2.0, 5.0], "spread": 18.0, "gravity": 0.0, "size": 0.05, "unshaded": true},
	"impact": {"amount": 6, "lifetime": 0.35, "color": Color(0.55, 0.5, 0.45, 0.8), "speed": [0.8, 2.2], "spread": 40.0, "gravity": -3.0, "size": 0.06},
	"smoke": {"amount": 20, "lifetime": 1.6, "color": Color(0.2, 0.2, 0.2, 0.6), "speed": [0.5, 2.0], "spread": 60.0, "gravity": 1.2, "size": 0.5},
}

## 시험용: 종류별 실제로 만든 횟수, 거리 때문에 건너뛴 횟수
var burst_count: Dictionary = {}
var skipped_count: Dictionary = {}
var enabled := true

var _pools: Dictionary = {}
var _next: Dictionary = {}


func _ready() -> void:
	for kind: String in KINDS:
		var list: Array[CPUParticles3D] = []
		for i in POOL_PER_KIND:
			var p := _make(KINDS[kind])
			add_child(p)
			list.append(p)
		_pools[kind] = list
		_next[kind] = 0


func _make(k: Dictionary) -> CPUParticles3D:
	var p := CPUParticles3D.new()
	p.emitting = false
	p.one_shot = true
	p.explosiveness = 0.9
	p.amount = int(k["amount"])
	p.lifetime = float(k["lifetime"])
	p.direction = Vector3.UP
	p.spread = float(k["spread"])
	p.initial_velocity_min = float(k["speed"][0])
	p.initial_velocity_max = float(k["speed"][1])
	p.gravity = Vector3(0, float(k["gravity"]), 0)
	p.scale_amount_min = 0.6
	p.scale_amount_max = 1.2
	p.color = k["color"]
	var fade := Gradient.new()
	fade.set_color(0, Color(1, 1, 1, 1))
	fade.set_color(1, Color(1, 1, 1, 0))
	p.color_ramp = fade
	var mesh := BoxMesh.new()
	var s := float(k["size"])
	mesh.size = Vector3(s, s, s)
	var mat := StandardMaterial3D.new()
	mat.vertex_color_use_as_albedo = true
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	if bool(k.get("unshaded", false)):
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		mat.disable_fog = true  # 불꽃은 안개에 묻히지 않게
	mesh.material = mat
	p.mesh = mesh
	p.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	p.local_coords = false
	return p


func _camera_pos() -> Variant:
	var vp := get_viewport()
	var cam := vp.get_camera_3d() if vp != null else null
	return cam.global_position if cam != null else null


## 한 번 터지는 효과. normal 방향으로 퍼진다. 만든 입자 노드(건너뛰면 null).
func burst(kind: String, pos: Vector3, normal := Vector3.UP) -> CPUParticles3D:
	if not enabled or not _pools.has(kind):
		if not _pools.has(kind):
			push_warning("Fx: 모르는 효과 %s" % kind)
		return null
	var cp: Variant = _camera_pos()
	if cp != null and (cp as Vector3).distance_to(pos) > MAX_DISTANCE:
		skipped_count[kind] = int(skipped_count.get(kind, 0)) + 1
		return null
	var list: Array = _pools[kind]
	var p: CPUParticles3D = null
	for i in list.size():
		var k: int = (int(_next[kind]) + i) % list.size()
		if not list[k].emitting:
			p = list[k]
			_next[kind] = (k + 1) % list.size()
			break
	if p == null:
		p = list[_next[kind]]
		_next[kind] = (int(_next[kind]) + 1) % list.size()
	p.global_position = pos
	p.direction = normal.normalized() if normal.length() > 0.01 else Vector3.UP
	p.restart()
	p.emitting = true
	burst_count[kind] = int(burst_count.get(kind, 0)) + 1
	return p


func pool_size(kind: String) -> int:
	return (_pools.get(kind, []) as Array).size()

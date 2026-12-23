## 굴뚝 연기(smoke)와 냉각탑 김(steam): 시설이 돌고 있을 때만 피어오른다. 멀리서도 발전소가 도는지 보인다.
## 새는 독가스(leak)와 폐수조의 김(fumes)은 거꾸로, 시설이 돌지 않을 때 나온다("idle").
class_name FacilityPlume
extends Node3D

const LOOKS := {
	"smoke": {"amount": 34, "life": 11.0, "speed": [2.6, 3.6], "size": [2.4, 4.6], "color": Color(0.22, 0.21, 0.2, 0.5), "spread": 6.0},
	"exhaust": {"amount": 22, "life": 5.0, "speed": [2.4, 3.4], "size": [1.0, 2.2], "color": Color(0.16, 0.155, 0.15, 0.5), "spread": 7.0},
	"dig_dust": {"amount": 30, "life": 6.0, "speed": [0.8, 2.2], "size": [3.0, 6.0], "color": Color(0.5, 0.39, 0.27, 0.4), "spread": 70.0, "area": Vector3(1.5, 2.5, 1.5)},
	"ore_fall": {"amount": 90, "life": 1.15, "speed": [0.2, 0.8], "size": [0.12, 0.34], "color": Color(0.3, 0.21, 0.14, 1.0), "spread": 25.0, "area": Vector3(0.35, 0.1, 0.35), "fall": 9.8},
	"leak": {"amount": 46, "life": 9.0, "speed": [0.9, 2.2], "size": [3.0, 6.5], "color": Color(0.50, 0.53, 0.16, 0.42), "spread": 28.0, "idle": true, "dir": Vector3(0, 0.25, 1), "gravity": Vector3(0.1, -0.09, 0.05)},
	"fumes": {"amount": 22, "life": 7.0, "speed": [0.2, 0.6], "size": [1.6, 3.6], "color": Color(0.47, 0.50, 0.17, 0.26), "spread": 35.0, "idle": true, "area": Vector3(5.5, 0.1, 3.6), "gravity": Vector3(0.05, 0.02, 0.03)},
	"steam": {"amount": 40, "life": 12.0, "speed": [1.8, 2.8], "size": [5.0, 8.5], "color": Color(0.93, 0.95, 0.97, 0.34), "spread": 9.0},
}

var facility := ""
var look := "smoke"
## 시설과 상관없이 늘 피어오름(화물선 굴뚝)
var always := false
var puffs: CPUParticles3D


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	look = str(spec.get("look", "smoke"))
	always = bool(spec.get("always", false))


func _ready() -> void:
	name = "Plume_" + look
	EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
		if id == facility or id.is_empty():
			refresh())
	refresh()


func refresh() -> void:
	var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
	var running := sys != null and sys.power(facility) != FacilitySystem.POWER_OFF
	if bool(LOOKS[look].get("idle", false)):  # 새는 가스는 정화탑이 다 돌 때까지 뿜는다
		running = sys == null or sys.power(facility) != FacilitySystem.POWER_ON
	running = running or always
	if running and puffs == null:
		puffs = _make()
		add_child(puffs)
	if puffs != null:
		puffs.emitting = running


func _make() -> CPUParticles3D:
	var k: Dictionary = LOOKS[look]
	var p := CPUParticles3D.new()
	p.amount = k["amount"]
	p.lifetime = k["life"]
	p.preprocess = k["life"]
	p.direction = global_basis * (k["dir"] as Vector3) if k.has("dir") else Vector3.UP
	p.spread = k["spread"]
	p.initial_velocity_min = k["speed"][0]
	p.initial_velocity_max = k["speed"][1]
	p.gravity = Vector3(0, -float(k["fall"]), 0) if k.has("fall") else k.get("gravity", Vector3(0.22, 0.05, 0.12))  # 바람에 천천히 기울어짐
	if k.has("area"):
		p.emission_shape = CPUParticles3D.EMISSION_SHAPE_BOX
		p.emission_box_extents = k["area"]
	p.scale_amount_min = k["size"][0]
	p.scale_amount_max = k["size"][1]
	var grow := Curve.new()
	grow.add_point(Vector2(0.0, 0.35))
	grow.add_point(Vector2(1.0, 1.0))
	p.scale_amount_curve = grow
	var c: Color = k["color"]
	var fade := Gradient.new()
	fade.set_color(0, c)
	fade.set_color(1, c if k.has("fall") else Color(c, 0.0))
	p.color_ramp = fade
	p.mesh = _lump_mesh() if k.has("fall") else Fx.puff_mesh(1.0)
	p.local_coords = false
	p.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	p.visibility_aabb = AABB(Vector3(-25, -5, -25), Vector3(60, 65, 60))
	return p


static var _lump: BoxMesh


## 떨어지는 광석 덩어리.
static func _lump_mesh() -> BoxMesh:
	if _lump == null:
		_lump = BoxMesh.new()
		_lump.size = Vector3(1.0, 0.8, 0.9)
		var m := StandardMaterial3D.new()
		m.vertex_color_use_as_albedo = true
		m.roughness = 1.0
		_lump.material = m
	return _lump

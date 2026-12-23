## 굴뚝 연기(smoke)와 냉각탑 김(steam): 시설이 돌고 있을 때만 피어오른다. 멀리서도 발전소가 도는지 보인다.
class_name FacilityPlume
extends Node3D

const LOOKS := {
	"smoke": {"amount": 34, "life": 11.0, "speed": [2.6, 3.6], "size": [2.4, 4.6], "color": Color(0.22, 0.21, 0.2, 0.5), "spread": 6.0},
	"steam": {"amount": 40, "life": 12.0, "speed": [1.8, 2.8], "size": [5.0, 8.5], "color": Color(0.93, 0.95, 0.97, 0.34), "spread": 9.0},
}

var facility := ""
var look := "smoke"
var puffs: CPUParticles3D


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	look = str(spec.get("look", "smoke"))


func _ready() -> void:
	name = "Plume_" + look
	EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
		if id == facility or id.is_empty():
			refresh())
	refresh()


func refresh() -> void:
	var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
	var running := sys != null and sys.power(facility) != FacilitySystem.POWER_OFF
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
	p.direction = Vector3.UP
	p.spread = k["spread"]
	p.initial_velocity_min = k["speed"][0]
	p.initial_velocity_max = k["speed"][1]
	p.gravity = Vector3(0.22, 0.05, 0.12)  # 바람에 천천히 기울어짐
	p.scale_amount_min = k["size"][0]
	p.scale_amount_max = k["size"][1]
	var grow := Curve.new()
	grow.add_point(Vector2(0.0, 0.35))
	grow.add_point(Vector2(1.0, 1.0))
	p.scale_amount_curve = grow
	var c: Color = k["color"]
	var fade := Gradient.new()
	fade.set_color(0, c)
	fade.set_color(1, Color(c, 0.0))
	p.color_ramp = fade
	p.mesh = Fx.puff_mesh(1.0)
	p.local_coords = false
	p.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	p.visibility_aabb = AABB(Vector3(-25, -5, -25), Vector3(60, 65, 60))
	return p

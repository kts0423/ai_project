## 큰 기계 소리와 불빛: 시설이 돌 때만 난다(발전소 터빈, 굴착기 엔진).
class_name FacilityHum
extends Node3D

var facility := ""
var sound := "turbine_hall"
var spread := 7.2  # 불빛 둘 사이의 반(m)
var _loop: AudioStreamPlayer3D
var _lights: Array[OmniLight3D] = []


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	sound = str(spec.get("sound", sound))
	spread = float(spec.get("lights", spread))


func _ready() -> void:
	name = "PlantHum"
	EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
		if id == facility or id.is_empty():
			refresh())
	for x: float in [-spread, spread]:
		var l := OmniLight3D.new()
		l.position = Vector3(x, 3.6 if spread > 6.0 else 2.2, 2.4 if spread > 6.0 else 0.0)
		l.omni_range = 11.0
		l.light_energy = 1.5
		l.light_color = Color(1.0, 0.9, 0.72)
		l.distance_fade_enabled = true
		l.distance_fade_begin = 45.0
		l.visible = false
		add_child(l)
		_lights.append(l)
	refresh()


func refresh() -> void:
	var sys := FacilitySystem.find(get_tree()) if is_inside_tree() else null
	var running := sys != null and sys.power(facility) != FacilitySystem.POWER_OFF
	for l in _lights:
		l.visible = running
	if running and _loop == null:
		_loop = Sfx.loop_at(sound, self)
		_loop.play()
	elif not running and _loop != null:
		_loop.queue_free()
		_loop = null

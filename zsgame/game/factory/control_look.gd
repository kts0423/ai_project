## 전기 조절 장치의 겉모습(스위치·타이머·배터리 계기·전력 분배기). 몸통은 구운 모델이고 레버·바늘·표지·등만 따로 움직인다.
## 자리와 도는 각은 tools/art/build_power.gd 주석을 따른다. 앞 = -Z.
class_name ControlLook
extends PowerLook

const MODELS := "res://assets/models/power/%s.res"
const BODY := {"power_switch": "switch_box", "power_timer": "timer_box", "battery_gauge": "battery_gauge", "power_splitter": "power_splitter"}
const LEVER_ON := -38.0
const LEVER_OFF := -142.0
const LEVER_SEC := 0.14
const ROWS := [1.19, 0.87, 0.55]
## 레버·바늘 같은 작은 조각은 이보다 멀면 그리지 않는다(m)
const SMALL_RANGE := 28.0
const BODY_RANGE := 80.0
const GREEN := Color(0.25, 0.95, 0.35)
const YELLOW := Color(1.0, 0.72, 0.2)
const RED := Color(0.95, 0.2, 0.12)
const UNLIT := Color(0.16, 0.17, 0.17)

var levers: Array[MeshInstance3D] = []
var lamps: Array[MeshInstance3D] = []
var hand: MeshInstance3D
var marks: Array[MeshInstance3D] = []
var _shown: Array = []
var _moves: Dictionary = {}  # 레버 번호 -> 움직이는 중인 Tween

static var _tints: Dictionary = {}


static func create(type: String) -> ControlLook:
	var look := ControlLook.new()
	look.name = "PowerLook"
	look.kind = type
	look._mesh(BODY[type], Vector3.ZERO).visibility_range_end = BODY_RANGE
	match type:
		"power_switch":
			look._lever(Vector3(0, 1.04, -0.135))
			look._lamp(Vector3(0, 1.215, -0.112))
		"power_timer":
			look.hand = look._small("timer_hand", Vector3(0, 1.09, -0.137))
			look._lamp(Vector3(0.1, 0.895, -0.112))
		"battery_gauge":
			look.hand = look._small("gauge_needle", Vector3(0, 1.03, -0.137))
			for i in 2:
				look.marks.append(look._small("gauge_mark", Vector3(0, 1.03, -0.137)))
			look._tint(look.marks[0], GREEN, 0.0)
			look._tint(look.marks[1], RED, 0.0)
			look._lamp(Vector3(0, 0.885, -0.112))
		"power_splitter":
			for y: float in ROWS:
				look._lever(Vector3(0.02, y, -0.16), "splitter_lever")
				look._lamp(Vector3(0.22, y, -0.145))
	return look


func _mesh(id: String, at: Vector3) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = load(MODELS % id)
	mi.position = at
	add_child(mi)
	return mi


func _small(id: String, at: Vector3) -> MeshInstance3D:
	var mi := _mesh(id, at)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.visibility_range_end = SMALL_RANGE
	return mi


func _lever(at: Vector3, id := "switch_lever") -> void:
	var mi := _small(id, at)
	mi.rotation_degrees.x = LEVER_OFF
	levers.append(mi)


func _lamp(at: Vector3) -> void:
	var mi := _small("lamp", at)
	_tint(mi, UNLIT, 0.0)
	lamps.append(mi)


## 모델의 tier 면(등·표지)을 이 색으로 바꾼다. energy가 0보다 크면 빛난다. 같은 색은 재질을 함께 쓴다.
func _tint(mi: MeshInstance3D, c: Color, energy: float) -> void:
	for i in mi.mesh.get_surface_count():
		var base := mi.mesh.surface_get_material(i) as StandardMaterial3D
		if base == null or not base.resource_path.ends_with("/tier.tres"):
			continue
		var key := "%s|%.1f" % [c.to_html(), energy]
		if not _tints.has(key):
			var m: StandardMaterial3D = base.duplicate()
			m.albedo_color = c
			if energy > 0.0:
				m.emission_enabled = true
				m.emission = c
				m.emission_energy_multiplier = energy
			_tints[key] = m
		mi.set_surface_override_material(i, _tints[key])


func _set_lamp(i: int, c: Color) -> void:
	_tint(lamps[i], c, 1.1 if c != UNLIT else 0.0)


func _set_lever(i: int, on: bool) -> void:
	var goal := deg_to_rad(LEVER_ON if on else LEVER_OFF)
	if _moves.has(i):
		(_moves[i] as Tween).kill()
	if is_equal_approx(levers[i].rotation.x, goal):
		return
	if is_inside_tree() and not _shown.is_empty():
		_moves[i] = create_tween()
		_moves[i].tween_property(levers[i], "rotation:x", goal, LEVER_SEC)
	else:
		levers[i].rotation.x = goal


## 앞에서 보아 시계 방향으로 turn바퀴(0~1) 돈 각.
static func _clock_turn(turn: float) -> float:
	return TAU * turn


## 계기 눈금의 각: 왼쪽 끝이 0%, 오른쪽 끝이 100%.
static func gauge_turn(percent: float) -> float:
	return -PI * (0.5 - clampf(percent, 0.0, 100.0) / 100.0)


## 장치의 지금 상태에 맞춘다. 보이는 값이 그대로면 아무것도 하지 않는다.
func show_control(sim: FactorySim, m: FactorySim.Machine) -> void:
	var now: Array = [m.status, m.enabled]
	var net := sim.network_of(m)
	match kind:
		"power_timer":
			now.append(roundi(sim.hour * 10.0))
		"battery_gauge":
			now.append_array([roundi(PowerControl.stored_percent(sim, net)), m.mark_on, m.mark_off])
		"power_splitter":
			for r in PowerControl.RANKS:
				now.append(_row_color(net, m, r))
	if now == _shown:
		return
	match kind:
		"power_switch":
			_set_lever(0, m.enabled)
		"power_timer":
			hand.rotation.z = _clock_turn(sim.hour / 24.0)
		"battery_gauge":
			hand.rotation.z = gauge_turn(now[2])
			marks[0].rotation.z = gauge_turn(m.mark_on)
			marks[1].rotation.z = gauge_turn(m.mark_off)
		"power_splitter":
			for r in PowerControl.RANKS:
				_set_lever(r, m.enabled and not m.closed_rows.has(r + 1))
				_set_lamp(r, now[2 + r])
	if kind != "power_splitter":
		_set_lamp(0, UNLIT if m.status in ["off", "no_targets"] else (GREEN if m.feeding else RED))
	_shown = now


## 분배기 줄의 등: 다 받으면 초록, 모자라면 노랑, 못 받으면 빨강, 꺼 두었거나 쓰는 기계가 없으면 꺼짐.
static func _row_color(net: FactorySim.Network, m: FactorySim.Machine, r: int) -> Color:
	if not m.enabled or m.closed_rows.has(r + 1) or net == null or net.rank_demand[r] <= 0.0:
		return UNLIT
	return GREEN if net.rank_share[r] >= 0.999 else (YELLOW if net.rank_share[r] > 0.01 else RED)

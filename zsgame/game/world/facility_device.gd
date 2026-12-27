## 시설 조작 장치. 발전소: 석탄 투입구(hopper, 숯을 넣음)·보일러 밸브(valve), 연구시설: 카드 단말기(card)·비상 차단기(breaker)·
## 시료 투입기(sampler)·백신 배출기(tray), 대도시 은행: 금고 문에 거는 드릴(drill), 제철소: 투입구·밸브·차단기·완성품 통(tray), 모두: 시동 조작대(lever).
## 거대 굴착기(DigWork): 연료 주입구(fueler)·광석 고르는 손잡이(picker)·저장통 문(bunker).
## 준비를 모두 마친 뒤 조작대를 쓰면 시동이 걸린다. 상태와 안내 글은 FacilitySystem(facilities.json power.steps)이 맡는다.
class_name FacilityDevice
extends StaticBody3D

const SIZES := {"hopper": Vector3(1.0, 1.3, 0.6), "valve": Vector3(1.0, 1.4, 0.5), "lever": Vector3(0.8, 0.5, 0.5),
	"card": Vector3(0.5, 1.6, 0.4), "breaker": Vector3(1.0, 1.9, 0.5), "sampler": Vector3(0.6, 0.6, 0.6), "tray": Vector3(0.9, 1.3, 0.6), "drill": Vector3(0.9, 1.5, 0.7),
	"fueler": Vector3(0.8, 1.5, 0.5), "picker": Vector3(0.5, 0.5, 0.5), "bunker": Vector3(0.9, 1.5, 0.5)}
const RED := Color(0.62, 0.14, 0.1)

var facility := ""
var kind := "valve"
var step := ""
## 완성품 통(tray)에 쌓이는 것이 백신이 아니라 철판 묶음인지
var goods := false
## 화약 깡통인지(정화탑)
var cans := false
var _moving: Node3D  # 밸브 바퀴·레버 손잡이
var _lamp: MeshInstance3D


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	kind = str(spec["device"])
	step = str(spec["step"])
	goods = bool(spec.get("goods", false))
	cans = bool(spec.get("cans", false))


func _ready() -> void:
	name = "Device_" + kind
	add_to_group("no_build")
	add_to_group(NetAsks.SITE_PARTS)
	collision_layer = 1 | 2
	collision_mask = 0
	var size: Vector3 = SIZES[kind]
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = size
	cs.shape = b
	cs.position.y = size.y * 0.5
	add_child(cs)
	_build_look()
	EventBus.facility_power_changed.connect(func(id: String, _s: String) -> void:
		if id == facility or id.is_empty():
			refresh())
	refresh()


func _build_look() -> void:
	var steel := SurfaceMaterials.get_material("steel_plate")
	var dark := SurfaceMaterials.get_material("steel_frame")
	var red := FacilityNodes.lamp_material(RED, 0.0)
	var yellow := FacilityNodes.lamp_material(Color(0.95, 0.72, 0.15), 0.0)
	_moving = Node3D.new()
	add_child(_moving)
	var lamp_at := Vector3.ZERO
	match kind:
		"hopper":  # 조작함과 손잡이
			add_child(FacilityNodes.box_mesh(Vector3(0.12, 0.8, 0.12), Vector3(0, 0.4, 0), dark))
			add_child(FacilityNodes.box_mesh(Vector3(0.8, 0.56, 0.3), Vector3(0, 0.98, 0), steel))
			add_child(FacilityNodes.box_mesh(Vector3(0.7, 0.1, 0.02), Vector3(0, 1.17, 0.16), yellow))
			_moving.position = Vector3(-0.18, 0.92, 0.18)
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.26, 0.05), Vector3(0, 0.08, 0.04), red))
			lamp_at = Vector3(0.2, 0.95, 0.17)
		"valve":  # 관에 달린 붉은 바퀴
			add_child(FacilityNodes.box_mesh(Vector3(0.34, 1.4, 0.34), Vector3(0, 0.7, -0.08), steel))
			add_child(FacilityNodes.box_mesh(Vector3(0.12, 0.12, 0.3), Vector3(0, 1.05, 0.16), dark))
			_moving.position = Vector3(0, 1.05, 0.32)
			var ring := TorusMesh.new()
			ring.inner_radius = 0.24
			ring.outer_radius = 0.31
			ring.rings = 18
			ring.ring_segments = 6
			var mi := MeshInstance3D.new()
			mi.mesh = ring
			mi.rotation.x = PI * 0.5
			mi.material_override = red
			_moving.add_child(mi)
			for a: float in [0.0, PI / 3.0, PI * 2.0 / 3.0]:
				_moving.add_child(FacilityNodes.box_mesh(Vector3(0.52, 0.045, 0.045), Vector3.ZERO, red, Basis(Vector3.BACK, a)))
			lamp_at = Vector3(0.0, 1.36, 0.1)
		"lever":
			add_child(FacilityNodes.box_mesh(Vector3(0.5, 0.14, 0.34), Vector3(0, 0.07, 0), dark))
			_moving.position = Vector3(0, 0.12, 0)
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.36, 0.05), Vector3(0, 0.18, 0), steel))
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.24, 0.08, 0.08), Vector3(0, 0.38, 0), red))
			lamp_at = Vector3(0.18, 0.16, 0.12)
		"card":  # 벽에 붙은 단말기
			add_child(FacilityNodes.box_mesh(Vector3(0.26, 0.4, 0.1), Vector3(0, 1.3, -0.12), dark))
			add_child(FacilityNodes.box_mesh(Vector3(0.18, 0.1, 0.02), Vector3(0, 1.4, -0.065), FacilityNodes.lamp_material(Color(0.25, 0.7, 0.85), 1.2)))
			add_child(FacilityNodes.box_mesh(Vector3(0.2, 0.03, 0.05), Vector3(0, 1.22, -0.06), steel))
			_moving.position = Vector3(0, 1.22, -0.03)
			lamp_at = Vector3(0.08, 1.31, -0.06)
		"breaker":  # 배전반과 큰 손잡이
			add_child(FacilityNodes.box_mesh(Vector3(1.0, 1.9, 0.3), Vector3(0, 0.95, -0.08), steel))
			add_child(FacilityNodes.box_mesh(Vector3(0.8, 0.7, 0.04), Vector3(0, 1.35, 0.08), dark))
			add_child(FacilityNodes.box_mesh(Vector3(0.8, 0.12, 0.02), Vector3(0, 1.82, 0.08), yellow))
			_moving.position = Vector3(-0.12, 1.3, 0.12)
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.06, 0.34, 0.06), Vector3(0, 0.15, 0.03), red))
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.2, 0.06, 0.08), Vector3(0, 0.33, 0.03), red))
			lamp_at = Vector3(0.24, 1.5, 0.11)
		"sampler":  # 시험관을 꽂는 투입기
			add_child(FacilityNodes.box_mesh(Vector3(0.6, 0.3, 0.5), Vector3(0, 0.15, 0), steel))
			add_child(FacilityNodes.box_mesh(Vector3(0.5, 0.03, 0.4), Vector3(0, 0.315, 0), dark))
			_moving.position = Vector3(0, 0.33, 0)
			for i in 4:
				_moving.add_child(FacilityNodes.box_mesh(Vector3(0.045, 0.2, 0.045), Vector3(-0.18 + i * 0.12, 0.1, 0), red))
			lamp_at = Vector3(0.2, 0.2, 0.25)
		"tray":  # 완성된 백신이 나오는 통
			add_child(FacilityNodes.box_mesh(Vector3(0.9, 1.25, 0.5), Vector3(0, 0.625, 0), steel))
			add_child(FacilityNodes.box_mesh(Vector3(0.6, 0.34, 0.04), Vector3(0, 0.92, 0.24), dark))
			_moving.position = Vector3(0, 0.84, 0.25)
			for i in 5 if goods else 0:
				_moving.add_child(FacilityNodes.box_mesh(Vector3(0.8, 0.05, 0.44), Vector3(0.01 * (i % 2), 0.45 + i * 0.06, -0.25), SurfaceMaterials.get_material("metal_sheet")))
			for i in 4 if cans else 0:
				_moving.add_child(FacilityNodes.box_mesh(Vector3(0.17, 0.26, 0.17), Vector3(-0.27 + i * 0.18, 0.56, -0.25 + 0.05 * (i % 2)), yellow if i % 2 == 0 else dark))
			for i in 0 if goods or cans else 3:
				_moving.add_child(FacilityNodes.box_mesh(Vector3(0.06, 0.16, 0.06), Vector3(-0.16 + i * 0.16, 0.02, 0.02), FacilityNodes.lamp_material(Color(0.4, 0.8, 1.0), 0.9)))
			lamp_at = Vector3(0.36, 1.14, 0.25)
		"fueler":  # 주유기: 눈금과 호스
			add_child(FacilityNodes.box_mesh(Vector3(0.7, 1.3, 0.4), Vector3(0, 0.65, 0), red))
			add_child(FacilityNodes.box_mesh(Vector3(0.74, 0.12, 0.44), Vector3(0, 1.34, 0), dark))
			add_child(FacilityNodes.box_mesh(Vector3(0.44, 0.26, 0.02), Vector3(0, 1.08, 0.205), FacilityNodes.lamp_material(Color(0.8, 0.8, 0.74), 0.0)))
			add_child(FacilityNodes.box_mesh(Vector3(0.12, 0.22, 0.12), Vector3(0.24, 0.72, 0.24), dark, Basis(Vector3.RIGHT, 0.5)))
			for i in 5:
				add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.2, 0.05), Vector3(0.24 - 0.09 * i, 0.55 - 0.1 * sin(i * PI / 4.0), 0.25), dark, Basis(Vector3.BACK, 1.1 - i * 0.5)))
			_moving.position = Vector3(-0.17, 0.98, 0.22)  # 눈금 바늘
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.025, 0.2, 0.02), Vector3(0, 0.1, 0), dark))
			lamp_at = Vector3(-0.2, 1.24, 0.2)
		"picker":  # 광석을 고르는 돌림 손잡이
			add_child(FacilityNodes.box_mesh(Vector3(0.46, 0.12, 0.34), Vector3(0, 0.06, 0), dark))
			_moving.position = Vector3(0, 0.14, 0)
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.16, 0.06, 0.16), Vector3(0, 0.03, 0), steel))
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.07, 0.26), Vector3(0, 0.08, 0.04), yellow))
			for i in 4:
				add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.02, 0.05), Vector3(sin(i * TAU / 4.0) * 0.18, 0.125, cos(i * TAU / 4.0) * 0.14), steel))
			lamp_at = Vector3(0.18, 0.13, 0.15)
		"bunker":  # 저장통 문의 조작함과 손잡이
			add_child(FacilityNodes.box_mesh(Vector3(0.12, 0.9, 0.12), Vector3(0, 0.45, 0), dark))
			add_child(FacilityNodes.box_mesh(Vector3(0.8, 0.6, 0.3), Vector3(0, 1.12, 0), steel))
			add_child(FacilityNodes.box_mesh(Vector3(0.7, 0.1, 0.02), Vector3(0, 1.33, 0.16), yellow))
			_moving.position = Vector3(-0.18, 1.05, 0.18)
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.26, 0.05), Vector3(0, 0.08, 0.04), red))
			lamp_at = Vector3(0.2, 1.08, 0.17)
		"drill":  # 삼각대에 얹은 큰 드릴(달기 전에는 받침만)
			for e: float in [-1.0, 1.0]:
				add_child(FacilityNodes.box_mesh(Vector3(0.06, 1.15, 0.06), Vector3(e * 0.28, 0.55, 0.1), dark, Basis(Vector3.BACK, e * 0.22)))
			add_child(FacilityNodes.box_mesh(Vector3(0.06, 1.15, 0.06), Vector3(0, 0.55, 0.26), dark, Basis(Vector3.RIGHT, -0.3)))
			add_child(FacilityNodes.box_mesh(Vector3(0.34, 0.1, 0.3), Vector3(0, 1.12, 0.05), steel))
			_moving.position = Vector3(0, 1.3, 0)
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.28, 0.28, 0.5), Vector3(0, 0, 0.08), yellow))
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.16, 0.16, 0.2), Vector3(0, 0, -0.25), steel))
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.05, 0.05, 0.45), Vector3(0, 0, -0.52), dark, Basis(Vector3.BACK, 0.5)))
			_moving.add_child(FacilityNodes.box_mesh(Vector3(0.5, 0.05, 0.05), Vector3(0, 0.05, 0.36), dark))
			lamp_at = Vector3(0.1, 1.14, 0.22)
	_lamp = FacilityNodes.box_mesh(Vector3(0.09, 0.09, 0.05), lamp_at, null)
	add_child(_lamp)


func _sys() -> FacilitySystem:
	return FacilitySystem.find(get_tree()) if is_inside_tree() else null


## 거대 굴착기의 장치인가(몇 번이고 쓴다).
func _digs() -> bool:
	var sys := _sys()
	return sys != null and DigWork.is_dig(sys.facility(facility))


## 이 장치가 할 일이 끝났는지(조작대는 시동이 걸렸는지).
func is_done() -> bool:
	var sys := _sys()
	if sys == null:
		return false
	if _digs():
		return false
	match kind:
		"lever": return sys.power(facility) != FacilitySystem.POWER_OFF
		"tray": return sys.yield_left(facility) <= 0
	return sys.has_step(facility, step)


func refresh() -> void:
	var done := is_done()
	_lamp.material_override = FacilityNodes.lamp_material(Color(0.2, 1.0, 0.3) if done else Color(1.0, 0.15, 0.1), 2.5)
	if _digs():
		_refresh_dig()
		return
	match kind:
		"hopper":
			_moving.rotation.x = 0.9 if done else 0.0
		"valve":
			_moving.rotation.z = 2.1 if done else 0.0
		"lever":
			_moving.rotation.x = -0.6 if done else 0.6
		"breaker":
			_moving.rotation.x = 0.0 if done else 1.9
		"sampler", "drill":
			_moving.visible = done
		"tray":
			_moving.visible = not done
			_lamp.material_override = FacilityNodes.lamp_material(Color(0.3, 0.32, 0.34) if done else Color(0.2, 1.0, 0.3), 0.0 if done else 2.5)


func _refresh_dig() -> void:
	var sys := _sys()
	var f := sys.facility(facility)
	var good := false
	match kind:
		"fueler":
			good = DigWork.fuel(sys, f) > 0.0
			_moving.rotation.z = lerpf(1.2, -1.2, DigWork.fuel(sys, f) / float(DigWork.cfg(f)["fuel"]["max"]))
		"picker":
			good = true
			_moving.rotation.y = DigWork.ores(f).find(DigWork.picked(sys, f)) * TAU / 4.0
		"bunker":
			good = DigWork.bin_count(sys, f) > 0
			_moving.rotation.x = 0.9 if good else 0.0
		"lever":
			good = DigWork.running(sys, f)
			_moving.rotation.x = -0.6 if good else 0.6
	_lamp.material_override = FacilityNodes.lamp_material(Color(0.2, 1.0, 0.3) if good else Color(1.0, 0.15, 0.1), 2.5)


func _dig_prompt() -> String:
	var sys := _sys()
	var f := sys.facility(facility)
	match kind:
		"fueler":
			var c: Dictionary = DigWork.cfg(f)["fuel"]
			return L.t("[E] 연료 넣기 (탱크 %d / %d)") % [ceili(DigWork.fuel(sys, f)), int(c["max"])]
		"picker":
			return L.t("[E] 캘 광석 바꾸기 (지금 %s)") % ItemDB.get_display_name(DigWork.picked(sys, f))
		"bunker":
			var b := DigWork.bin(sys, f)
			var list := b.keys().filter(func(k: String) -> bool: return int(b[k]) > 0)
			if list.is_empty():
				return L.t("광석 저장통이 비어 있음")
			return L.t("[E] 광석 꺼내기 (%s)") % ", ".join(list.map(func(k: String) -> String: return "%s %d" % [ItemDB.get_display_name(k), int(b[k])]))
	var texts: Dictionary = f["def"]["power"]["texts"]
	if DigWork.running(sys, f):
		return L.t("[E] %s (연료 %d초 남음)") % [L.t(str(texts["stop_lever"])), ceili(DigWork.seconds_left(sys, f))]
	if DigWork.fuel(sys, f) <= 0.0:
		return L.t("기관실에 연료를 먼저 채워야 합니다")
	return L.t("[E] %s (%s, %d초)") % [L.t(str(texts["lever"])), ItemDB.get_display_name(DigWork.picked(sys, f)), ceili(DigWork.seconds_left(sys, f))]


func can_interact() -> bool:
	return not is_done()


func get_interaction_prompt() -> String:
	var sys := _sys()
	if sys == null:
		return ""
	if _digs():
		return _dig_prompt()
	if kind == "lever":
		var left := sys.missing_steps(facility)
		if not left.is_empty():
			return L.t("시동 준비가 덜 됨: %s") % ", ".join(left.map(func(s: Dictionary) -> String: return L.t(str(s["name"]))))
		return "[E] " + L.t(sys.lever_text(facility))
	if kind == "tray":
		return L.t(sys.yield_text(facility)) % sys.yield_left(facility)
	var text := "[E] " + L.t(sys.step_name(facility, step))
	var needs := sys.step_needs(facility, step)
	if needs.is_empty():
		return text
	return "%s (%s)" % [text, ", ".join(needs.keys().map(func(id: String) -> String: return "%s %d" % [ItemDB.get_display_name(id), int(needs[id])]))]


func interact(player: Node) -> void:
	GameCommands.sites.request_use_device(player, self)


func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	var h: Vector3 = SIZES[kind] * 0.5
	return global_transform * Vector3(clampf(local.x, -h.x, h.x), clampf(local.y, 0.0, h.y * 2.0), clampf(local.z, -h.z, h.z))

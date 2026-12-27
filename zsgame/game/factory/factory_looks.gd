## 기계의 겉모습: 등불·전선·텃밭·전기 장치의 불빛과 소리.
class_name FactoryLooks
extends RefCounted

var fs: FactorySystem

## 실제 빛을 켜는 전등 수(가까운 것부터). 나머지는 갓만 빛난다.
const REAL_LIGHTS := 6
var wire_mesh: ImmediateMesh
var wires_dirty := true
var lamp_status: Dictionary = {}  # piece id -> 마지막 상태
var fire_on: Dictionary = {}  # 모닥불 piece id -> 불 켜짐
var farm_look_left := 0.0
var farm_look: Dictionary = {}  # piece id -> 마지막 모습 키
var power_look_left := 0.0


func _init(f: FactorySystem) -> void:
	fs = f


func update_lamps() -> void:
	for id: int in fs.sim.machines:
		var m: FactorySim.Machine = fs.sim.machines[id]
		var was: String = lamp_status.get(id, "?")
		if was == m.status:
			continue
		lamp_status[id] = m.status
		if m.def.has("control") and [was, m.status] in [["feeding", "holding"], ["holding", "feeding"]] and PowerControl.kind(m) != "switch":  # 손으로 켠 스위치의 소리는 명령이 낸다
			Sfx.play("timer_ding" if PowerControl.kind(m) == "timer" and m.feeding else "relay_click", m.pos + Vector3.UP)
		var p := fs.machine_piece(id)
		if p != null:
			p.fittings.set_lamp(lamp_color(m.status))
			if m.type == "generator":
				_set_hum(p, m.status == "working", "generator", 0.8)
			elif bool(m.def.get("wind", false)):
				_set_hum(p, m.status == "working", "turbine", PowerLook.HUB_HEIGHT)
			elif m.def.has("sprinkler"):
				_set_hum(p, m.status == "spraying", "sprinkler_loop", 1.3)
			elif str(m.def.get("station", "")) == "kitchen":
				_set_hum(p, m.job and m.power > 0.0, "pot_boil_loop", 0.9)
			power_look_left = 0.0
	for id: int in fs.sim.machines:
		var m: FactorySim.Machine = fs.sim.machines[id]
		if fs.sim.is_burner(m):
			var on := fs.sim.is_burning(m)
			if fire_on.get(id, not on) != on:
				fire_on[id] = on
				var p := fs.machine_piece(id)
				if p != null:
					p.fittings.set_fire(on)


# --- 전력 기계 모습 ---

## 다음 프레임에 모습을 다시 맞춘다(스위치를 막 움직였을 때).
func touch_looks() -> void:
	power_look_left = 0.0


func update_power_looks() -> void:
	var wind := fs.wind_now()
	var toward := WorldTime.wind_direction()
	var lamps: Array = []  # [거리², 기계, 모습]
	var cam := fs.get_viewport().get_camera_3d()
	var eye := cam.global_position if cam != null else Vector3.ZERO
	for id: int in fs.sim.machines:
		var m: FactorySim.Machine = fs.sim.machines[id]
		var p := fs.machine_piece(id)
		if p == null or p.power_look == null:
			continue
		var look := p.power_look
		match look.kind:
			"power_switch", "power_timer", "battery_gauge", "power_splitter":
				(look as ControlLook).show_control(fs.sim, m)
			"wind_turbine":
				look.set_wind(clampf(wind * m.site, 0.0, 1.0) if m.on else 0.0, toward)
			"battery":
				look.set_charge(fs.sim.charge_ratio(m))
			"logger":
				look.set_saw(m.status == "working")
			"electric_fence":
				look.set_live(m.status == "live")
			"grid_box":
				look.set_eye(m.status == "working", true)
			"sensor":
				look.set_eye(m.status in ["watching", "detected"], m.status == "detected")
			"alarm":
				look.set_beacon(m.status == "ringing", fs.guards.is_sounding(id))
			"door_opener":
				var opened := (fs.doors.get(id, []) as Array).any(func(d: int) -> bool: return fs.door_near.has(d))
				look.set_eye(m.status == "watching", opened)
			"light", "lantern", "grow_lamp":
				lamps.append([p.global_position.distance_squared_to(eye), m, look])
			"sprinkler":
				(look as FarmLook).set_spray(m.status == "spraying")
			"kitchen_counter", "pot_tripod":
				(look as FarmLook).set_cooking(m.job)
	lamps.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	var real := 0
	for e: Array in lamps:
		var m: FactorySim.Machine = e[1]
		var power := m.power if m.on and m.wanted else 0.0
		var spec: Dictionary = m.def.get("light", m.def.get("grow_light"))
		(e[2] as PowerLook).set_light(power, real < REAL_LIGHTS, float(spec.get("glow", spec["range"])), float(spec["energy"]))
		if power > 0.0:
			real += 1


## 텃밭(심은 것·자람·물기·거둘 것)과 빗물 받이(찬 정도) 모습을 상태에 맞춘다(바뀐 것만).
func update_farm_looks() -> void:
	for id: int in fs.sim.machines:
		var m: FactorySim.Machine = fs.sim.machines[id]
		var key: Variant = null
		if m.def.has("garden"):
			var p := fs.machine_piece(id)
			if p == null:
				continue
			fs.crops.show_bed(m, p.global_transform)
			key = m.fuel_left > 0.0
			if farm_look.get(id) != key:
				p.fittings.set_soil(key)
		elif m.def.has("rain"):
			var cap := maxi(1, int(m.def.get("buffer", FactorySim.DEFAULT_BUFFER)))
			var fill := float(m.outputs.get(str(m.def["rain"].get("item", "")), 0)) / float(cap)
			key = roundi(fill * 20.0)
			if farm_look.get(id) != key:
				var p := fs.machine_piece(id)
				if p != null:
					p.fittings.set_collector_fill(fill)
		if key != null:
			farm_look[id] = key
	fs.crops.rebuild()


## 돌아가는 발전기·바람개비 소음(반복 소리를 기계에 붙여 두고 켜고 끈다).
func _set_hum(p: StructurePiece, on: bool, sound: String, height: float) -> void:
	var hum: AudioStreamPlayer3D = p.get_node_or_null("Hum")
	if hum == null:
		if not on:
			return
		hum = Sfx.loop_at(sound, p)
		hum.name = "Hum"
		hum.position = Vector3(0, height, 0)
	if on and not hum.playing:
		hum.play()
	elif not on and hum.playing:
		hum.stop()


static func lamp_color(status: String) -> Color:
	match status:
		"working", "ready", "listening", "growing", "collecting", "watching", "repairing", "live", "armed", "charging", "full", "discharging", "feeding", "sharing":
			return Color(0.2, 0.9, 0.3)
		"no_power", "no_fuel", "no_ammo", "empty", "no_door", "no_material", "no_tree", "no_river", "no_ore", "no_road", "detected", "ringing":
			return Color(0.95, 0.2, 0.15)
		"off", "cut", "holding", "no_targets", "":
			return Color(0.3, 0.3, 0.3)
	return Color(0.95, 0.75, 0.2)


func rebuild_wires() -> void:
	wires_dirty = false
	wire_mesh.clear_surfaces()
	if fs.sim.machines.is_empty():
		return
	PowerGrid.rebuild_networks(fs.sim)
	var any := false
	for e: Array in fs.sim.power_edges:
		var a: FactorySim.Machine = fs.sim.machines.get(e[0])
		var b: FactorySim.Machine = fs.sim.machines.get(e[1])
		if a == null or b == null or (a.type != "power_pole" and b.type != "power_pole"):
			continue
		if not any:
			wire_mesh.surface_begin(Mesh.PRIMITIVE_LINES)
			any = true
		wire_mesh.surface_add_vertex(fs.to_local(_wire_point(a)))
		wire_mesh.surface_add_vertex(fs.to_local(_wire_point(b)))
	if any:
		wire_mesh.surface_end()


func _wire_point(m: FactorySim.Machine) -> Vector3:
	var h := MachineDB.size_of(m.type).y
	return m.pos + Vector3.UP * (h - 0.15 if m.type == "power_pole" else float(m.def.get("wire_y", h)))

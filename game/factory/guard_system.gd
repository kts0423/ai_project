## 전기 방어: 감지 센서가 좀비를 보면 같은 전력망의 경보기를 울리고 전기 울타리를 켠다.
## 센서가 없는 전력망의 울타리는 늘 켜져 있고, 센서가 있으면 좀비가 가까울 때만 전기를 쓴다.
## 계산(전력·상태)은 FactorySim이 하고, 여기서는 좀비를 찾아 wanted를 정하고 감전·소리·알림을 맡는다.
class_name GuardSystem
extends RefCounted

const SCAN_SEC := 0.2
const HOLD_SEC := 3.0  # 마지막으로 본 뒤 이만큼은 감지한 것으로 친다
const SENSE_HEIGHT := 6.0
const TOUCH := 0.35  # 좀비 몸과 울타리 사이가 이만큼 안이면 닿은 것
const RING_SEC := 2.8  # 경보 한 번의 길이
const RINGS := 4  # 처음 이만큼은 잇달아 울리고, 그 뒤로는 REMIND_SEC마다 한 번
const REMIND_SEC := 20.0
const NOTICE_SEC := 12.0

## 감전시킨 횟수(시험·통계용)
var shocks := 0
var _scan_left := 0.0
var _seen: Dictionary = {}  # 센서 id -> 마지막으로 본 뒤 지난 초
var _found: Dictionary = {}  # 센서 id -> {"count", "pos"}
var _cool: Dictionary = {}  # 울타리 id -> 다음 감전까지 초
var _ring: Dictionary = {}  # 경보기 id -> {"left", "n"}
var _notice_left := 0.0


func forget(id: int) -> void:
	for d: Dictionary in [_seen, _found, _cool, _ring]:
		d.erase(id)


func clear() -> void:
	for d: Dictionary in [_seen, _found, _cool, _ring]:
		d.clear()
	_notice_left = 0.0


## 자는 동안처럼 한꺼번에 많은 시간을 계산할 때: 둘레에 좀비가 없어야 잘 수 있으므로 센서는 조용한 것으로 친다.
func set_quiet(sim: FactorySim) -> void:
	_seen.clear()
	_found.clear()
	_apply(sim)


func update(fs: FactorySystem, delta: float) -> void:
	_notice_left = maxf(0.0, _notice_left - delta)
	_scan_left -= delta
	if _scan_left > 0.0:
		return
	var dt := SCAN_SEC
	_scan_left = SCAN_SEC
	var sensors: Array[FactorySim.Machine] = []
	var fences: Array[FactorySim.Machine] = []
	var alarms: Array[FactorySim.Machine] = []
	for m: FactorySim.Machine in fs.sim.machines.values():
		if m.def.has("sensor"):
			sensors.append(m)
		elif m.def.has("fence"):
			fences.append(m)
		elif m.def.has("alarm"):
			alarms.append(m)
	if sensors.is_empty() and fences.is_empty() and alarms.is_empty():
		return
	var zombies: Array[Zombie] = []
	for n in fs.get_tree().get_nodes_in_group("zombies"):
		var z := n as Zombie
		if z != null and z.is_active() and not z.is_dead():
			zombies.append(z)
	for m in sensors:
		_sense(m, zombies, dt)
	_apply(fs.sim)
	for m in fences:
		_cool[m.id] = maxf(0.0, float(_cool.get(m.id, 0.0)) - dt)
		if m.status == "live" and float(_cool[m.id]) <= 0.0:
			_shock(fs, m, zombies)
	for m in alarms:
		_sound(fs, m, dt)


func _sense(m: FactorySim.Machine, zombies: Array[Zombie], dt: float) -> void:
	if not m.enabled or m.power < float(m.def.get("min_power", 0.5)):
		_seen.erase(m.id)
		_found.erase(m.id)
		return
	var r := float(m.def["sensor"]["range"])
	var count := 0
	var nearest := INF
	var at := Vector3.ZERO
	for z in zombies:
		var to := z.global_position - m.pos
		var d := Vector2(to.x, to.z).length()
		if d > r or absf(to.y) > SENSE_HEIGHT:
			continue
		count += 1
		if d < nearest:
			nearest = d
			at = z.global_position
	if count > 0:
		_seen[m.id] = 0.0
		_found[m.id] = {"count": count, "pos": at}
	elif _seen.has(m.id):
		_seen[m.id] = float(_seen[m.id]) + dt
		if float(_seen[m.id]) > HOLD_SEC:
			_seen.erase(m.id)
			_found.erase(m.id)


## 센서가 본 것을 같은 전력망의 울타리·경보기에 전한다.
func _apply(sim: FactorySim) -> void:
	var nets := {}  # 전력망 번호 -> 그 안의 센서가 좀비를 보았는가(센서가 있는 전력망만)
	for m: FactorySim.Machine in sim.machines.values():
		if m.def.has("sensor"):
			m.wanted = _seen.has(m.id)
			if m.enabled:
				var net := sim.network_of(m)
				if net != null:
					nets[net.id] = bool(nets.get(net.id, false)) or m.wanted
	for m: FactorySim.Machine in sim.machines.values():
		if m.def.has("fence"):
			var net := sim.network_of(m)
			m.wanted = bool(nets.get(net.id, true)) if net != null else false
		elif m.def.has("alarm"):
			var net := sim.network_of(m)
			m.linked = net != null and nets.has(net.id)
			m.wanted = m.linked and bool(nets[net.id])


## 울타리에 닿은 좀비를 모두 감전시킨다. 전기는 철갑꾼의 앞 철판도 지나간다.
func _shock(fs: FactorySystem, m: FactorySim.Machine, zombies: Array[Zombie]) -> void:
	var piece := fs.machine_piece(m.id)
	if piece == null:
		return
	var size := MachineDB.size_of(m.type)
	var to_local := piece.global_transform.affine_inverse()
	var hit := false
	for z in zombies:
		if z.is_dead() or z.global_position.distance_squared_to(m.pos) > 9.0:
			continue
		var at := to_local * z.global_position
		if absf(at.x) > size.x * 0.5 + z.body_radius() or absf(at.z) > size.z * 0.5 + z.body_radius() + TOUCH or at.y < -1.0 or at.y > size.y:
			continue
		hit = true
		shocks += 1
		var spec: Dictionary = m.def["fence"]
		z.shock(float(spec["damage"]) * m.power, float(spec["stun"]))
		Fx.burst("spark", z.global_position.lerp(piece.global_transform * Vector3(at.x, 0, 0), 0.5) + Vector3.UP * 0.9)
	if hit:
		_cool[m.id] = float(m.def["fence"]["every"])
		Sfx.play("zap", m.pos + Vector3.UP * 0.8)


func _sound(fs: FactorySystem, m: FactorySim.Machine, dt: float) -> void:
	if m.status != "ringing":
		_ring.erase(m.id)
		return
	if not _ring.has(m.id):
		_ring[m.id] = {"left": 0.0, "n": 0}
		_notify(fs, m)
	var r: Dictionary = _ring[m.id]
	r["left"] = float(r["left"]) - dt
	if float(r["left"]) <= 0.0:
		r["n"] = int(r["n"]) + 1
		r["left"] = RING_SEC if int(r["n"]) < RINGS else REMIND_SEC
		var at := m.pos + Vector3.UP * MachineDB.size_of(m.type).y
		Sfx.play("siren", at)
		EventBus.noise_emitted.emit(at, float(m.def["alarm"]["noise"]))


## 지금 소리를 내는 중인가(깜빡이는 등).
func is_sounding(id: int) -> bool:
	if not _ring.has(id):
		return false
	var r: Dictionary = _ring[id]
	return int(r["n"]) < RINGS or float(r["left"]) > REMIND_SEC - RING_SEC


func _notify(fs: FactorySystem, m: FactorySim.Machine) -> void:
	if _notice_left > 0.0:
		return
	var net := fs.sim.network_of(m)
	var best := {}
	for id: int in _found:
		var s := fs.sim.get_machine(id)
		if s != null and s.network == net.id and int(_found[id]["count"]) > int(best.get("count", 0)):
			best = _found[id]
	var player := fs.get_tree().get_first_node_in_group("player") as Node3D
	if best.is_empty() or player == null:
		return
	_notice_left = NOTICE_SEC
	var to: Vector3 = best["pos"] - player.global_position
	EventBus.notification.emit(L.t("경보: %s쪽 %dm에 좀비 %d") % [compass(to), roundi(Vector2(to.x, to.z).length()), int(best["count"])])


## 방향 이름(-Z가 북쪽).
static func compass(to: Vector3) -> String:
	var names := [L.t("북"), L.t("북동"), L.t("동"), L.t("남동"), L.t("남"), L.t("남서"), L.t("서"), L.t("북서")]
	return names[posmod(roundi(atan2(to.x, -to.z) / (PI * 0.25)), 8)]

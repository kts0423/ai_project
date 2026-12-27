## 지하철 운행(열린 월드의 "Metro" 노드, 저장됨). 순환선에 열차가 한 대 있다.
## - 조작대를 잡으면 직접 몬다(앞 = 가속, 뒤 = 제동·후진). 승강장 호출기로 부르면 가까운 쪽으로 돌아온다.
## - 숯을 태워 달린다. 발전소가 돌아 섬 전력망이 켜져 있으면 연료가 들지 않는다.
## - 앞에 선 좀비를 들이받고, 선로에 선 플레이어도 다친다. 달리는 소리는 좀비를 부른다.
## 노선·역 자리는 MetroMap, 모양은 MetroTrain, 터널과 역의 좀비 자리는 FacilitySystem이 맡는다.
class_name MetroSystem
extends Node3D

const PERSIST_KEY := "metro"
const GROUP := "metro_system"
const STOP_GAP := 3.0  # 역에 섰다고 보는 거리(m)
const STOPPED_RANGE := 12.0  # 이 안에 서면 옆문이 승강장에 닿아 내릴 수 있다(m)
const HIT_WAIT := 0.6  # 같은 상대를 다시 칠 때까지(초)
const FAR := 260.0  # 이보다 먼 열차는 부르면 FAR_SPEED로 온다(보이지 않을 때 오래 기다리지 않게)
const FAR_SPEED := 45.0
const NOISE_SEC := 0.8

var map: MetroMap
var train: MetroTrain
var t := 0.0  # 노선 위 자리(m)
var v := 0.0  # 속도(노선의 앞 방향이 +)
var fuel := 0.0
var called := ""  # 부른 역 id
var driver: Player
var other: NetPerson = null  ## 손님의 화면: 다른 사람이 몰고 있음
var way := 1.0  # 몰고 있는 조작대의 앞쪽
var throttle := 0.0  # 장치 입력(-1~1), 시험은 직접 넣는다
var _gen: TerrainGen
var _placed := false
var _hits := {}  # 부딪힌 몸 -> 남은 시간
var _noise_left := 0.0
var _see_left := 0.0


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	fuel = float(cfg()["start_fuel"])
	train = MetroTrain.new()
	train.position = Vector3(0, -500, 0)  # 자리가 정해지기 전에 시작점의 플레이어와 닿지 않게
	add_child(train)
	_set_active(false)


static func find(tree: SceneTree) -> MetroSystem:
	return tree.get_first_node_in_group(GROUP) as MetroSystem


static func cfg() -> Dictionary:
	return MetroMap.cfg()["train"]


func fuel_item() -> String:
	return str(cfg()["fuel_item"])


func tank() -> int:
	return int(cfg()["tank"])


func room_for_fuel() -> int:
	return maxi(floori(tank() - fuel), 0)


func _grid_on() -> bool:
	var fs := FacilitySystem.find(get_tree())
	return fs != null and fs.grid_on()


func has_power() -> bool:
	return fuel > 0.0 or _grid_on()


func _set_active(on: bool) -> void:
	train.visible = on
	for c in train.solids:
		c.disabled = not on
	train.process_mode = Node.PROCESS_MODE_INHERIT if on else Node.PROCESS_MODE_DISABLED


## 월드가 정해지면 노선을 받아 열차를 세운다. 지하철이 없는 월드(판 6 이하)는 false.
func ensure_ready() -> bool:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null or cm.gen == null:
		return false
	if cm.gen != _gen:
		_gen = cm.gen
		map = _gen.atlas.metro()
		_set_active(map != null)
	if map == null:
		return false
	if not _placed:
		_placed = true
		var home := Vector2.ZERO  # 처음에는 시작점에서 가장 가까운 역에 서 있다
		var best := INF
		for s: Dictionary in map.stations:
			if (s["center"] as Vector2).distance_to(home) < best:
				best = (s["center"] as Vector2).distance_to(home)
				t = float(s["t"])
		_put()
	return true


func _put() -> void:
	t = fposmod(t, map.line.length())
	train.global_transform = map.pose(t)


func _physics_process(delta: float) -> void:
	if not ensure_ready():
		return
	var before := train.global_transform
	if Net.is_guest():
		_follow_told(delta)
	elif driver != null:
		_drive(delta)
	elif not called.is_empty():
		_come(delta)
	else:
		v = move_toward(v, 0.0, float(cfg()["brake"]) * delta)
	if v != 0.0 and not Net.is_guest():
		t += v * delta
		_put()
		_hit_things(delta)
		_noise_left -= delta
		if _noise_left <= 0.0 and absf(v) > 2.0:
			_noise_left = NOISE_SEC
			EventBus.noise_emitted.emit(train.global_position, float(cfg()["noise"]) * clampf(absf(v) / float(cfg()["max_speed"]), 0.3, 1.0))
	if driver != null and driver.is_local:
		_carry(before)
	var heading := way if is_driven() else signf(v)
	train.show_state(absf(v), heading)
	_see_left -= delta
	if _see_left <= 0.0:
		_see_left = 0.15
		var cam := get_viewport().get_camera_3d()
		train.visible = cam != null and (is_driven() or MetroMap.sees_tracks(_gen, cam.global_position))


# ---------------------------------------------------------------- 몰기

## 조작대를 잡는다(end = 앞이 되는 쪽).
func board(player: Player, end: float) -> bool:
	if driver != null or map == null or not has_power():
		return false
	sit(player, end)
	return true


func is_driven() -> bool:
	return driver != null or other != null


## 조작대에 세운다(손님의 화면에서는 방장이 알린 대로).
func sit(player: Player, end: float) -> void:
	driver = player
	way = end
	called = ""
	throttle = 0.0
	player.seat.riding = self
	player.velocity = Vector3.ZERO
	player.global_position = train.seat(way)
	player.rotation.y = train.global_rotation.y + (0.0 if way > 0.0 else PI)
	player.build.refresh_mode()


## 조작대를 놓는다. 열차는 스스로 멈추고, 탄 사람은 칸 안에 그대로 선다.
func leave() -> void:
	let_go()


func let_go() -> void:
	if driver == null:
		return
	driver.seat.riding = null
	driver.velocity = Vector3.ZERO
	driver.build.refresh_mode()
	driver = null
	throttle = 0.0


func _drive(delta: float) -> void:
	var c := cfg()
	if driver.stats.dead:
		leave()
		return
	var u := v * way  # 잡은 조작대에서 본 속도
	var pull := throttle if has_power() else minf(throttle, 0.0 if u <= 0.0 else throttle)
	if pull > 0.05:
		if u < 0.0:
			u = minf(u + float(c["brake"]) * delta, 0.0)
		else:
			u = minf(u + float(c["accel"]) * pull * delta, float(c["max_speed"]))
	elif pull < -0.05:
		if u > 0.0:
			u = maxf(u + float(c["brake"]) * pull * delta, 0.0)
		elif has_power():
			u = maxf(u + float(c["accel"]) * pull * delta, -float(c["reverse_speed"]))
	else:
		u = move_toward(u, 0.0, float(c["drag"]) * delta)
	v = u * way
	if absf(pull) > 0.05 and not _grid_on():
		_burn(absf(v) * delta)


func _burn(meters: float) -> void:
	var had := fuel > 0.0
	fuel = maxf(fuel - meters / float(cfg()["meters_per_fuel"]), 0.0)
	if had and fuel <= 0.0 and driver != null:
		driver.tell_with(func(_p: Player) -> String: return L.t("열차 연료가 떨어졌습니다"))


# ---------------------------------------------------------------- 함께 하기

## 방장이 알릴 지금 상태. 노선 위의 자리와 빠르기로 손님의 화면도 스스로 달린다.
func told_state() -> Array:
	return [t, v, fuel, called, way, throttle if driver != null else 0.0]


var _told_t := 0.0
var _told_at := -1.0  # 받은 때(초). 아직 없으면 -1


func follow(d: Array) -> void:
	_told_t = float(d[0])
	v = float(d[1])
	fuel = clampf(float(d[2]), 0.0, float(tank()))
	called = str(d[3])
	if driver == null:
		way = float(d[4])
	_told_at = Time.get_ticks_msec() / 1000.0


## 알려 준 자리에서 그 빠르기로 왔을 곳까지, 어긋난 만큼은 조금씩 다가간다.
func _follow_told(delta: float) -> void:
	if _told_at < 0.0:
		return
	var gap := map.along(t, fposmod(_told_t + v * minf(Time.get_ticks_msec() / 1000.0 - _told_at, 1.0), map.line.length()))
	if absf(gap) < 0.002 and v == 0.0:
		return
	t += gap if absf(gap) > 8.0 else gap * minf(delta * 10.0, 1.0)
	_put()


## 탄 사람을 조작대 자리에 붙이고, 굽은 길에서는 보는 방향도 함께 돌린다.
func _carry(before: Transform3D) -> void:
	driver.global_position = train.seat(way)
	driver.velocity = Vector3.ZERO
	var a := before.basis.z
	var b := train.global_transform.basis.z
	driver.rotate_y(wrapf(atan2(b.x, b.z) - atan2(a.x, a.z), -PI, PI))


## 화면에 보일 운행 정보 [속도 km/h, 다음 역, 남은 거리 m].
func ride_info() -> Array:
	var dir := signf(v) if absf(v) > 0.2 else way
	var s := map.next_station(t, dir)
	return [absf(v) * 3.6, MetroMap.station_name(s), fposmod((float(s["t"]) - t) * dir, map.line.length())]


## 지금 속도에서 끝까지 제동하면 가는 거리(m).
func stopping_distance() -> float:
	return v * v / (2.0 * float(cfg()["brake"]))


## 멈춰 선 역(승강장에 내릴 수 있는 자리일 때만, 아니면 {}).
func stopped_at() -> Dictionary:
	if map == null or absf(v) > 0.3:
		return {}
	var s := map.nearest_station(t)
	return s if not s.is_empty() and distance_to(s["id"]) < STOPPED_RANGE else {}


# ---------------------------------------------------------------- 부르기

func distance_to(id: String) -> float:
	var s := map.station(id) if map != null else {}
	return absf(map.along(t, float(s["t"]))) if not s.is_empty() else INF


## 이 역에서 본 열차: here = 서 있음, coming = 오는 중, busy = 누가 몰거나 다른 역으로 감, "" = 부를 수 있음.
func call_state(id: String) -> String:
	if map == null:
		return "busy"
	if called == id:
		return "coming"
	if is_driven() or not called.is_empty():
		return "busy"
	return "here" if distance_to(id) < STOP_GAP and absf(v) < 0.1 else ""


## 부를 때 모자란 숯(열차에 실린 것으로 되면 0).
func call_cost(id: String) -> int:
	if _grid_on():
		return 0
	return maxi(ceili(distance_to(id) / float(cfg()["meters_per_fuel"]) - fuel), 0)


func call_to(id: String) -> bool:
	if not call_state(id).is_empty() or map.station(id).is_empty() or call_cost(id) > 0:
		return false
	called = id
	Net.world.sound("train_bell", train.global_position + Vector3.UP * 2.0)
	return true


func _come(delta: float) -> void:
	var c := cfg()
	var gap := map.along(t, float(map.station(called)["t"]))
	var top := float(c["call_speed"])
	var watcher := Players.distance(train.global_position)
	if watcher < INF and watcher > FAR:
		top = FAR_SPEED
	var want := minf(top, sqrt(2.0 * float(c["brake"]) * 0.7 * absf(gap)))
	var go := signf(gap)
	v = go * minf(move_toward(maxf(v * go, 0.0), want, (float(c["accel"]) * 2.0 if v * go < want else 20.0) * delta), absf(gap) / delta)
	if not _grid_on():
		_burn(absf(v) * delta)
	if absf(gap) < 0.05:
		v = 0.0
		called = ""
		Net.world.sound("train_bell", train.global_position + Vector3.UP * 2.0)


# ---------------------------------------------------------------- 부딪힘

func _hit_things(delta: float) -> void:
	for k: Variant in _hits.keys():
		_hits[k] -= delta
		if _hits[k] <= 0.0:
			_hits.erase(k)
	var c := cfg()
	if absf(v) < float(c["ram_min_speed"]):
		return
	var dir := train.global_transform.basis * Vector3(0, 0, -signf(v))
	for n in get_tree().get_nodes_in_group(Creature.GROUP):
		var z := n as Creature
		if z == null or not z.is_active() or z.is_dead() or _hits.has(z.get_instance_id()) or not _in_front(z.global_position):
			continue
		_hits[z.get_instance_id()] = HIT_WAIT
		var push := (dir + Vector3.UP * 0.35 + train.global_transform.basis.x * signf(_side(z.global_position)) * 0.5).normalized()
		z.note_hit(z.global_position + Vector3.UP, push * absf(v) * 18.0)
		z.take_damage(float(c["ram"]) * absf(v), driver, 1.0)
		Net.world.sound("boss_slam", z.global_position, -6.0)
		v *= 0.93 if z.is_dead() else 0.45
	for p in Players.living():
		if p == driver or _hits.has(p.get_instance_id()) or not _in_front(p.global_position):
			continue
		_hits[p.get_instance_id()] = HIT_WAIT
		Net.world.sound("boss_slam", p.global_position, -4.0)
		p.push((dir + train.global_transform.basis.x * signf(_side(p.global_position))) * absf(v) * 0.8)
		p.apply_damage(minf(float(c["ram"]) * absf(v) * 0.5, 90.0))


func _side(p: Vector3) -> float:
	return (train.global_transform.affine_inverse() * p).x


## 발이 선로에 있고 열차 앞머리에 닿은 몸.
func _in_front(p: Vector3) -> bool:
	var q := train.global_transform.affine_inverse() * p
	var ahead := -q.z * signf(v)
	return absf(q.x) < MetroTrain.HALF_W + 0.3 and q.y > -0.6 and q.y < MetroTrain.FLOOR_Y - 0.15 and ahead > MetroTrain.HALF_LEN - 1.6 and ahead < MetroTrain.HALF_LEN + 0.7


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"t": t, "fuel": fuel, "called": called, "placed": _placed}


func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	leave()
	other = null
	_told_at = -1.0
	v = 0.0
	_hits = {}
	_placed = bool(d.get("placed", false))
	t = maxf(float(d.get("t", 0.0)), 0.0)
	fuel = clampf(float(d.get("fuel", cfg()["start_fuel"])), 0.0, float(tank()))
	called = str(d.get("called", ""))
	_gen = null  # 불러온 월드의 노선을 다시 받는다
	map = null
	if ensure_ready():
		if map.station(called).is_empty():
			called = ""
		_put()

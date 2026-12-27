## 직접 모는 헬기 한 대. 차와 같은 틀(부품·연료·짐칸·저장)을 쓰되 날개로 떠서 난다(HeliDrive).
## 엔진 쪽을 보면 고치기와 연료, 짐 상자 쪽을 보면 짐칸, 나머지는 타기. 부서져도 없어지지 않고 비스듬히 내려앉는다.
class_name Heli
extends Vehicle

const LOW := 3.0  # 이보다 높으면 하늘에 떠 있는 것
const FAILING := 0.25  # 차체가 이 비율 밑이면 연기를 뿜고 흔들린다
const ON_DECK_SLIDE := 0.8
const SHORE_FAR := 1600.0
const SHORE_STEP := 16.0
const FLOAT_CALM := 1.6
const HEARD := 240.0  # 밖에서 들리는 거리(m)

var struck := 0  ## 날개가 무엇에 닿은 횟수(점검용)
var _strike_left := 0.0
var _edge_told := false
var _smoke_left := 0.0
var _wash_left := 0.0
var _tipped_sec := 0.0
var _still := 0.0  # 밟아도 뜨지 못한 시간


func _make_drive() -> VehicleDrive:
	return HeliDrive.new(self)


func _make_view() -> VehicleView:
	return HeliView.new()


func air() -> HeliDrive:
	return drive as HeliDrive


func is_closed() -> bool:
	return not bool(def["open"])


## 모는 사람은 두 손으로 조종간을 잡는다.
func holds_hands() -> bool:
	return true


func is_flying() -> bool:
	return not freeze and air().grounded == 0 and air().height > LOW or is_told() and air().height > LOW


func is_failing() -> bool:
	return hp < max_hp() * FAILING


## 내려앉아 있는 화물선. 아니면 null.
func deck() -> CargoShip:
	var sea := SeaSystem.find(get_tree()) if is_inside_tree() else null
	return sea.ship if sea != null and is_instance_valid(sea.ship) and sea.ship.holds(global_position + Vector3.UP * 0.4) else null


func own_pace() -> Vector3:
	var ship := deck() if air().grounded >= 2 or freeze else null
	return super() - ship.speed if ship != null and not freeze else super()


## 달리는 배의 갑판에서 몰기 시작하면 배의 빠르기를 지닌다.
func sit(p: Player, at: int) -> void:
	super(p, at)
	var ship := deck() if at == 0 and not freeze else null
	if ship != null:
		linear_velocity = ship.speed
		_last_v = ship.speed


## 머리는 몸통보다 덜 기운다(멀미가 나지 않게, 앞이 보이게).
func tilt() -> Basis:
	return Basis(Quaternion.IDENTITY.slerp(super().get_rotation_quaternion(), 0.55))


func refresh_look() -> void:
	view.show_cargo(float(cargo_count()) / float(def["capacity"]))
	view.show_lights(lights_on, false)


# ---------------------------------------------------------------- 바라보고 [E]

func zone_at(p: Vector3) -> String:
	var z := (global_transform.affine_inverse() * p).z
	for zone: String in ["hood", "trunk"]:
		var r: Array = def["zones"][zone]
		if z >= float(r[0]) and z <= float(r[1]):
			return zone
	return "door"


func get_interaction_prompt() -> String:
	var player := Players.viewer()
	if is_driven():
		return ride_along_prompt()
	if is_stranded():
		return L.t("[E] %s 끌어내기") % display_name()
	var zone := zone_for(player) if player != null else "door"
	if zone == "trunk":
		return L.t("[E] %s 짐칸 (%d/%d)") % [display_name(), cargo_count(), int(def["capacity"])]
	if not is_complete():
		return L.t("[E] %s 고치기: %s") % [display_name(), VehicleDB.missing_text(kind, parts)]
	var state := L.t("연료 %d/%d · 차체 %d%%") % [ceili(fuel), int(def["tank"]), hp_percent()]
	if zone == "hood":
		return L.t("[E] 엔진: 연료 넣고 철판으로 고치기 (%s)") % state
	return L.t("[E] %s 타기 (%s)") % [display_name(), state]


func why_not() -> String:
	if hp <= 0.0:
		return L.t("헬기가 부서졌습니다. 내려앉은 뒤 엔진 쪽에서 철판으로 고치세요") if is_flying() else L.t("헬기가 부서졌습니다. 엔진 쪽에서 철판으로 고치세요")
	if stalled:
		return L.t("엔진이 물에 잠겼습니다")
	if fuel <= 0.0:
		return L.t("연료가 떨어졌습니다! 땅에 닿기 직전에 상승 키를 눌러 늦추세요") if is_flying() else L.t("연료가 없습니다. 엔진 쪽에서 연료를 넣으세요")
	return ""


# ---------------------------------------------------------------- 타고 내리기

func _board_sound() -> void:
	driver.hear("heli_start")


## 하늘에서 내리면 떨어진다: 한 번 더 눌러야 한다.
func exit_warning() -> String:
	if is_flying():
		return L.t("%dm 높이입니다. 뛰어내리려면 한 번 더 누르세요") % roundi(air().height)
	return super()


func _jump_hurt(speed: float) -> float:
	return 0.0 if is_flying() or deck() != null else super(speed)


## 날개가 엔진으로 도는지도 함께 알린다.
func pose_now() -> RidePose:
	var s := super()
	if can_run() and is_driven():
		s.flags |= RidePose.SPIN
	return s


func _landing(p: CollisionObject3D) -> Vector3:
	var g := gen()
	var at := global_transform * Vector3(float(def["door"][0]) + 0.3, 0.0, float(def["door"][1]))
	if g != null and g.island != null and g.water_level(at.x, at.z) > maxf(at.y, g.height(at.x, at.z) + 0.8):
		return Vector3(at.x, g.water_level(at.x, at.z) - WaterSense.FLOAT_DEPTH, at.z)
	return at if is_flying() else super(p)


# ---------------------------------------------------------------- 날기

func _physics_process(delta: float) -> void:
	super(delta)
	if freeze and not is_driven() and air().rotor > 0.0:
		air().rotor = move_toward(air().rotor, 0.0, delta * 0.2)
	if not freeze and not is_told():
		_blade_strike(delta)


## 높이 떠 있으면 땅이 아직 올라오지 않아도 날아간다. 낮으면 떠오르며 기다린다.
func _land_ok() -> bool:
	var cm := _chunks()
	if cm == null or cm.is_ready_around(global_position) and cm.is_ready_around(global_position + linear_velocity * AHEAD_SEC):
		return cm == null or super()
	var over := global_position.y - cm.gen.height(global_position.x, global_position.z)
	if over > float(VehicleDB.heli_cfg()["free_height"]):
		return true
	waiting_for_land += 1
	linear_velocity.x *= 0.94
	linear_velocity.z *= 0.94
	if not cm.is_ready_around(global_position):
		linear_velocity.y = maxf(linear_velocity.y, 2.0 if driver != null else 0.0)
	_last_v = linear_velocity
	return true


## 사람이 내린 뒤: 땅이 없는 곳이면 그 자리의 땅 위에, 배 위면 갑판에 세운다.
func _settle(delta: float) -> void:
	var cm := _chunks()
	if cm != null and not cm.is_ready_around(global_position):
		_set_down()
		return
	var ship := deck()
	if ship != null and air().grounded >= 2 and (linear_velocity - ship.speed).length() < ON_DECK_SLIDE:
		park()
		return
	super(delta)


func _set_down() -> void:
	var g := gen()
	var p := global_position
	var y := g.height(p.x, p.z) + 0.1
	if g.island != null:
		y = maxf(y, g.water_level(p.x, p.z) - float(def["float"]))
	global_transform = Transform3D(Basis(Vector3.UP, yaw() + PI), Vector3(p.x, y, p.z))
	park()


func _pose_parts() -> void:
	view.show_lights(lights_on, false)


## 낮은 날개가 나무·벽·비탈을 치면 차체가 상하고 튕긴다.
func _blade_strike(delta: float) -> void:
	_strike_left -= delta
	if _strike_left > 0.0 or air().rotor < 0.35 or air().height > 40.0:
		return
	var c: Dictionary = VehicleDB.heli_cfg()["strike"]
	_strike_left = 0.05
	var r: Array = def["rotor"]
	var disc := CylinderShape3D.new()
	disc.radius = float(r[3]) * 0.94
	disc.height = 0.1
	var hub := global_transform * Vector3(r[0], r[1], r[2])
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = disc
	q.transform = Transform3D(global_transform.basis.orthonormalized(), hub)
	q.collision_mask = VehicleDrive.MASK
	q.exclude = [get_rid()]
	var space := get_world_3d().direct_space_state
	var at := space.collide_shape(q, 1)
	if at.is_empty():
		return
	_strike_left = float(c["every"])
	struck += 1
	var out := hub - at[0]
	out = out.normalized() if out.length() > 0.05 else Vector3.UP
	air().rotor = maxf(0.0, air().rotor - float(c["slow"]))
	linear_velocity += out * float(c["kick"])
	angular_velocity += Vector3(randf_range(-0.5, 0.5), randf_range(-0.9, 0.9), randf_range(-0.5, 0.5))
	_last_v = linear_velocity
	var hit := float(c["hit"]) * clampf(air().rotor + 0.2, 0.3, 1.0)
	if Net.is_guest():
		if driver != null:
			Net.rides.crashed(hit)
	else:
		take_crash(hit, -out)


# ---------------------------------------------------------------- 물

func _check_water() -> void:
	var d := water_depth()
	var was := stalled
	stalled = d > float(def["wade"])
	if stalled and not was and driver != null and not Net.is_guest():
		_tell_why()
	if freeze or is_told():
		return
	if d > 0.0:  # 떠 있을 만큼만 잠긴다
		apply_central_force(Vector3.UP * mass * 9.8 * clampf(d / float(def["float"]), 0.0, 2.2))
		linear_velocity *= 1.0 - minf(FLOAT_CALM * clampf(d, 0.0, 1.0) * get_physics_process_delta_time(), 1.0)
		_last_v = linear_velocity
	_turn_back()


## 지도 끝에 다가가면 바람이 섬 쪽으로 민다.
func _turn_back() -> void:
	var g := gen()
	if g == null or g.island == null:
		return
	var m := g.island
	var c: Dictionary = VehicleDB.heli_cfg()["edge"]
	var p := Vector2(global_position.x, global_position.z)
	var near := Rect2(m.origin, Vector2.ONE * m.n * m.cell).grow(-float(c["margin"]))
	var to := p.clamp(near.position, near.end) - p
	if to == Vector2.ZERO:
		_edge_told = false
		return
	var push := to.normalized() * mass * float(c["push"]) * clampf(to.length() / 40.0, 0.2, 1.5)
	apply_central_force(Vector3(push.x, 0, push.y))
	if not _edge_told and driver != null:
		_edge_told = true
		driver.tell_with(func(_p: Player) -> String: return L.t("먼바다의 거센 바람이 섬 쪽으로 밀어냅니다. 더 나갈 수 없습니다"))


# ---------------------------------------------------------------- 연료와 소리

func _burn(delta: float) -> void:
	if not can_run():
		return
	var work := 1.0 if air().height > 0.5 else 0.3
	fuel -= delta / float(def["burn_sec"]) * (work + 0.3 * maxf(drive.throttle, 0.0))
	if fuel <= 0.0:
		fuel = 0.0
		if driver != null and not Net.is_guest():
			driver.hear("car_stop")
			_tell_why()


## 소리는 헬기에서 나지만 좀비는 땅에 있으므로, 높이 날수록 좁은 둘레만 듣는다.
func _make_noise(delta: float) -> void:
	_noise_left -= delta
	if _noise_left > 0.0 or air().rotor < 0.3:
		return
	var c: Dictionary = VehicleDB.heli_cfg()["noise"]
	_noise_left = float(c["every"])
	var reach := float(c["fly"] if air().height > 0.5 else c["idle"]) * float(def["loud"])
	var h := air().height
	if h < reach:
		EventBus.noise_emitted.emit(global_position + Vector3.DOWN * h, sqrt(reach * reach - h * h))


## 헬기에는 경적이 없다.
func honk() -> void:
	pass


func engine_sound() -> String:
	return "heli_rotor"


func _sound(delta: float) -> void:
	if _engine == null or _engine.stream == null:
		return
	var turn_ := air().rotor
	var run := turn_ > 0.03 and Sfx.enabled
	if run != _engine.playing:
		if run:
			_engine.play()
		else:
			_engine.stop()
	if not run:
		return
	var pitch := _rotor_pitch()
	if absf(_engine.pitch_scale - pitch) > 0.01:
		_engine.pitch_scale = pitch
	Sfx.set_level(_engine, move_toward(Sfx.level(_engine), lerpf(-26.0, -6.0 if is_closed() else -4.0, sqrt(turn_)), delta * 40.0))


## 날개가 도는 빠르기에, 힘을 줄 때와 세게 기울일 때 조금 더.
func _rotor_pitch() -> float:
	return clampf(air().rotor, 0.12, 1.0) * (0.96 + 0.07 * drive.throttle + 0.05 * clampf(absf(drive.v) / float(def["speed"]), 0.0, 1.0))


func _sound_told(delta: float) -> void:
	if crew.any(func(p: Variant) -> bool: return p is Player and (p as Player).is_local):
		super(delta)
	else:
		_hum_outside()


## 밖에서 듣는 소리: 남이 몰거나, 사람이 내린 뒤 날개가 느려지는 동안.
func _hum_outside() -> void:
	var run := air().rotor > 0.05 and Sfx.enabled
	if _hum == null:
		if not run:
			return
		_hum = Sfx.loop_at(engine_sound(), self)
		_hum.max_distance = HEARD
		_hum.position = Vector3(0, 2.0, 0)
	if run != _hum.playing:
		if run:
			_hum.play()
		else:
			_hum.stop()
	if run:
		_hum.pitch_scale = _rotor_pitch()


func _process(delta: float) -> void:
	var a := air()
	(view as HeliView).fly(delta, a.rotor, a.lean if driver != null and not is_told() else Vector2.ZERO, a.throttle, a.steer_angle)
	if not is_driven() and not is_told():
		_hum_outside()
	_smoke_left -= delta
	if _smoke_left <= 0.0 and is_failing() and (is_flying() or is_driven() and hp > 0.0):
		_smoke_left = 0.16 if hp <= 0.0 else 0.4
		Fx.burst("smoke" if hp <= 0.0 else "smoulder", global_transform * Vector3(0, float(def["rotor"][1]) - 0.8, -0.9))
	_wash_left -= delta
	if _wash_left <= 0.0 and a.rotor > 0.6 and a.height < 7.0 and (is_driven() or not freeze):
		_wash_left = 0.2
		_wash(a.height)


## 날개 바람: 발밑의 먼지나 눈, 물보라가 둥글게 밀려난다.
func _wash(h: float) -> void:
	var g := gen()
	var ang := randf() * TAU
	var out := Vector3(cos(ang), 0, sin(ang))
	var at := global_position + Vector3.DOWN * (h - 0.25) + out * float(def["rotor"][3]) * randf_range(0.5, 1.0)
	var kind_ := "rotor_dust"
	if g != null and g.island != null and g.water_level(at.x, at.z) > at.y - 0.4:
		kind_ = "rotor_spray"
	elif WorldTime.ground == "snow":
		kind_ = "rotor_snow"
	elif WorldTime.is_wet():
		return
	Fx.burst(kind_, at, out + Vector3.UP * 0.14)


# ---------------------------------------------------------------- 끌어내기

## 물에 빠졌거나, 넘어졌거나, 날개가 다 도는데도 무엇에 걸려 뜨지 못한다.
func _check_wedged(delta: float) -> void:
	_tipped_sec = _tipped_sec + delta if global_transform.basis.y.y < 0.5 and linear_velocity.length() < 1.5 else 0.0
	_still = _still + delta if drive.throttle > 0.5 and can_run() and air().rotor >= HeliDrive.TAKE_OFF and linear_velocity.length() < 0.4 else 0.0
	wedged = stalled or _tipped_sec > 1.5 or _still > WEDGED_SEC


## 가까운 평평한 땅으로, 바다 한가운데면 가장 가까운 물가로 옮긴다.
func recover() -> bool:
	if super():
		return true
	var g := gen()
	var here := global_position
	var r := SHORE_STEP * 6.0
	while r < SHORE_FAR:
		for k in 24:
			var a := TAU * k / 24.0
			var at := Vector3(here.x + cos(a) * r, 0, here.z + sin(a) * r)
			if _is_clearing(g, at, yaw()):
				at.y = g.height(at.x, at.z) + 0.15
				place_at(at, yaw())
				return true
		r += SHORE_STEP
	return false


## 지형만 보고 고른 평평하고 마른 빈터(청크가 아직 없는 먼 곳).
func _is_clearing(g: TerrainGen, at: Vector3, y: float) -> bool:
	var h := g.height(at.x, at.z)
	if g.island == null or h < g.water_level(at.x, at.z) + 0.3 or not g.atlas.facility_at(at.x, at.z, 8.0).is_empty() or g.atlas.in_town(at.x, at.z):
		return false
	return VehicleSystem.is_level(g, at, y, float(def["skids"][0]) + 0.6, float(def["skids"][1]) + 1.0, 0.8)


func place_at(at: Vector3, y: float) -> void:
	super(at, y)
	_tipped_sec = 0.0
	_still = 0.0
	air().let_go()


# ---------------------------------------------------------------- 저장

func save_state() -> Dictionary:
	var d := super()
	d["rotor"] = snappedf(air().rotor, 0.01)
	return d


func load_state(d: Dictionary) -> void:
	super(d)
	if Net.is_guest():
		if driver == null or not driver.is_local:  # 날고 있는 헬기를 도중에 들어와 처음 볼 때
			air().rotor = maxf(air().rotor, float(d.get("rotor", 0.0)))
		return
	air().rotor = clampf(float(d.get("rotor", 0.0)), 0.0, 1.0)
	if air().rotor > 0.1 and not bool(d.get("driven", false)) and gen() != null:  # 남이 몰고 날던 것: 그 아래 땅에 세운다
		_set_down()
		air().rotor = 0.0

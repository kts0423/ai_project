## 고쳐서 모는 차 한 대. 부품을 다 달고 연료를 넣으면 달린다. 세워 두면 굳은 물체가 되어 자리만 지킨다.
## 바라보는 곳에 따라 [E]가 다르다: 앞 = 보닛(부품·연료·철판), 가운데 = 문(타기), 뒤 = 짐칸.
## 차는 없어지지 않는다. 다 부서지면 멈춰 설 뿐이고 철판으로 다시 고친다.
class_name Vehicle
extends RigidBody3D

const GROUP := "player_vehicles"
const REST_SPEED := 0.12
const REST_SEC := 0.6
const HIT_WAIT := 0.7
const WEDGED_SEC := 2.5
const AHEAD_SEC := 1.1  # 이만큼 앞의 땅이 아직 없으면 속도를 줄인다
const EXIT_SAFE_SPEED := 5.0
const FLOOD_DEPTH := 1.5  # 운전석까지 잠김

var kind := ""
var def: Dictionary
var wreck_id := ""  # 원래 버려져 있던 차(그 자리의 잔해를 지우는 데 쓴다)
var parts: Dictionary = {}
var fuel := 0.0
var hp := 0.0
var hold := FactorySim.Machine.new()  # 짐칸. 보관함과 같은 규칙으로 넣고 뺀다
var driver: Player = null
var last_driver: Player = null  # 마지막으로 몬 사람(세운 뒤 정비대가 알릴 사람)
var wheels: Array[Dictionary] = []  # {x, z, r, mesh, steer}
var drive: VehicleDrive
var view := VehicleView.new()
var lights_on := false
var stalled := false  # 엔진이 물에 잠김
var wedged := false  # 끼어서 못 움직임
var waiting_for_land := 0  # 앞의 땅을 기다린 프레임 수(점검용)
var crashes := 0

static var _sim: FactorySim
var _rest := 0.0
var _rode := false  # 탔다가 아직 세워지지 않음
var _last_v := Vector3.ZERO
var _noise_left := 0.0
var _stuck := 0.0
var _hits: Dictionary = {}
var _engine: AudioStreamPlayer
var _pitch := 1.0
var _dust_left := 0.0
var _idle_burn := 0.0
var _last_yaw := 0.0


func setup(p_kind: String) -> void:
	kind = p_kind
	def = VehicleDB.get_def(kind)
	hp = max_hp()
	hold.type = "vehicle"
	hold.def = {"capacity": int(def["capacity"])}
	var mid := 0.0
	for w: Array in def["wheels"]:
		for s: float in [1.0, -1.0]:
			wheels.append({"x": float(w[0]) * s, "z": float(w[1]), "r": float(w[2]), "mesh": str(w[3]), "steer": int(w[4]) == 1})
			mid += float(w[1])
	mass = float(def["mass"])
	center_of_mass_mode = RigidBody3D.CENTER_OF_MASS_MODE_CUSTOM
	center_of_mass = Vector3(0, float(def["hull"][0][1]) * 0.8, mid / maxi(wheels.size(), 1))
	drive = _make_drive()


func _make_drive() -> VehicleDrive:
	return VehicleDrive.new(self)


## 문이 닫힌 차인가. 배처럼 열려 있으면 탄 채로 손에 든 것을 쓰고 비를 맞는다.
func is_closed() -> bool:
	return true


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("no_build")
	collision_layer = 1 | 2
	collision_mask = 1 | 16
	freeze_mode = RigidBody3D.FREEZE_MODE_STATIC
	freeze = true
	can_sleep = false
	linear_damp_mode = RigidBody3D.DAMP_MODE_REPLACE  # 프로젝트 기본 감쇠가 최고 속도를 깎지 않게
	angular_damp_mode = RigidBody3D.DAMP_MODE_REPLACE
	angular_damp = 0.6
	linear_damp = 0.02
	var slip := PhysicsMaterial.new()
	slip.friction = 0.35
	slip.bounce = 0.1
	physics_material_override = slip
	for h: Array in def["hull"]:
		var cs := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(h[3], h[4], h[5])
		cs.shape = box
		cs.position = Vector3(h[0], h[1], h[2])
		add_child(cs)
	add_child(view)
	view.setup(def, wheels)
	refresh_look()


func _exit_tree() -> void:
	if driver != null and is_instance_valid(driver) and driver.seat.driving == self:
		driver.seat.driving = null
		driver = null


static func sim() -> FactorySim:
	if _sim == null:
		_sim = FactorySim.new()
	return _sim


func gen() -> TerrainGen:
	var cm := _chunks()
	return cm.gen if cm != null else null


func _chunks() -> ChunkManager:
	return get_tree().get_first_node_in_group("chunk_manager") as ChunkManager if is_inside_tree() else null


func display_name() -> String:
	return VehicleDB.display_name(kind)


func max_hp() -> float:
	return float(def["hp"])


func is_complete() -> bool:
	var need: Dictionary = def["parts"]
	for item: String in need:
		if int(parts.get(item, 0)) < int(need[item]):
			return false
	return true


func can_run() -> bool:
	return is_complete() and fuel > 0.0 and hp > 0.0 and not stalled


func cargo_count() -> int:
	return FactorySim._total(hold.inputs)


## 짐칸을 넣고 뺄 때 쓰는 보관함. 자리는 늘 차가 있는 곳.
func trunk() -> FactorySim.Machine:
	hold.pos = global_position
	return hold


## 차체·바퀴·짐이 지금 상태대로 보이게.
func refresh_look() -> void:
	var need := int(def["parts"]["car_tire"])
	var have := int(parts.get("car_tire", 0))
	for i in wheels.size():
		view.pose_wheel(i, have >= ceili((i + 1) * float(need) / wheels.size()), drive.wheel_y[i], drive.steer_angle if wheels[i]["steer"] else 0.0, drive.roll[i])
	view.show_cargo(float(cargo_count()) / float(def["capacity"]))
	view.show_lights(lights_on, drive.braking and driver != null)


# ---------------------------------------------------------------- 바라보고 [E]

func can_interact() -> bool:
	return driver == null


## 바라보는 곳: "hood" 보닛, "door" 문, "trunk" 짐칸.
func zone_at(p: Vector3) -> String:
	var z := (global_transform.affine_inverse() * p).z
	var ends: Array = def["hull"].map(func(h: Array) -> float: return float(h[2]) + float(h[5]) * 0.5)
	var tails: Array = def["hull"].map(func(h: Array) -> float: return float(h[2]) - float(h[5]) * 0.5)
	var at := inverse_lerp(float(tails.min()), float(ends.max()), z)
	var c: Dictionary = VehicleDB.cfg()["zone"]
	return "hood" if at > 1.0 - float(c["front"]) else ("trunk" if at < float(c["rear"]) else "door")


func zone_for(player: Node) -> String:
	var ray := player.get("interact_ray") as RayCast3D
	if ray != null and ray.is_colliding() and ray.get_collider() == self:
		return zone_at(ray.get_collision_point())
	return zone_at(player.global_position)


func get_interaction_prompt() -> String:
	var player := Players.viewer()
	if is_stranded():
		return L.t("[E] %s 끌어내기") % display_name()
	var zone := zone_for(player) if player != null else "door"
	if zone == "trunk":
		return L.t("[E] %s 짐칸 (%d/%d)") % [display_name(), cargo_count(), int(def["capacity"])]
	if not is_complete():
		return L.t("[E] %s 고치기: %s") % [display_name(), VehicleDB.missing_text(kind, parts)]
	var state := L.t("연료 %d/%d · 차체 %d%%") % [ceili(fuel), int(def["tank"]), hp_percent()]
	if zone == "hood":
		return L.t("[E] 보닛: 연료 넣고 철판으로 고치기 (%s)") % state
	return L.t("[E] %s 타기 (%s)") % [display_name(), state]


func hp_percent() -> int:
	return ceili(hp / max_hp() * 100.0)


func interact(player: Node) -> void:
	if is_stranded():
		GameCommands.rides.request_recover_vehicle(player, self)
		return
	var zone := zone_for(player)
	if zone == "trunk":
		GameCommands.rides.request_open_trunk(player, self)
	elif zone == "hood" or not is_complete():
		GameCommands.rides.request_service_vehicle(player, self)
	else:
		GameCommands.rides.request_drive(player, self)


## 큰 물체라 손은 가장 가까운 겉면까지의 거리로 본다.
func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	var best := Vector3.ZERO
	var best_d := INF
	for h: Array in def["hull"]:
		var c := Vector3(h[0], h[1], h[2])
		var s := Vector3(h[3], h[4], h[5]) * 0.5
		var q := local.clamp(c - s, c + s)
		if q.distance_squared_to(local) < best_d:
			best_d = q.distance_squared_to(local)
			best = q
	return global_transform * best


# ---------------------------------------------------------------- 고치기

## 차체를 고치는 아이템과 하나로 고치는 만큼.
func fix_item() -> String:
	return VehicleDB.plate_item()


func fix_each() -> float:
	return float(VehicleDB.cfg()["plate_hp"])


## 가진 부품·연료·철판을 넣는다. have(아이템) → 가진 수. 실제로 쓴 것 {아이템: 수}.
func service(have: Callable) -> Dictionary:
	var used := {}
	var need: Dictionary = def["parts"]
	for item: String in need:
		var n := mini(int(need[item]) - int(parts.get(item, 0)), int(have.call(item)))
		if n > 0:
			parts[item] = int(parts.get(item, 0)) + n
			used[item] = n
	if is_complete():
		var f := VehicleDB.fuel_item()
		var pour := mini(floori(float(def["tank"]) - fuel), int(have.call(f)))
		if pour > 0:
			fuel += pour
			used[f] = pour
		var plate := fix_item()
		var each := fix_each()
		var n := mini(ceili((max_hp() - hp) / each), int(have.call(plate)))
		if n > 0:
			hp = minf(max_hp(), hp + n * each)
			used[plate] = n
	refresh_look()
	return used


# ---------------------------------------------------------------- 타고 내리기

func board(p: Player) -> bool:
	if driver != null or not is_complete() or p.seat.is_mounted() or p.stats.dead:
		return false
	driver = p
	_rode = true
	freeze = false
	_rest = 0.0
	_stuck = 0.0
	wedged = false
	_last_v = Vector3.ZERO
	_last_yaw = yaw()
	drive.let_go()
	drive.handbrake = false
	p.seat.on_boarded(self)
	if can_run():
		_board_sound()
	else:
		_tell_why()
	_start_engine_sound()
	return true


func _board_sound() -> void:
	driver.hear("car_start")


## 달릴 수 없는 까닭을 모는 사람에게 알린다.
func _tell_why() -> void:
	driver.tell_with(func(_p: Player) -> String: return why_not())


## 시동이 안 걸리는 까닭("" = 달릴 수 있음).
func why_not() -> String:
	if hp <= 0.0:
		return L.t("차가 망가졌습니다. 보닛에서 철판으로 고치세요")
	if stalled:
		return L.t("엔진이 물에 잠겼습니다")
	if fuel <= 0.0:
		return L.t("연료가 없습니다. 보닛에서 연료를 넣으세요")
	return ""


func leave() -> void:
	if driver == null:
		return
	var p := driver
	driver = null
	drive.let_go()
	if _engine != null:
		_engine.stop()
	var speed := linear_velocity.length()
	var at := _landing(p)
	p.seat.on_left_vehicle(at, linear_velocity * 0.4)
	if speed > EXIT_SAFE_SPEED and not p.stats.dead:
		p.apply_damage((speed - EXIT_SAFE_SPEED) * 4.0, false, false, "fall")
	refresh_look()


## 내려설 빈자리: 문 쪽, 반대쪽, 뒤, 앞, 지붕 위.
func _landing(p: Player) -> Vector3:
	var space := get_world_3d().direct_space_state
	var shape := CapsuleShape3D.new()
	shape.radius = 0.32
	shape.height = 1.7
	var dx := float(def["door"][0])
	var dz := float(def["door"][1])
	var skip: Array[RID] = [get_rid(), p.get_rid()]
	var eye := eye_point()
	for off: Vector3 in [Vector3(dx, 0, dz), Vector3(-dx, 0, dz), Vector3(dx, 0, dz - 1.6), Vector3(-dx, 0, dz - 1.6), Vector3(0, 0, -3.4), Vector3(0, 0, 3.4)]:
		var at := global_transform * off
		at.y = global_position.y
		var side := PhysicsRayQueryParameters3D.create(eye, Vector3(at.x, eye.y, at.z), VehicleDrive.MASK, skip)
		if not space.intersect_ray(side).is_empty():
			continue
		var down := space.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(at.x, eye.y, at.z), at + Vector3.DOWN * 2.2, VehicleDrive.MASK, skip))
		if down.is_empty():
			continue
		var stand: Vector3 = (down["position"] as Vector3) + Vector3.UP * 0.05
		var q := PhysicsShapeQueryParameters3D.new()
		q.shape = shape
		q.transform = Transform3D(Basis.IDENTITY, stand + Vector3.UP * 0.95)
		q.collision_mask = VehicleDrive.MASK
		q.exclude = [p.get_rid()]
		if space.intersect_shape(q, 1).is_empty():
			return stand
	var high := 0.0
	for h: Array in def["hull"]:
		high = maxf(high, float(h[1]) + float(h[4]) * 0.5)
	return global_position + Vector3.UP * (high + 0.1)


func eye_point() -> Vector3:
	var e: Array = def["eye"]
	return global_transform * Vector3(e[0], e[1], e[2])


## 차 앞이 향한 방향(플레이어의 회전과 같은 기준: 0이면 -Z).
func yaw() -> float:
	var f := global_transform.basis.z
	return atan2(-f.x, -f.z)


## 지난 물리 프레임 뒤로 돈 각(탄 사람의 시선을 함께 돌린다).
func take_turn() -> float:
	var y := yaw()
	var d := wrapf(y - _last_yaw, -PI, PI)
	_last_yaw = y
	return d


## 앞뒤·옆으로 기운 정도(좌우 방향은 뺀 회전).
func tilt() -> Basis:
	return global_transform.basis.orthonormalized() * Basis(Vector3.UP, yaw() + PI).inverse()


func toggle_lights() -> void:
	if int(parts.get("car_battery", 0)) <= 0:
		return
	lights_on = not lights_on
	if driver != null:
		driver.hear("ui_click", -4.0)
	refresh_look()


func honk() -> void:
	Sfx.play("car_horn", global_position + Vector3.UP)
	EventBus.noise_emitted.emit(global_position, float(VehicleDB.cfg()["noise"]["horn"]))


# ---------------------------------------------------------------- 달리기

func _physics_process(delta: float) -> void:
	if freeze:
		return
	if driver == null:
		_settle(delta)
		if freeze:
			return
	if not _land_ok():
		return
	_feel_crash()
	_check_water()
	if driver == null and stalled:
		linear_velocity *= 1.0 - minf(delta * 2.0, 1.0)
	drive.step(delta, driver != null and can_run())
	_last_v = linear_velocity + Vector3.DOWN * 9.8 * delta
	if driver == null:
		refresh_look()
		return
	_burn(delta)
	_ram(delta)
	_make_noise(delta)
	_check_wedged(delta)
	for i in wheels.size():
		view.pose_wheel(i, true, drive.wheel_y[i], drive.steer_angle if wheels[i]["steer"] else 0.0, drive.roll[i])
	view.pose_steer(-drive.steer_angle * 5.0)
	view.show_lights(lights_on, drive.braking)
	_sound(delta)


## 사람이 내린 뒤: 다 멈추면 굳힌다. 땅이 내려가면 그 자리에서 굳힌다.
func _settle(delta: float) -> void:
	_rest = _rest + delta if linear_velocity.length() < REST_SPEED and angular_velocity.length() < 0.15 else 0.0
	var cm := _chunks()
	if _rest > REST_SEC or (cm != null and not cm.is_ready_around(global_position)):
		park()


func park() -> void:
	linear_velocity = Vector3.ZERO
	angular_velocity = Vector3.ZERO
	freeze = true
	drive.v = 0.0
	refresh_look()
	if _rode:
		_rode = false
		EventBus.vehicle_parked.emit(self)


## 청크가 아직 올라오지 않은 쪽으로는 달리지 않는다. 발밑이 없으면 그 자리에 멈춰 세운다.
func _land_ok() -> bool:
	var cm := _chunks()
	if cm == null:
		return true
	var ahead := global_position + linear_velocity * AHEAD_SEC
	if not cm.is_ready_around(global_position):
		linear_velocity = Vector3.ZERO
		angular_velocity = Vector3.ZERO
		waiting_for_land += 1
		return false
	if not cm.is_ready_around(ahead):
		waiting_for_land += 1
		linear_velocity *= 0.94
		_last_v = linear_velocity
	# 땅을 뚫고 빠졌으면 다시 올린다(지하 구조물 위는 빼고)
	var g := cm.gen
	var p := global_position
	if g != null and p.y < g.height(p.x, p.z) - 2.5 and g.atlas.basement_at(p).is_empty():
		place_at(Vector3(p.x, g.height(p.x, p.z) + 0.3, p.z), yaw())
	return true


## 물리 엔진이 한 프레임에 속도를 크게 바꿨으면 부딪힌 것이다.
func _feel_crash() -> void:
	var hit := (linear_velocity - _last_v).length()
	var c: Dictionary = VehicleDB.cfg()["crash"]
	if hit < float(c["from"]):
		return
	crashes += 1
	hurt((hit - float(c["from"])) * float(c["damage"]))
	Sfx.play("car_crash", global_position + Vector3.UP, clampf(hit - 8.0, -8.0, 0.0))
	Fx.burst("chips_metal", global_position + _last_v.normalized() * 2.0 + Vector3.UP * 0.7)
	EventBus.noise_emitted.emit(global_position, 30.0)
	if driver != null:
		driver.sight.feel_blast(driver.global_position, 1.0 + hit * 0.3)
		if hit > float(c["hurt_from"]):
			driver.apply_damage((hit - float(c["hurt_from"])) * float(c["hurt"]), false, false, "fall")


## 차체가 상한다. 0이 되면 멈춰 서고 철판으로 고쳐야 다시 간다.
func hurt(amount: float) -> void:
	if hp <= 0.0 or amount <= 0.0:
		return
	hp = maxf(0.0, hp - amount)
	if hp <= 0.0:
		Sfx.play("break", global_position + Vector3.UP)
		Fx.burst("smoke", global_transform * Vector3(0, 1.1, float(def["lights"][2]) - 0.6))
		if driver != null:
			_tell_why()


## 탄 사람이 맞을 피해를 차가 대신 받는다. 사람에게 남는 피해.
func shield(amount: float) -> float:
	if hp <= 0.0:
		return amount
	var take := amount * float(def["sheltered"])
	hurt(take)
	return amount - take


func water_depth() -> float:
	var g := gen()
	if g == null or g.island == null or not g.atlas.basement_at(global_position).is_empty():
		return 0.0
	return maxf(g.water_level(global_position.x, global_position.z) - global_position.y, 0.0)


func _check_water() -> void:
	var d := water_depth()
	var was := stalled
	stalled = d > float(def["wade"])
	if stalled and not was and driver != null:
		_tell_why()
	if d > 0.25:
		linear_velocity *= 1.0 - minf(d, 1.5) * 0.02
	if d > FLOOD_DEPTH and driver != null:
		leave()


func _burn(delta: float) -> void:
	if not can_run():
		return
	fuel -= absf(drive.v) * delta / float(def["meters_per_fuel"]) + delta / float(VehicleDB.cfg()["idle_fuel_sec"])
	if fuel <= 0.0:
		fuel = 0.0
		if driver != null:
			driver.hear("car_stop")
			_tell_why()


## 앞에 있는 좀비·동물을 친다. 차도 조금 상하고 느려진다.
func _ram(delta: float) -> void:
	for k: Variant in _hits.keys():
		_hits[k] -= delta
		if _hits[k] <= 0.0:
			_hits.erase(k)
	var speed := absf(drive.v)
	if speed < 3.0:
		return
	var inv := global_transform.affine_inverse()
	var nose := float(def["lights"][2])
	var half := float(def["hull"][0][3]) * 0.5
	var dir := signf(drive.v)
	for n in get_tree().get_nodes_in_group(Creature.GROUP):
		var z := n as Creature
		if z == null or z is SettlerBody or not z.is_active() or z.is_dead() or _hits.has(z.get_instance_id()):
			continue
		var q := inv * z.global_position
		var r := z.body_radius()
		if absf(q.x) > half + r or absf(q.y) > 1.6 or q.z * dir < 0.0 or q.z * dir > nose + r + 0.35:
			continue
		_hits[z.get_instance_id()] = HIT_WAIT
		var push := (global_transform.basis.z * dir + Vector3.UP * 0.35 + global_transform.basis.x * (0.45 if q.x >= 0.0 else -0.45)).normalized()
		z.note_hit(z.global_position + Vector3.UP, push * speed * 22.0)
		z.take_damage(float(def["ram"]) * speed, driver)
		Sfx.play("car_hit", z.global_position + Vector3.UP)
		hurt(speed * (0.5 if z.is_dead() else 1.6))
		var lose := (0.05 if z.is_dead() else 0.3) * clampf(1500.0 / mass, 0.3, 1.0)
		linear_velocity *= 1.0 - lose
		_last_v = linear_velocity


func _make_noise(delta: float) -> void:
	_noise_left -= delta
	if _noise_left > 0.0 or not can_run():
		return
	var c: Dictionary = VehicleDB.cfg()["noise"]
	_noise_left = float(c["every"])
	var k := clampf(absf(drive.v) / float(def["speed"]), 0.0, 1.0)
	EventBus.noise_emitted.emit(global_position, (float(c["idle"]) if k < 0.05 else lerpf(float(c["run"]), float(c["fast"]), k)) * float(def.get("loud", 1.0)))


# ---------------------------------------------------------------- 끼임·뒤집힘

## 밟는데도 움직이지 않으면 끼인 것으로 본다(HUD가 끌어내기를 알려 준다).
func _check_wedged(delta: float) -> void:
	var trying := absf(drive.throttle) > 0.5 and can_run()
	if linear_velocity.length() > 1.0:
		_stuck = 0.0
	elif trying or drive.grounded < 2:
		_stuck += delta
	wedged = _stuck > WEDGED_SEC


func is_stranded() -> bool:
	return driver == null and freeze and (global_transform.basis.y.dot(Vector3.UP) < 0.45 or water_depth() > float(def["wade"]))


## 가까운 마르고 평평한 자리로 옮겨 바로 세운다. 자리가 없으면 false.
func recover() -> bool:
	var g := gen()
	var y := yaw()
	if g == null:  # 지형 없는 시험장
		place_at(global_position + Vector3.UP * 0.6, y)
		return true
	var here := global_position
	for ring in 32:
		var r := ring * 3.0
		for k in (1 if ring == 0 else 12):
			var a := TAU * k / 12.0
			var at := Vector3(here.x + cos(a) * r, 0, here.z + sin(a) * r)
			at.y = g.height(at.x, at.z)
			if _fits(g, at, y):
				place_at(at + Vector3.UP * 0.12, y)
				return true
	return false


func _fits(g: TerrainGen, at: Vector3, y: float) -> bool:
	var cm := _chunks()
	if not cm.is_ready_around(at) or (g.island != null and g.water_level(at.x, at.z) > at.y - 0.05) or not g.atlas.basement_at(at).is_empty():
		return false
	var b := Basis(Vector3.UP, y + PI)
	for off: Vector3 in [Vector3(1.2, 0, 2.5), Vector3(-1.2, 0, 2.5), Vector3(1.2, 0, -2.5), Vector3(-1.2, 0, -2.5)]:
		var p := at + b * off
		if absf(g.height(p.x, p.z) - at.y) > 0.7:
			return false
	var box := BoxShape3D.new()
	box.size = Vector3(2.7, 1.9, 5.8)
	var q := PhysicsShapeQueryParameters3D.new()
	q.shape = box
	q.transform = Transform3D(b, at + Vector3.UP * 1.75)
	q.collision_mask = VehicleDrive.MASK
	q.exclude = [get_rid()]
	return get_world_3d().direct_space_state.intersect_shape(q, 1).is_empty()


func place_at(at: Vector3, y: float) -> void:
	global_transform = Transform3D(Basis(Vector3.UP, y + PI), at)
	PhysicsServer3D.body_set_state(get_rid(), PhysicsServer3D.BODY_STATE_TRANSFORM, global_transform)
	linear_velocity = Vector3.ZERO
	angular_velocity = Vector3.ZERO
	_last_v = Vector3.ZERO
	_stuck = 0.0
	wedged = false
	stalled = false
	_last_yaw = yaw()
	if driver == null:  # 바닥에 앉을 때까지만 움직인다
		freeze = false
		_rest = 0.0


# ---------------------------------------------------------------- 소리

func _start_engine_sound() -> void:
	if _engine == null:
		_engine = AudioStreamPlayer.new()
		Sfx.give_own_bus(_engine, "Vehicle Engine", "SFX")
		_engine.stream = Sfx.stream_of("car_engine")
		add_child(_engine)
	Sfx.set_level(_engine, -60.0)


## 단을 바꾸듯 속도에 따라 음높이가 오르내린다. 음량은 버스로 바꾼다(재생 중 volume_db를 바꾸지 않음).
func _sound(delta: float) -> void:
	if _engine == null or _engine.stream == null:
		return
	var run := can_run() and Sfx.enabled
	if run != _engine.playing:
		if run:
			_engine.play()
		else:
			_engine.stop()
	if not run:
		return
	var k := clampf(absf(drive.v) / float(def["speed"]), 0.0, 1.0) * 4.0
	var gear := minf(floorf(k), 3.0)
	var load_ := absf(drive.throttle)
	var goal := 0.72 + (0.0 if k < 0.05 else 0.3 + (k - gear) * 0.55 + gear * 0.06) + load_ * 0.12
	_pitch = lerpf(_pitch, goal, minf(delta * 6.0, 1.0))
	if absf(_engine.pitch_scale - _pitch) > 0.01:
		_engine.pitch_scale = _pitch
	Sfx.set_level(_engine, move_toward(Sfx.level(_engine), lerpf(-15.0, -7.0, maxf(load_, k * 0.2)), delta * 40.0))
	_dust_left -= delta
	if _dust_left <= 0.0 and not drive.on_road and absf(drive.v) > 5.0 and drive.grounded > 1 and (WorldTime.ground == "snow" or not WorldTime.is_wet()):
		_dust_left = 0.22
		Fx.burst("snow_puff" if WorldTime.ground == "snow" else "dust", global_transform * Vector3(0, 0.2, -2.4))


# ---------------------------------------------------------------- 저장

func save_state() -> Dictionary:
	var p := global_position
	var q := global_transform.basis.get_rotation_quaternion()
	var d := {
		"kind": kind, "position": [p.x, p.y, p.z], "rotation": [q.x, q.y, q.z, q.w], "parts": parts.duplicate(),
		"fuel": fuel, "hp": hp, "hold": FactorySave.machine_state(sim(), hold), "wreck": wreck_id, "lights": lights_on,
	}
	if driver != null:
		d["driven"] = true
	return d


func load_state(d: Dictionary) -> void:
	var need: Dictionary = def["parts"]
	var had: Variant = d.get("parts")
	parts = {}
	for item: String in need:
		parts[item] = clampi(int(had.get(item, 0)) if had is Dictionary else 0, 0, int(need[item]))
	fuel = clampf(float(d.get("fuel", 0.0)), 0.0, float(def["tank"]))
	hp = clampf(float(d.get("hp", max_hp())), 0.0, max_hp())
	wreck_id = str(d.get("wreck", ""))
	lights_on = bool(d.get("lights", false))
	if d.get("hold") is Dictionary:
		FactorySave.apply_machine_state(sim(), hold, d["hold"])

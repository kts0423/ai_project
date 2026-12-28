## 1인칭 플레이어. 이동·달리기·점프·시점·상호작용·근접 공격·생존 수치.
## 테스트와 향후 네트워크 입력을 위해 장치 입력을 끄고 move_input 등으로 직접 조종할 수 있다.
class_name Player
extends CharacterBody3D

## 다른 화면의 사람(is_local = false)에게 갈 소식: 글, 소리, 화면 신호(EventBus의 신호 이름과 값). 통신이 받아 그 사람에게 보낸다.
signal told(text: String)
signal heard(sound: String, db: float)
signal screened(what: StringName, args: Array)

const PERSIST_KEY := "player"
const FALL_RESPAWN_Y := -50.0
const DUSK_HOUR := 18
const PITCH_LIMIT := deg_to_rad(89.0)
## 이 높이까지의 턱(토대 가장자리, 계단 한 칸)은 걸어서 오른다.
const STEP_HEIGHT := 0.45
## 선착장 옆에서 기어오르는 속도(m/s)와, 발에서 상판까지 이보다 높으면 못 오르는 높이(m). 헤엄칠 때는 1.84m쯤이다
const PIER_CLIMB := 2.6
const PIER_REACH := 2.1
const BOAT_LOOK := 4.0  # 배를 바라보고 탈 수 있는 거리(m). 실제로는 배의 가장 가까운 면이 손 닿는 곳에 있어야 함
const STEP_FORWARD := 0.3
const BODY_MASK := 25  # 지형, 좀비·동물, 건축물(player.tscn과 같은 값)
## 떨어질 때 다치기 시작하는 속도(m/s, 약 4.6m 높이)와 죽는 속도(약 17m)
const SAFE_FALL_SPEED := 9.5
const DEADLY_FALL_SPEED := 18.5
const LAND_DIP_MAX := 0.28
const BLOCK_SOUND_MIN := 1.0  # 이만큼은 막아야 막는 소리가 난다(산성 웅덩이처럼 잦은 작은 피해는 조용히)
## 키와 눈높이(m): 선 자세, 웅크린 자세. 웅크리면 낮은 벽 뒤에 숨고 좁은 틈으로 들어간다.
const STAND_HEIGHT := 1.8
const CROUCH_HEIGHT := 1.1
const EYE_STAND := 1.5
const EYE_CROUCH := 0.9
const CROUCH_RATE := 9.0  # 자세가 바뀌는 빠르기

@export var walk_speed := 2.8
@export var sprint_speed := 5.5
@export var crouch_speed := 1.7
@export var jump_velocity := 4.8
@export var ground_accel := 14.0
@export var air_accel := 3.0
const BASE_MOUSE_SENSITIVITY := 0.0025
## 게임패드 오른쪽 스틱을 끝까지 밀었을 때 초당 회전(라디안, 감도 1.0 기준)
const BASE_STICK_SPEED := 2.6
@export var mouse_sensitivity := BASE_MOUSE_SENSITIVITY
var stick_speed := BASE_STICK_SPEED
@export var inventory_slots := 24

## false면 키보드·마우스를 읽지 않고 아래 값만 쓴다(테스트, 원격 입력용).
@export var use_device_input := true
## 이 컴퓨터의 화면을 보는 사람인가. false면 규칙만 받는 몸이다: 카메라·손·HUD·저장이 없고, 소식은 위의 신호로 나간다(Players.add_body).
var is_local := true
## 다른 화면의 사람이 읽는 언어("" = 이 컴퓨터와 같음). 이 몸을 계산하는 동안 만드는 글은 이 언어로 쓴다.
var lang := ""
## 이 화면의 사람이 남의 방에 와 있음: 이동과 시점만 스스로 하고, 몸 상태와 가방은 방장이 알려 준 것을 보여 준다(NetSession).
var mirror := false
## 다른 컴퓨터가 움직이는 몸이면 그 움직임을 받는 쪽(방장의 월드에만 있음).
var post: GuestBody = null
## 세상이 아직 알아채지 못하는 사람: 좀비·짐승·과학자가 노리지 않고 다치지 않는다(떨어짐·허기·추위는 그대로).
var unnoticed := false
var acts := 0  ## 휘두르거나 쏜 횟수(다른 화면에 그 동작을 보이려고 셈)
var move_input := Vector2.ZERO
var sprint_input := false
var crouch_input := false

var inventory: Inventory
var stats: SurvivalStats
var gear := WornGear.new()  ## 입은 옷과 방어구
var arms := PlayerArms.new(self)  ## 든 무기: 탄창·재장전·활·던지기
var seat := PlayerSeat.new(self)  ## 타고 있는 말·차·배·열차
var sight := PlayerSight.new(self)  ## 시점 흔들림·확대·발소리
var senses := PlayerSenses.new(self)  ## 기온·비·아늑함·지역
var waking := PlayerWaking.new(self)  ## 쓰러진 까닭과 일어날 곳
## 기술 해금 상태(새 게임만 진행 요소가 켜짐)
var tech := TechState.new()
## 새 게임 첫 목표 안내
var objectives: Objectives
var far_boat: Boat = null  # 손보다 멀리서 바라본 배와 그 겉면의 자리(배의 어느 쪽을 보는지 가릴 때 씀)
var far_point := Vector3.ZERO
var map_pin := Vector2.INF  ## 지도에 직접 찍은 표식(XZ). INF = 없음
var _last_hit := ""  # 지금 받고 있는 피해의 방식(몸 안에서 깎이는 것이면 "")
var _died_frame := -1000
var build: BuildMode
## 장착한 무기·도구 아이템 id. 빈 문자열이면 맨손.
var equipped_id := ""
var attack_cooldown_left := 0.0
## 공격 버튼을 누르고 있음(연사 총: 누르고 있는 동안 쏜다). 장치 입력이면 매 물리 프레임 갱신, 시험은 직접 넣는다.
var attack_held := false
## 게임 화면에서 받은 공격 누름(UI 클릭·마우스 잡기 클릭은 제외). 버튼을 떼면 풀린다.
var _attack_latched := false
const BOW_WALK := 0.6
var aiming := GunAim.new()  ## 총 겨누기·조준경
var is_sprinting := false
var is_crouching := false
var look_up_sign := 1.0  # 위아래 시점 뒤집기면 -1
var _hold_crouch := true  # 키를 누르는 동안만 웅크림(설정에서 끄면 한 번 눌러 웅크리고 다시 눌러 일어섬)
var crouch_latched := false  # 게임패드는 한 번 누르면 웅크리고 다시 누르면 일어선다
var _body: CapsuleShape3D
var breathing := Breathing.new()  ## 독한 공기·방독면 필터·기침
var water := WaterSense.new()  ## 물에 잠긴 깊이·헤엄·마시기
var ladder := LadderClimb.new()  ## 사다리 오르내리기
var flashlight: Flashlight
var fishing := Fishing.new()

var jump_requested := false
var ui_blocking := false
var _focused: Variant = null
var _focus_text := ""
var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)

@onready var head: Node3D = $Head
@onready var camera: Camera3D = $Head/Camera3D
@onready var interact_ray: RayCast3D = $Head/Camera3D/InteractRay
@onready var view_model: ViewModel = $Head/Camera3D/ViewModel  # 1인칭 손·팔과 든 물건
@onready var weapon_view: MeshInstance3D = $Head/Camera3D/ViewModel/WeaponView
var camera_base: Vector3


func _enter_tree() -> void:
	if is_local:
		return
	($Head/Camera3D as Camera3D).current = false  # 이 화면의 카메라를 빼앗지 않게
	($Head/Camera3D/ViewModel as ViewModel).unseen = true


func _ready() -> void:
	add_to_group(Players.GROUP)
	if is_local:
		add_to_group(Players.MINE)
		add_to_group("persist")
	set_process(is_local)
	waking.spawn_position = global_position
	inventory = Inventory.new(inventory_slots, ItemDB)
	inventory.reserved = Inventory.HOTBAR_SLOTS
	inventory.changed.connect(_on_inventory_changed)
	stats = SurvivalStats.new()
	stats.died.connect(_on_died)
	stats.injured.connect(_on_injured)
	stats.healed.connect(func(part: String) -> void: tell(L.t("부러진 다리가 다 나았습니다") if part == "leg" else L.t("부러진 팔이 다 나았습니다")))
	gear.changed.connect(_on_gear_changed)
	interact_ray.add_exception(self)
	for s in SettlerBody.everyone:  # 기지 사람과는 서로 비켜 지나간다
		add_collision_exception_with(s)
	if is_local:
		EventBus.ui_blocking_changed.connect(func(b: bool) -> void: ui_blocking = b)
		Settings.changed.connect(apply_settings)
	build = BuildMode.new()
	build.name = "BuildMode"
	add_child(build)
	objectives = Objectives.new()
	objectives.name = "Objectives"
	add_child(objectives)
	_body = ($CollisionShape3D.shape as CapsuleShape3D).duplicate()  # 웅크리면 높이가 바뀐다
	$CollisionShape3D.shape = _body
	head.position.y = EYE_STAND
	camera_base = camera.position
	apply_settings()
	flashlight = Flashlight.new(self)
	WorldTime.hour_changed.connect(_on_hour_changed)
	camera.add_child(flashlight)
	arms.make_muzzle()
	view_model.sounded.connect(hear)
	view_model.show_item(equipped_id, false)


# ---------------------------------------------------------------- 이 사람에게 알리기

## 이 사람의 화면에 글을 띄운다.
func tell(text: String) -> void:
	if is_local:
		EventBus.notification.emit(text)
	else:
		told.emit(text)


## 이 사람의 몸 밖(세상·시설·동료)에서 알릴 때: say(이 사람) = 볼 글. 이 사람의 언어로 쓴다.
func tell_with(say: Callable) -> void:
	tell(in_words(say.bind(self)))


## work를 하는 동안 만드는 글을 이 사람의 언어로 쓴다.
func in_words(work: Callable) -> Variant:
	return work.call() if lang.is_empty() else L.read_as(lang, work)


## 이 사람에게만 들리는 소리(자리 없는 소리).
func hear(sound: String, db := 0.0) -> void:
	if is_local:
		Sfx.play_ui(sound, db)
	else:
		heard.emit(sound, db)


## 이 사람의 화면에 보일 일(창 열기, 탄 수, 바라보는 것의 이름): EventBus의 신호를 이 사람에게만 낸다.
func on_screen(what: Signal, ...args: Array) -> void:
	if is_local:
		what.emit.callv(args)
	else:
		screened.emit(what.get_name(), args)


# ---------------------------------------------------------------- 매 프레임

func _unhandled_input(event: InputEvent) -> void:
	if not use_device_input:
		return
	if event.is_action_pressed("respawn") and stats.dead:
		if Engine.get_physics_frames() - _died_frame > int(PlayerWaking.WAKE_GUARD * Engine.physics_ticks_per_second):
			waking.respawn_after_death()
		return
	if ui_blocking or stats.dead:
		return
	if event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		var rel: Vector2 = event.screen_relative
		var slow := sight.look_scale()
		rotate_look(-rel.x * mouse_sensitivity * slow, -rel.y * mouse_sensitivity * slow * look_up_sign)
	elif event.is_action_pressed("interact"):
		var node := get_focused() as ResourceNode
		if node != null and node.is_strike() and not seat.is_mounted():
			arms.begin_strike(node)
		else:
			try_interact()
	elif event.is_action_pressed("attack") and pointer_ok(event) and not build.active:
		_attack_latched = true
		press_attack()
	elif event.is_action_pressed("build_menu") and arms.drawing:
		arms.cancel_draw()
	elif event.is_action_pressed("reload") and seat.driving != null and (seat.driving.wedged or seat.hands_busy()):
		if seat.driving.wedged and seat.place == 0:
			GameCommands.rides.request_recover_vehicle(self, seat.driving)
	elif event.is_action_pressed("reload") and not build.active and get_focused() is StructurePiece and (get_focused() as StructurePiece).quick_switch():
		GameCommands.machines.request_open_machine(self, get_focused())
	elif event.is_action_pressed("reload") and FishingDB.is_rod(equipped_id):
		fishing.next_bait(inventory)
		hear("ui_click", -4.0)
	elif event.is_action_pressed("reload") and not build.active:
		if ItemDB.get_bow(equipped_id).is_empty():
			if not GameCommands.combat.request_reload(self):
				GameCommands.combat.request_switch_bolt(self)
		else:
			GameCommands.combat.request_switch_arrow(self)
	elif event.is_action_pressed("drop_item"):
		drop_held()
	elif (event.is_action_pressed("crouch_toggle") and not build.active) or (not _hold_crouch and event.is_action_pressed("crouch")):
		crouch_latched = not crouch_latched
	elif event.is_action_pressed("sprint"):
		crouch_latched = false
	elif event.is_action_pressed("toggle_light"):
		if seat.driving != null and seat.driving.def["parts"].has("car_battery"):
			GameCommands.rides.request_lights(self)
		else:
			flashlight.toggle()
	elif event.is_action_pressed("build_next"):  # 설계도를 들었으면 BuildMode가 먼저 받는다
		cycle_hotbar(1)
	elif event.is_action_pressed("build_prev"):
		cycle_hotbar(-1)
	else:
		for i in Inventory.HOTBAR_SLOTS:
			if event.is_action_pressed("hotbar_%d" % (i + 1)):
				GameCommands.items.request_use_slot(self, i)
				return


func _physics_process(delta: float) -> void:
	in_words(_live.bind(delta))


func _live(delta: float) -> void:
	if post != null:
		post.live(delta)
		return
	senses.update_ground(delta)
	var input_dir := move_input
	var sprint_wanted := sprint_input
	if use_device_input:
		if ui_blocking or stats.dead:
			input_dir = Vector2.ZERO
			sprint_wanted = false
		else:
			input_dir = Input.get_vector("move_left", "move_right", "move_back", "move_forward")
			sprint_wanted = Input.is_action_pressed("sprint")
			crouch_input = (_hold_crouch and Input.is_action_pressed("crouch")) or crouch_latched
			if Input.is_action_just_pressed("jump"):
				jump_requested = true
	if stats.dead:
		input_dir = Vector2.ZERO
		sprint_wanted = false
		jump_requested = false

	_update_crouch(delta)
	attack_cooldown_left = maxf(0.0, attack_cooldown_left - delta)
	if use_device_input:
		if not Input.is_action_pressed("attack"):
			_attack_latched = false
		attack_held = _attack_latched and not (ui_blocking or stats.dead or build.active)
		var free := not (ui_blocking or stats.dead or build.active or seat.hands_busy())
		aiming.held = free and Input.is_action_pressed("build_menu")
		aiming.hold_breath = free and Input.is_action_pressed("sprint")
		if ui_blocking:
			arms.cancel_draw()  # 창을 열면 쏘지 않고 내린다
	arms.update_bow(delta)
	aiming.update(self, delta)
	fishing.update(self, delta)
	sight.update_zoom(delta)
	if attack_held and not stats.dead and not build.active and attack_cooldown_left <= 0.0 and arms.can_auto_fire():
		arms.try_shoot()
	arms.update_timers(delta)

	if seat.riding != null:
		seat.ride(input_dir, delta)
		return
	if seat.mount != null:
		seat.ride_horse(input_dir, sprint_wanted, delta)
		return
	if seat.driving != null:
		seat.drive(input_dir, delta)
		return
	match water.update(self, delta):
		"enter":
			hear("splash", clampf(-velocity.y - 4.0, -4.0, 5.0))
	if ladder.update(self, input_dir, delta):
		velocity.y = ladder.speed
		if jump_requested:
			ladder.let_go(self)
			jump_requested = false
	elif water.swimming:
		velocity.y = water.float_velocity(velocity.y, _gravity, jump_requested or (use_device_input and not ui_blocking and Input.is_action_pressed("jump")), delta)
	elif not is_on_floor():
		velocity.y -= _gravity * delta
	if jump_requested and is_on_floor() and stats.spend_stamina(stats.jump_cost()):
		velocity.y = jump_velocity * stats.jump_multiplier()
	jump_requested = false

	# 달리기: 앞으로 갈 때만, 시작에는 최소 스태미나 필요, 0이 되면 멈춤
	var forward := input_dir.y > 0.0
	if sprint_wanted and forward and not is_crouching and not arms.drawing and aiming.amount <= 0.0:
		is_sprinting = stats.can_keep_sprinting() if is_sprinting else stats.can_start_sprint()
	else:
		is_sprinting = false

	var dir := (transform.basis * Vector3(input_dir.x, 0.0, -input_dir.y))
	dir.y = 0.0
	if dir.length() > 1.0:
		dir = dir.normalized()
	var pace := stats.speed_multiplier() * gear.speed_multiplier()
	var speed := (sprint_speed if is_sprinting else (crouch_speed if is_crouching else walk_speed)) * pace * (BOW_WALK if arms.drawing else lerpf(1.0, GunAim.WALK, aiming.amount))
	if water.depth > 0.3:
		speed = walk_speed * pace * water.speed_factor(is_sprinting) if water.swimming else speed * water.speed_factor(false)
	var accel := ground_accel if is_on_floor() else air_accel
	var t := clampf(accel * delta, 0.0, 1.0)
	velocity.x = lerpf(velocity.x, dir.x * speed, t)
	velocity.z = lerpf(velocity.z, dir.z * speed, t)

	if ladder.on:
		is_sprinting = false
		var hold := ladder.steer(self, dir * walk_speed)
		velocity.x = hold.x
		velocity.z = hold.z
	elif is_on_floor() and dir.length() > 0.1:
		var stepped := try_step_up(Vector3(velocity.x, 0.0, velocity.z) * delta)
		if not stepped and is_on_wall() and get_wall_normal().dot(dir) < -0.35:
			# 턱 옆면을 타고 미끄러지는 중이면 속도는 옆을 향한다 → 가려는 쪽으로 다시 본다
			StepUp.try(self, dir * speed * delta, STEP_HEIGHT, STEP_FORWARD, true)
	if not ladder.on and dir.length() > 0.1 and _pier_side(dir):
		velocity.y = maxf(velocity.y, PIER_CLIMB)
	var fall := -velocity.y
	var was_in_air := not is_on_floor()
	var stood := global_position
	move_and_slide()
	if not was_in_air and not ladder.on and dir.length() > 0.1 and Vector2(global_position.x - stood.x, global_position.z - stood.z).length() < speed * delta * 0.2:
		# 계단 칸 모서리에 걸쳐 앞 칸에 끼었을 때(닿은 면이 바닥처럼 보여 위의 오르기가 듣지 않는다)
		StepUp.try(self, dir * speed * delta, STEP_HEIGHT, STEP_FORWARD, true)
	if was_in_air and is_on_floor():
		_land(fall)
	sight.update_footsteps(delta)
	sight.update_view_bob(delta)

	var moving := Vector2(velocity.x, velocity.z).length() > 0.5
	if mirror:
		stats.tick_stamina(delta, is_sprinting and moving)
	else:
		var wet := senses.wetness()
		senses.update_comfort(delta)
		stats.tick(delta, is_sprinting and moving, senses.felt_temperature(wet), wet)

	if global_position.y < FALL_RESPAWN_Y:
		waking.respawn()
	update_focus()


## 광선 판정에서 뺄 것: 내 몸과 타고 있는 말.
func own_rids() -> Array[RID]:
	var out: Array[RID] = [get_rid()]
	if seat.mount != null:
		out.append_array(seat.mount.body_rids())
	if seat.driving != null:
		out.append(seat.driving.get_rid())
	return out


## 시체를 한 번 자른다(휘두른 것이 이미 닿았을 때).
func cut(animal: Animal) -> void:
	attack_cooldown_left = maxf(float(arms.get_weapon_stats()["cooldown"]), float(AnimalDB.cfg()["butcher"]["cooldown"]))
	GameCommands.gather.request_butcher(self, animal)


## 시체를 한 번 자른다(든 도구의 간격을 따른다). 잘랐으면 true.
func butcher(animal: Animal) -> bool:
	if stats.dead or attack_cooldown_left > 0.0:
		return false
	var cooldown := maxf(float(arms.get_weapon_stats()["cooldown"]), float(AnimalDB.cfg()["butcher"]["cooldown"]))
	attack_cooldown_left = cooldown
	if not ItemDB.is_gun(equipped_id):
		view_model.play_attack(cooldown)
	var before := animal.cuts_left
	GameCommands.gather.request_butcher(self, animal)
	return animal.cuts_left < before


## 착지: 빠를수록 시점이 크게 내려앉고, 너무 높으면 다친다(물이 받아 주면 덜하다).
func _land(speed: float) -> void:
	if speed < 2.0:
		return
	sight.land_dip = minf(LAND_DIP_MAX, speed * 0.018)
	view_model.sway.landed(clampf(speed / 6.0, 0.3, 2.0))
	if mirror:
		Net.motion.landed(speed)
	var dmg := fall_damage(speed - minf(water.depth, 1.5) * 6.0)
	if dmg <= 0.0:
		return
	apply_damage(dmg, false, false, "fall")
	hear("break", -4.0)
	sight.shake = maxf(sight.shake, 0.4)
	velocity.x *= 0.3
	velocity.z *= 0.3


static func fall_damage(speed: float) -> float:
	if speed <= SAFE_FALL_SPEED:
		return 0.0
	return pow((speed - SAFE_FALL_SPEED) / (DEADLY_FALL_SPEED - SAFE_FALL_SPEED), 1.3) * 100.0


## 설정 반영: 마우스 감도(기본값 × 배율), 시점 흔들림.
func apply_settings() -> void:
	mouse_sensitivity = BASE_MOUSE_SENSITIVITY * float(Settings.get_value("mouse_sensitivity"))
	stick_speed = BASE_STICK_SPEED * float(Settings.get_value("stick_sensitivity"))
	sight.view_bob = bool(Settings.get_value("view_bob"))
	look_up_sign = -1.0 if bool(Settings.get_value("invert_y")) else 1.0
	_hold_crouch = not bool(Settings.get_value("crouch_toggle"))
	sight.base_fov = float(Settings.get_value("fov"))
	if aiming.amount <= 0.0 and arms.bow_draw <= 0.0:
		camera.fov = sight.base_fov


func _process(delta: float) -> void:
	view_model.visible = not stats.dead and not water.swimming and not sight.is_scoped() and not seat.hands_busy() and ((seat.mount == null and seat.driving == null) or not equipped_id.is_empty())  # 맨손으로 말이나 배를 타면 주먹을 들지 않는다
	if seat.driving != null and seat.place == 0:
		seat.driving.view.show_hands(seat.steering_hands(), gear.look())
	view_model.set_aim(aiming.amount)
	view_model.set_reload(1.0 - arms.reload_left / arms.reload_time if arms.is_reloading() else -1.0)
	if view_model.bow != null:
		view_model.set_bow(arms.bow_draw, arms.current_arrow())
	if view_model.crossbow != null:
		view_model.set_bolt(arms.loaded_bolt if arms.get_mag(equipped_id) > 0 else "", arms.gun_ammo(equipped_id))
	if use_device_input and not ui_blocking and not stats.dead and not build.menu_open():
		apply_stick_look(Input.get_vector("look_left", "look_right", "look_up", "look_down"), delta)


## 게임패드 오른쪽 스틱 시점(가장자리로 갈수록 빠르게: 제곱 곡선으로 미세 조준이 쉬움).
func apply_stick_look(stick: Vector2, delta: float) -> void:
	if stick == Vector2.ZERO:
		return
	var curved := stick * stick.length()
	var slow := sight.look_scale()
	rotate_look(-curved.x * stick_speed * delta * slow, -curved.y * stick_speed * delta * slow * look_up_sign)


## 클릭이 게임 조작인가: 마우스가 잡혀 있거나(창 밖 클릭 아님) 게임패드 입력.
static func pointer_ok(event: InputEvent) -> bool:
	return event is InputEventJoypadButton or event is InputEventJoypadMotion or Input.mouse_mode == Input.MOUSE_MODE_CAPTURED


## 앞이 낮은 턱으로 막혀 있으면 그 위로 올라선다. 올라섰으면 true(StepUp.try).
func try_step_up(motion: Vector3) -> bool:
	return StepUp.try(self, motion, STEP_HEIGHT, STEP_FORWARD)


## 선착장 옆면에 닿은 채 그쪽으로 가려 하는가: 모래톱이나 물속에서 상판으로 기어오른다(PIER_CLIMB).
func _pier_side(dir: Vector3) -> bool:
	var hit := KinematicCollision3D.new()
	if not test_move(global_transform, dir.normalized() * 0.2, hit):
		return false
	var pier := hit.get_collider() as StructurePiece
	if pier == null or pier.type != "pier" or hit.get_normal().dot(dir) > -0.3 * dir.length():
		return false
	var rise := pier.global_position.y - global_position.y
	return rise > (STEP_HEIGHT if is_on_floor() else 0.02) and rise < PIER_REACH


## 다음 물리 프레임에 바닥에 있으면 점프한다(스태미나 필요).
func request_jump() -> void:
	jump_requested = true


## yaw는 몸통(좌우), pitch는 머리(상하). 단위는 라디안.
func rotate_look(yaw_delta: float, pitch_delta: float) -> void:
	if seat.is_piloting() and not seat.looking:
		seat.fly(Vector2(yaw_delta, pitch_delta * look_up_sign))
		return
	rotate_y(yaw_delta)
	head.rotation.x = clampf(head.rotation.x + pitch_delta, -PITCH_LIMIT, PITCH_LIMIT)


func get_eye_position() -> Vector3:
	return camera.global_position


## 가슴(적이 겨누는 곳). 웅크리면 함께 낮아진다.
func get_chest_position() -> Vector3:
	return global_position + Vector3.UP * head.position.y * 0.7


## 웅크리기: 몸(충돌 캡슐)과 눈높이를 함께 낮춘다. 머리 위가 막혀 있으면 키를 놓아도 일어서지 못한다.
func _update_crouch(delta: float) -> void:
	var want := crouch_input and not stats.dead and not water.swimming and not ladder.on and not seat.is_mounted()
	if want != is_crouching and (want or can_stand_up()):
		is_crouching = want
		set_height(CROUCH_HEIGHT if want else STAND_HEIGHT)
	head.position.y = lerpf(head.position.y, EYE_CROUCH if is_crouching else EYE_STAND, 1.0 - exp(-CROUCH_RATE * delta))


func set_height(h: float) -> void:
	_body.height = h
	$CollisionShape3D.position.y = h * 0.5


func can_stand_up() -> bool:
	return not test_move(global_transform, Vector3.UP * (STAND_HEIGHT - CROUCH_HEIGHT))


func get_aim_direction() -> Vector3:
	return -camera.global_transform.basis.z


func get_focused() -> Object:
	if _focused != null and is_instance_valid(_focused):
		return _focused
	return null


## 빠른 칸에서 손에 들 수 있는 다음(dir 1)·이전(-1) 물건을 든다. 없으면 그대로.
func cycle_hotbar(dir: int) -> void:
	var cur := inventory.first_slot_of(equipped_id) if not equipped_id.is_empty() else -1
	if cur < 0 or cur >= Inventory.HOTBAR_SLOTS:
		cur = -1 if dir > 0 else Inventory.HOTBAR_SLOTS
	for k in Inventory.HOTBAR_SLOTS:
		cur = posmod(cur + dir, Inventory.HOTBAR_SLOTS)
		var s: Variant = inventory.get_slot(cur)
		if s != null and s["id"] != equipped_id and GameCommands.items.can_equip(s["id"]):
			GameCommands.items.request_equip(self, s["id"])
			return


## 바라보는 대상과 상호작용. 대상이 있었으면 true.
func try_interact() -> bool:
	if stats.dead:
		return false
	if seat.riding != null or seat.mount != null:
		seat.get_off()
		return true
	if seat.hands_busy():
		seat.step_out()
		return true
	var target := get_focused()
	if target == null and seat.driving != null:
		seat.step_out()
		return true
	if target == null:
		return false
	target.interact(self)
	interact_ray.force_raycast_update()
	update_focus()
	return true


## 공격 버튼을 누름. 휘두르는 무기는 손이 먼저 나가고 닿는 순간에 때린다(PlayerArms.begin_strike). 나머지는 바로.
func press_attack() -> void:
	if not arms.is_melee() or seat.hands_busy() or water.swimming or (aiming.held and not ItemDB.get_hurl(equipped_id).is_empty()):
		try_attack()
	elif not stats.dead and stats.stamina < float(arms.get_weapon_stats()["stamina"]) and attack_cooldown_left <= 0.0 and not arms.is_striking():
		try_attack()  # 힘이 모자라면 휘두르지 못한다(알림만)
	else:
		arms.begin_strike()


## 바로 때린다(시험과 다른 컴퓨터의 요청). 공격 버튼: 총이면 사격(결과는 request_shoot), 아니면 근접 공격(결과 Dictionary(attacked, hit, target, damage)).
func try_attack() -> Dictionary:
	if seat.hands_busy():
		var gate := GameCommands.build.garage_ahead(self)
		if gate != null:
			GameCommands.build.request_toggle_door(self, gate)
		else:
			GameCommands.rides.request_honk(self)
		return {"attacked": false, "hit": false}
	if water.swimming:
		return {"attacked": false, "hit": false}
	if FishingDB.is_rod(equipped_id):
		fishing.click(self)
		return {"attacked": fishing.active(), "hit": false}
	var body := get_focused() as AnimalBody
	if body != null and body.animal.is_dead() and not ItemDB.is_gun(equipped_id) and ItemDB.get_bow(equipped_id).is_empty() and ItemDB.get_throwable(equipped_id).is_empty():
		return {"attacked": butcher(body.animal), "hit": false}
	if ItemDB.is_gun(equipped_id):
		return arms.try_shoot()
	if not ItemDB.get_bow(equipped_id).is_empty():  # 활은 누르고 있는 동안 당기고 떼면 쏜다(update_bow)
		return {"attacked": false, "hit": false}
	if not ItemDB.get_throwable(equipped_id).is_empty():
		return {"attacked": arms.try_throw() != null, "hit": false}
	if aiming.held and not ItemDB.get_hurl(equipped_id).is_empty():  # 창을 들어 올렸으면 던진다(덜 올렸으면 아직)
		return {"attacked": arms.try_hurl() != null, "hit": false}
	var result := GameCommands.combat.request_melee(self)
	if result.get("attacked", false):
		acts += 1
		view_model.play_attack(float(arms.get_weapon_stats()["cooldown"]))
		view_model.land(result.get("hit", false) or int(result.get("harvested", 0)) > 0)
		hear("swing")
	return result


## 든 물건 하나를 버린다. 맨손이면 아무 일도 없다.
func drop_held() -> Pickup:
	var slot := inventory.first_slot_of(equipped_id) if not equipped_id.is_empty() else -1
	return GameCommands.items.request_drop(self, slot, 1) if slot >= 0 else null


## 장착 상태 직접 설정(검증은 GameCommands.items.request_equip에서).
func set_equipped(item_id: String) -> void:
	if equipped_id == item_id:
		return
	arms.cancel_reload()  # 무기를 바꾸면 재장전 취소(탄은 옮겨지지 않는다)
	arms.cancel_strike()
	arms.cancel_draw()
	aiming.drop()
	equipped_id = item_id
	view_model.fitted = arms.kit.parts_of(item_id)
	view_model.show_item(item_id)
	build.follow_hand()
	on_screen(EventBus.equipped_changed, equipped_id)


## 첫날 해 질 녘에 한 번, 손전등이 없으면 밤을 넘기는 법을 알린다.
func _on_hour_changed(hour: int) -> void:
	if not mirror and hour == DUSK_HOUR and WorldTime.day == 1 and not stats.dead and not flashlight.owned():
		tell_with(func(_me: Player) -> String: return L.t("곧 어두워집니다. 침대에서 자면 아침이 됩니다. 손전등은 '무기 제작' 연구 뒤 만들 수 있습니다"))


## 받은 피해 처리. bleed = 출혈, infect = 감염(물림) 유발 여부(확률 판정은 공격자 쪽).
## hit = 맞은 방식(survival.json armor.hits). 비어 있으면 입은 것이 막지 못한다.
func apply_damage(amount: float, bleed := false, infect := false, hit := "") -> void:
	if mirror or (unnoticed and hit != "fall"):
		return
	if not stats.dead:
		in_words(_take_hit.bind(amount, bleed, infect, hit))


func _take_hit(amount: float, bleed: bool, infect: bool, hit: String) -> void:
	if seat.in_cab() and hit in ["bite", "bullet", "blast"]:  # 차가 먼저 맞는다. 문이 닫혀 있어 물리거나 피가 나지 않는다
		amount = seat.driving.shield(amount)
		if seat.driving.hp > 0.0:
			bleed = false
			infect = false
	var was_infected := stats.is_infected()
	var was_bleeding := stats.bleeding
	if not hit.is_empty() and not gear.is_empty():
		var res := gear.absorb(amount, hit)
		amount = res["damage"]
		var kept_out := gear.guard(res["part"])
		bleed = bleed and gear.rng.randf() >= kept_out
		infect = infect and gear.rng.randf() >= kept_out
		_feel_block(res)
	_last_hit = hit if not hit.is_empty() else "hurt"
	stats.take_damage(amount, bleed, infect)
	_last_hit = ""
	stats.try_injure(hit, amount)
	on_screen(EventBus.player_damaged, amount)
	if stats.bleeding and not was_bleeding and not stats.dead and inventory.count_item("bandage") == 0:
		tell(L.t("피가 납니다. 붕대를 감으면 바로 멎습니다 (제작 창에서 천 조각 2개로 만듦)"))
	if infect and not was_infected and stats.is_infected() and not stats.dead:
		tell(L.t("물렸습니다! 감염됐습니다. 항생제를 구하세요"))


func _on_injured(part: String) -> void:
	hear("bone_crack")
	sight.shake = maxf(sight.shake, 0.5)
	tell(L.t("다리가 부러졌습니다! 부목을 대세요 (느려지고 달릴 수 없음)") if part == "leg" else L.t("팔이 부러졌습니다! 부목을 대세요 (조준이 흔들리고 손이 느려짐)"))


## 막은 소리와 닳음 알림.
func _feel_block(res: Dictionary) -> void:
	if res["blocked"] >= BLOCK_SOUND_MIN:
		hear("armor_hit" if res["hard"] else "cloth_hit")
	for id: String in res["worn_out"]:
		tell(L.t("%s: 거의 망가졌습니다. 수리 도구로 고치세요") % ItemDB.get_display_name(id))
	for id: String in res["broken"]:
		hear("armor_break", -4.0)
		tell(L.t("%s: 부서졌습니다") % ItemDB.get_display_name(id))


## 강한 공격에 밀려난다(속도를 더한다. 땅에서는 금방 멈춘다).
func push(impulse: Vector3) -> void:
	if stats.dead:
		return
	if post != null:
		post.pushed.emit(impulse)
	else:
		velocity += impulse


func has_map_pin() -> bool:
	return map_pin != Vector2.INF


func _on_died() -> void:
	_died_frame = Engine.get_physics_frames()
	waking.death_hit = _last_hit
	if seat.mount != null or seat.driving != null:
		seat.get_off()
	is_sprinting = false
	arms.cancel_reload()
	on_screen(EventBus.player_died)
	EventBus.person_died.emit(self)


func _on_inventory_changed() -> void:
	if not equipped_id.is_empty() and inventory.count_item(equipped_id) == 0:
		set_equipped("")
	for gun: String in arms.kit.fitted.keys():
		if inventory.count_item(gun) == 0:
			GameCommands.combat.keep_parts(self, gun)
	on_screen(EventBus.inventory_changed, inventory)


func _on_gear_changed() -> void:
	view_model.set_look(gear.look())
	for s: Dictionary in inventory.resize(inventory_slots + gear.extra_slots()):  # 벗기 전에 자리를 보므로 보통은 넘치지 않는다
		var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
		if root != null:
			root.toss(s["id"], int(s["count"]), get_eye_position(), Vector3.UP, int(s.get("dur", -1)))
	on_screen(EventBus.gear_changed, gear)


## 물에 낮게 뜬 배는 선착장에서 가운데를 보면 손 닿는 거리보다 멀다. 조금 더 멀리까지 본다.
func _boat_ahead() -> Boat:
	var from := get_eye_position()
	var q := PhysicsRayQueryParameters3D.create(from, from + get_aim_direction() * BOAT_LOOK, interact_ray.collision_mask, [get_rid()])
	var hit := get_world_3d().direct_space_state.intersect_ray(q)
	far_point = hit.get("position", Vector3.ZERO)
	return hit.get("collider") as Boat


func update_focus() -> void:
	var target: Object = null
	far_boat = null
	var free := seat.mount == null and not seat.hands_busy()
	if free and interact_ray.is_colliding():
		var c := interact_ray.get_collider()
		if c != null and c.has_method("interact") and c.has_method("get_interaction_prompt"):
			if not c.has_method("can_interact") or c.can_interact():
				target = c
	if target == null and free and seat.driving == null:
		far_boat = _boat_ahead()
		target = far_boat
	if target == null and free and seat.driving == null and not water.swimming and water.look(self, get_eye_position(), get_aim_direction()):
		target = water
	# 같은 대상이라도 문구가 바뀌면 다시 알린다(남은 양, 바꿔 든 도구)
	var text := Players.prompt_for(self, target) if target != null else ""
	if target != get_focused() or text != _focus_text:
		_focused = target
		_focus_text = text
		on_screen(EventBus.interaction_focus_changed, text)


# --- 저장 ---
func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var p := global_position
	return things_state().merged({
		"position": [p.x, p.y, p.z],
		"yaw": rotation.y,
		"pitch": head.rotation.x,
		"stats": stats.to_dict(),
		"light": flashlight.on,
		"tech": tech.to_dict(),
		"objectives": objectives.to_dict(),
		"build_tools": true,
		"regions_met": senses.regions_met.duplicate(),
		"map_pin": [map_pin.x, map_pin.y] if has_map_pin() else [],
	})


func load_state(data: Dictionary) -> void:
	seat.get_off()
	var pos: Variant = data.get("position")
	if typeof(pos) == TYPE_ARRAY and pos.size() == 3:
		global_position = Vector3(float(pos[0]), float(pos[1]), float(pos[2]))
	rotation.y = float(data.get("yaw", rotation.y))
	head.rotation.x = clampf(float(data.get("pitch", 0.0)), -PITCH_LIMIT, PITCH_LIMIT)
	velocity = Vector3.ZERO
	if typeof(data.get("stats")) == TYPE_DICTIONARY:
		stats.from_dict(data["stats"])
	else:
		stats.reset()
	objectives.active = false  # 아래에서 물건을 되돌리는 동안 하던 판의 목표가 이루어진 것으로 치지 않게
	senses.regions_met = (data.get("regions_met", []) as Array).duplicate()
	_load_things(data)
	tech.from_dict(data.get("tech"))  # 없으면(예전 세이브) 모두 해금
	objectives.from_dict(data.get("objectives"))  # 없으면 안내 없음
	var pin: Variant = data.get("map_pin", [])
	map_pin = Vector2(float(pin[0]), float(pin[1])) if typeof(pin) == TYPE_ARRAY and pin.size() == 2 else Vector2.INF
	flashlight.switch(bool(data.get("light", false)) and flashlight.owned())
	if not data.has("build_tools"):
		# v0.32까지는 건축에 도구가 필요 없었다: 예전 저장에는 설계도와 망치를 넣어 준다
		for tool: String in ["plan", "hammer"]:
			var tool_id := ItemDB.find_build_tool(tool)
			if inventory.count_item(tool_id) == 0:
				inventory.add_item(tool_id, 1)
	arms.cancel_reload()
	var eq := str(data.get("equipped", ""))
	set_equipped(eq if inventory.count_item(eq) > 0 else "")
	update_focus()


## 가방·입은 것·든 것(저장과 같은 모양). 방장이 손님에게 바뀔 때마다 보낸다.
func things_state() -> Dictionary:
	return {
		"inventory": inventory.to_dict(),
		"gear": gear.to_dict(),
		"equipped": equipped_id,
		"gun_mag": arms.gun_mag.duplicate(),
		"gun_parts": arms.kit.to_dict(),
		"bolt": [arms.bolt_id, arms.loaded_bolt],
		"arrow": arms.arrow_id,
		"home_bed": waking.home_bed,
	}


## 방장이 알려 준 가방을 그대로 보인다.
func show_things(data: Dictionary) -> void:
	_load_things(data)
	var eq := str(data.get("equipped", ""))
	set_equipped(eq if inventory.count_item(eq) > 0 else "")


func _load_things(data: Dictionary) -> void:
	waking.home_bed = int(data.get("home_bed", 0))
	inventory.slots.fill(null)
	arms.kit.from_dict(null)  # 아래에서 가방이 바뀌는 동안 하던 판의 부착물이 섞이지 않게
	gear.from_dict(data.get("gear"))  # 없으면(예전 세이브) 아무것도 안 입음. 멘 배낭이 가방 칸 수를 정하므로 가방보다 먼저
	if typeof(data.get("inventory")) == TYPE_DICTIONARY:
		var dropped := inventory.from_dict(data["inventory"])
		if dropped > 0:
			push_warning("세이브의 아이템 %d건을 복원하지 못함(정의 없음 또는 한도 초과)" % dropped)
	arms.kit.from_dict(data.get("gun_parts"))
	for gun: String in arms.kit.fitted.keys():
		if inventory.count_item(gun) == 0:
			arms.kit.strip(gun)
	arms.gun_mag = {}
	var mags: Variant = data.get("gun_mag", {})
	if typeof(mags) == TYPE_DICTIONARY:
		for id: String in mags:
			var g := arms.kit.stats(id)
			if not g.is_empty():
				arms.gun_mag[id] = clampi(int(mags[id]), 0, int(g["magazine"]))
	arms.arrow_id = str(data.get("arrow", ""))
	var bolts: Variant = data.get("bolt")
	arms.bolt_id = str(bolts[0]) if bolts is Array and (bolts as Array).size() == 2 else ""
	arms.loaded_bolt = str(bolts[1]) if bolts is Array and (bolts as Array).size() == 2 and not ItemDB.get_arrow(str(bolts[1])).is_empty() else ""

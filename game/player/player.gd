## 1인칭 플레이어. 이동·달리기·점프·시점·상호작용·근접 공격·생존 수치.
## 테스트와 향후 네트워크 입력을 위해 장치 입력을 끄고 move_input 등으로 직접 조종할 수 있다.
class_name Player
extends CharacterBody3D

const PERSIST_KEY := "player"
const FALL_RESPAWN_Y := -50.0
const DUSK_HOUR := 18
## 쓰러진 뒤 이만큼은 일어날 곳을 고르지 못한다(s): 싸우며 누르던 재장전·점프·클릭으로 저절로 골라지지 않게
const WAKE_GUARD := 0.8
const WAKE_CLEAR_ZOMBIES := 30.0
const WAKE_CLEAR_ANIMALS := 50.0
const WAKE_SHY_SEC := 45.0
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
const FISTS := {"damage": 8.0, "range": 1.7, "cooldown": 0.5, "stamina": 5.0, "noise": 3.0}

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
## x = 오른쪽(+)/왼쪽(-), y = 앞(+)/뒤(-)
## 발소리 보폭(m)·착지 소리 기준 체공 시간
const STRIDE_WALK := 1.45
const STRIDE_SPRINT := 2.2
const LAND_SOUND_AIR_SEC := 0.35
var footsteps := 0
var _step_dist := 0.0
var _air_time := 0.0
var move_input := Vector2.ZERO
var sprint_input := false
var crouch_input := false

var inventory: Inventory
var stats: SurvivalStats
var gear := WornGear.new()  ## 입은 옷과 방어구
## 기술 해금 상태(새 게임만 진행 요소가 켜짐)
var tech := TechState.new()
## 새 게임 첫 목표 안내
var objectives: Objectives
var spawn_position := Vector3.ZERO
const COMFORT_SCAN_SEC := 0.5
var _comfort_wait := 0.0
var far_boat: Boat = null  # 손보다 멀리서 바라본 배와 그 겉면의 자리(배의 어느 쪽을 보는지 가릴 때 씀)
var far_point := Vector3.ZERO
## 쓰러진 까닭: 맞은 방식(survival.json armor.hits) → 글
const DEATH_CAUSES := {"bite": "물어뜯겨 쓰러졌습니다", "bullet": "총에 맞았습니다", "blast": "폭발에 휘말렸습니다", "crush": "무너지거나 쓰러지는 것에 깔렸습니다", "fall": "세게 떨어지거나 부딪혔습니다",
	"slam": "강한 내려치기에 맞았습니다", "rock": "날아온 돌에 맞았습니다", "acid": "산을 뒤집어썼습니다", "acid_pool": "산 웅덩이에서 녹아내렸습니다", "wheel": "굴착기 바퀴에 휘말렸습니다", "hurt": "큰 상처를 입었습니다"}
var map_pin := Vector2.INF  ## 지도에 직접 찍은 표식(XZ). INF = 없음
var _last_hit := ""  # 지금 받고 있는 피해의 방식(몸 안에서 깎이는 것이면 "")
var _death_hit := ""
var _died_frame := -1000
var home_bed := 0  # 쓰러지면 일어날 침대의 건축물 번호(0 = 정하지 않음)
var build: BuildMode
## 장착한 무기·도구 아이템 id. 빈 문자열이면 맨손.
var equipped_id := ""
var attack_cooldown_left := 0.0
## 공격 버튼을 누르고 있음(연사 총: 누르고 있는 동안 쏜다). 장치 입력이면 매 물리 프레임 갱신, 시험은 직접 넣는다.
var attack_held := false
## 게임 화면에서 받은 공격 누름(UI 클릭·마우스 잡기 클릭은 제외). 버튼을 떼면 풀린다.
var _attack_latched := false
## 총별 탄창에 든 탄 수(총 id -> 개수). 저장된다.
var gun_mag: Dictionary = {}
## 재장전 남은 시간(0 = 재장전 중 아님)과 재장전 중인 총
var reload_left := 0.0
var reloading_id := ""
var kit := GunKit.new()  ## 총에 단 부착물
var bolt_id := ""  # 석궁에 다음에 넣을 볼트로 고른 것(없으면 가진 것 가운데 처음)
var loaded_bolt := ""  # 석궁에 장전된 볼트(gun_mag이 1일 때)
var _reload_time := 1.0  # 이번 재장전에 걸리는 전체 시간
## 활: 당기는 중인지, 당긴 정도(0~1), 고른 화살(없으면 가진 것 가운데 처음)
var drawing := false
var bow_draw := 0.0
var arrow_id := ""
var _draw_blocked := false  # 그만둔 뒤에는 버튼을 뗐다가 다시 눌러야 당긴다
var _base_fov := 75.0
const BOW_ZOOM := 0.8  # 다 당겼을 때 시야각 비율
const BOW_WALK := 0.6
var aiming := GunAim.new()  ## 총 겨누기·조준경
var _was_scoped := false
var _muzzle_light: OmniLight3D
var _muzzle_flash: MeshInstance3D  # 총구 불꽃(잠깐 보이는 빛나는 덩어리)
var _muzzle_light_left := 0.0
var is_sprinting := false
var is_crouching := false
var look_up_sign := 1.0  # 위아래 시점 뒤집기면 -1
var _hold_crouch := true  # 키를 누르는 동안만 웅크림(설정에서 끄면 한 번 눌러 웅크리고 다시 눌러 일어섬)
var _crouch_latched := false  # 게임패드는 한 번 누르면 웅크리고 다시 누르면 일어선다
var _body: CapsuleShape3D
var breathing := Breathing.new()  ## 독한 공기·방독면 필터·기침
var water := WaterSense.new()  ## 물에 잠긴 깊이·헤엄·마시기
var _stroke_left := 0.0
var ladder := LadderClimb.new()  ## 사다리 오르내리기
var flashlight: Flashlight
var mount: Animal  ## 타고 있는 말
var driving: Vehicle  ## 몰고 있는 차나 배
const GROUND_SCAN_SEC := 0.5
const NEED_LOW := 30.0
const NEED_OK := 45.0
var _needs_told: Array = []
var _ground_wait := 0.0
var regions_met: Array = []  ## 들어서 본 기후 지역("cold"·"dry")
const JUMP_CONFIRM_MS := 2000
var _jump_asked := -JUMP_CONFIRM_MS
var fishing := Fishing.new()
var riding: MetroSystem  ## 몰고 있는 열차(조작대를 잡은 동안 제자리에 서 있다)

var _jump_requested := false
var _ui_blocking := false
var _focused: Variant = null
var _focus_text := ""
var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)

@onready var head: Node3D = $Head
@onready var camera: Camera3D = $Head/Camera3D
@onready var interact_ray: RayCast3D = $Head/Camera3D/InteractRay
@onready var view_model: ViewModel = $Head/Camera3D/ViewModel  # 1인칭 손·팔과 든 물건
@onready var weapon_view: MeshInstance3D = $Head/Camera3D/ViewModel/WeaponView

## 걸을 때 시점이 살짝 오르내림(설정에서 끌 수 있음). 무기도 함께 흔들린다.
var view_bob := true
const BOB_AMOUNT := 0.035
var bob_offset := 0.0
var _bob_phase := 0.0
var _camera_base: Vector3
var _land_dip := 0.0  # 착지 때 시점이 내려앉은 정도(m)
var _shake := 0.0  # 폭발 등의 흔들림 1 → 0


func _ready() -> void:
	add_to_group("player")
	add_to_group("persist")
	spawn_position = global_position
	inventory = Inventory.new(inventory_slots, ItemDB)
	inventory.reserved = Inventory.HOTBAR_SLOTS
	inventory.changed.connect(_on_inventory_changed)
	stats = SurvivalStats.new()
	stats.died.connect(_on_died)
	stats.injured.connect(_on_injured)
	stats.healed.connect(func(part: String) -> void: EventBus.notification.emit(L.t("부러진 다리가 다 나았습니다") if part == "leg" else L.t("부러진 팔이 다 나았습니다")))
	gear.changed.connect(_on_gear_changed)
	interact_ray.add_exception(self)
	EventBus.ui_blocking_changed.connect(func(b: bool) -> void: _ui_blocking = b)
	build = BuildMode.new()
	build.name = "BuildMode"
	add_child(build)
	objectives = Objectives.new()
	objectives.name = "Objectives"
	add_child(objectives)
	_body = ($CollisionShape3D.shape as CapsuleShape3D).duplicate()  # 웅크리면 높이가 바뀐다
	$CollisionShape3D.shape = _body
	head.position.y = EYE_STAND
	_camera_base = camera.position
	Settings.changed.connect(apply_settings)
	apply_settings()
	_muzzle_light = OmniLight3D.new()
	_muzzle_light.name = "MuzzleLight"
	_muzzle_light.light_color = Color(1.0, 0.8, 0.45)
	_muzzle_light.omni_range = 6.0
	_muzzle_light.light_energy = 0.0
	_muzzle_light.visible = false
	_muzzle_light.shadow_enabled = false
	camera.add_child(_muzzle_light)
	flashlight = Flashlight.new(self)
	WorldTime.hour_changed.connect(_on_hour_changed)
	camera.add_child(flashlight)
	_muzzle_flash = MeshInstance3D.new()
	_muzzle_flash.name = "MuzzleFlash"
	var fm := SphereMesh.new()
	fm.radius = 0.045
	fm.height = 0.09
	fm.radial_segments = 6
	fm.rings = 3
	var fmat := StandardMaterial3D.new()
	fmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	fmat.albedo_color = Color(1.0, 0.82, 0.45)
	fmat.disable_fog = true
	fm.material = fmat
	_muzzle_flash.mesh = fm
	_muzzle_flash.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_muzzle_flash.layers = ViewModel.NEAR_LAYER
	_muzzle_flash.visible = false
	weapon_view.add_child(_muzzle_flash)
	view_model.show_item(equipped_id, false)


func _unhandled_input(event: InputEvent) -> void:
	if not use_device_input:
		return
	if event.is_action_pressed("respawn") and stats.dead:
		if Engine.get_physics_frames() - _died_frame > int(WAKE_GUARD * Engine.physics_ticks_per_second):
			respawn_after_death()
		return
	if _ui_blocking or stats.dead:
		return
	if event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		var rel: Vector2 = event.screen_relative
		var slow := look_scale()
		rotate_look(-rel.x * mouse_sensitivity * slow, -rel.y * mouse_sensitivity * slow * look_up_sign)
	elif event.is_action_pressed("interact"):
		try_interact()
	elif event.is_action_pressed("attack") and pointer_ok(event) and not build.active:
		_attack_latched = true
		try_attack()
	elif event.is_action_pressed("build_menu") and drawing:
		cancel_draw()
	elif event.is_action_pressed("reload") and driving != null and (driving.wedged or in_cab()):
		if driving.wedged:
			GameCommands.rides.request_recover_vehicle(self, driving)
	elif event.is_action_pressed("reload") and not build.active and get_focused() is StructurePiece and (get_focused() as StructurePiece).quick_switch():
		GameCommands.machines.request_open_machine(self, get_focused())
	elif event.is_action_pressed("reload") and FishingDB.is_rod(equipped_id):
		fishing.next_bait(inventory)
		Sfx.play_ui("ui_click", -4.0)
	elif event.is_action_pressed("reload") and not build.active:
		if ItemDB.get_bow(equipped_id).is_empty():
			if not GameCommands.combat.request_reload(self):
				GameCommands.combat.request_switch_bolt(self)
		else:
			GameCommands.combat.request_switch_arrow(self)
	elif event.is_action_pressed("drop_item"):
		drop_held()
	elif (event.is_action_pressed("crouch_toggle") and not build.active) or (not _hold_crouch and event.is_action_pressed("crouch")):
		_crouch_latched = not _crouch_latched
	elif event.is_action_pressed("sprint"):
		_crouch_latched = false
	elif event.is_action_pressed("toggle_light"):
		if driving != null and driving.def["parts"].has("car_battery"):
			driving.toggle_lights()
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
	_update_ground(delta)
	var input_dir := move_input
	var sprint_wanted := sprint_input
	if use_device_input:
		if _ui_blocking or stats.dead:
			input_dir = Vector2.ZERO
			sprint_wanted = false
		else:
			input_dir = Input.get_vector("move_left", "move_right", "move_back", "move_forward")
			sprint_wanted = Input.is_action_pressed("sprint")
			crouch_input = (_hold_crouch and Input.is_action_pressed("crouch")) or _crouch_latched
			if Input.is_action_just_pressed("jump"):
				_jump_requested = true
	if stats.dead:
		input_dir = Vector2.ZERO
		sprint_wanted = false
		_jump_requested = false

	_update_crouch(delta)
	attack_cooldown_left = maxf(0.0, attack_cooldown_left - delta)
	if use_device_input:
		if not Input.is_action_pressed("attack"):
			_attack_latched = false
		attack_held = _attack_latched and not (_ui_blocking or stats.dead or build.active)
		var free := not (_ui_blocking or stats.dead or build.active or in_cab())
		aiming.held = free and Input.is_action_pressed("build_menu")
		aiming.hold_breath = free and Input.is_action_pressed("sprint")
		if _ui_blocking:
			cancel_draw()  # 창을 열면 쏘지 않고 내린다
	_update_bow(delta)
	aiming.update(self, delta)
	fishing.update(self, delta)
	_update_zoom(delta)
	if attack_held and not stats.dead and not build.active and attack_cooldown_left <= 0.0 and can_auto_fire():
		try_shoot()
	if reload_left > 0.0:
		reload_left -= delta
		if reload_left <= 0.0:
			var id := reloading_id
			cancel_reload()
			GameCommands.combat.complete_reload(self, id)
	if _muzzle_light_left > 0.0:
		_muzzle_light_left -= delta
		if _muzzle_light_left <= 0.0:
			_muzzle_light.light_energy = 0.0
			_muzzle_light.visible = false
			_muzzle_flash.visible = false

	if riding != null:
		_ride(input_dir, delta)
		return
	if mount != null:
		_ride_horse(input_dir, sprint_wanted, delta)
		return
	if driving != null:
		_drive(input_dir, delta)
		return
	match water.update(self, delta):
		"enter":
			Sfx.play_ui("splash", clampf(-velocity.y - 4.0, -4.0, 5.0))
	if ladder.update(self, input_dir, delta):
		velocity.y = ladder.speed
		if _jump_requested:
			ladder.let_go(self)
			_jump_requested = false
	elif water.swimming:
		velocity.y = water.float_velocity(velocity.y, _gravity, _jump_requested or (use_device_input and not _ui_blocking and Input.is_action_pressed("jump")), delta)
	elif not is_on_floor():
		velocity.y -= _gravity * delta
	if _jump_requested and is_on_floor() and stats.spend_stamina(stats.jump_cost()):
		velocity.y = jump_velocity * stats.jump_multiplier()
	_jump_requested = false

	# 달리기: 앞으로 갈 때만, 시작에는 최소 스태미나 필요, 0이 되면 멈춤
	var forward := input_dir.y > 0.0
	if sprint_wanted and forward and not is_crouching and not drawing and aiming.amount <= 0.0:
		is_sprinting = stats.can_keep_sprinting() if is_sprinting else stats.can_start_sprint()
	else:
		is_sprinting = false

	var dir := (transform.basis * Vector3(input_dir.x, 0.0, -input_dir.y))
	dir.y = 0.0
	if dir.length() > 1.0:
		dir = dir.normalized()
	var pace := stats.speed_multiplier() * gear.speed_multiplier()
	var speed := (sprint_speed if is_sprinting else (crouch_speed if is_crouching else walk_speed)) * pace * (BOW_WALK if drawing else lerpf(1.0, GunAim.WALK, aiming.amount))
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
	_update_footsteps(delta)
	_update_view_bob(delta)

	var moving := Vector2(velocity.x, velocity.z).length() > 0.5
	var wet := wetness()
	_update_comfort(delta)
	stats.tick(delta, is_sprinting and moving, felt_temperature(wet), wet)

	if global_position.y < FALL_RESPAWN_Y:
		respawn()
	_update_focus()


## 열차를 모는 동안: 앞뒤 입력은 가속과 제동이 되고, 몸은 열차가 옮긴다(MetroSystem).
func _ride(input_dir: Vector2, delta: float) -> void:
	riding.throttle = input_dir.y
	is_sprinting = false
	_jump_requested = false
	_air_time = 0.0
	_update_view_bob(delta)
	_update_comfort(delta)
	stats.tick(delta, false, felt_temperature(0.0), 0.0)
	_update_focus()


## 말을 탄 동안: 앞뒤 입력은 속도, 좌우는 방향, 달리기 키는 습보, 점프는 말이 뛴다. 몸은 안장을 따라가고 시선은 자유롭다.
func _ride_horse(input_dir: Vector2, gallop: bool, delta: float) -> void:
	var r := mount.ride
	r.throttle = input_dir.y
	r.steer = input_dir.x
	r.gallop = gallop
	r.jump = _jump_requested
	_jump_requested = false
	is_sprinting = false
	_air_time = 0.0
	global_position = r.seat()
	velocity = mount.velocity
	water.update(self, delta)
	bob_offset = r.bob if view_bob else 0.0
	_land_dip = 0.0
	_shake = move_toward(_shake, 0.0, delta * 1.6)
	camera.position = _camera_base + Vector3(0, bob_offset, 0)
	view_model.set_bob(Vector3(0, bob_offset * 0.4, 0))
	var wet := wetness()
	_update_comfort(delta)
	stats.tick(delta, false, felt_temperature(wet), wet)
	_update_focus()


## 차를 모는 동안: 앞뒤 입력은 가속과 제동, 좌우는 핸들, 점프는 손 브레이크. 눈은 운전석을 따라가고 시선은 차와 함께 돈다.
func _drive(input_dir: Vector2, delta: float) -> void:
	var car := driving
	car.drive.throttle = input_dir.y
	car.drive.steer = input_dir.x
	car.drive.handbrake = _jump_requested or (use_device_input and not _ui_blocking and Input.is_action_pressed("jump"))
	_jump_requested = false
	is_sprinting = false
	_air_time = 0.0
	rotate_y(car.take_turn())
	head.position.y = EYE_STAND
	global_position = car.eye_point() - Vector3.UP * (EYE_STAND + _camera_base.y)
	velocity = car.linear_velocity
	var wet := 0.0
	if not car.is_closed():
		water.update(self, delta)
		water.depth = 0.0
		water.swimming = false
		wet = wetness()
	bob_offset = 0.0
	_land_dip = 0.0
	_shake = move_toward(_shake, 0.0, delta * 1.6)
	camera.position = _camera_base
	var k := _shake * _shake * 0.05 if view_bob else 0.0
	camera.h_offset = randf_range(-k, k)
	camera.v_offset = randf_range(-k, k)
	_update_comfort(delta)
	stats.tick(delta, false, felt_temperature(wet), wet)
	_update_focus()


func on_boarded(car: Vehicle) -> void:
	driving = car
	interact_ray.add_exception(car)
	fishing.stop(self)
	cancel_draw()
	cancel_reload()
	water.depth = 0.0
	water.swimming = false
	_sit()
	rotation.y = car.yaw()
	head.rotation.x = 0.0
	build.refresh_mode()
	_update_focus()


func on_left_vehicle(at: Vector3, speed: Vector3) -> void:
	if driving != null and is_instance_valid(driving):
		interact_ray.remove_exception(driving)
		driving.view.show_hands([], {})
	driving = null
	fishing.stop(self)
	camera.h_offset = 0.0
	camera.v_offset = 0.0
	collision_mask = BODY_MASK
	global_position = at
	velocity = speed
	build.refresh_mode()
	_update_focus()


## 문이 닫힌 차 안인가(손에 든 것을 쓸 수 없고 비를 맞지 않음). 배는 아니다.
func in_cab() -> bool:
	return driving != null and driving.is_closed()


## 핸들이나 노를 잡고 있는 손. 배에서 물건을 들면 그 물건을 쥐지 않은 손만 핸들에 남는다.
func steering_hands() -> Array[String]:
	var out: Array[String] = []
	if driving == null or stats.dead:
		return out
	for side: String in ["right", "left"]:
		if in_cab() or equipped_id.is_empty() or (not driving.def.get("row", false) and not ModelLibrary.held_hands(equipped_id).has(side)):
			out.append(side)
	return out


## 말·차·열차 가운데 무엇이든 타고 있는가.
func is_mounted() -> bool:
	return mount != null or riding != null or driving != null


## 타고 있으면 내린다.
func get_off() -> void:
	if riding != null:
		riding.leave()
	if mount != null:
		mount.ride.dismount()
	if driving != null:
		driving.leave()


## 앉은 자세: 웅크림을 풀고, 몸은 탄 것이 옮긴다.
func _sit() -> void:
	_crouch_latched = false
	is_crouching = false
	_body.height = STAND_HEIGHT
	$CollisionShape3D.position.y = STAND_HEIGHT * 0.5
	collision_mask = 0


func on_mounted(horse: Animal) -> void:
	mount = horse
	_sit()
	rotation.y = horse.rotation.y
	build.refresh_mode()
	_update_focus()


func on_dismounted(at: Vector3, speed: Vector3) -> void:
	mount = null
	collision_mask = BODY_MASK
	global_position = at
	velocity = speed
	build.refresh_mode()


## 광선 판정에서 뺄 것: 내 몸과 타고 있는 말.
func own_rids() -> Array[RID]:
	var out: Array[RID] = [get_rid()]
	if mount != null:
		out.append_array(mount.body_rids())
	if driving != null:
		out.append(driving.get_rid())
	return out


## 시체를 한 번 자른다(든 도구의 간격을 따른다). 잘랐으면 true.
func butcher(animal: Animal) -> bool:
	if stats.dead or attack_cooldown_left > 0.0:
		return false
	var cooldown := maxf(float(get_weapon_stats()["cooldown"]), float(AnimalDB.cfg()["butcher"]["cooldown"]))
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
	_land_dip = minf(LAND_DIP_MAX, speed * 0.018)
	var dmg := fall_damage(speed - minf(water.depth, 1.5) * 6.0)
	if dmg <= 0.0:
		return
	apply_damage(dmg, false, false, "fall")
	Sfx.play_ui("break", -4.0)
	_shake = maxf(_shake, 0.4)
	velocity.x *= 0.3
	velocity.z *= 0.3


static func fall_damage(speed: float) -> float:
	if speed <= SAFE_FALL_SPEED:
		return 0.0
	return pow((speed - SAFE_FALL_SPEED) / (DEADLY_FALL_SPEED - SAFE_FALL_SPEED), 1.3) * 100.0


## 가까운 폭발에 시점이 흔들린다.
func feel_blast(center: Vector3, r: float) -> void:
	_shake = maxf(_shake, clampf(1.3 - global_position.distance_to(center) / (r * 4.0), 0.0, 1.0))


## 발소리: 걸은 거리만큼(달리면 보폭이 넓고 소리가 크다), 높이서 떨어지면 착지 소리.
func _update_footsteps(delta: float) -> void:
	if water.swimming:
		_air_time = 0.0
		if Vector2(velocity.x, velocity.z).length() > 0.6:
			_stroke_left -= delta
			if _stroke_left <= 0.0:
				_stroke_left = 0.7 if is_sprinting else 1.05
				Sfx.play_ui("swim", 1.0 if is_sprinting else -2.0)
		return
	if ladder.on:
		_air_time = 0.0
		return
	if not is_on_floor():
		_air_time += delta
		return
	if _air_time > LAND_SOUND_AIR_SEC:
		Sfx.play_ui(Footing.sound(self), 4.0)
		footsteps += 1
	_air_time = 0.0
	var hv := Vector2(velocity.x, velocity.z).length()
	if hv < 0.5:
		return
	_step_dist += hv * delta
	var stride := STRIDE_SPRINT if is_sprinting else STRIDE_WALK
	if _step_dist >= stride:
		_step_dist -= stride
		Sfx.play_ui(Footing.sound(self), 3.0 if is_sprinting else (-9.0 if is_crouching else 0.0))
		footsteps += 1


## 설정 반영: 마우스 감도(기본값 × 배율), 시점 흔들림.
func apply_settings() -> void:
	mouse_sensitivity = BASE_MOUSE_SENSITIVITY * float(Settings.get_value("mouse_sensitivity"))
	stick_speed = BASE_STICK_SPEED * float(Settings.get_value("stick_sensitivity"))
	view_bob = bool(Settings.get_value("view_bob"))
	look_up_sign = -1.0 if bool(Settings.get_value("invert_y")) else 1.0
	_hold_crouch = not bool(Settings.get_value("crouch_toggle"))
	_base_fov = float(Settings.get_value("fov"))
	if aiming.amount <= 0.0 and bow_draw <= 0.0:
		camera.fov = _base_fov


## 시점 흔들림: 걸음마다 한 번 내려갔다 올라온다. 멈추면 제자리로 부드럽게.
func _update_view_bob(delta: float) -> void:
	var hv := Vector2(velocity.x, velocity.z).length() if is_on_floor() else 0.0
	var target := 0.0
	if view_bob and hv > 0.5:
		_bob_phase = fmod(_bob_phase + hv * delta * PI / STRIDE_WALK, TAU)
		target = -absf(sin(_bob_phase)) * BOB_AMOUNT * clampf(hv / walk_speed, 0.0, 1.5)
	else:
		_bob_phase = 0.0
	bob_offset = target if target != 0.0 else move_toward(bob_offset, 0.0, delta * 0.3)
	_land_dip = move_toward(_land_dip, 0.0, delta * (0.5 + _land_dip * 5.0))
	_shake = move_toward(_shake, 0.0, delta * 1.6)
	var dip := _land_dip if view_bob else 0.0
	camera.position = _camera_base + Vector3(0, bob_offset - dip, 0)
	var k := _shake * _shake * 0.09 if view_bob else 0.0
	camera.h_offset = randf_range(-k, k)
	camera.v_offset = randf_range(-k, k)
	view_model.set_bob(Vector3(sin(_bob_phase) * 0.012 * float(view_bob), bob_offset * 0.5, 0))


func _process(delta: float) -> void:
	view_model.visible = not stats.dead and not water.swimming and not is_scoped() and not in_cab() and ((mount == null and driving == null) or not equipped_id.is_empty())  # 맨손으로 말이나 배를 타면 주먹을 들지 않는다
	if driving != null:
		driving.view.show_hands(steering_hands(), gear.look())
	view_model.set_aim(aiming.amount)
	view_model.set_reload(1.0 - reload_left / _reload_time if is_reloading() else -1.0)
	if view_model.bow != null:
		view_model.set_bow(bow_draw, current_arrow())
	if view_model.crossbow != null:
		view_model.set_bolt(loaded_bolt if get_mag(equipped_id) > 0 else "", gun_ammo(equipped_id))
	if use_device_input and not _ui_blocking and not stats.dead and not build.menu_open():
		apply_stick_look(Input.get_vector("look_left", "look_right", "look_up", "look_down"), delta)


## 게임패드 오른쪽 스틱 시점(가장자리로 갈수록 빠르게: 제곱 곡선으로 미세 조준이 쉬움).
func apply_stick_look(stick: Vector2, delta: float) -> void:
	if stick == Vector2.ZERO:
		return
	var curved := stick * stick.length()
	var slow := look_scale()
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
	_jump_requested = true


## yaw는 몸통(좌우), pitch는 머리(상하). 단위는 라디안.
func rotate_look(yaw_delta: float, pitch_delta: float) -> void:
	rotate_y(yaw_delta)
	head.rotation.x = clampf(head.rotation.x + pitch_delta, -PITCH_LIMIT, PITCH_LIMIT)


func get_eye_position() -> Vector3:
	return camera.global_position


## 가슴(적이 겨누는 곳). 웅크리면 함께 낮아진다.
func get_chest_position() -> Vector3:
	return global_position + Vector3.UP * head.position.y * 0.7


## 웅크리기: 몸(충돌 캡슐)과 눈높이를 함께 낮춘다. 머리 위가 막혀 있으면 키를 놓아도 일어서지 못한다.
func _update_crouch(delta: float) -> void:
	var want := crouch_input and not stats.dead and not water.swimming and not ladder.on and not is_mounted()
	if want != is_crouching and (want or can_stand_up()):
		is_crouching = want
		_body.height = CROUCH_HEIGHT if want else STAND_HEIGHT
		$CollisionShape3D.position.y = _body.height * 0.5
	head.position.y = lerpf(head.position.y, EYE_CROUCH if is_crouching else EYE_STAND, 1.0 - exp(-CROUCH_RATE * delta))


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
	if riding != null:
		riding.leave()
		return true
	if mount != null:
		mount.ride.dismount()
		return true
	if in_cab():
		_step_out()
		return true
	var target := get_focused()
	if target == null and driving != null:
		_step_out()
		return true
	if target == null:
		return false
	target.interact(self)
	interact_ray.force_raycast_update()
	_update_focus()
	return true


## 차나 배에서 내린다. 다칠 만큼 빠르게 달리는 중이면 먼저 알리고, 곧 한 번 더 눌러야 뛰어내린다.
func _step_out() -> void:
	var now := Time.get_ticks_msec()
	if driving.linear_velocity.length() > Vehicle.EXIT_SAFE_SPEED and now - _jump_asked > JUMP_CONFIRM_MS:
		_jump_asked = now
		EventBus.notification.emit(L.t("달리는 중입니다. 뛰어내리려면 한 번 더 누르세요"))
		return
	_jump_asked = -JUMP_CONFIRM_MS
	driving.leave()


## 공격 버튼: 총이면 사격(결과는 request_shoot), 아니면 근접 공격(결과 Dictionary(attacked, hit, target, damage)).
func try_attack() -> Dictionary:
	if in_cab():
		var gate := GameCommands.build.garage_ahead(self)
		if gate != null:
			GameCommands.build.request_toggle_door(self, gate)
		else:
			driving.honk()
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
		return try_shoot()
	if not ItemDB.get_bow(equipped_id).is_empty():  # 활은 누르고 있는 동안 당기고 떼면 쏜다(_update_bow)
		return {"attacked": false, "hit": false}
	if not ItemDB.get_throwable(equipped_id).is_empty():
		return {"attacked": try_throw() != null, "hit": false}
	if aiming.held and not ItemDB.get_hurl(equipped_id).is_empty():  # 창을 들어 올렸으면 던진다(덜 올렸으면 아직)
		return {"attacked": try_hurl() != null, "hit": false}
	var result := GameCommands.combat.request_melee(self)
	if result.get("attacked", false):
		view_model.play_attack(float(get_weapon_stats()["cooldown"]))
		Sfx.play_ui("swing")
	return result


## 연사 총(automatic)을 들고 있고, 탄창에 탄이 있거나 재장전할 탄약이 있음(탄약이 아예 없으면 누르고 있어도 헛방 소리를 되풀이하지 않는다).
func can_auto_fire() -> bool:
	var g := held_gun()
	if g.is_empty() or not bool(g.get("automatic", false)) or is_reloading():
		return false
	return get_mag(equipped_id) > 0 or inventory.count_item(gun_ammo(equipped_id)) > 0


## 든 것을 던진다(사제 폭탄).
func try_throw() -> ThrownBomb:
	var id := equipped_id
	var bomb := GameCommands.combat.request_throw(self)
	if bomb != null:
		if equipped_id == id:  # 마지막 하나였으면 이미 맨손
			view_model.play_throw(float(ItemDB.get_throwable(id).get("cooldown", 1.1)))
		Sfx.play_ui("swing")
	return bomb


## 들어 올린 창을 던진다. 날아가는 창, 못 던지면 null.
func try_hurl() -> Arrow:
	if aiming.amount < GunAim.HURL_AT:
		return null
	var id := equipped_id
	var spear := GameCommands.combat.request_hurl(self)
	if spear != null:
		aiming.drop()
		if equipped_id == id:  # 하나뿐이었으면 이미 맨손
			view_model.play_throw(float(ItemDB.get_hurl(id)["cooldown"]))
	return spear


## 든 물건 하나를 버린다. 맨손이면 아무 일도 없다.
func drop_held() -> Pickup:
	var slot := inventory.first_slot_of(equipped_id) if not equipped_id.is_empty() else -1
	return GameCommands.items.request_drop(self, slot, 1) if slot >= 0 else null


func try_shoot() -> Dictionary:
	if water.swimming or in_cab():
		return {"fired": false}
	var result := GameCommands.combat.request_shoot(self)
	if result.get("fired", false):
		var recoil := float(held_gun().get("recoil", 0.06))
		view_model.play_recoil(recoil)
		aiming.kick(recoil)
		if held_gun().has("damage"):  # 석궁은 불꽃이 없다
			_flash_muzzle()
	return result


# --- 활 ---

## 공격 버튼을 누르고 있으면 당기고, 떼면 쏜다. 덜 당겼으면 그냥 내린다. 힘이 다하면 놓치지 않고 내린다.
func _update_bow(delta: float) -> void:
	var b := ItemDB.get_bow(equipped_id)
	if b.is_empty() or stats.dead or build.active or water.swimming or in_cab():
		cancel_draw()
		_draw_blocked = attack_held
	elif not attack_held:
		_draw_blocked = false
		if drawing:
			loose_arrow()
	elif drawing:
		bow_draw = minf(1.0, bow_draw + delta / (float(b["draw"]) * stats.arm_slowdown()))
		if bow_draw >= 1.0 and not stats.spend_stamina(float(b.get("hold_stamina", 0.0)) * delta):
			cancel_draw()
	elif not _draw_blocked and attack_cooldown_left <= 0.0:
		drawing = not GameCommands.combat.request_draw(self).is_empty()
		_draw_blocked = not drawing


## 활을 당기거나 총을 겨눈 만큼 시야각을 좁히고, 손떨림만큼 시점을 흔든다. 조준경은 눈을 대고 뗄 때 바로 바뀐다.
func _update_zoom(delta: float) -> void:
	var goal := lerpf(1.0, BOW_ZOOM, smoothstep(0.3, 1.0, bow_draw)) * _base_fov
	if aiming.amount > 0.0:
		goal = aiming.fov(_base_fov, aim_spec())
	var scoped := is_scoped()
	camera.fov = goal if scoped or _was_scoped else lerpf(camera.fov, goal, 1.0 - exp(-12.0 * delta))
	_was_scoped = scoped
	camera.rotation = Vector3(aiming.sway.y, aiming.sway.x, 0.0)
	if driving != null:  # 비탈에서는 차와 함께 시야도 기운다
		var seat := head.global_transform.basis.orthonormalized()
		camera.basis = seat.inverse() * driving.tilt() * seat


## 조준경을 들여다보고 있는가.
func is_scoped() -> bool:
	return aiming.is_scoped(aim_spec())


## 확대해 볼 때는 같은 손놀림에 화면이 같은 만큼 움직이게 시점을 천천히 돌린다.
func look_scale() -> float:
	return tan(deg_to_rad(camera.fov) * 0.5) / tan(deg_to_rad(_base_fov) * 0.5) if aiming.amount > 0.0 else 1.0


## 당긴 만큼의 힘으로 쏜다. 날아가는 화살(덜 당겼으면 null).
func loose_arrow() -> Arrow:
	var shot := GameCommands.combat.request_loose(self, bow_draw)
	drawing = false
	bow_draw = 0.0
	if shot != null and not ItemDB.get_bow(equipped_id).is_empty():  # 마지막 내구도로 쏘면 활이 부서진다
		view_model.play_loose(float(ItemDB.get_bow(equipped_id)["cooldown"]))
	return shot


func cancel_draw() -> void:
	if not drawing:
		return
	drawing = false
	bow_draw = 0.0
	_draw_blocked = true


## 든 활에 쓸 수 있고 가지고 있는 화살들.
func usable_arrows() -> Array:
	return (ItemDB.get_bow(equipped_id).get("arrows", []) as Array).filter(func(id: String) -> bool: return inventory.count_item(id) > 0)


## 지금 쏠 화살. 고른 것이 떨어지면 다른 것. 없으면 "".
func current_arrow() -> String:
	var have := usable_arrows()
	if have.has(arrow_id):
		return arrow_id
	return have[0] if not have.is_empty() else ""


func set_arrow(id: String) -> void:
	arrow_id = id
	EventBus.ammo_changed.emit(id)


# --- 총 ---

## 든 총의 수치(부착물 반영). 총이 아니면 빈 Dictionary.
func held_gun() -> Dictionary:
	return kit.stats(equipped_id)


## 든 것을 겨눌 때의 값(총, 던지는 창). 겨눌 수 없으면 빈 Dictionary.
func aim_spec() -> Dictionary:
	return GunAim.spec(held_gun()) if ItemDB.is_gun(equipped_id) else ItemDB.get_hurl(equipped_id).get("aim", {})


## 이 총에 다음에 넣을 탄약. 석궁은 고른 볼트, 없으면 가진 것.
func gun_ammo(id: String) -> String:
	var g := ItemDB.get_gun(id)
	var have := usable_bolts(id)
	if have.is_empty():
		return str(g.get("ammo", ""))
	return bolt_id if have.has(bolt_id) else str(have[0])


func usable_bolts(id: String) -> Array:
	return (ItemDB.get_gun(id).get("bolts", []) as Array).filter(func(b: String) -> bool: return inventory.count_item(b) > 0)


## 부착물이 바뀐 뒤 손에 든 모습을 맞춘다.
func refit(gun: String) -> void:
	if equipped_id == gun:
		cancel_reload()
		view_model.fitted = kit.parts_of(gun)
		view_model.show_item(gun, false)
	EventBus.ammo_changed.emit(gun)


func get_mag(id: String) -> int:
	return int(gun_mag.get(id, 0))


func set_mag(id: String, n: int) -> void:
	gun_mag[id] = maxi(0, n)
	EventBus.ammo_changed.emit(id)


func is_reloading() -> bool:
	return reload_left > 0.0


func start_reload(id: String, seconds: float) -> void:
	reloading_id = id
	reload_left = maxf(seconds, 0.01)
	_reload_time = reload_left
	EventBus.ammo_changed.emit(id)


func cancel_reload() -> void:
	var was := reloading_id
	reload_left = 0.0
	reloading_id = ""
	if not was.is_empty():
		EventBus.ammo_changed.emit(was)


## 총구 위치(월드). 총을 안 들었으면 눈 앞.
func get_muzzle_position() -> Vector3:
	if not weapon_view.visible:
		return get_eye_position() + get_aim_direction() * 0.5
	return weapon_view.global_transform * ModelLibrary.fitted_muzzle(equipped_id, kit.parts_of(equipped_id))


func _flash_muzzle() -> void:
	var pos := get_muzzle_position()
	Fx.burst("muzzle", pos, get_aim_direction())
	_muzzle_light.global_position = pos + get_aim_direction() * 0.6  # 총 자체가 하얗게 타지 않게 앞쪽에서 비춘다
	var hushed := not kit.get_part(equipped_id, "muzzle").is_empty()  # 소음기는 불꽃도 가린다
	_muzzle_light.light_energy = 0.25 if hushed else 1.2
	_muzzle_light.visible = true
	_muzzle_flash.position = ModelLibrary.fitted_muzzle(equipped_id, kit.parts_of(equipped_id)) + Vector3(0, 0, -0.05)
	var parts := ModelLibrary.held_parts(equipped_id)
	var gun_len := ModelLibrary.parts_aabb(parts).size.z if not parts.is_empty() else 0.5
	_muzzle_flash.scale = Vector3(1.0, 1.0, 2.2) * clampf(gun_len / 0.7, 0.5, 1.2) * randf_range(0.8, 1.2) * (0.45 if hushed else 1.0)  # 작은 총은 불꽃도 작게
	_muzzle_flash.rotation.z = randf() * TAU
	_muzzle_flash.visible = true
	_muzzle_light_left = 0.06


func is_muzzle_flash_visible() -> bool:
	return _muzzle_flash.visible


func get_weapon_stats() -> Dictionary:
	var w := ItemDB.get_weapon(equipped_id) if not equipped_id.is_empty() else {}
	return w if not w.is_empty() else FISTS


## 나무·바위·광맥을 휘둘러 캔다(E). 왼쪽 클릭으로 맞힌 것과 같고, 든 도구의 간격을 따른다.
func swing_at(node: ResourceNode) -> int:
	if stats.dead or attack_cooldown_left > 0.0:
		return 0
	var cooldown := float(get_weapon_stats()["cooldown"])
	attack_cooldown_left = cooldown
	if not ItemDB.is_gun(equipped_id):
		view_model.play_attack(cooldown)
	return GameCommands.gather.request_harvest(self, node)


## 장착 상태 직접 설정(검증은 GameCommands.request_equip에서).
func set_equipped(item_id: String) -> void:
	if equipped_id == item_id:
		return
	cancel_reload()  # 무기를 바꾸면 재장전 취소(탄은 옮겨지지 않는다)
	cancel_draw()
	aiming.drop()
	equipped_id = item_id
	view_model.fitted = kit.parts_of(item_id)
	view_model.show_item(item_id)
	EventBus.equipped_changed.emit(equipped_id)


## 첫날 해 질 녘에 한 번, 손전등이 없으면 밤을 넘기는 법을 알린다.
func _on_hour_changed(hour: int) -> void:
	if hour == DUSK_HOUR and WorldTime.day == 1 and not stats.dead and not flashlight.owned():
		EventBus.notification.emit(L.t("곧 어두워집니다. 침대에서 자면 아침이 됩니다. 손전등은 '무기 제작' 연구 뒤 만들 수 있습니다"))


## 받은 피해 처리. bleed = 출혈, infect = 감염(물림) 유발 여부(확률 판정은 공격자 쪽).
## hit = 맞은 방식(survival.json armor.hits). 비어 있으면 입은 것이 막지 못한다.
func apply_damage(amount: float, bleed := false, infect := false, hit := "") -> void:
	if stats.dead:
		return
	if in_cab() and hit in ["bite", "bullet", "blast"]:  # 차가 먼저 맞는다. 문이 닫혀 있어 물리거나 피가 나지 않는다
		amount = driving.shield(amount)
		if driving.hp > 0.0:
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
	EventBus.player_damaged.emit(amount)
	if stats.bleeding and not was_bleeding and not stats.dead and inventory.count_item("bandage") == 0:
		EventBus.notification.emit(L.t("피가 납니다. 붕대를 감으면 바로 멎습니다 (제작 창에서 천 조각 2개로 만듦)"))
	if infect and not was_infected and stats.is_infected() and not stats.dead:
		EventBus.notification.emit(L.t("물렸습니다! 감염됐습니다. 항생제를 구하세요"))


func _on_injured(part: String) -> void:
	Sfx.play_ui("bone_crack")
	_shake = maxf(_shake, 0.5)
	EventBus.notification.emit(L.t("다리가 부러졌습니다! 부목을 대세요 (느려지고 달릴 수 없음)") if part == "leg" else L.t("팔이 부러졌습니다! 부목을 대세요 (조준이 흔들리고 손이 느려짐)"))


## 막은 소리와 닳음 알림.
func _feel_block(res: Dictionary) -> void:
	if res["blocked"] >= BLOCK_SOUND_MIN:
		Sfx.play_ui("armor_hit" if res["hard"] else "cloth_hit")
	for id: String in res["worn_out"]:
		EventBus.notification.emit(L.t("%s: 거의 망가졌습니다. 수리 도구로 고치세요") % ItemDB.get_display_name(id))
	for id: String in res["broken"]:
		Sfx.play_ui("armor_break", -4.0)
		EventBus.notification.emit(L.t("%s: 부서졌습니다") % ItemDB.get_display_name(id))


## 강한 공격에 밀려난다(속도를 더한다. 땅에서는 금방 멈춘다).
func push(impulse: Vector3) -> void:
	if not stats.dead:
		velocity += impulse


## 장착한 무기·도구의 [남은 내구도, 최대 내구도](내구도 없는 물건·맨손이면 [-1, 0]).
func equipped_durability() -> Array:
	if equipped_id.is_empty() or not ItemDB.has_durability(equipped_id):
		return [-1, 0]
	var slot := inventory.first_slot_of(equipped_id)
	return [inventory.get_durability(slot), ItemDB.get_max_durability(equipped_id)] if slot >= 0 else [-1, 0]


## 주변 모닥불에서 받는 온기(°C).
func warmth() -> float:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	return fs.warmth_at(global_position) if fs != null else 0.0


## 둘레 공기(독한 정도)와 가구의 아늑함(0.5초마다 다시 셈).
func _update_comfort(delta: float) -> void:
	breathing.update(self, delta)
	_comfort_wait -= delta
	if _comfort_wait <= 0.0:
		_comfort_wait = COMFORT_SCAN_SEC
		refresh_comfort()


func refresh_comfort() -> void:
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var before := stats.is_home()
	stats.comfort = fs.comfort_at(global_position, is_sheltered()) if fs != null and not is_mounted() else 0.0
	if stats.is_home() and not before:
		EventBus.came_home.emit(stats.comfort)


## 서 있는 곳의 기온(°C): 하루 기온·날씨 + 높은 산의 추위 - 찬물.
func local_temperature() -> float:
	var g := water.gen_of(self)
	var cellar: Dictionary = g.basement_at(global_position) if g != null else {}
	if not cellar.is_empty():  # 지하는 낮밤·날씨와 상관없이 늘 같다
		return float(cellar["temp_c"])
	if g == null:
		return WorldTime.ambient_temperature() - water.chill()
	var heat := g.heat_at(global_position.x, global_position.z, WorldTime.darkness())
	if heat > 0.0 and is_sheltered():
		heat = maxf(0.0, heat - float(stats.cfg["temperature"]["shade_c"]))
	return WorldTime.ambient_temperature() - g.cold_at(global_position.x, global_position.z) + heat - water.chill()


## 서 있는 땅에 비가 무엇으로 내리는지 날씨에 알린다(눈 지대의 눈, 마른 땅의 모래바람). 굴이나 지하에서도 위의 땅을 따른다.
func _update_ground(delta: float) -> void:
	_ground_wait -= delta
	if _ground_wait > 0.0:
		return
	_ground_wait = GROUND_SCAN_SEC
	_warn_needs()
	var g := water.gen_of(self)
	WorldTime.ground = g.falls_as(global_position.x, global_position.z) if g != null else "rain"
	if g != null and g.has_climate():
		_warn_region(g.climate(global_position.x, global_position.z))


## 목이 마르거나 배가 고프기 시작하면(NEED_LOW) 무엇을 하면 되는지 한 번 알려 준다. 채워지면(NEED_OK) 다음에 또 알린다.
func _warn_needs() -> void:
	if stats.dead:
		return
	for need: Array in [["thirst", stats.thirst], ["hunger", stats.hunger]]:
		if need[1] > NEED_OK:
			_needs_told.erase(need[0])
		elif need[1] < NEED_LOW and not _needs_told.has(need[0]):
			_needs_told.append(need[0])
			EventBus.notification.emit(InputSetup.fill_keys(L.t("목이 마릅니다. 마을의 손 펌프나 강에서 {interact}로 물을 마실 수 있습니다. 마을과 강은 지도({toggle_map})에 보입니다"))
				if need[0] == "thirst" else L.t("배가 고픕니다. 굶으면 다친 몸이 낫지 않으니 산딸기 덤불이나 찬장을 찾고, 짐승을 잡아 모닥불에 구워 드세요"))


## 눈 지대나 마른 땅에 처음 들어서면 무엇을 챙겨야 하는지 한 번 알려 준다.
func _warn_region(c: Vector2) -> void:
	var id := "cold" if c.x > 0.5 else ("dry" if c.y > 0.5 else "")
	if id.is_empty() or regions_met.has(id):
		return
	regions_met.append(id)
	EventBus.notification.emit(L.t("눈 지대입니다. 따뜻한 옷과 모닥불 없이 오래 머물면 몸이 얼어붙습니다") if id == "cold"
		else L.t("마른 땅입니다. 낮에는 뜨거우니 물을 챙기고, 그늘에서 쉬며 두꺼운 옷은 벗으세요"))


## 화면 흔들기(0~1, 이미 더 세게 흔들리면 그대로).
func add_shake(amount: float) -> void:
	_shake = maxf(_shake, amount)


func is_underground() -> bool:
	var g := water.gen_of(self)
	return g != null and not g.basement_at(global_position).is_empty()


## 젖은 정도 0~1: 물에 빠지면 흠뻑, 비는 옷이 막는 만큼 덜 젖는다.
func wetness() -> float:
	if water.wet_left > 0.0:
		return 1.0
	return (1.0 - gear.rain_guard()) * WorldTime.wetness() if WorldTime.is_wet() and not is_sheltered() else 0.0


## 몸이 느끼는 기온(°C): 서 있는 곳 + 모닥불 + 입은 옷.
func felt_temperature(wet := 0.0) -> float:
	return feel(local_temperature(), warmth(), wet)


## 기온 c인 곳에서 온기 warm을 쬐며 느끼는 기온. 모닥불은 추위만 녹이고 더위를 보태지는 않는다.
func feel(c: float, warm: float, wet := 0.0) -> float:
	var t: Dictionary = stats.cfg["temperature"]
	return gear.felt_temperature(maxf(c, minf(c + warm, float(t["warm_top_c"]))), float(t["comfort_low_c"]), wet, float(t["comfort_high_c"]))


## 머리 위에 막는 것이 있으면 비를 피한다(Phase 4 건축 지붕도 같은 방식으로 인정).
func is_sheltered() -> bool:
	if in_cab():
		return true
	var from := global_position + Vector3.UP * 1.0
	var q := PhysicsRayQueryParameters3D.create(from, from + Vector3.UP * 30.0, 1 | 16, [get_rid()])
	return not get_world_3d().direct_space_state.intersect_ray(q).is_empty()


func has_map_pin() -> bool:
	return map_pin != Vector2.INF


func respawn() -> void:
	get_off()
	global_position = spawn_position
	velocity = Vector3.ZERO


## 쓰러지면 일어날 침대: 마지막으로 놓거나 잔 침대, 그것이 없어졌으면 가장 나중에 놓은 침대. 없으면 null.
func home_bed_piece() -> StructurePiece:
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem if is_inside_tree() else null
	if bs == null:
		return null
	var best := bs.get_piece(home_bed)
	if best != null and best.is_bed():
		return best
	best = null
	for p: StructurePiece in bs.pieces.values():
		if p.is_bed() and (best == null or p.piece_id > best.piece_id):
			best = p
	return best


## 쓰러진 뒤 일어나는 자리(침대 위, 침대가 없으면 처음 시작한 곳).
func wake_point() -> Vector3:
	var bed := home_bed_piece()
	return bed.wake_spot() if bed != null else spawn_position


## 사망 후 부활: 침대(없으면 시작 위치)에서 지친 채로 깨어난다(SurvivalStats.revive). 인벤토리는 유지(Phase 2 기준, 이후 규칙 결정).
## bed_id = 고른 잠자리의 건축물 번호(0 = 마지막으로 잔 곳).
func respawn_after_death(bed_id := 0) -> void:
	var bs := get_tree().get_first_node_in_group("building_system") as BuildingSystem
	var bed := bs.get_piece(bed_id) if bs != null and bed_id > 0 else null
	stats.revive()
	respawn()
	global_position = bed.wake_spot() if bed != null and bed.is_bed() else wake_point()
	_clear_waking_place()
	EventBus.player_respawned.emit()


## 깨어나는 자리에 있던 떠도는 좀비와 짐승이 일어나자마자 다시 쓰러뜨리는 일이 되풀이되지 않게 물린다.
## 습격으로 온 무리도 곁의 것은 흩어진다(침대에서 일어날 때마다 다시 쓰러지던 것). 남은 웨이브는 그대로 오지만 두 번 쓰러지면 습격이 끝난다. 마지막 습격은 곁에서도 물러서지 않고, 세 번 쓰러지면 구조 신호를 잃는다(Endgame).
func _clear_waking_place() -> void:
	var raid := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var spawner := get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
	if spawner != null and (raid == null or not raid.active or not raid.final_raid):
		for z in spawner.get_active():
			if not z.is_dead() and z.global_position.distance_to(global_position) < WAKE_CLEAR_ZOMBIES:
				if z.hunting and raid != null:
					raid.left_early += 1
				z.deactivate()
	if raid != null:
		raid.on_player_woke()
	for a: Animal in Animal.everyone.duplicate():
		if a.global_position.distance_to(global_position) < WAKE_CLEAR_ANIMALS:
			a.back_off(global_position, WAKE_SHY_SEC)


func _on_died() -> void:
	_died_frame = Engine.get_physics_frames()
	_death_hit = _last_hit
	if mount != null or driving != null:
		get_off()
	is_sprinting = false
	cancel_reload()
	EventBus.player_died.emit()


## 쓰러진 까닭 한 줄. 맞아서가 아니면 몸 상태에서 고른다.
func death_cause() -> String:
	if not _death_hit.is_empty():
		return L.t(DEATH_CAUSES.get(_death_hit, DEATH_CAUSES["hurt"]))
	if stats.bleeding:
		return L.t("피를 너무 많이 흘렸습니다")
	if stats.is_hypothermic():
		return L.t("추위에 얼어붙었습니다")
	if stats.is_heatstruck():
		return L.t("더위를 이기지 못했습니다")
	if stats.thirst <= 0.0:
		return L.t("목이 말라 쓰러졌습니다")
	if stats.hunger <= 0.0:
		return L.t("굶주려 쓰러졌습니다")
	if stats.is_infected():
		return L.t("감염을 이기지 못했습니다")
	return L.t(DEATH_CAUSES["hurt"])


func _on_inventory_changed() -> void:
	if not equipped_id.is_empty() and inventory.count_item(equipped_id) == 0:
		set_equipped("")
	for gun: String in kit.fitted.keys():
		if inventory.count_item(gun) == 0:
			GameCommands.combat.keep_parts(self, gun)
	EventBus.inventory_changed.emit(inventory)


func _on_gear_changed() -> void:
	view_model.set_look(gear.look())
	for s: Dictionary in inventory.resize(inventory_slots + gear.extra_slots()):  # 벗기 전에 자리를 보므로 보통은 넘치지 않는다
		var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
		if root != null:
			root.toss(s["id"], int(s["count"]), get_eye_position(), Vector3.UP, int(s.get("dur", -1)))
	EventBus.gear_changed.emit(gear)


## 물에 낮게 뜬 배는 선착장에서 가운데를 보면 손 닿는 거리보다 멀다. 조금 더 멀리까지 본다.
func _boat_ahead() -> Boat:
	var from := get_eye_position()
	var q := PhysicsRayQueryParameters3D.create(from, from + get_aim_direction() * BOAT_LOOK, interact_ray.collision_mask, [get_rid()])
	var hit := get_world_3d().direct_space_state.intersect_ray(q)
	far_point = hit.get("position", Vector3.ZERO)
	return hit.get("collider") as Boat


func _update_focus() -> void:
	var target: Object = null
	far_boat = null
	var free := mount == null and not in_cab()
	if free and interact_ray.is_colliding():
		var c := interact_ray.get_collider()
		if c != null and c.has_method("interact") and c.has_method("get_interaction_prompt"):
			if not c.has_method("can_interact") or c.can_interact():
				target = c
	if target == null and free and driving == null:
		far_boat = _boat_ahead()
		target = far_boat
	if target == null and free and driving == null and not water.swimming and water.look(self, get_eye_position(), get_aim_direction()):
		target = water
	# 같은 대상이라도 문구가 바뀌면 다시 알린다(남은 양, 바꿔 든 도구)
	var text: String = target.get_interaction_prompt() if target != null else ""
	if target != get_focused() or text != _focus_text:
		_focused = target
		_focus_text = text
		EventBus.interaction_focus_changed.emit(text)


# --- 저장 ---
func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var p := global_position
	return {
		"position": [p.x, p.y, p.z],
		"yaw": rotation.y,
		"pitch": head.rotation.x,
		"inventory": inventory.to_dict(),
		"stats": stats.to_dict(),
		"gear": gear.to_dict(),
		"equipped": equipped_id,
		"gun_mag": gun_mag.duplicate(),
		"gun_parts": kit.to_dict(),
		"bolt": [bolt_id, loaded_bolt],
		"arrow": arrow_id,
		"light": flashlight.on,
		"tech": tech.to_dict(),
		"objectives": objectives.to_dict(),
		"build_tools": true,
		"home_bed": home_bed,
		"regions_met": regions_met.duplicate(),
		"map_pin": [map_pin.x, map_pin.y] if has_map_pin() else [],
	}


func load_state(data: Dictionary) -> void:
	get_off()
	var pos: Variant = data.get("position")
	if typeof(pos) == TYPE_ARRAY and pos.size() == 3:
		global_position = Vector3(float(pos[0]), float(pos[1]), float(pos[2]))
	rotation.y = float(data.get("yaw", rotation.y))
	head.rotation.x = clampf(float(data.get("pitch", 0.0)), -PITCH_LIMIT, PITCH_LIMIT)
	velocity = Vector3.ZERO
	objectives.active = false  # 아래에서 물건을 되돌리는 동안 하던 판의 목표가 이루어진 것으로 치지 않게
	home_bed = int(data.get("home_bed", 0))
	regions_met = (data.get("regions_met", []) as Array).duplicate()
	inventory.slots.fill(null)
	kit.from_dict(null)  # 아래에서 가방이 바뀌는 동안 하던 판의 부착물이 섞이지 않게
	gear.from_dict(data.get("gear"))  # 없으면(예전 세이브) 아무것도 안 입음. 멘 배낭이 가방 칸 수를 정하므로 가방보다 먼저
	if typeof(data.get("inventory")) == TYPE_DICTIONARY:
		var dropped := inventory.from_dict(data["inventory"])
		if dropped > 0:
			push_warning("세이브의 아이템 %d건을 복원하지 못함(정의 없음 또는 한도 초과)" % dropped)
	if typeof(data.get("stats")) == TYPE_DICTIONARY:
		stats.from_dict(data["stats"])
	else:
		stats.reset()
	tech.from_dict(data.get("tech"))  # 없으면(예전 세이브) 모두 해금
	objectives.from_dict(data.get("objectives"))  # 없으면 안내 없음
	kit.from_dict(data.get("gun_parts"))
	for gun: String in kit.fitted.keys():
		if inventory.count_item(gun) == 0:
			kit.strip(gun)
	gun_mag = {}
	var mags: Variant = data.get("gun_mag", {})
	if typeof(mags) == TYPE_DICTIONARY:
		for id: String in mags:
			var g := kit.stats(id)
			if not g.is_empty():
				gun_mag[id] = clampi(int(mags[id]), 0, int(g["magazine"]))
	arrow_id = str(data.get("arrow", ""))
	var bolts: Variant = data.get("bolt")
	bolt_id = str(bolts[0]) if bolts is Array and (bolts as Array).size() == 2 else ""
	loaded_bolt = str(bolts[1]) if bolts is Array and (bolts as Array).size() == 2 and not ItemDB.get_arrow(str(bolts[1])).is_empty() else ""
	var pin: Variant = data.get("map_pin", [])
	map_pin = Vector2(float(pin[0]), float(pin[1])) if typeof(pin) == TYPE_ARRAY and pin.size() == 2 else Vector2.INF
	flashlight.switch(bool(data.get("light", false)) and flashlight.owned())
	if not data.has("build_tools"):
		# v0.32까지는 건축에 도구가 필요 없었다: 예전 저장에는 설계도와 망치를 넣어 준다
		for tool: String in ["plan", "hammer"]:
			var tool_id := ItemDB.find_build_tool(tool)
			if inventory.count_item(tool_id) == 0:
				inventory.add_item(tool_id, 1)
	cancel_reload()
	var eq := str(data.get("equipped", ""))
	set_equipped(eq if inventory.count_item(eq) > 0 else "")
	_update_focus()

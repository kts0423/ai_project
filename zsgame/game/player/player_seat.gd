## 말·차·배·열차에 타고 있는 동안의 움직임과 타고 내리기.
class_name PlayerSeat
extends RefCounted

var player: Player

var mount: Animal  ## 타고 있는 말
var driving: Vehicle  ## 타고 있는 차나 배
var place := 0  ## 차나 배의 몇째 자리인가(0 = 모는 자리)
var looking := false  ## 헬기를 몰며 둘러보는 중(시점이 조종간에서 떨어짐)
const JUMP_CONFIRM_MS := 2000
var _jump_asked := -JUMP_CONFIRM_MS
var riding: MetroSystem  ## 몰고 있는 열차(조작대를 잡은 동안 제자리에 서 있다)


func _init(p: Player) -> void:
	player = p


## 열차를 모는 동안: 앞뒤 입력은 가속과 제동이 되고, 몸은 열차가 옮긴다(MetroSystem).
func ride(input_dir: Vector2, delta: float) -> void:
	riding.throttle = input_dir.y
	player.is_sprinting = false
	player.jump_requested = false
	player.sight.air_time = 0.0
	player.sight.update_view_bob(delta)
	_live_on(delta, 0.0)


## 말을 탄 동안: 앞뒤 입력은 속도, 좌우는 방향, 달리기 키는 습보, 점프는 말이 뛴다. 몸은 안장을 따라가고 시선은 자유롭다.
func ride_horse(input_dir: Vector2, gallop: bool, delta: float) -> void:
	var r := mount.ride
	r.throttle = input_dir.y
	r.steer = input_dir.x
	r.gallop = gallop
	r.jump = player.jump_requested
	player.jump_requested = false
	player.is_sprinting = false
	player.sight.air_time = 0.0
	player.global_position = spot()
	player.velocity = mount.velocity
	player.water.update(player, delta)
	player.sight.bob_offset = r.bob if player.sight.view_bob else 0.0
	player.sight.land_dip = 0.0
	player.sight.shake = move_toward(player.sight.shake, 0.0, delta * 1.6)
	player.camera.position = player.camera_base + Vector3(0, player.sight.bob_offset, 0)
	player.view_model.set_bob(Vector3(0, player.sight.bob_offset * 0.4, 0))
	_live_on(delta, player.senses.wetness())


## 차를 모는 동안: 앞뒤 입력은 가속과 제동, 좌우는 핸들, 점프는 손 브레이크. 눈은 운전석을 따라가고 시선은 차와 함께 돈다.
func drive(input_dir: Vector2, delta: float) -> void:
	var car := driving
	if place == 0:
		car.drive.throttle = input_dir.y
		car.drive.steer = input_dir.x
		car.drive.handbrake = player.jump_requested or (player.use_device_input and not player.ui_blocking and Input.is_action_pressed("jump"))
	player.jump_requested = false
	player.is_sprinting = false
	player.sight.air_time = 0.0
	player.rotate_y(car.take_turn())
	if is_piloting():
		looking = player.use_device_input and not player.ui_blocking and Input.is_action_pressed("build_menu")
		_face_ahead(delta)
	player.head.position.y = Player.EYE_STAND
	player.global_position = spot()
	player.velocity = car.pace()
	var wet := weather(delta)
	player.sight.bob_offset = 0.0
	player.sight.land_dip = 0.0
	player.sight.shake = move_toward(player.sight.shake, 0.0, delta * 1.6)
	player.camera.position = player.camera_base
	var k := player.sight.shake * player.sight.shake * 0.05 if player.sight.view_bob else 0.0
	player.camera.h_offset = randf_range(-k, k)
	player.camera.v_offset = randf_range(-k, k)
	_live_on(delta, wet)


## 타고 있는 동안의 몸(손님의 화면에서는 방장이 셈한 것을 받으므로 기력만).
func _live_on(delta: float, wet: float) -> void:
	player.senses.update_comfort(delta)
	if not player.mirror:
		player.stats.tick(delta, false, player.senses.felt_temperature(wet), wet)
	player.update_focus()


## 앉은 사람의 발 자리.
func spot() -> Vector3:
	if riding != null:
		return riding.train.seat(riding.way)
	if mount != null:
		return mount.ride.seat()
	return driving.eye_point(place) - Vector3.UP * (Player.EYE_STAND + player.camera_base.y)


## 탄 것의 빠르기.
func pace() -> Vector3:
	return mount.velocity if mount != null else (driving.pace() if driving != null else Vector3.ZERO)


## 탄 채로 비에 젖는 정도. 배 위에서는 물에 잠긴 것으로 보지 않는다.
func weather(delta: float) -> float:
	if riding != null or in_cab():
		return 0.0
	player.water.update(player, delta)
	if driving != null:
		player.water.depth = 0.0
		player.water.swimming = false
	return player.senses.wetness()


func on_boarded(car: Vehicle, p_place := 0) -> void:
	driving = car
	place = p_place
	player.interact_ray.add_exception(car)
	player.fishing.stop(player)
	player.arms.cancel_draw()
	player.arms.cancel_reload()
	player.water.depth = 0.0
	player.water.swimming = false
	_sit()
	player.rotation.y = car.yaw()
	player.head.rotation.x = 0.0
	player.build.refresh_mode()
	player.update_focus()


func on_left_vehicle(at: Vector3, speed: Vector3) -> void:
	if driving != null and is_instance_valid(driving):
		player.interact_ray.remove_exception(driving)
		driving.view.show_hands([], {})
	driving = null
	place = 0
	player.fishing.stop(player)
	player.camera.h_offset = 0.0
	player.camera.v_offset = 0.0
	player.collision_mask = Player.BODY_MASK
	player.global_position = at
	player.velocity = speed
	player.build.refresh_mode()
	player.update_focus()


## 문이 닫힌 차 안인가(손에 든 것을 쓸 수 없고 비를 맞지 않음). 배는 아니다.
func in_cab() -> bool:
	return driving != null and driving.is_closed()


## 헬기를 모는 동안: 마우스와 스틱이 시점 대신 기울기를 정한다. 둘러보기(우클릭)를 누르는 동안은 시점.
func is_piloting() -> bool:
	return driving is Heli and place == 0


## 손에 든 것을 쓸 수 없는가: 문 닫힌 차 안이거나 조종간을 잡고 있다.
func hands_busy() -> bool:
	return driving != null and (driving.is_closed() or place == 0 and driving.holds_hands())


## 시점을 돌릴 만큼(라디안)을 조종간에 준다. 앞으로 밀면 기수가 내려간다.
func fly(by: Vector2) -> void:
	(driving as Heli).air().tip(Vector2(-by.x, by.y * (-1.0 if bool(Settings.get_value("invert_fly")) else 1.0)))


## 조종하는 사람의 시선은 앞을 보고, 둘러보다 놓으면 앞으로 돌아온다.
func _face_ahead(delta: float) -> void:
	if looking:
		return
	var k := 1.0 - exp(-7.0 * delta)
	player.rotation.y = lerp_angle(player.rotation.y, driving.yaw(), k)
	player.head.rotation.x = lerpf(player.head.rotation.x, 0.0, k)


## 핸들이나 노를 잡고 있는 손. 배에서 물건을 들면 그 물건을 쥐지 않은 손만 핸들에 남는다.
func steering_hands() -> Array[String]:
	var out: Array[String] = []
	if driving == null or place != 0 or player.stats.dead:
		return out
	for side: String in ["right", "left"]:
		if hands_busy() or player.equipped_id.is_empty() or (not driving.def.get("row", false) and not ModelLibrary.held_hands(player.equipped_id).has(side)):
			out.append(side)
	return out


## 말·차·열차 가운데 무엇이든 타고 있는가.
func is_mounted() -> bool:
	return mount != null or riding != null or driving != null


## 타고 있으면 내린다. 손님은 방장에게 부탁하고, 답이 오면 내린다(off_as_told).
## gently = 달리는 중이어도 다치지 않게(연결이 끊긴 사람).
func get_off(gently := false) -> void:
	if not is_mounted():
		return
	if player.mirror:
		GameCommands.rides.request_get_off(player)
		return
	if riding != null:
		riding.leave()
	if mount != null:
		mount.ride.dismount()
	if driving != null:
		driving.leave_seat(player, gently)


## 손님: 방장이 내렸다고 알렸다. 설 자리는 방장이 따로 정해 준다(NetMotion.place).
func off_as_told() -> void:
	if riding != null:
		riding.let_go()
	if mount != null:
		mount.ride.let_go_as_told()
		on_dismounted(player.global_position, Vector3.ZERO)
	if driving != null:
		driving.off_as_told(player)
		on_left_vehicle(player.global_position, Vector3.ZERO)


## 앉은 자세: 웅크림을 풀고, 몸은 탄 것이 옮긴다.
func _sit() -> void:
	player.crouch_latched = false
	player.is_crouching = false
	player.set_height(Player.STAND_HEIGHT)
	player.collision_mask = 0


func on_mounted(horse: Animal) -> void:
	mount = horse
	_sit()
	player.rotation.y = horse.rotation.y
	player.build.refresh_mode()
	player.update_focus()


func on_dismounted(at: Vector3, speed: Vector3) -> void:
	mount = null
	player.collision_mask = Player.BODY_MASK
	player.global_position = at
	player.velocity = speed
	player.build.refresh_mode()


## 차나 배에서 내린다. 다칠 만큼 빠르게 달리는 중이면 먼저 알리고, 곧 한 번 더 눌러야 뛰어내린다.
func step_out() -> void:
	var now := Time.get_ticks_msec()
	var risk := driving.exit_warning()
	if not risk.is_empty() and now - _jump_asked > JUMP_CONFIRM_MS:
		_jump_asked = now
		player.tell(risk)
		return
	_jump_asked = -JUMP_CONFIRM_MS
	get_off()

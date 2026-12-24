## 말·차·배·열차에 타고 있는 동안의 움직임과 타고 내리기.
class_name PlayerSeat
extends RefCounted

var player: Player

var mount: Animal  ## 타고 있는 말
var driving: Vehicle  ## 몰고 있는 차나 배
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
	player.senses.update_comfort(delta)
	player.stats.tick(delta, false, player.senses.felt_temperature(0.0), 0.0)
	player.update_focus()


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
	player.global_position = r.seat()
	player.velocity = mount.velocity
	player.water.update(player, delta)
	player.sight.bob_offset = r.bob if player.sight.view_bob else 0.0
	player.sight.land_dip = 0.0
	player.sight.shake = move_toward(player.sight.shake, 0.0, delta * 1.6)
	player.camera.position = player.camera_base + Vector3(0, player.sight.bob_offset, 0)
	player.view_model.set_bob(Vector3(0, player.sight.bob_offset * 0.4, 0))
	var wet := player.senses.wetness()
	player.senses.update_comfort(delta)
	player.stats.tick(delta, false, player.senses.felt_temperature(wet), wet)
	player.update_focus()


## 차를 모는 동안: 앞뒤 입력은 가속과 제동, 좌우는 핸들, 점프는 손 브레이크. 눈은 운전석을 따라가고 시선은 차와 함께 돈다.
func drive(input_dir: Vector2, delta: float) -> void:
	var car := driving
	car.drive.throttle = input_dir.y
	car.drive.steer = input_dir.x
	car.drive.handbrake = player.jump_requested or (player.use_device_input and not player.ui_blocking and player.Input.is_action_pressed("jump"))
	player.jump_requested = false
	player.is_sprinting = false
	player.sight.air_time = 0.0
	player.rotate_y(car.take_turn())
	player.head.position.y = Player.EYE_STAND
	player.global_position = car.eye_point() - Vector3.UP * (Player.EYE_STAND + player.camera_base.y)
	player.velocity = car.linear_velocity
	var wet := 0.0
	if not car.is_closed():
		player.water.update(player, delta)
		player.water.depth = 0.0
		player.water.swimming = false
		wet = player.senses.wetness()
	player.sight.bob_offset = 0.0
	player.sight.land_dip = 0.0
	player.sight.shake = move_toward(player.sight.shake, 0.0, delta * 1.6)
	player.camera.position = player.camera_base
	var k := player.sight.shake * player.sight.shake * 0.05 if player.sight.view_bob else 0.0
	player.camera.h_offset = randf_range(-k, k)
	player.camera.v_offset = randf_range(-k, k)
	player.senses.update_comfort(delta)
	player.stats.tick(delta, false, player.senses.felt_temperature(wet), wet)
	player.update_focus()


func on_boarded(car: Vehicle) -> void:
	driving = car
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


## 핸들이나 노를 잡고 있는 손. 배에서 물건을 들면 그 물건을 쥐지 않은 손만 핸들에 남는다.
func steering_hands() -> Array[String]:
	var out: Array[String] = []
	if driving == null or player.stats.dead:
		return out
	for side: String in ["right", "left"]:
		if in_cab() or player.equipped_id.is_empty() or (not driving.def.get("row", false) and not ModelLibrary.held_hands(player.equipped_id).has(side)):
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
	if driving.linear_velocity.length() > Vehicle.EXIT_SAFE_SPEED and now - _jump_asked > JUMP_CONFIRM_MS:
		_jump_asked = now
		EventBus.notification.emit(L.t("달리는 중입니다. 뛰어내리려면 한 번 더 누르세요"))
		return
	_jump_asked = -JUMP_CONFIRM_MS
	driving.leave()

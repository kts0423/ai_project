## 방장의 월드에 서 있는 손님의 몸(Player)을 손님이 보낸 움직임대로 옮긴다.
## 이동은 손님이 정하지만 너무 빠르거나 벽을 지난 것은 받지 않고 마지막 자리로 돌려보낸다.
## 허기·추위·물·독한 공기 같은 몸의 규칙은 방장이 이 몸으로 계산한다.
class_name GuestBody
extends RefCounted

## 규칙(부활, 되돌리기)이 몸을 옮겼다: 손님에게 새 자리를 알려야 한다.
signal placed
## 세게 맞아 밀렸다: 이동은 손님이 하므로 손님에게 알린다.
signal pushed(by: Vector3)

const RUN_MAX := 8.5  # m/s. 가장 빠른 달리기(5.5)에 음식·물건의 힘을 넉넉히 더한 값
const RUN_SAVED := 13.0  # 소식이 끊겼다 한꺼번에 와도 받아 주는 거리(m)
const CLIMB_MAX := 6.0
const CLIMB_SAVED := 8.0
const FALL_MAX := 70.0
const CHEST := 1.0
const STUCK_SEC := 0.6  # 이만큼 이어서 받을 수 없는 자리만 오면 돌려보낸다
const WALLS := 1 | 16

var player: Player
var pose := PersonPose.new()  ## 마지막으로 받아들인 모습
var turn := 0  ## 방장이 몸을 옮긴 횟수(0~255). 그 전에 보낸 움직임은 버린다
var refused := 0  ## 받지 않은 움직임 수(점검용)
var _want: PersonPose = null
var _spot := Vector3.ZERO  # 여기서 마지막으로 둔 자리. 다르면 규칙이 몸을 옮긴 것
var _run_left := RUN_SAVED
var _climb_left := CLIMB_SAVED
var _stuck := 0.0
var _speed := Vector3.ZERO


func _init(p: Player) -> void:
	player = p
	_spot = p.global_position
	pose = PersonPose.of(p)


## 손님이 보낸 모습. 다음 물리 프레임에 확인하고 옮긴다.
func take(p: PersonPose, for_turn: int) -> void:
	if for_turn == turn:
		_want = p


func live(delta: float) -> void:
	if player.global_position != _spot:
		_moved_by_rules()
	_run_left = minf(RUN_SAVED, _run_left + RUN_MAX * delta)
	_climb_left = minf(CLIMB_SAVED, _climb_left + CLIMB_MAX * delta)
	player.senses.update_ground(delta)
	player.attack_cooldown_left = maxf(0.0, player.attack_cooldown_left - delta)
	player.arms.update_timers(delta)
	var before := player.global_position
	if _want != null and not player.stats.dead:
		if _allows(_want.at):
			_accept(_want)
			_stuck = 0.0
		else:
			refused += 1
			_stuck += delta
			if _stuck > STUCK_SEC:
				_moved_by_rules()
	if player.stats.dead:
		_want = null
	player._update_crouch(delta)
	_speed = _speed.lerp((player.global_position - before) / maxf(delta, 0.001), 0.15)
	player.velocity = _speed
	var moving := Vector2(_speed.x, _speed.z).length() > 0.5
	player.is_sprinting = moving and pose.has(PersonPose.SPRINT)
	player.water.update(player, delta)
	var wet := player.senses.wetness()
	player.senses.update_comfort(delta)
	player.stats.tick(delta, player.is_sprinting, player.senses.felt_temperature(wet), wet)
	if player.global_position != _spot:
		_moved_by_rules()


func _accept(p: PersonPose) -> void:
	var step := p.at - player.global_position
	_run_left -= Vector2(step.x, step.z).length()
	_climb_left -= maxf(step.y, 0.0)
	pose = p
	_want = null
	player.global_position = p.at
	_spot = player.global_position
	player.rotation.y = p.yaw
	player.head.rotation.x = clampf(p.pitch, -Player.PITCH_LIMIT, Player.PITCH_LIMIT)
	player.crouch_input = p.has(PersonPose.CROUCH)
	if p.has(PersonPose.LIGHT) != player.flashlight.on:
		player.flashlight.switch(p.has(PersonPose.LIGHT) and player.flashlight.owned())


## 갈 수 있는 자리인가: 남은 거리 안이고, 벽이나 땅을 뚫지 않았다. 묶음이 빠지면 모퉁이를 가로지른 것처럼 보이므로 꺾은 길도 본다.
func _allows(to: Vector3) -> bool:
	var from := player.global_position
	var step := to - from
	if Vector2(step.x, step.z).length() > _run_left or step.y > _climb_left or -step.y > FALL_MAX:
		return false
	if step.length() < 0.02:
		return true
	return _clear([from, to]) or _clear([from, Vector3(to.x, maxf(from.y, to.y), from.z), to]) or _clear([from, Vector3(from.x, maxf(from.y, to.y), to.z), to])


func _clear(path: Array[Vector3]) -> bool:
	var space := player.get_world_3d().direct_space_state
	for i in path.size() - 1:
		if path[i].distance_squared_to(path[i + 1]) < 0.0001:
			continue
		var q := PhysicsRayQueryParameters3D.create(path[i] + Vector3.UP * CHEST, path[i + 1] + Vector3.UP * CHEST, WALLS, [player.get_rid()])
		if not space.intersect_ray(q).is_empty():
			return false
	return true


func _moved_by_rules() -> void:
	turn = (turn + 1) % 256
	_want = null
	_stuck = 0.0
	_run_left = RUN_SAVED
	_climb_left = CLIMB_SAVED
	_speed = Vector3.ZERO
	_spot = player.global_position
	pose.at = _spot
	pose.yaw = player.rotation.y
	placed.emit()


## 다른 사람에게 보일 지금 모습: 자리와 몸짓은 손님이 보낸 것, 살아 있는지와 든 물건은 방장이 아는 것.
func shown() -> PersonPose:
	pose.held = player.equipped_id
	pose.flags = (pose.flags & ~(PersonPose.DEAD | PersonPose.LIGHT | PersonPose.SEATED)) | (PersonPose.DEAD if player.stats.dead else 0) | (PersonPose.LIGHT if player.flashlight.on else 0)
	return pose

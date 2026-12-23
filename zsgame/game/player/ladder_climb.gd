## 사다리 오르내리기. "ladders" 그룹(지은 사다리 해치 StructurePiece, 망루의 고정 사다리 FixedLadder: climb_height()가 있음)의 통로 안에 있으면 중력 대신 오르내리는 속도를 쓴다.
## 사다리를 보고 앞으로 = 오르기(아래를 내려다보면 내려가기), 뒤로 = 내려가기, 점프 = 손 놓기. 아무것도 안 누르면 매달려 있다.
class_name LadderClimb
extends RefCounted

const UP_SPEED := 2.6
const DOWN_SPEED := 3.2
const HALF_WIDTH := 0.42
const FRONT := -0.42  # 사다리 앞면(부품 기준 z)
const REACH_FLOOR := 0.25  # 바닥에 서 있을 때는 이만큼 다가서야 잡는다
const REACH_AIR := 0.5
const LOOK_DOWN := -0.7  # 이보다 아래를 보면(라디안) 앞으로가 내려가기
const LET_GO_SEC := 0.45
const RUNG := 0.45  # 이만큼 움직일 때마다 발소리

var on := false
var ladder: Node3D
var speed := 0.0  # 위아래 속도(+ 위)
var _let_go := 0.0
var _moved := 0.0


## 물리 프레임마다. input = (오른쪽, 앞). 사다리에 붙어 있으면 true.
func update(player: Player, input: Vector2, delta: float) -> bool:
	_let_go = maxf(0.0, _let_go - delta)
	var was_rising := on and speed > 0.0
	on = false
	speed = 0.0
	if _let_go > 0.0:
		return false
	for p: Node3D in player.get_tree().get_nodes_in_group("ladders"):
		var off := player.global_position - p.global_position  # 원점은 꼭대기라 높은 사다리는 발밑이 멀다
		if off.x * off.x + off.z * off.z < 9.0 and _grabs(p, player, input):
			ladder = p
			on = true
			break
	if not on:
		if was_rising:
			player.velocity.y = 0.0  # 꼭대기에 닿으면 튀어 오르지 않고 바닥에 올라선다
		return false
	var facing := (-player.global_basis.z).dot(-ladder.global_basis.z) > 0.0
	if input.y > 0.1:
		speed = UP_SPEED if facing and player.head.rotation.x > LOOK_DOWN else -DOWN_SPEED
	elif input.y < -0.1:
		speed = -DOWN_SPEED
	if speed < 0.0 and player.is_on_floor():
		on = false  # 다 내려왔다
		return false
	_moved += absf(speed) * delta
	if _moved >= RUNG:
		_moved = 0.0
		Sfx.play_ui("step", -3.0)
	return true


func _grabs(p: Node3D, player: Player, input: Vector2) -> bool:
	var at := p.global_transform.affine_inverse() * player.global_position
	if absf(at.x) > HALF_WIDTH or at.z < FRONT or at.y > 0.02 or at.y < -float(p.call("climb_height")) - 0.2:
		return false
	if not player.is_on_floor():
		return at.z <= REACH_AIR
	# 바닥에서는 사다리 쪽으로 걸어 들어갈 때만
	var wish := player.global_basis * Vector3(input.x, 0, -input.y)
	return at.z <= REACH_FLOOR and wish.dot(-p.global_basis.z) > 0.4


## 사다리에 붙은 동안의 옆 움직임: 가운데로 모이고, 꼭대기에서는 앞으로 걸어 나간다.
func steer(player: Player, walk: Vector3) -> Vector3:
	var at := ladder.global_transform.affine_inverse() * player.global_position
	if at.y > -0.2 and speed > 0.0:
		return walk
	return ladder.global_basis * Vector3(-at.x * 5.0, 0, clampf((-0.06 - at.z) * 5.0, -1.5, 1.5))


## 손을 놓고 뒤로 살짝 물러난다.
func let_go(player: Player) -> void:
	_let_go = LET_GO_SEC
	var back := ladder.global_basis.z * 1.8
	player.velocity = Vector3(back.x, 0.5, back.z)
	on = false

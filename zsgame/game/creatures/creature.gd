## 살아 움직이는 몸(좀비, 무장 과학자, 동물)의 공통 부분: 체력과 피해, 박힌 화살, 쓰러지는 몸, 길 따라가기, 턱 오르기.
## 무엇을 노리고 어떻게 움직일지는 물려받는 쪽이 정한다. 총·화살·폭발·포탑처럼 때리는 쪽은 이 클래스만 안다.
class_name Creature
extends CharacterBody3D

const GROUP := "creatures"
const LAYER_WORLD := 1
const LAYER_STRUCTURE := 16
const LAYER_BODY := 8
const STALL_BEFORE_STEP := 0.15  # 건축물에 닿은 채 거의 못 움직이면 이만큼 뒤 턱 오르기를 억지로 시도
## 낮은 턱 오르기(토대 가장자리·계단 한 칸). 길찾기 agent_max_climb 0.5보다 낮게.
const STEP_HEIGHT := 0.45
const STEP_FORWARD := 0.3
## 피해 1마다 몸을 미는 충격(N·s)
const HIT_PUSH := 2.6
## 이보다 빠르게 떨어지면 다친다(m/s, 약 5m 높이). 넘는 1m/s마다 FALL_DAMAGE
const SAFE_FALL_SPEED := 10.0
const FALL_DAMAGE := 14.0
const MAX_ARROWS_SEEN := 6

var type_id := ""
var cfg: Dictionary = {}
var health := 1.0
var max_health := 1.0
const STAY_WITH := 0.8  # 다른 사람이 보던 사람보다 이 배율보다 가까워야 그쪽으로 바꾼다
var corpse_left := 0.0
## 감전: 남은 시간 동안 그 자리에 굳는다
var stun_left := 0.0
## 마지막으로 때린 쪽과 그때의 물리 프레임(함께 싸우는 동료가 표적을 고를 때 본다)
var struck_by: Node3D = null
var struck_at := 0
var lodged: Dictionary = {}  # 몸에 박힌 화살·창 id -> 수
var _lodged_wear: Dictionary = {}  # 박힌 창 id -> [남은 내구도, …]
var ragdoll: Ragdoll = null
## 함께 하기: 통신에서 부르는 번호(0 = 아직 없음, NetFoes가 정한다)
var net_id := 0
## 손님의 월드에서 방장이 알려 준 대로만 움직이는 몸이면 그것을 맡은 쪽. 스스로 생각하거나 다치지 않는다.
var puppet: FoePuppet = null
## 길 따라가기. 길 계산은 작업 스레드에서 한다(PathJobs).
var nav := PathFollower.new(self)
var visual: Node3D
var _rng := RandomNumberGenerator.new()
var _gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)
var _anim: AnimationPlayer = null
var _skel: Skeleton3D = null
var _head_bone := -1
var _player: Player  # 지금 신경 쓰는 사람(mind_people)
var _arrow_nodes: Array[Node3D] = []
var _stall_time := 0.0
## 마지막으로 맞은 곳과 충격(N·s). 쓰러질 때 몸이 그쪽으로 넘어간다.
var _hit_pos := Vector3.ZERO
var _hit_impulse := Vector3.ZERO


func _ready() -> void:
	add_to_group(GROUP)
	visual = $Visual


# ---------------------------------------------------------------- 물려받는 쪽이 정하는 것

func is_active() -> bool:
	return true


func is_dead() -> bool:
	return false


func is_boss() -> bool:
	return false


## 좀비가 노릴 수 있는가.
func is_target() -> bool:
	return false


## 자동 포탑이 쏠 상대인가(닭·말처럼 해를 끼치지 않는 동물은 아니다).
func is_threat() -> bool:
	return true


## 포탑이 겨누는 높이(발에서).
func aim_height() -> float:
	return 1.1


func body_radius() -> float:
	return 0.35


## 방어판·방탄복이 막고 실제로 들어가는 피해.
func _absorb(amount: float, _source: Node3D, _pierce: float) -> float:
	return amount


## 방금 맞은 것을 단단한 것이 막았는지(쇳소리와 불꽃).
func _blocked_last_hit() -> bool:
	return false


## 맞은 순간(쓰러지는 한 방 포함).
func _on_struck(_amount: float, _source: Node3D) -> void:
	pass


## 맞았지만 살아 있음.
func _on_wounded(_amount: float, _source: Node3D) -> void:
	pass


func _die() -> void:
	pass


## 손님의 화면에서: 방장이 알려 준 모습(FoePose.look·lean)으로 보인다. pace = 지금 걷는 빠르기.
func show_as(_look: int, _lean: int, _pace: float, _delta: float) -> void:
	pass


## 손님의 화면에서: 공격·움찔함 같은 동작을 한 번 보인다(FoePose.ATTACK…).
func show_act(_kind: int) -> void:
	pass


## 손님의 화면에서: 쓰러진다. laid = 들어왔을 때 이미 쓰러져 있던 것.
func fall_as_told(_laid: bool) -> void:
	health = 0.0
	_die()


## 뼈대 모델이 없을 때 머리 아래쪽 높이(월드).
func _fallback_head_y() -> float:
	return global_position.y + 1.45


func _model_height() -> float:
	return 1.8


## 지금 신경 쓰는 사람. 혼자 하는 게임에서는 늘 그 사람이다.
func _get_player() -> Player:
	if not is_instance_valid(_player) or not _player.is_inside_tree():
		_player = Players.nearest(global_position)
	return _player


## 생각할 때마다 누구를 신경 쓸지 다시 정한다: 알아챈 사람 가운데 가장 가까운 사람, 없으면 그냥 가장 가까운 사람.
## 두 사람 사이에서 자꾸 갈팡질팡하지 않게, 보던 사람보다 뚜렷이 가까울 때만 바꾼다.
func mind_people() -> void:
	var list := Players.living()
	if list.size() < 2:
		if not list.is_empty():
			_player = list[0]
		return
	var here := global_position
	list.sort_custom(func(a: Player, b: Player) -> bool: return a.global_position.distance_squared_to(here) < b.global_position.distance_squared_to(here))
	var pick: Player = null
	for p in list:
		if _notices_person(p):
			pick = p
			break
	var noticed := pick != null
	if not noticed:
		pick = list[0]
	var now := _get_player()
	if now != pick and not now.stats.dead and (not noticed or _notices_person(now)) and pick.global_position.distance_to(here) > now.global_position.distance_to(here) * STAY_WITH:
		return
	_player = pick


## 이 사람을 알아챘는가(물려받는 쪽이 정한다).
func _notices_person(_p: Player) -> bool:
	return false


# ---------------------------------------------------------------- 피해

## 이번 피해가 어디에 얼마나 세게 들어왔는지(take_damage 바로 앞에 부른다).
func note_hit(pos: Vector3, impulse: Vector3) -> void:
	_hit_pos = pos
	_hit_impulse = impulse


## 전기 울타리에 닿음: 앞 철판을 지나는 피해와 잠깐의 멈춤(보스는 멈추지 않는다).
func shock(damage: float, stun: float) -> void:
	if is_dead() or not is_active():
		return
	if not is_boss():
		stun_left = maxf(stun_left, stun)
	take_damage(damage)


## 피해를 준다. source = 때린 쪽(없으면 가시·폭발), pierce = amount 가운데 방어판이 못 막는 몫. 실제로 들어간 피해.
func take_damage(amount: float, source: Node3D = null, pierce := 0.0) -> float:
	if is_dead() or not is_active():
		return 0.0
	if _hit_impulse == Vector3.ZERO and source != null:
		var push := global_position - source.global_position
		push.y = 0.0
		note_hit(global_position + Vector3.UP * 1.1, push.normalized() * amount * HIT_PUSH)
	if puppet != null:  # 맞은 티만 낸다. 얼마나 다쳤는지는 방장이 정한다
		_absorb(amount, source, pierce)
		puppet.struck()
		_on_struck(amount, source)
		_hit_impulse = Vector3.ZERO
		return 0.0
	if source != null:
		struck_by = source
		struck_at = Engine.get_physics_frames()
	amount = _absorb(amount, source, pierce)
	health -= amount
	_on_struck(amount, source)
	if health <= 0.0:
		_die()
		return amount
	_hit_impulse = Vector3.ZERO
	_on_wounded(amount, source)
	return amount


## 맞은 자리의 소리·입자: 방어판이 막았으면 쇳소리와 불꽃, 아니면 피.
func hit_fx(pos: Vector3, normal: Vector3, sound := true) -> void:
	var hard := _blocked_last_hit()
	if sound:
		Net.world.sound("hit_metal" if hard else "hit_flesh", pos, 0.0, Net.asking)
	Net.world.burst("chips_metal" if hard else "blood", pos, normal, Net.asking)


## 총알이 머리에 맞았는지: 맞은 높이가 목(머리 뼈 시작점) 위면 머리. 뼈대 모델이 없으면 기본 모양의 머리 구 아래쪽 기준.
func is_head_hit(pos: Vector3) -> bool:
	return pos.y >= head_bottom_y()


func head_bottom_y() -> float:
	if _skel != null and _head_bone >= 0:
		return (_skel.global_transform * _skel.get_bone_global_pose(_head_bone).origin).y
	return _fallback_head_y()


# ---------------------------------------------------------------- 박힌 화살

## 화살이 박힌다: 가까운 뼈에 붙어 함께 움직이고, 쓰러질 때 떨어져 다시 주울 수 있다.
func lodge_arrow(id: String, tip: Transform3D, dur := -1) -> void:
	lodged[id] = int(lodged.get(id, 0)) + 1
	if dur > 0:
		_lodged_wear[id] = _lodged_wear.get(id, []) + [dur]
	Net.foes.lodged(self, id, tip)
	show_lodged(id, tip)


## 박힌 화살의 모습.
func show_lodged(id: String, tip: Transform3D) -> void:
	if _arrow_nodes.size() >= MAX_ARROWS_SEEN:
		return
	var holder: Node3D = visual
	if _skel != null:
		var local := _skel.global_transform.affine_inverse() * tip.origin
		var best := 0
		var best_d := INF
		for b in _skel.get_bone_count():
			var d := _skel.get_bone_global_pose(b).origin.distance_squared_to(local)
			if d < best_d:
				best_d = d
				best = b
		var bone := BoneAttachment3D.new()
		_skel.add_child(bone)
		bone.bone_idx = best
		bone.transform = _skel.get_bone_global_pose(best)
		holder = bone
		_arrow_nodes.append(bone)
	var look := Node3D.new()
	Arrow.add_look(look, id)
	holder.add_child(look)
	look.global_transform = tip.orthonormalized()
	if holder == visual:
		_arrow_nodes.append(look)


func _clear_arrows() -> void:
	lodged.clear()
	_lodged_wear.clear()
	for n in _arrow_nodes:
		if is_instance_valid(n):
			n.queue_free()
	_arrow_nodes.clear()


## 쓰러지면 박혀 있던 화살이 몸 옆에 떨어진다.
func _drop_arrows() -> void:
	var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
	if root != null:
		for id: String in lodged:
			var worn: Array = _lodged_wear.get(id, [])
			var single := ItemDB.has_durability(id)  # 닳는 무기는 하나씩 따로
			for i in (int(lodged[id]) if single else 1):
				root.toss(id, 1 if single else lodged[id], global_position + Vector3.UP * 0.9, Vector3(randf_range(-1, 1), 1.5, randf_range(-1, 1)), int(worn[i]) if i < worn.size() else -1)
	_clear_arrows()


## 박힌 모습은 되살리지 않고 수와 내구도만 저장한다.
func _save_arrows(d: Dictionary) -> void:
	if not lodged.is_empty():
		d["arrows"] = lodged.duplicate()
	if not _lodged_wear.is_empty():
		d["arrow_wear"] = _lodged_wear.duplicate(true)


func _load_arrows(d: Dictionary) -> void:
	var arrows: Variant = d.get("arrows")
	if not arrows is Dictionary:
		return
	var wear: Variant = d.get("arrow_wear")
	for id: String in arrows:
		if Arrow.spec_of(id).is_empty():
			continue
		lodged[id] = maxi(0, int(arrows[id]))
		if wear is Dictionary and wear.get(id) is Array:
			_lodged_wear[id] = (wear[id] as Array).map(func(v: Variant) -> int: return int(v))


# ---------------------------------------------------------------- 쓰러지는 몸

## 가까이서 죽으면 물리 몸으로 쓰러진다(멀거나 자리가 없으면 애니메이션).
func _start_ragdoll() -> bool:
	if _anim == null or not visible or Players.distance(global_position) > Ragdoll.RANGE:
		return false
	_anim.pause()
	visual.position = Vector3.ZERO
	ragdoll = Ragdoll.start(self, _skel, _model_height(), velocity, _hit_pos, _hit_impulse)
	return ragdoll != null


func _drop_ragdoll() -> void:
	if ragdoll != null and is_instance_valid(ragdoll):
		ragdoll.settle()
		ragdoll.queue_free()
	ragdoll = null


# ---------------------------------------------------------------- 움직임

## 움직이는 배 위에 서 있는 동안 배와 함께 옮긴다(d = 이번 프레임에 배가 움직인 변환).
func carry(d: Transform3D) -> void:
	global_transform = d * global_transform
	velocity = d.basis * velocity
	nav.carry(d)


func face(point: Vector3) -> void:
	var d := point - global_position
	d.y = 0.0
	if d.length() > 0.01:
		rotation.y = atan2(-d.x, -d.z)


## velocity대로 한 프레임 움직인다. 낮은 턱은 오르고, 높은 데서 떨어지면 다친다(죽을 수도 있음).
func step_and_slide(speed: float, delta: float) -> void:
	var on_floor := is_on_floor()
	if on_floor and speed > 0.0 and _stall_time >= STALL_BEFORE_STEP:
		# 계단 칸 모서리에 걸쳐 다음 칸 앞면에 끼면 벽에 닿은 것으로 안 잡힌다(닿은 면이 바닥처럼 보임) → 억지로 오른다
		_stall_time = 0.0
		StepUp.try(self, Vector3(velocity.x, 0.0, velocity.z) * delta, STEP_HEIGHT, STEP_FORWARD, true)
	elif on_floor and speed > 0.0 and is_on_wall() and _hit_static_wall():
		# 지난 이동에서 고정된 물체(토대·계단·바위)에 막혔을 때만 낮은 턱을 오른다
		# (좀비끼리 부딪힐 때마다 확인하면 몰려올 때 물리 시간이 30% 늘었음)
		StepUp.try(self, Vector3(velocity.x, 0.0, velocity.z) * delta, STEP_HEIGHT, STEP_FORWARD)
	var fall := -velocity.y
	move_and_slide()
	if not on_floor and fall > SAFE_FALL_SPEED and is_on_floor():
		take_damage((fall - SAFE_FALL_SPEED) * FALL_DAMAGE)
		if is_dead():
			return
	_update_stall(speed, delta)


## 걸으려는데(speed > 0) 건축물에 닿은 채 거의 제자리면 멈춘 시간을 센다.
func _update_stall(speed: float, delta: float) -> void:
	var rv := get_real_velocity()
	if speed > 0.0 and is_on_floor() and Vector2(rv.x, rv.z).length() < speed * 0.2 and _touching_step():
		_stall_time += delta
	else:
		_stall_time = 0.0


## 억지로 오를 만한 것(건축물, 마을·시설의 건물과 소품)에 닿아 있는지.
func _touching_step() -> bool:
	for i in get_slide_collision_count():
		var c := get_slide_collision(i).get_collider()
		if c is StructurePiece or (c is StaticBody3D and c.is_in_group("no_build")):
			return true
	return false


func _hit_static_wall() -> bool:
	for i in get_slide_collision_count():
		var c := get_slide_collision(i)
		if c.get_collider() is StaticBody3D and c.get_normal().y < 0.7:
			return true
	return false

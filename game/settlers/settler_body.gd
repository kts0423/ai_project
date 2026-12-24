## 기지에 사는 생존자의 눈에 보이는 몸: 걷고, 문을 여닫고, 일하는 동작을 하고, 위험하면 싸우거나 숨는다.
## 무엇을 할지는 Settler.steps(SettlerSystem)가 정하고, 여기서는 그 자리로 가서 움직이는 모습만 맡는다.
class_name SettlerBody
extends Creature

const ANIMS := {"idle": "work_idle", "walk": "work_walk", "run": "work_run", "carry": "work_carry", "chop": "work_chop", "low": "work_low", "busy": "work_busy", "hammer": "work_hammer", "lie": "work_lie",
	"aim": "pistol_idle", "aim_walk": "pistol_walk", "swing": "work_chop", "hit": "hit", "death": "death", "wave": "wave", "yes": "yes", "no": "no"}
const HIT_AT := {"chop": 0.47, "hammer": 0.6}
const TURN_SPEED := 7.0
const EYE := 1.5
const LAYER_PLAYER := 4
const ANIM_DISTANCE := 70.0
const SHADOW_DISTANCE := 22.0
const STRIDE := 1.5
const DOOR_STAND := 0.9  # 문에서 이만큼 앞에 서서 연다
const DOOR_FAR := 1.8  # 이만큼 지나갔으면 언제나 다 지난 것
const CLIMB_OUT := 1.95  # 나선 계단·해치 가운데에서 걸어 들어오고 나가는 자리까지
const DOOR_CLEAR := 1.5  # 이 안에 아무도 없으면 닫는다
const DOOR_WALK_SEC := 20.0
const SIGHT := 6.0
const WAY_OUT_SEC := 4.0
const TURNS := ["stairs_u", "stairs_l"]
const CLIMB_RATE := 0.75  # 나선 계단·사다리에서 걷는 속도에 곱함
const DOORS_TRIED := 4  # 문을 고를 때 길을 재 보는 수
const FIND_SEC := 0.5  # 문을 다시 찾아보는 간격(못 찾을 때마다 두 배)
const LIE_HEIGHT := 0.8  # 침대 바닥에서 몸 한가운데까지(매트 윗면 0.66)
const LATE_SEC := 12.0  # 걸어서 걸릴 시간보다 이만큼 늦으면 길이 막힌 것으로 본다
const GIVE_UP_SEC := 10.0
const STUCK_SEC := 0.6
const SIDLE_SEC := 0.8

var sys: SettlerSystem
var who: Settler
var foe: Creature = null
## 시험·점검용
var shots := 0
var warps := 0
var last_warp := ""

var _model: Node3D
var _mesh: MeshInstance3D
var _touch: SettlerTouch
var _box: MeshInstance3D
var _held: Dictionary = {}  # 도구 id → 손에 든 모델
var _flash: OmniLight3D
var _flash_left := 0.0
var _goal := Vector3.ZERO
var _reach := 0.7
var _late := 0.0
var _nearest := 0.0  # 이번 길에서 목표에 가장 가까웠던 거리
var _least_left := INF  # 이번 길에서 가장 적게 남았던 길이
var _walked := false
var _speed := 0.0
var _face := Vector3.INF
var _oneshot := ""
var _phase := 0.0
var _scan_left := 0.0
var _alarm := 0.0
var _hid := 0.0  # 숨어 지낸 시간
var _given_up: Creature = null
var _given_up_left := 0.0
var _hurry := false  # 좀비가 가까워 뛰어간다
var _cool := 0.0
var _step_dist := 0.0
var _door: StructurePiece = null
var _slipped: Array = []  # 끼어서 부딪히지 않기로 한 열린 문짝
var _door_ready := false  # 문 앞에 섰고 열려 있음(이제 지나간다)
var _door_left := 0.0
var _find_left := 0.0
var _find_wait := FIND_SEC
var _way_out := Vector3.INF  # 가구 틈에서 빠져나갈 자리
var _way_left := 0.0
var _straight := false  # 길은 끊겼지만 보이는 자리라 곧장 간다
var _door_side := 1.0  # 문의 어느 쪽에서 가는가(±1)
var _climb: PackedVector3Array = []  # 나선 계단·사다리에서 남은 자리(길찾기 바닥이 없어 정해진 자리를 따라 오르내린다)
var _climb_piece: StructurePiece = null
var _opened_doors: Array[StructurePiece] = []  # 내가 열어 두어서 닫아야 하는 문
var _used_doors: Array[StructurePiece] = []  # 이번 길에 지나온 문
var _anim_accum := 0.0
var _anim_tick := 0
var _left := false
var _checked := Vector3.ZERO  # 걸음이 나아가는지 보려고 적어 둔 자리
var _check_left := STUCK_SEC
var _sidle := 0.0  # 남은 비켜 걷기 시간
var _sidle_dir := 1.0
var _counter: TradeCounter = null
## 거래 창이 상인을 가리지 않고 읽는 값(안전 거점의 상인인가)
var outpost := false

## 지금 서 있는 사람들(좀비가 먹잇감을 고를 때 훑는다)
static var everyone: Array[SettlerBody] = []


func _init() -> void:
	var v := Node3D.new()
	v.name = "Visual"
	add_child(v)
	var col := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.32
	cap.height = 1.75
	col.shape = cap
	col.position.y = 0.875
	add_child(col)


func setup(p_sys: SettlerSystem, p_who: Settler) -> void:
	sys = p_sys
	who = p_who
	type_id = "settler"
	name = "Settler_%s" % who.key.validate_node_name()
	nav.waypoint_distance = 0.15
	max_health = SettlerDB.num("health", "max")
	health = who.health


func _ready() -> void:
	super()
	add_to_group("settlers")
	everyone.append(self)
	collision_layer = LAYER_BODY
	collision_mask = LAYER_WORLD | LAYER_STRUCTURE  # 사람끼리는 비켜 지나간 것으로 친다(좁은 집에서 길을 막지 않게)
	var p := _get_player()
	if p is PhysicsBody3D:
		(p as PhysicsBody3D).add_collision_exception_with(self)
	_touch = SettlerTouch.new(self)
	add_child(_touch)
	_build_model()


func _exit_tree() -> void:
	everyone.erase(self)


## 몸을 거둔다(하던 일은 Settler에 남는다).
func leave() -> void:
	_left = true
	everyone.erase(self)
	collision_layer = 0
	_touch.collision_layer = 0
	_mind_doors(true)
	set_physics_process(false)


func _build_model() -> void:
	var ch := SurvivorDB.character(who.character)
	var m := People.make(str(ch.get("model", "")), float(ch.get("height", 1.8)))
	if m.is_empty():
		return
	_model = m["root"]
	visual.add_child(_model)
	_mesh = m["mesh"]
	_anim = m["player"]
	_skel = m["skeleton"]
	_head_bone = _skel.find_bone("Head")
	_box = FacilityNodes.box_mesh(Vector3(0.38, 0.28, 0.3), Vector3(0, 1.08, -0.42), SurfaceMaterials.get_material("planks"))
	_box.visible = false
	visual.add_child(_box)
	_flash = OmniLight3D.new()
	_flash.light_color = Color(1.0, 0.8, 0.45)
	_flash.light_energy = 3.0
	_flash.omni_range = 4.0
	_flash.visible = false
	_flash.position = Vector3(0, 1.4, -0.7)
	add_child(_flash)
	_play("idle", 0.0)


# ---------------------------------------------------------------- Creature

func is_active() -> bool:
	return not _left


func is_dead() -> bool:
	return who.is_down()


## 침대에 누워 있거나 쓰러졌으면 노리지 않는다.
func is_target() -> bool:
	return is_inside_tree() and not _left and not who.is_down() and not who.asleep


func is_threat() -> bool:
	return false


## 플레이어가 잘못 때리거나 쏜 것은 다치지 않는다.
func take_damage(amount: float, source: Node3D = null, pierce := 0.0) -> float:
	if source is Player or who.asleep:
		return 0.0
	health = who.health
	var done := super(amount, source, pierce)
	if not who.is_down():
		who.health = maxf(1.0, health)
	return done


## 좀비가 물 때 부른다(사람과 같은 이름).
func apply_damage(amount: float, _bleed := false, _infect := false, _hit := "") -> void:
	take_damage(amount)


func _on_wounded(_amount: float, _source: Node3D) -> void:
	_alarm = SettlerDB.num("danger", "calm_sec")
	if _oneshot == "":
		_start_oneshot("hit")


func _die() -> void:
	_climb = []
	_climb_piece = null
	_door = null
	_stop_walking()
	foe = null
	_oneshot = ""
	_start_oneshot("death")
	sys.knock_down(who)


# ---------------------------------------------------------------- 말 걸기

func get_interaction_prompt() -> String:
	return L.t("[E] %s · %s") % [who.full_name(), sys.status_text(who)]


func interact(player: Node) -> void:
	GameCommands.people.request_settler(player, self)


func on_talk() -> void:
	if not who.asleep and not who.is_down() and not who.working and foe == null:
		_start_oneshot("wave")


## 거래 창구(마을에 있을 때와 같은 물건, 같은 하루 횟수).
func counter() -> TradeCounter:
	if _counter == null:
		_counter = TradeCounter.new()
		_counter.attach(who.key, offers(), get_tree().get_first_node_in_group(SurvivorRegistry.GROUP) as SurvivorRegistry)
	return _counter


func offers() -> Array:
	return SurvivorDB.role(who.role).get("offers", [])


func trade(inv: Inventory, i: int) -> String:
	var why := counter().trade(inv, i)
	_start_oneshot("yes" if why == "" else "no")
	return why


func panel_info(inv: Inventory) -> Dictionary:
	counter().restock_if_new_day()
	return {"title": who.full_name(), "note": "", "actions": counter().rows(inv)}


# ---------------------------------------------------------------- 걷기

## 걸음의 자리에 닿았는가. 아니면 그쪽으로 걷는다(매 프레임 SettlerSystem이 부른다).
func has_reached(st: Dictionary) -> bool:
	if _oneshot in ["wave", "death"]:
		return false
	if is_near(st):
		_stop_walking()
		return true
	_walk_to(st["at"], float(SettlerDB.cfg()["run_speed" if _hurry else "walk_speed"]), float(st["reach"]))
	return false


func is_near(st: Dictionary) -> bool:
	var to: Vector3 = st["at"] - global_position
	var reach := float(st["reach"])
	return Vector2(to.x, to.z).length() <= reach and absf(to.y) < (4.5 if st.get("high", false) else 1.8)


func _walk_to(at: Vector3, speed: float, reach := 0.7) -> void:
	_reach = reach
	if at.distance_to(_goal) > 0.3 or not _walked:
		_goal = at
		_nearest = global_position.distance_to(at)
		_least_left = INF
		_door = null
		_used_doors.clear()
		_straight = false
		if _way_out != Vector3.INF or _climb_piece != null and _climb.is_empty():
			_climb = []
			_climb_piece = null
		_way_out = Vector3.INF
		_find_left = 0.0
		_find_wait = FIND_SEC
		_late = -(global_position.distance_to(at) * 1.8 / speed + LATE_SEC)
	_walked = true
	_speed = speed
	nav.set_target(at)


## 길이 목표에 닿는 데까지 이어지지 않는가. 나무나 바위는 발치에 길찾기 바닥이 없으니 손이 닿는 곳까지면 된다.
func _is_cut() -> bool:
	if not nav.falls_short():
		return false
	var end := nav.path[-1]
	return Vector2(end.x - _goal.x, end.z - _goal.z).length() > _reach or absf(end.y - _goal.y) > 1.8


func _stop_walking() -> void:
	_door = null  # 문간에서 싸우거나 멈추면 문을 붙들고 있지 않는다
	_walked = false
	_speed = 0.0


## 제자리에 바로 선다(막힌 길, 잠에서 깬 뒤, 처음 세울 때). 가장 가까운 걸을 수 있는 자리를 쓴다.
func snap_to(at: Vector3) -> void:
	var map := get_world_3d().navigation_map
	var on := at
	if NavigationServer3D.map_get_iteration_id(map) > 0:
		on = NavigationServer3D.map_get_closest_point(map, at)
		if on.distance_to(at) > 4.0:
			on = at
	var q := PhysicsRayQueryParameters3D.create(on + Vector3.UP * 0.4, on + Vector3.DOWN * 1.5, LAYER_WORLD | LAYER_STRUCTURE)
	var floor_hit := get_world_3d().direct_space_state.intersect_ray(q)  # 길찾기 바닥은 실제 바닥보다 조금 떠 있다
	global_position = (floor_hit["position"] if not floor_hit.is_empty() else on) + Vector3.UP * 0.05
	velocity = Vector3.ZERO
	who.pos = global_position
	nav.reset()
	_climb = []
	_climb_piece = null
	_stop_walking()


## 길이 닫힌 문에서 끊겼으면 가장 알맞은 문으로 간다. 이번 길에 이미 지나온 문은 고르지 않는다.
## 두 쪽 가운데 한쪽만 걸어갈 수 있는 문이라야 지금 길을 이어 준다.
func _find_door() -> void:
	var cost := {}
	for p: StructurePiece in sys.buildings().pieces.values():
		if not p.is_door() or p.has_ladder() or _used_doors.has(p):
			continue
		var c := door_center(p)
		if c.distance_to(global_position) < 30.0:
			cost[p] = c.distance_to(global_position) + c.distance_to(_goal)
	var near := cost.keys()
	near.sort_custom(func(a: StructurePiece, b: StructurePiece) -> bool: return cost[a] < cost[b])
	for p: StructurePiece in near.slice(0, DOORS_TRIED):
		var front := _can_reach(_door_front(p, 1.0))
		if front != _can_reach(_door_front(p, -1.0)):
			_door = p
			_door_ready = false
			_door_side = 1.0 if front else -1.0
			_door_left = DOOR_WALK_SEC
			_late = minf(_late, -DOOR_WALK_SEC)  # 돌아가는 만큼 더 기다린다
			return
	_used_doors.clear()  # 남은 문이 없으면 다음에는 지나온 문도 다시 본다


## 가구와 벽 사이의 외딴 길찾기 조각에 들어서 있으면(길이 발밑에서 끝남) 둘레와 이어진 가까운 자리로 곧장 빠져나간다.
func _find_way_out() -> bool:
	var end := nav.path[-1]
	if Vector2(end.x - global_position.x, end.z - global_position.z).length() > 1.0:
		return false
	var widest := sys.room_at(global_position)
	if widest >= SettlerSystem.ROOMY:
		return false
	widest += 0.7  # 이만큼은 더 넓어야 옮길 만하다
	var map := get_world_3d().navigation_map
	for r: float in [0.8, 1.3, 1.8, 2.4, 3.0]:
		for i in 24:  # 침대 사이 틈은 좁아서 촘촘히 봐야 빠지는 쪽이 보인다
			var at := global_position + Vector3.FORWARD.rotated(Vector3.UP, i * TAU / 24.0) * r
			var on := NavigationServer3D.map_get_closest_point(map, at)
			if Vector2(on.x - at.x, on.z - at.z).length() < 0.3 and absf(on.y - at.y) < 1.2 and _in_sight(at):
				var room := sys.room_at(on)
				if room > widest:
					widest = room
					_way_out = at
					_way_left = WAY_OUT_SEC
		if _way_out != Vector3.INF:
			return true
	return false


static func _door_front(p: StructurePiece, side: float) -> Vector3:
	return door_center(p) + p.global_transform.basis.z.normalized() * side * DOOR_STAND


func _can_reach(at: Vector3) -> bool:
	if _in_sight(at):
		return true
	var path := NavigationServer3D.map_get_path(get_world_3d().navigation_map, global_position, at, true)
	if path.is_empty():
		return false
	var end := path[-1]
	return Vector2(end.x - at.x, end.z - at.z).length() < 0.5 and absf(end.y - at.y) < 1.5


## 가구 사이 좁은 틈은 길찾기 바닥이 끊겨 있어도, 가까이 훤히 보이면 곧장 갈 수 있다.
func _in_sight(at: Vector3) -> bool:
	if at.distance_to(global_position) > SIGHT or absf(at.y - global_position.y) > 1.0:
		return false
	for up: float in [0.4, 1.1]:  # 침대처럼 낮은 가구 너머도 막힌 것
		var q := PhysicsRayQueryParameters3D.create(global_position + Vector3.UP * up, Vector3(at.x, global_position.y + up, at.z), LAYER_WORLD | LAYER_STRUCTURE)
		if not get_world_3d().direct_space_state.intersect_ray(q).is_empty():
			return false
	return true


static func door_center(p: StructurePiece) -> Vector3:
	return p.global_position if p.type in ["double_door", "garage_door", "outer_gate"] else p.global_transform * Vector3(PieceShapes.DOOR_W * 0.5, 0, 0)


## 다른 층으로 가야 하는데 길이 끊겼으면 가까운 나선 계단이나 사다리로 간다. 거기까지 걸어왔으면 오르내리기 시작한다.
## near > 0이면 그 안에 들머리가 있는 꺾이는 계단만 본다: 길찾기는 두 줄 사이의 틈을 질러가라고 해서 걸리거나 떨어진다.
func _find_climb(near := 0.0) -> bool:
	if absf(_goal.y - global_position.y) < 1.8:
		return false
	var up := _goal.y > global_position.y
	var best := PackedVector3Array()
	var cost := 60.0
	for p: StructurePiece in sys.buildings().pieces.values():
		if not (p.type in TURNS or near == 0.0 and (p.type == "stairs_spiral" or p.has_ladder())) or _used_doors.has(p) or p.global_position.distance_to(global_position) > (30.0 if near == 0.0 else 5.0):
			continue
		for way in climb_ways(p):
			if not up:
				way.reverse()
			var k := way[0].distance_to(global_position) + way[-1].distance_to(_goal)
			if near > 0.0 and way[0].distance_to(global_position) > near:
				continue
			if k < cost and absf(way[0].y - global_position.y) < 1.5 and _can_reach(way[0]):
				cost = k
				best = way
				_climb_piece = p
	if best.is_empty():
		return false
	_way_out = best[0]
	_way_left = best[0].distance_to(global_position) * 2.0 / _speed + 2.0
	_climb = best
	_late = minf(_late, -_way_left - LATE_SEC)
	return true


## 이 부품으로 오르는 길들: 아래에서 위까지 디딜 자리(월드 좌표).
static func climb_ways(p: StructurePiece) -> Array[PackedVector3Array]:
	var out: Array[PackedVector3Array] = []
	var xf := p.global_transform
	if p.type == "stairs_spiral":
		var way := PackedVector3Array([Vector3(0, 0, CLIMB_OUT)])
		for i in PieceShapes.STAIR_STEPS:
			var v := Vector2.from_angle(PI * 1.5 + (i + 0.5) * TAU / PieceShapes.STAIR_STEPS) * 0.85
			way.append(PieceShapes.flat() * Vector3(v.x, v.y, (i + 1) * PieceShapes.H / PieceShapes.STAIR_STEPS))
		way.append(Vector3(0, PieceShapes.H, CLIMB_OUT))
		out.append(xf * way)
		return out
	if p.type in TURNS:
		var x := (PieceShapes.G - PieceShapes.FLIGHT_W) * 0.5  # 한 줄의 가운데
		var half := PieceShapes.STAIR_STEPS / 2
		var run := (PieceShapes.G - PieceShapes.FLIGHT_W) / half
		var rise := PieceShapes.H / PieceShapes.STAIR_STEPS
		var from := PieceShapes.FLIGHT_W - PieceShapes.G * 0.5
		var way := PackedVector3Array([Vector3(-x, 0, CLIMB_OUT)])
		for i in half:
			way.append(Vector3(-x, (i + 1) * rise, PieceShapes.G * 0.5 - (i + 0.5) * run))
		way.append(Vector3(-x, half * rise, -x))
		if p.type == "stairs_u":
			way.append(Vector3(x, half * rise, -x))
		for i in half:
			var y := (half + i + 1) * rise
			way.append(Vector3(x, y, from + (i + 0.5) * run) if p.type == "stairs_u" else Vector3(from + (i + 0.5) * run, y, -x))
		way.append(Vector3(x, PieceShapes.H, CLIMB_OUT) if p.type == "stairs_u" else Vector3(CLIMB_OUT, PieceShapes.H, -x))
		out.append(xf * way)
		return out
	for i in 4:  # 해치: 사다리 앞에서 곧장 올라가 네 쪽 가운데 하나로 나간다
		var side := Vector3(0, 0, CLIMB_OUT).rotated(Vector3.UP, i * PI * 0.5)
		out.append(xf * PackedVector3Array([Vector3(0, -PieceShapes.H, 0.5), Vector3(0, -PieceShapes.H, -0.1), Vector3(0, 0, -0.1), side]))
	return out


## 오르내리는 중이면 한 걸음 옮기고 true. 부품이 사라지면 그만둔다(떨어진다).
func _climb_on(delta: float) -> bool:
	if _climb.is_empty() or _way_out != Vector3.INF:
		return false
	if not is_instance_valid(_climb_piece) or not _climb_piece.is_inside_tree():
		_climb = []
		return false
	if _climb_piece.has_ladder() and not _climb_piece.is_open:
		_move_door(true, _climb_piece)
	if _climb_piece.has_ladder() and not _opened_doors.has(_climb_piece):
		_opened_doors.append(_climb_piece)
	velocity = Vector3.ZERO
	var before := global_position
	var speed := maxf(_speed, float(SettlerDB.cfg()["walk_speed"])) * CLIMB_RATE
	global_position = before.move_toward(_climb[0], speed * delta)
	if global_position.distance_to(_climb[0]) < 0.02:
		_climb.remove_at(0)
		if _climb.is_empty():
			_used_doors.append(_climb_piece)
			_climb_piece = null
			_find_left = FIND_SEC
			_late = minf(_late, -LATE_SEC)
			nav.reset()
	var step := global_position - before
	if Vector2(step.x, step.z).length() > 0.001:
		rotation.y = rotate_toward(rotation.y, atan2(-step.x, -step.z), TURN_SPEED * delta)
	_animate(delta, speed)
	return true


## 문 앞에 서서 열고, 곧장 지나간 뒤 놓아 준다(닫는 일은 _mind_doors). 이번 프레임에 걸을 방향을 돌려준다.
func _through_door(delta: float) -> Vector3:
	_door_left -= delta
	if not is_instance_valid(_door) or not _door.is_inside_tree() or _door_left <= 0.0:
		if is_instance_valid(_door):
			_used_doors.append(_door)
		_door = null
		return Vector3.ZERO
	var c := door_center(_door)
	var out := _door.global_transform.basis.z.normalized()
	var off := (global_position - c).dot(out)
	var before := _door_front(_door, _door_side)
	if not _door.is_open or not _door_ready:
		var to := before - global_position
		to.y = 0.0
		if to.length() > 0.45:
			nav.set_target(before)
			var step := nav.next_position(global_position, delta) - global_position
			step.y = 0.0
			return to if nav.finished or nav.falls_short() and _in_sight(before) else step
		if not _door.is_open:
			_move_door(true)
			_opened_doors.append(_door)  # 이미 열려 있던 문은 그대로 둔다
		_door_ready = true
		_door_left = 6.0
	if off * _door_side < -DOOR_STAND * 0.8 and _is_past(c, out) or off * _door_side < -DOOR_FAR:
		_used_doors.append(_door)
		_door = null
		_find_left = FIND_SEC
		_find_wait = FIND_SEC
		nav.reset()
		return Vector3.ZERO
	var ahead := c - out * _door_side * (DOOR_FAR + 0.3) - global_position
	if off * _door_side > 0.1:  # 문틀에 걸리지 않게 먼저 문간 한가운데로
		ahead = c - global_position
	ahead.y = 0.0
	return ahead


## 문을 다 지났는가: 가장 가까운 길찾기 바닥도 문 너머여야 한다. 문 밖이 바로 계단이면 문 안쪽 바닥이 더 가까워 길이 도로 안으로 잡힌다.
func _is_past(c: Vector3, out: Vector3) -> bool:
	var on := NavigationServer3D.map_get_closest_point(get_world_3d().navigation_map, global_position)
	return (on - c).dot(out) * _door_side < -0.2


## 연 문은 문간이 비면 닫는다.
func _mind_doors(all := false) -> void:
	_mind_slipped()
	for p: StructurePiece in _opened_doors.duplicate():
		if not is_instance_valid(p) or not p.is_inside_tree() or not p.is_open:
			_opened_doors.erase(p)
		elif p != _door and p != _climb_piece or all:
			var c := door_center(p)
			var who_near: Array[Node3D] = [sys.player()]
			who_near.append_array(everyone)
			if all or not who_near.any(func(n: Node3D) -> bool: return n != null and n.global_position.distance_to(c) < DOOR_CLEAR):
				_opened_doors.erase(p)
				_move_door(false, p)


func _move_door(open: bool, p := _door) -> void:
	p.set_open(open, global_position)
	EventBus.noise_emitted.emit(p.global_position, 3.0)
	Sfx.play(p.door_sound(), p.global_position + Vector3.UP)


# ---------------------------------------------------------------- 위험

func is_busy_with_danger() -> bool:
	return foe != null or _alarm > 0.0


func _scan() -> void:
	foe = null
	who.hiding = false
	if who.is_down():
		return
	var d: Dictionary = SettlerDB.cfg()["danger"]
	var g: Dictionary = SettlerDB.cfg()["guard"]
	var on_watch := who.job == "guard" and not who.asleep and not who.weary
	var shoots := on_watch and who.rounds > 0
	var reload := on_watch and not shoots and _has_ammo()
	var near: Creature = null
	var near_d := float(g["range"]) if shoots else float(d["flee"])
	for n in get_tree().get_nodes_in_group("zombies"):
		var z := n as Zombie
		if z == null or not z.is_active() or z.is_dead():
			continue
		var k := z.global_position.distance_to(global_position)
		if z == _given_up and _given_up_left > 0.0 and k > float(d["melee_range"]):
			continue
		if k < near_d and (shoots or k < float(d["flee_calm"]) or z.state in [Zombie.State.CHASE, Zombie.State.ATTACK]) and _clear_shot(z):  # 벽 너머에 붙은 것과는 싸우지 않는다
			near = z
			near_d = k
	for a in Animal.everyone:
		if a.is_predator() and a.state == Animal.State.HUNT and not a.is_dead():
			var k := a.global_position.distance_to(global_position)
			if k < near_d and _clear_shot(a):
				near = a
				near_d = k
	var rd := get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var raid := rd != null and rd.active and not on_watch
	if near != null and (shoots or _stands_ground(near, near_d, on_watch and not reload)):
		foe = near
	_hurry = near != null
	if reload:  # 빈 총으로 버티지 않고 보관함으로 탄을 가지러 간다
		_alarm = 0.0
		if near != null and not who.steps.any(func(st: Dictionary) -> bool: return str(st.get("do", "")) == "load"):
			who.clear_steps()
	elif (near != null or raid) and foe == null and not who.asleep:
		_alarm = float(d["calm_sec"])
	elif _alarm > 0.0 and _hid < float(d["hide_max"]) and _is_besieged(float(d["flee"])):
		_alarm = float(d["calm_sec"])  # 집 둘레를 떠나지 않은 동안은 나갔다 들어오기를 되풀이하지 않는다
	who.hiding = _alarm > 0.0 and foe == null


func _is_besieged(r: float) -> bool:
	return get_tree().get_nodes_in_group("zombies").any(func(n: Node) -> bool: return n is Zombie and n.is_active() and not n.is_dead() and n.state in [Zombie.State.CHASE, Zombie.State.ATTACK] and n.global_position.distance_to(who.home) < r)


## 가까이 온 것과 맞서 싸우는가. 여럿이 몰려오거나 몸이 약하면 달아나고(침대 곁까지 몰리면 싸운다), 혼자 온 약한 좀비는 일꾼도 쫓아낸다.
func _stands_ground(z: Creature, far: float, on_watch: bool) -> bool:
	var d: Dictionary = SettlerDB.cfg()["danger"]
	var close := far <= float(d["melee_range"])
	if close and is_near(sys.bed_step(who)):
		return true
	var crowd := 0
	for n in get_tree().get_nodes_in_group("zombies"):
		var other := n as Zombie
		if other != null and other.is_active() and not other.is_dead() and other.state in [Zombie.State.CHASE, Zombie.State.ATTACK] and other.global_position.distance_to(global_position) < float(d["crowd_range"]):
			crowd += 1
	if crowd > (2 if on_watch else 1) or who.weary or z is Zombie and (z as Zombie).special_kind() == "explode":
		return false
	return close or far < float(d["crowd_range"]) and (on_watch or z is Zombie and z.max_health <= float(d["brave"]))


func _has_ammo() -> bool:
	return SettlerJobs.stock(sys.stores_of(who), str(SettlerDB.cfg()["guard"]["ammo"])) > 0


func _clear_shot(z: Creature) -> bool:
	var q := PhysicsRayQueryParameters3D.create(global_position + Vector3.UP * EYE, z.global_position + Vector3.UP * z.aim_height(), LAYER_WORLD | LAYER_PLAYER | LAYER_STRUCTURE)
	return get_world_3d().direct_space_state.intersect_ray(q).is_empty()


func _fight(_delta: float) -> void:
	if not is_instance_valid(foe) or foe.is_dead() or not foe.is_active():
		foe = null
		return
	_face = foe.global_position
	var far := foe.global_position.distance_to(global_position)
	var d: Dictionary = SettlerDB.cfg()["danger"]
	var g: Dictionary = SettlerDB.cfg()["guard"]
	if who.job == "guard" and who.rounds > 0:
		_stop_walking()
		if _cool <= 0.0 and _facing(foe.global_position) < 0.35 and _clear_shot(foe):
			_shoot(g)
	elif far > float(d["melee_range"]):
		_walk_to(foe.global_position, float(SettlerDB.cfg()["run_speed"]) * 0.7)
	else:
		_stop_walking()
		if _cool <= 0.0:
			_cool = float(d["melee_cooldown"])
			_start_oneshot("swing")
			Sfx.play("swing", global_position + Vector3.UP * 1.3)
			var from := (global_position - foe.global_position).normalized()
			foe.take_damage(float(d["melee_damage"]), self)
			foe.hit_fx(foe.global_position + Vector3.UP * 1.2, from)


func _shoot(g: Dictionary) -> void:
	_cool = float(g["cooldown"])
	who.rounds -= 1
	shots += 1
	var muzzle := global_position + Vector3.UP * EYE
	var aim := foe.global_position + Vector3.UP * foe.aim_height()
	Sfx.play("pistol_shot", muzzle)
	foe.take_damage(float(g["damage"]), self)
	foe.hit_fx(aim, (muzzle - aim).normalized(), false)
	_flash.visible = true
	_flash_left = 0.06
	EventBus.noise_emitted.emit(global_position, float(g["noise"]))


func _facing(at: Vector3) -> float:
	var to := at - global_position
	return absf(angle_difference(rotation.y, atan2(-to.x, -to.z)))


# ---------------------------------------------------------------- 매 프레임

func _physics_process(delta: float) -> void:
	_cool = maxf(0.0, _cool - delta)
	_alarm = maxf(0.0, _alarm - delta)
	_hid = _hid + delta if _alarm > 0.0 else 0.0
	_given_up_left -= delta
	if _flash_left > 0.0:
		_flash_left -= delta
		if _flash_left <= 0.0:
			_flash.visible = false
	_mind_doors()
	_scan_left -= delta
	if _scan_left <= 0.0:
		_scan_left = SettlerDB.num("danger", "scan")
		_scan()
	_face = Vector3.INF
	if not who.is_here():
		return
	if who.is_down():
		_lie_down(delta)
		return
	if foe != null:
		_fight(delta)
	elif _alarm > 0.0:
		var bed := sys.bed_step(who)
		if is_near(bed):
			_stop_walking()
		else:
			_walk_to(bed["at"], float(SettlerDB.cfg()["run_speed"]))
	elif who.working:
		_stop_walking()
	elif who.steps.is_empty():
		_stop_walking()
	_move(delta)
	who.pos = global_position


func _lie_down(delta: float) -> void:
	_speed = 0.0
	var fell := SettlerDB.num("health", "down_sec") - who.down_left
	if fell > SettlerDB.num("health", "lie_sec") and _oneshot == "death":
		_oneshot = ""
		snap_to(sys.bed_step(who)["at"])
	_fall(delta)
	_animate(delta, 0.0)


func _fall(delta: float) -> void:
	velocity.x = 0.0
	velocity.z = 0.0
	if not is_on_floor():
		velocity.y -= _gravity * delta
		move_and_slide()


func _move(delta: float) -> void:
	if _climb_on(delta):
		return
	var dir := Vector3.ZERO
	var speed := _speed if _oneshot in ["", "swing"] else 0.0
	if speed > 0.0:
		_late += delta
		var left := INF if _is_cut() else nav.remaining(global_position)
		if global_position.distance_to(_goal) < _nearest - 0.5 or left < _least_left - 0.5:
			_nearest = minf(_nearest, global_position.distance_to(_goal))
			_least_left = minf(_least_left, left)
			_late = minf(_late, -LATE_SEC)  # 가까워지고 있으면 기다린다
		if _door != null:
			dir = _through_door(delta)
		if _door == null:
			var climbing := _way_out != Vector3.INF and not _climb.is_empty()  # 계단·사다리 앞까지는 길을 따라간다
			nav.set_target(_way_out if climbing else _goal)
			dir = nav.next_position(global_position, delta) - global_position
			dir.y = 0.0
			_find_left -= delta
			if _find_left <= 0.0 and _way_out == Vector3.INF and _is_cut():
				_find_left = _find_wait
				_find_wait = minf(_find_wait * 2.0, 8.0)
				_straight = _in_sight(_goal)
				if not _straight:
					if _find_way_out():
						_find_wait = FIND_SEC
					elif not _find_climb():
						_find_door()
			elif _way_out == Vector3.INF and _find_left <= 0.0:
				_find_left = 0.25
				_find_climb(1.6)
			if _way_out != Vector3.INF:
				_way_left -= delta
				if not climbing or Vector2(_way_out.x - global_position.x, _way_out.z - global_position.z).length() < 0.6:
					dir = _way_out - global_position
					dir.y = 0.0
				var there := Vector2(_way_out.x - global_position.x, _way_out.z - global_position.z).length() < 0.25
				if there or _way_left <= 0.0:
					if not there:
						_climb = []
						_climb_piece = null
					_way_out = Vector3.INF
					_find_left = 0.0
					nav.reset()
			elif _straight:
				dir = _goal - global_position
				dir.y = 0.0
			elif nav.finished and dir.length() < 0.35:
				dir = _goal - global_position  # 길이 끝난 곳에서 조금 남은 거리는 곧장
				dir.y = 0.0
		dir = _around(dir.normalized(), delta) if dir.length() > 0.05 else Vector3.ZERO
		if _late > 0.0:
			_skip_ahead()
			return
	velocity.x = dir.x * speed
	velocity.z = dir.z * speed
	var look := dir
	if _face != Vector3.INF:
		look = _face - global_position
	elif speed == 0.0 and not who.steps.is_empty():
		look = who.step().get("look", who.step()["at"]) - global_position
	look.y = 0.0
	if look.length() > 0.1:
		rotation.y = rotate_toward(rotation.y, atan2(-look.x, -look.z), TURN_SPEED * delta)
	var moving := speed if dir != Vector3.ZERO else 0.0
	_animate(delta, moving)
	_step_dist += moving * delta
	if _step_dist > STRIDE:
		_step_dist = 0.0
		Sfx.play("step", global_position)
	if not is_on_floor():
		velocity.y -= _gravity * delta
	elif moving == 0.0 and velocity.y <= 0.0:
		return
	step_and_slide(moving, delta)


## 상자 모서리 같은 데 걸려 나아가지 못하면 잠깐 옆으로 비켜 걷는다. 그래도 막히면 다음에는 반대쪽으로.
func _around(dir: Vector3, delta: float) -> Vector3:
	_check_left -= delta
	if _check_left <= 0.0:
		_check_left = STUCK_SEC
		if _sidle <= 0.0 and _checked.distance_to(global_position) < 0.15:
			_sidle = SIDLE_SEC
			_sidle_dir = -_sidle_dir
			_slip_past_leaf()
		_checked = global_position
	if _sidle <= 0.0:
		return dir
	_sidle -= delta
	return (dir * 0.25 + dir.cross(Vector3.UP) * _sidle_dir).normalized()


## 밖으로 열린 문짝과 계단 난간·벽 사이에 끼었으면 그 문짝은 닫힐 때까지 비켜 준 것으로 본다.
## 길찾기 바닥은 문짝 너머에 있어 길이 문짝을 뚫고 시작한다.
func _slip_past_leaf() -> void:
	for i in get_slide_collision_count():
		var p := get_slide_collision(i).get_collider() as StructurePiece
		if p != null and p.is_door() and p.is_open and not _slipped.has(p):
			_slipped.append(p)
			add_collision_exception_with(p)


func _mind_slipped() -> void:
	for p: Variant in _slipped.duplicate():
		if not is_instance_valid(p):
			_slipped.erase(p)
		elif not p.is_open:
			_slipped.erase(p)
			remove_collision_exception_with(p)


## 너무 오래 못 갔다(길이 막힘): 플레이어가 보고 있지 않으면 바로 그 자리에 선다. 보고 있으면 조금 더 기다린다.
func _skip_ahead() -> void:
	if foe != null:  # 쫓아가던 것에 닿지 못했다: 한동안 상관하지 않는다
		_given_up = foe
		_given_up_left = GIVE_UP_SEC
		foe = null
		_stop_walking()
		return
	if _late < 20.0 and _is_watched():
		velocity = Vector3(0, velocity.y, 0)
		_animate(get_physics_process_delta_time(), 0.0)
		return
	warps += 1
	last_warp = trace()
	_door = null
	snap_to(_goal)
	_late = 0.0


## 어디서 어디로 가려다 막혔는지 한 줄(점검용).
func trace() -> String:
	var at := {"at": global_position.snappedf(0.01), "goal": _goal.snappedf(0.01), "path": "%d/%d" % [nav.index, nav.path.size()], "find": snappedf(_find_left, 0.1)}
	if nav.has_path():
		at["path_end"] = nav.path[-1].snappedf(0.01)
	if _is_cut():
		at["cut"] = true
	if is_instance_valid(_door):
		at["door"] = door_center(_door).snappedf(0.1)
	if _straight:
		at["straight"] = true
	if _way_out != Vector3.INF:
		at["way_out"] = _way_out
	return str(at)


func _is_watched() -> bool:
	var cam := get_viewport().get_camera_3d()
	if cam == null:
		return false
	return cam.global_position.distance_to(global_position) < 40.0 and (cam.is_position_in_frustum(global_position + Vector3.UP) or cam.is_position_in_frustum(_goal + Vector3.UP))


func _touching_step() -> bool:
	return _hit_static_wall() or super()


# ---------------------------------------------------------------- 모습

func _play(action: String, blend := 0.2) -> void:
	if _anim != null and (String(_anim.current_animation) != str(ANIMS[action]) or not _anim.is_playing()):
		_anim.play(ANIMS[action], blend)


func _start_oneshot(action: String) -> void:
	if _anim == null:
		return
	_oneshot = action
	_anim.stop(true)
	_anim.speed_scale = 1.0
	_anim.play(ANIMS[action], 0.12)


func current_action() -> String:
	return String(_anim.current_animation) if _anim != null else ""


## 지금 보일 동작.
func _pose(speed: float) -> String:
	if who.is_down() or who.asleep:
		return "lie"
	var armed := who.job == "guard" and who.rounds > 0
	if speed > 2.6:
		return "run"
	if speed > 0.1:
		return "carry" if not who.carry.is_empty() else "walk"
	if foe != null:
		return "aim" if armed else "idle"
	if who.hiding:
		return "low"
	return str(who.step().get("act", "idle")) if who.working else "idle"


func _animate(delta: float, speed: float) -> void:
	if _anim == null:
		return
	var cam := get_viewport().get_camera_3d()
	var far := cam.global_position.distance_to(global_position) if cam != null else 0.0
	_anim_accum += delta
	_anim_tick += 1
	if far > ANIM_DISTANCE or (_anim_tick + int(get_instance_id() % 4)) % (1 if far < 18.0 else (2 if far < 40.0 else 4)) != 0:
		return
	var dt := _anim_accum
	_anim_accum = 0.0
	_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if far < SHADOW_DISTANCE else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if _oneshot != "":
		if _anim.is_playing() or _oneshot == "death":
			_anim.advance(dt)
			return
		_oneshot = ""
	var pose := _pose(speed)
	_play(pose)
	_anim.speed_scale = 1.0
	if pose in ["walk", "carry"]:
		_anim.speed_scale = clampf(speed / float(SettlerDB.cfg()["walk_ref"]), 0.6, 1.6)
	elif pose == "run":
		_anim.speed_scale = clampf(speed / float(SettlerDB.cfg()["run_ref"]), 0.7, 1.4)
	_anim.advance(dt)
	_beat(pose)
	_show_in_hand(pose)
	_place_visual(pose)


## 도끼나 망치가 닿는 순간의 소리와 부스러기.
func _beat(pose: String) -> void:
	if not HIT_AT.has(pose):
		_phase = 0.0
		return
	var now := _anim.current_animation_position / maxf(_anim.current_animation_length, 0.01)
	if _phase < HIT_AT[pose] and now >= HIT_AT[pose]:
		var stone := str(who.step().get("tool", "")).contains("pickaxe")
		var at := global_position - global_transform.basis.z * 1.1 + Vector3.UP * 1.0
		Sfx.play("hit_stone" if stone else "hit_wood", at)
		Fx.burst("chips_stone" if stone else "chips_wood", at, global_transform.basis.z)
	_phase = now


func _show_in_hand(pose: String) -> void:
	var item := ""
	if pose in ["chop", "hammer"]:
		item = str(who.step().get("tool", ""))
	elif pose in ["aim", "aim_walk"]:
		item = "pistol"
	if item != "" and not _held.has(item):
		_held[item] = People.give(_skel, item, "pistol" if item == "pistol" else "tool")
	for id: String in _held:
		if _held[id] != null:
			(_held[id] as Node3D).visible = id == item
	_box.visible = pose == "carry"


## 누울 때는 몸을 침대 위로 눕힌다(충돌 몸은 침대 곁에 그대로).
func _place_visual(pose: String) -> void:
	var bed := sys.piece(who.bed_id)
	if pose != "lie" or bed == null:
		visual.transform = Transform3D.IDENTITY
		_touch.global_transform = Transform3D(Basis.IDENTITY, global_position + Vector3.UP * 0.9)
		return
	var size := MachineDB.size_of(bed.type)
	var b := bed.global_transform.basis.orthonormalized()
	# 머리는 침대의 +Z 쪽: 몸의 위(+Y)가 침대 길이, 앞(-Z)이 하늘
	visual.global_transform = Transform3D(Basis(b.x, b.z, -b.y), bed.global_position + b.y * LIE_HEIGHT - b.z * (_model_height() * 0.5))
	_touch.global_transform = Transform3D(Basis(b.x, b.z, -b.y), bed.global_position + Vector3.UP * (size.y + 0.15))


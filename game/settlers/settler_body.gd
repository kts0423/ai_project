## 기지에 사는 생존자의 눈에 보이는 몸: 걷고, 문을 여닫고, 일하는 동작을 하고, 위험하면 싸우거나 숨는다.
## 무엇을 할지는 Settler.steps(SettlerSystem)가 정하고, 여기서는 그 자리로 가서 움직이는 모습만 맡는다.
class_name SettlerBody
extends Creature

const ANIMS := {"idle": "work_idle", "walk": "work_walk", "run": "work_run", "carry": "work_carry", "chop": "work_chop", "low": "work_low", "busy": "work_busy", "hammer": "work_hammer", "lie": "work_lie",
	"aim": "pistol_idle", "aim_walk": "pistol_walk", "swing": "hit_chop", "hit": "hit", "death": "death", "wave": "wave", "yes": "yes", "no": "no",
	"water": "work_water", "sweep": "work_sweep", "sit": "work_sit", "downed": "work_downed", "r_idle": "rifle_idle", "r_walk": "rifle_walk", "r_run": "rifle_run", "r_crouch": "rifle_crouch",
	"p_run": "pistol_run", "p_crouch": "pistol_crouch", "r_reload": "rifle_reload", "p_reload": "pistol_reload"}
const HIT_AT := {"chop": 0.47, "hammer": 0.6, "sweep": 0.35}
const WALKS := ["walk", "carry", "aim_walk", "r_walk"]
const RUNS := ["run", "p_run", "r_run"]
const EYE := 1.5
const LAYER_PLAYER := 4
const ANIM_DISTANCE := 70.0
const SHADOW_DISTANCE := 22.0
const FALL_SEC := 1.6  # 쓰러지는 동작 뒤에 바닥에서 버티는 모습으로
const LIE_HEIGHT := 0.8  # 침대 바닥에서 몸 한가운데까지(매트 윗면 0.66)

var route := SettlerRoute.new(self)  ## 길 가기·문·사다리
var escort := SettlerEscort.new(self)  ## 따라다니며 싸우기
var sys: SettlerSystem
var who: Settler
var foe: Creature = null
## 시험·점검용
var shots := 0
var warps := 0
var hops := 0  ## 처져서 앞사람의 발자취로 옮긴 수
var dealt := 0.0  ## 준 피해
var last_warp := ""

var _model: Node3D
var _mesh: MeshInstance3D
var _touch: SettlerTouch
var _box: MeshInstance3D
var _held: Dictionary = {}  # 도구 id → 손에 든 모델
var _flash: OmniLight3D
var _flash_left := 0.0
var _layer: BodyLayer
var _speed := 0.0
var _face := Vector3.INF
var _oneshot := ""
var _oneshot_until := 0  # 이 동작이 끝나는 때(ms). 멀리 있어 뼈대를 움직이지 않을 때도 손님에게 바르게 알리려고
var _phase := 0.0
var _scan_left := 0.0
var _alarm := 0.0
var _hid := 0.0  # 숨어 지낸 시간
var _given_up: Creature = null
var _given_up_left := 0.0
var _hurry := false  # 좀비가 가까워 뛰어간다
var _cool := 0.0
var _door: StructurePiece = null
var _climb: PackedVector3Array = []  # 나선 계단·사다리에서 남은 자리(길찾기 바닥이 없어 정해진 자리를 따라 오르내린다)
var _climb_piece: StructurePiece = null
var _anim_accum := 0.0
var _anim_tick := 0
var _left := false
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
	for p in Players.all():
		p.add_collision_exception_with(self)
	_touch = SettlerTouch.new(self)
	add_child(_touch)
	_build_model()


func _exit_tree() -> void:
	everyone.erase(self)


## 몸을 거둔다(하던 일은 Settler에 남는다).
func leave() -> void:
	_left = true
	escort.get_off()
	everyone.erase(self)
	collision_layer = 0
	_touch.collision_layer = 0
	route.mind_doors(true)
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
	_layer = BodyLayer.new(_skel)
	_head_bone = _skel.find_bone("Head")
	_box = carry_box()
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
	return is_inside_tree() and not _left and not who.is_down() and not who.asleep and escort.riding == null


func is_threat() -> bool:
	return false


## 플레이어가 잘못 때리거나 쏜 것은 다치지 않는다.
func take_damage(amount: float, source: Node3D = null, pierce := 0.0) -> float:
	if source is Player or source is SettlerBody or who.asleep or escort.riding != null:
		return 0.0
	health = who.health
	if who.is_escorting():
		escort.on_hurt(source as Creature)
	var done := super(amount, source, pierce)
	if not who.is_down():
		who.health = maxf(1.0, health)
	return done


## 좀비가 물 때 부른다(사람과 같은 이름).
func apply_damage(amount: float, _bleed := false, _infect := false, _hit := "") -> void:
	take_damage(amount)


func _on_wounded(_amount: float, _source: Node3D) -> void:
	_alarm = SettlerDB.num("danger", "calm_sec")
	if _oneshot == "" and not (who.is_escorting() and foe != null):  # 싸우는 동료는 맞아도 멈칫하지 않는다
		_start_oneshot("hit")


func _die() -> void:
	_climb = []
	_climb_piece = null
	_door = null
	route.stop_walking()
	foe = null
	_oneshot = ""
	_start_oneshot("death")
	if who.is_escorting():
		SettlerCrew.fall(who)
	else:
		sys.knock_down(who)


# ---------------------------------------------------------------- 말 걸기

func get_interaction_prompt() -> String:
	return who.prompt(sys)


func interact(player: Node) -> void:
	if who.is_fallen():
		GameCommands.people.request_revive(player, self)
	else:
		GameCommands.people.request_settler(player, self)


func on_talk(_who: Player = null) -> void:
	if not who.asleep and not who.is_down() and not who.working and foe == null and escort.riding == null and _speed == 0.0:
		_start_oneshot("wave")


func offers() -> Array:
	return who.offers()


func trade(inv: Inventory, i: int) -> String:
	var why := who.counter(get_tree()).trade(inv, i)
	_start_oneshot("yes" if why == "" else "no")
	return why


func panel_info(inv: Inventory) -> Dictionary:
	return who.panel_info(get_tree(), inv)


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
	if close and route.is_near(sys.bed_step(who)):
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
		route.stop_walking()
		if _cool <= 0.0 and _facing(foe.global_position) < 0.35 and _clear_shot(foe):
			_shoot(g)
	elif far > float(d["melee_range"]):
		route.walk_to(foe.global_position, float(SettlerDB.cfg()["run_speed"]) * 0.7)
	else:
		route.stop_walking()
		if _cool <= 0.0:
			_cool = float(d["melee_cooldown"])
			_start_oneshot("swing")
			Net.world.sound("swing", global_position + Vector3.UP * 1.3, 0.0)
			var from := (global_position - foe.global_position).normalized()
			foe.take_damage(float(d["melee_damage"]), self)
			foe.hit_fx(foe.global_position + Vector3.UP * 1.2, from)


func _shoot(g: Dictionary) -> void:
	_cool = float(g["cooldown"])
	who.rounds -= 1
	shots += 1
	var muzzle := global_position + Vector3.UP * EYE
	var aim := foe.global_position + Vector3.UP * foe.aim_height()
	Net.world.sound("pistol_shot", muzzle, 0.0)
	foe.take_damage(float(g["damage"]), self)
	foe.hit_fx(aim, (muzzle - aim).normalized(), false)
	_flash.visible = true
	_flash_left = 0.06
	_layer.kick()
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
	route.mind_doors()
	if who.is_escorting() and not who.is_down():
		_face = Vector3.INF
		_alarm = 0.0
		escort.tick(delta)
		return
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
		if route.is_near(bed):
			route.stop_walking()
		else:
			route.walk_to(bed["at"], float(SettlerDB.cfg()["run_speed"]))
	elif who.working:
		route.stop_walking()
	elif who.steps.is_empty():
		route.stop_walking()
	route.move(delta)
	who.pos = global_position


func _lie_down(delta: float) -> void:
	_speed = 0.0
	if who.is_fallen():
		escort.get_off()
		if _oneshot == "death" and SettlerDB.num("escort", "held_sec") - who.fallen_left > FALL_SEC:
			_oneshot = ""
		_fall(delta)
		_animate(delta, 0.0)
		return
	var fell := SettlerDB.num("health", "down_sec") - who.down_left
	if fell > SettlerDB.num("health", "lie_sec") and _oneshot == "death":
		_oneshot = ""
		route.snap_to(sys.bed_step(who)["at"])
	_fall(delta)
	_animate(delta, 0.0)


func _fall(delta: float) -> void:
	velocity.x = 0.0
	velocity.z = 0.0
	if not is_on_floor():
		velocity.y -= _gravity * delta
		move_and_slide()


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
	_oneshot_until = Time.get_ticks_msec() + roundi(_anim.get_animation(ANIMS[action]).length * 1000.0)
	_anim.stop(true)
	_anim.speed_scale = 1.0
	_anim.play(ANIMS[action], 0.12)


func current_action() -> String:
	return String(_anim.current_animation) if _anim != null else ""


## 지금 보일 동작.
func _pose(speed: float) -> String:
	if who.is_escorting() or who.is_fallen():
		return escort.pose(speed)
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
	_anim.speed_scale = pace_scale(pose, speed)
	_anim.advance(dt)
	_layer.apply(dt, speed)
	_beat(pose)
	_show_in_hand(pose)
	_place_visual(pose)


## 걷는 빠르기에 맞춘 동작 배속.
static func pace_scale(pose: String, speed: float) -> float:
	if pose in WALKS:
		return clampf(speed / float(SettlerDB.cfg()["walk_ref"]), 0.6, 1.9)
	if pose in RUNS:
		return clampf(speed / float(SettlerDB.cfg()["run_ref"]), 0.7, 1.7)
	return 1.0


## 도끼나 망치가 닿는 순간의 소리와 부스러기.
func _beat(pose: String) -> void:
	if not HIT_AT.has(pose):
		_phase = 0.0
		return
	var now := _anim.current_animation_position / maxf(_anim.current_animation_length, 0.01)
	if _phase < HIT_AT[pose] and now >= HIT_AT[pose]:
		beat_fx(global_transform, str(who.step().get("tool", "")))
	_phase = now


## from에 선 사람이 도구로 앞을 친 소리와 부스러기.
static func beat_fx(from: Transform3D, tool: String) -> void:
	if tool == "broom":
		Sfx.play("sweep", from.origin)
		return
	var stone := tool.contains("pickaxe")
	var at := from.origin - from.basis.z * 1.1 + Vector3.UP * 1.0
	Sfx.play("hit_stone" if stone else "hit_wood", at)
	Fx.burst("chips_stone" if stone else "chips_wood", at, from.basis.z)


## 이 동작을 할 때 손에 드는 것.
func _tool_for(pose: String) -> String:
	if who.is_escorting():
		return escort.in_hand()
	if pose in ["chop", "hammer", "sweep", "water"]:
		return str(who.step().get("tool", ""))
	return "pistol" if pose in ["aim", "aim_walk"] else ""


func _show_in_hand(pose: String) -> void:
	var item := _tool_for(pose)
	if item != "" and not _held.has(item):
		_held[item] = People.give(_skel, item, PersonView.hold_of(item))
	for id: String in _held:
		if _held[id] != null:
			(_held[id] as Node3D).visible = id == item
	_box.visible = pose == "carry"


## 안고 나르는 나무 상자.
static func carry_box() -> MeshInstance3D:
	var b := FacilityNodes.box_mesh(Vector3(0.38, 0.28, 0.3), Vector3(0, 1.08, -0.42), SurfaceMaterials.get_material("planks"))
	b.visible = false
	return b


# ---------------------------------------------------------------- 함께 하기(NetFoes)

func _shown() -> String:
	return _oneshot if _oneshot != "" and Time.get_ticks_msec() < _oneshot_until else _pose(_speed)


## 손님에게 알릴 모습: ANIMS의 몇 번째 동작인지.
func look_bits() -> int:
	return maxi(0, ANIMS.keys().find(_shown()))


## 총소리와 불꽃.
func show_shot(gun: String) -> void:
	Sfx.play(str(ItemDB.get_gun(gun).get("sound", "pistol_shot")), global_position + Vector3.UP * EYE)
	_flash.visible = true
	_flash_left = SettlerArms.FLASH_SEC
	_layer.kick()


## 총구의 자리(빛줄기가 나오는 곳).
func muzzle() -> Vector3:
	return global_position + Vector3.UP * EYE + global_transform.basis * Vector3(0.1, -0.12, -0.8)


func in_hand_now() -> String:
	return _tool_for(_shown())


## 침대에 누운 모습으로 보이고 있는가.
func is_lying() -> bool:
	return _shown() == "lie" and sys.piece(who.bed_id) != null


func lying_yaw() -> float:
	return sys.piece(who.bed_id).global_rotation.y


## 누울 때는 몸을 침대 위로 눕힌다(충돌 몸은 침대 곁에 그대로).
func _place_visual(pose: String) -> void:
	var bed := sys.piece(who.bed_id)
	if pose != "lie" or bed == null or who.is_fallen():
		visual.transform = Transform3D.IDENTITY
		_touch.global_transform = Transform3D(Basis.IDENTITY, global_position + Vector3.UP * (0.3 if who.is_fallen() else 0.9))
		return
	var size := MachineDB.size_of(bed.type)
	var b := bed.global_transform.basis.orthonormalized()
	# 머리는 침대의 +Z 쪽: 몸의 위(+Y)가 침대 길이, 앞(-Z)이 하늘
	visual.global_transform = Transform3D(Basis(b.x, b.z, -b.y), bed.global_position + b.y * LIE_HEIGHT - b.z * (_model_height() * 0.5))
	_touch.global_transform = Transform3D(Basis(b.x, b.z, -b.y), bed.global_position + Vector3.UP * (size.y + 0.15))

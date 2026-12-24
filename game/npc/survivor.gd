## 마을 생존자: 필지 앞마당(문 옆)에 서서 물물교환을 한다. E로 말을 걸면 교환 창이 열린다.
## 가까이 온 좀비는 권총으로 쏜다(총소리가 좀비를 부름). 좀비는 생존자를 공격하지 않는다(쓰러지지 않음).
## 상태(남은 교환 횟수·채운 날·만났는지)는 SurvivorRegistry에 두어 청크가 내려가도, 저장해도 남는다.
class_name Survivor
extends StaticBody3D

const GROUP := "survivors"
const EYE_HEIGHT := 1.5
const AIM_HEIGHT := 1.1
const LAYER_WORLD := 1
const LAYER_PLAYER := 4
const LAYER_STRUCTURE := 16
const TURN_SPEED := 6.0
const FLASH_SEC := 0.06

var key := ""
var seed_value := 0
var character := ""
var role := ""
## 처음 서 있는 방향(도로 쪽, 월드 XZ)
var post_dir := Vector2(0, 1)
## 안전 거점의 상인인가(역할·모델이 정해져 있고, 플레이어가 적대 상태면 거래하지 않음)
var outpost := false
var counter := TradeCounter.new()
## 교환 창구의 상태(TradeCounter.state와 같은 객체)
var state: Dictionary:
	get: return counter.state
## 시험용: 쏜 횟수
var shots := 0
var target: Zombie = null

var _anim: AnimationPlayer = null
var _anim_names: Dictionary = {}
var _model: Node3D = null
var _oneshot := ""
var _cool := 0.0
var _scan := 0.0
var _flash_left := 0.0
var _flash: OmniLight3D
var _greet_ready := true
var _player: Node3D = null


## 청크가 만들 때 부른다(트리에 넣기 전).
func setup(p_key: String, p_seed: int, face: Vector2) -> void:
	key = p_key
	seed_value = p_seed
	post_dir = face.normalized() if face.length() > 0.001 else Vector2(0, 1)
	var p := SurvivorDB.pick(p_seed)
	character = str(p.get("character", ""))
	role = str(p.get("role", ""))


## 안전 거점의 상인으로 정한다(setup 뒤, 트리에 넣기 전).
func setup_outpost(p_role: String, p_character: String) -> void:
	outpost = true
	role = p_role
	character = p_character


func _ready() -> void:
	name = "Survivor_%s" % key
	add_to_group(GROUP)
	add_to_group("no_build")
	collision_layer = LAYER_WORLD | 2
	collision_mask = 0
	var cs := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.35
	cap.height = 1.8
	cs.shape = cap
	cs.position = Vector3(0, 0.9, 0)
	add_child(cs)
	var m := ModelLibrary.make_survivor_model(character)
	if not m.is_empty():
		_model = m["root"]
		add_child(_model)
		_anim = m["player"]
		_anim_names = m["anims"]
		var w: MeshInstance3D = m.get("weapon")
		_flash = OmniLight3D.new()
		_flash.light_color = Color(1.0, 0.8, 0.45)
		_flash.light_energy = 3.0
		_flash.omni_range = 4.0
		_flash.visible = false
		if w != null:
			w.add_child(_flash)
		else:
			_flash.position = Vector3(0, 1.3, -0.5)
			add_child(_flash)
		_play("idle", 0.0)
	rotation.y = _yaw_of(post_dir)
	reload_state()


## 저장소의 상태를 다시 읽는다(없으면 새로 만든다).
func reload_state() -> void:
	counter.attach(key, offers(), _registry())
	_set_here(not bool(state.get("joined", false)))


## 플레이어의 기지로 떠난 동안은 이 자리에 없다.
func _set_here(on: bool) -> void:
	if visible == on:
		return
	visible = on
	collision_layer = (LAYER_WORLD | 2) if on else 0
	set_physics_process(on)


func _registry() -> SurvivorRegistry:
	if not is_inside_tree():
		return null
	return get_tree().get_first_node_in_group(SurvivorRegistry.GROUP) as SurvivorRegistry


func offers() -> Array:
	return SurvivorDB.role(role).get("offers", [])


func display_name() -> String:
	return "%s (%s)" % [L.t(str(SurvivorDB.character(character).get("name", character))), L.t(str(SurvivorDB.role(role).get("title", role)))]


func greeting() -> String:
	var lines: Array = SurvivorDB.role(role).get("greeting", [])
	if lines.is_empty():
		return ""
	return L.t(str(lines[absi(seed_value / 3) % lines.size()]))


func get_interaction_prompt() -> String:
	return L.t("[E] 거래: %s") % display_name()


func interact(player: Node) -> void:
	GameCommands.people.request_talk(player, self)


## 말을 걸었다: 처음이면 알림, 손을 흔든다.
func on_talk() -> void:
	counter.restock_if_new_day()
	if not bool(state.get("met", false)):
		state["met"] = true
		EventBus.notification.emit(L.josa(L.t("생존자 %s을(를) 만났습니다") % display_name()))
	_play_oneshot("wave")


func stock_left(i: int) -> int:
	return counter.left(i)


## 교환 i를 할 수 없는 이유("" = 가능).
func trade_block(inv: Inventory, i: int) -> String:
	return counter.block(inv, i)


## 교환 i. 결과 문구("" = 성공).
func trade(inv: Inventory, i: int) -> String:
	var why := counter.trade(inv, i)
	if why == "":
		state["trades"] = int(state.get("trades", 0)) + 1  # 기지로 부르려면 얼마쯤 친해져야 한다
	_play_oneshot("yes" if why == "" else "no")
	return why


## 거래 창 내용: {title, note, actions(TradeCounter.rows), invite(기지로 부를 수 없는 이유, "" = 부를 수 있음. 부를 수 없는 상대면 없음)}.
func panel_info(inv: Inventory) -> Dictionary:
	counter.restock_if_new_day()
	var info := {"title": display_name(), "note": "\"%s\"" % greeting(), "actions": counter.rows(inv)}
	var home := SettlerSystem.find(get_tree()) if not outpost else null
	if home != null:
		info["invite"] = home.invite_block(self)
	return info


## 플레이어에게 맞았다: 쓰러지지는 않지만 거점에서는 경비가 나선다.
func on_attacked_by_player() -> void:
	_play_oneshot("no")
	if outpost:
		var z := SafeZone.find(get_tree())
		if z != null:
			z.offend()


# --- 움직임·방어 ---

func _physics_process(delta: float) -> void:
	var p := _get_player()
	var cam_d := 1e9
	var vp := get_viewport()
	var cam := vp.get_camera_3d() if vp != null else null
	if cam != null:
		cam_d = cam.global_position.distance_to(global_position)
	_cool = maxf(0.0, _cool - delta)
	_scan -= delta
	if _flash_left > 0.0:
		_flash_left -= delta
		if _flash_left <= 0.0 and _flash != null:
			_flash.visible = false
	var def: Dictionary = SurvivorDB.value("defense", {})
	if _scan <= 0.0:
		_scan = float(def.get("scan", 0.3))
		target = find_target(float(def.get("range", 14.0)))
	var face_to := Vector3.INF
	if target != null and is_instance_valid(target) and target.is_active() and not target.is_dead():
		var aim := target.global_position + Vector3.UP * AIM_HEIGHT
		face_to = target.global_position
		if _cool <= 0.0 and _facing_error(face_to) < 0.35 and clear_shot(aim):
			_shoot(target, aim, def)
	elif p != null:
		var d := global_position.distance_to(p.global_position)
		if d <= float(SurvivorDB.value("face_radius", 6.0)):
			face_to = p.global_position
		if d <= float(SurvivorDB.value("greet_radius", 9.0)):
			if _greet_ready:
				_greet_ready = false
				_play_oneshot("wave")
		elif d > float(SurvivorDB.value("greet_radius", 9.0)) + 6.0:
			_greet_ready = true
	var want := _yaw_of(post_dir)
	if face_to != Vector3.INF:
		var to := face_to - global_position
		if Vector2(to.x, to.z).length() > 0.05:
			want = _yaw_of(Vector2(to.x, to.z))
	rotation.y = rotate_toward(rotation.y, want, TURN_SPEED * delta)
	if _anim != null and cam_d <= float(SurvivorDB.value("anim_distance", 60.0)):
		_anim.advance(delta)
		if _oneshot != "" and not _anim.is_playing():
			_oneshot = ""
			_play("idle", 0.2)


## 몸 앞(-Z)이 dir(월드 XZ)을 보는 회전.
static func _yaw_of(dir: Vector2) -> float:
	return atan2(-dir.x, -dir.y)


func _facing_error(pos: Vector3) -> float:
	var to := pos - global_position
	return absf(angle_difference(rotation.y, _yaw_of(Vector2(to.x, to.z))))


## 사거리 안에서 가장 가까운, 보이는 좀비.
func find_target(range_m: float) -> Zombie:
	var best: Zombie = null
	var best_d := range_m * range_m
	for n in get_tree().get_nodes_in_group("zombies"):
		var z := n as Zombie
		if z == null or not z.is_active() or z.is_dead():
			continue
		var d := z.global_position.distance_squared_to(global_position)
		if d <= best_d and clear_shot(z.global_position + Vector3.UP * AIM_HEIGHT):
			best = z
			best_d = d
	return best


## 눈에서 겨눈 곳까지 땅·건물·건축물에 가리지 않았는지. 플레이어가 사선에 있어도 쏘지 않는다.
func clear_shot(aim: Vector3) -> bool:
	var eye := global_position + Vector3.UP * EYE_HEIGHT
	var q := PhysicsRayQueryParameters3D.create(eye, aim, LAYER_WORLD | LAYER_PLAYER | LAYER_STRUCTURE, [get_rid()])
	var hit := get_world_3d().direct_space_state.intersect_ray(q)
	return hit.is_empty() or hit.get("collider") is Zombie


func _shoot(z: Zombie, aim: Vector3, def: Dictionary) -> void:
	_cool = float(def.get("cooldown", 1.1))
	shots += 1
	var muzzle := global_position + Vector3.UP * EYE_HEIGHT
	Sfx.play("pistol_shot", muzzle)
	z.take_damage(float(def.get("damage", 34.0)), self)
	z.hit_fx(aim, (muzzle - aim).normalized(), false)
	if _flash != null:
		_flash.visible = true
		_flash_left = FLASH_SEC
	EventBus.noise_emitted.emit(global_position, float(def.get("noise", 25.0)))


func _get_player() -> Node3D:
	if _player == null or not is_instance_valid(_player):
		_player = get_tree().get_first_node_in_group("player") as Node3D
	return _player


func _play(action: String, blend := 0.2) -> bool:
	if _anim == null or not _anim_names.has(action):
		return false
	_anim.play(_anim_names[action], blend)
	return true


func _play_oneshot(action: String) -> void:
	if _play(action, 0.15):
		_oneshot = action


func current_action() -> String:
	return _oneshot if _oneshot != "" else "idle"

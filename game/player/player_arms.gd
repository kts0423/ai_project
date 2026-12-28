## 손에 든 것 쓰기: 총·재장전·활·던지기·휘두르기와 총구 불꽃.
## 든 물건(equipped_id)과 공격 간격은 Player에 있고, 여기에는 탄창·당긴 정도처럼 무기에만 필요한 상태가 있다.
class_name PlayerArms
extends RefCounted

var player: Player

const FISTS := {"damage": 8.0, "range": 1.7, "cooldown": 0.5, "stamina": 5.0, "noise": 3.0}
## 총별 탄창에 든 탄 수(총 id -> 개수). 저장된다.
var gun_mag: Dictionary = {}
## 재장전 남은 시간(0 = 재장전 중 아님)과 재장전 중인 총
var reload_left := 0.0
var reloading_id := ""
var reloads := 0  ## 끝낸 재장전의 수(손님과 방장이 견준다)
var kit := GunKit.new()  ## 총에 단 부착물
var bolt_id := ""  # 석궁에 다음에 넣을 볼트로 고른 것(없으면 가진 것 가운데 처음)
var loaded_bolt := ""  # 석궁에 장전된 볼트(gun_mag이 1일 때)
var reload_time := 1.0  # 이번 재장전에 걸리는 전체 시간
## 활: 당기는 중인지, 당긴 정도(0~1), 고른 화살(없으면 가진 것 가운데 처음)
var drawing := false
var bow_draw := 0.0
var arrow_id := ""
var _draw_blocked := false  # 그만둔 뒤에는 버튼을 뗐다가 다시 눌러야 당긴다
## 휘두르는 중(버튼을 눌러 시작함)이면 닿을 때까지 남은 시간(초), 아니면 음수. 닿는 순간에 규칙(GameCommands)을 부른다.
var strike_left := -1.0
var _strike_node: ResourceNode = null  # E로 캐기 시작한 것(null = 바라보는 대로 때림)
var _strike_time := 0.0
var _again := false  # 휘두르는 끝 무렵에 다시 눌렀음: 끝나자마자 이어서
const AGAIN_WINDOW := 0.25
const SWISH_LEAD := 0.07  # 바람 가르는 소리는 닿기 조금 전에
var _swished := false
var _muzzle_light: OmniLight3D
var _muzzle_flash: MeshInstance3D  # 총구 불꽃(잠깐 보이는 빛나는 덩어리)
var _muzzle_light_left := 0.0


func _init(p: Player) -> void:
	player = p


## 연사 총(automatic)을 들고 있고, 탄창에 탄이 있거나 재장전할 탄약이 있음(탄약이 아예 없으면 누르고 있어도 헛방 소리를 되풀이하지 않는다).
func can_auto_fire() -> bool:
	var g := held_gun()
	if g.is_empty() or not bool(g.get("automatic", false)) or is_reloading():
		return false
	return get_mag(player.equipped_id) > 0 or player.inventory.count_item(gun_ammo(player.equipped_id)) > 0


## 든 것을 던진다(사제 폭탄).
func try_throw() -> ThrownBomb:
	var id := player.equipped_id
	var bomb := GameCommands.combat.request_throw(player)
	if bomb != null:
		if player.equipped_id == id:  # 마지막 하나였으면 이미 맨손
			player.view_model.play_throw(float(ItemDB.get_throwable(id).get("cooldown", 1.1)))
		player.hear("swing")
	return bomb


## 들어 올린 창을 던진다. 날아가는 창, 못 던지면 null.
func try_hurl() -> Arrow:
	if player.aiming.amount < GunAim.HURL_AT:
		return null
	var id := player.equipped_id
	var spear := GameCommands.combat.request_hurl(player)
	if spear != null:
		player.aiming.drop()
		if player.equipped_id == id:  # 하나뿐이었으면 이미 맨손
			player.view_model.play_throw(float(ItemDB.get_hurl(id)["cooldown"]))
	return spear


func try_shoot() -> Dictionary:
	if player.water.swimming or player.seat.hands_busy():
		return {"fired": false}
	var result := GameCommands.combat.request_shoot(player)
	if result.get("fired", false):
		player.acts += 1
		var recoil := float(held_gun().get("recoil", 0.06))
		player.view_model.play_recoil(recoil)
		player.aiming.kick(recoil)
		if held_gun().has("damage"):  # 석궁은 불꽃이 없다
			_flash_muzzle()
	return result


# --- 휘두르기 ---

## 손에 든 것이 휘둘러 때리는 것인가(총·활·던지는 것·낚싯대가 아님).
func is_melee() -> bool:
	var id := player.equipped_id
	return not ItemDB.is_gun(id) and ItemDB.get_bow(id).is_empty() and ItemDB.get_throwable(id).is_empty() and not FishingDB.is_rod(id)


func is_striking() -> bool:
	return strike_left >= 0.0


## 버튼으로 휘두르기 시작한다: 손이 먼저 움직이고, Swings.strike_time 뒤 닿는 순간에 때리거나 캔다. node = E로 캘 것.
func begin_strike(node: ResourceNode = null) -> void:
	if player.stats.dead or player.water.swimming or player.seat.hands_busy():
		return
	if is_striking() or player.attack_cooldown_left > 0.0:
		_again = _again or player.attack_cooldown_left < AGAIN_WINDOW and not is_striking()
		return
	var cooldown := float(get_weapon_stats()["cooldown"])
	_strike_node = node
	_strike_time = Swings.strike_time(cooldown)
	strike_left = _strike_time
	_swished = false
	_again = false
	player.acts += 1
	player.view_model.play_attack(cooldown)


func cancel_strike() -> void:
	strike_left = -1.0
	_strike_node = null
	_again = false


## 휘두른 것이 닿는 때를 센다(매 물리 프레임). 누르고 있으면 이어서 휘두른다.
func update_strike(delta: float) -> void:
	if not is_striking():
		if (_again or player.attack_held) and player.attack_cooldown_left <= 0.0 and is_melee() and not player.aiming.held and not player.build.active:
			_again = false
			player.press_attack()
		return
	if player.stats.dead or player.water.swimming or player.seat.hands_busy():
		cancel_strike()
		return
	strike_left -= delta
	if not _swished and strike_left <= SWISH_LEAD:
		_swished = true
		player.hear("swing")
	if strike_left > 0.0:
		return
	strike_left = -1.0
	var hit := _land_strike()
	player.attack_cooldown_left = maxf(0.0, player.attack_cooldown_left - _strike_time)  # 휘두르기 시작한 때부터 센다
	player.view_model.land(hit)
	player.sight.feel_strike(hit)


## 닿은 순간의 규칙. 무엇이든 맞았으면 true.
func _land_strike() -> bool:
	var node := _strike_node
	_strike_node = null
	if node != null and is_instance_valid(node):
		player.attack_cooldown_left = float(get_weapon_stats()["cooldown"])
		GameCommands.gather.request_harvest(player, node)
		return true
	var body := player.get_focused() as AnimalBody
	if body != null and body.animal.is_dead():
		player.cut(body.animal)
		return true
	var result := GameCommands.combat.request_melee(player)
	if not result.get("attacked", false):
		return false
	return result.get("hit", false) or int(result.get("harvested", 0)) > 0 or _touches_something()


## 벽이나 나무처럼 다치지 않는 것이라도 닿았는가(손에 전해지는 느낌만).
func _touches_something() -> bool:
	var eye := player.get_eye_position()
	var q := PhysicsRayQueryParameters3D.create(eye, eye + player.get_aim_direction() * float(get_weapon_stats()["range"]) * 0.85, 1 | 8 | 16, player.own_rids())
	return not player.get_world_3d().direct_space_state.intersect_ray(q).is_empty()


# --- 활 ---

## 공격 버튼을 누르고 있으면 당기고, 떼면 쏜다. 덜 당겼으면 그냥 내린다. 힘이 다하면 놓치지 않고 내린다.
func update_bow(delta: float) -> void:
	var b := ItemDB.get_bow(player.equipped_id)
	if b.is_empty() or player.stats.dead or player.build.active or player.water.swimming or player.seat.hands_busy():
		cancel_draw()
		_draw_blocked = player.attack_held
	elif not player.attack_held:
		_draw_blocked = false
		if drawing:
			loose_arrow()
	elif drawing:
		bow_draw = minf(1.0, bow_draw + delta / (float(b["draw"]) * player.stats.arm_slowdown()))
		if bow_draw >= 1.0 and not player.stats.spend_stamina(float(b.get("hold_stamina", 0.0)) * delta):
			cancel_draw()
	elif not _draw_blocked and player.attack_cooldown_left <= 0.0:
		drawing = not GameCommands.combat.request_draw(player).is_empty()
		_draw_blocked = not drawing


## 당긴 만큼의 힘으로 쏜다. 날아가는 화살(덜 당겼으면 null).
func loose_arrow() -> Arrow:
	var shot := GameCommands.combat.request_loose(player, bow_draw)
	drawing = false
	bow_draw = 0.0
	if shot != null and not ItemDB.get_bow(player.equipped_id).is_empty():  # 마지막 내구도로 쏘면 활이 부서진다
		player.view_model.play_loose(float(ItemDB.get_bow(player.equipped_id)["cooldown"]))
	return shot


func cancel_draw() -> void:
	if not drawing:
		return
	drawing = false
	bow_draw = 0.0
	_draw_blocked = true


## 든 활에 쓸 수 있고 가지고 있는 화살들.
func usable_arrows() -> Array:
	return (ItemDB.get_bow(player.equipped_id).get("arrows", []) as Array).filter(func(id: String) -> bool: return player.inventory.count_item(id) > 0)


## 지금 쏠 화살. 고른 것이 떨어지면 다른 것. 없으면 "".
func current_arrow() -> String:
	var have := usable_arrows()
	if have.has(arrow_id):
		return arrow_id
	return have[0] if not have.is_empty() else ""


func set_arrow(id: String) -> void:
	arrow_id = id
	player.on_screen(EventBus.ammo_changed, id)


# --- 총 ---

## 든 총의 수치(부착물 반영). 총이 아니면 빈 Dictionary.
func held_gun() -> Dictionary:
	return kit.stats(player.equipped_id)


## 든 것을 겨눌 때의 값(총, 던지는 창). 겨눌 수 없으면 빈 Dictionary.
func aim_spec() -> Dictionary:
	return GunAim.spec(held_gun()) if ItemDB.is_gun(player.equipped_id) else ItemDB.get_hurl(player.equipped_id).get("aim", {})


## 이 총에 다음에 넣을 탄약. 석궁은 고른 볼트, 없으면 가진 것.
func gun_ammo(id: String) -> String:
	var g := ItemDB.get_gun(id)
	var have := usable_bolts(id)
	if have.is_empty():
		return str(g.get("ammo", ""))
	return bolt_id if have.has(bolt_id) else str(have[0])


func usable_bolts(id: String) -> Array:
	return (ItemDB.get_gun(id).get("bolts", []) as Array).filter(func(b: String) -> bool: return player.inventory.count_item(b) > 0)


## 부착물이 바뀐 뒤 손에 든 모습을 맞춘다.
func refit(gun: String) -> void:
	if player.equipped_id == gun:
		cancel_reload()
		player.view_model.fitted = kit.parts_of(gun)
		player.view_model.show_item(gun, false)
	player.on_screen(EventBus.ammo_changed, gun)


func get_mag(id: String) -> int:
	return int(gun_mag.get(id, 0))


func set_mag(id: String, n: int) -> void:
	gun_mag[id] = maxi(0, n)
	player.on_screen(EventBus.ammo_changed, id)


func is_reloading() -> bool:
	return reload_left > 0.0


func start_reload(id: String, seconds: float) -> void:
	reloading_id = id
	reload_left = maxf(seconds, 0.01)
	reload_time = reload_left
	player.on_screen(EventBus.ammo_changed, id)


func cancel_reload() -> void:
	var was := reloading_id
	reload_left = 0.0
	reloading_id = ""
	if not was.is_empty():
		player.on_screen(EventBus.ammo_changed, was)


func finish_reload() -> void:
	var id := reloading_id
	cancel_reload()
	reloads += 1
	GameCommands.combat.complete_reload(player, id)


## 재장전이 끝났는지와 총구 불꽃을 끌 때를 센다(매 물리 프레임).
func update_timers(delta: float) -> void:
	update_strike(delta)
	if reload_left > 0.0:
		reload_left -= delta
		if reload_left <= 0.0:
			finish_reload()
	if _muzzle_light_left > 0.0:
		_muzzle_light_left -= delta
		if _muzzle_light_left <= 0.0:
			_muzzle_light.light_energy = 0.0
			_muzzle_light.visible = false
			_muzzle_flash.visible = false


## 총구 위치(월드). 총을 안 들었으면 눈 앞.
func get_muzzle_position() -> Vector3:
	if not player.weapon_view.visible:
		return player.get_eye_position() + player.get_aim_direction() * 0.5
	return player.view_model.seen_at(player.weapon_view.transform * ModelLibrary.fitted_muzzle(player.equipped_id, kit.parts_of(player.equipped_id)))


func make_muzzle() -> void:
	_muzzle_light = OmniLight3D.new()
	_muzzle_light.name = "MuzzleLight"
	_muzzle_light.light_color = Color(1.0, 0.8, 0.45)
	_muzzle_light.omni_range = 6.0
	_muzzle_light.light_energy = 0.0
	_muzzle_light.visible = false
	_muzzle_light.shadow_enabled = false
	player.camera.add_child(_muzzle_light)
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
	fm.material = ModelLibrary.view_material(fmat)
	_muzzle_flash.mesh = fm
	_muzzle_flash.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_muzzle_flash.layers = ViewModel.NEAR_LAYER
	_muzzle_flash.visible = false
	player.weapon_view.add_child(_muzzle_flash)


func _flash_muzzle() -> void:
	var pos := get_muzzle_position()
	Fx.burst("muzzle", pos, player.get_aim_direction())
	_muzzle_light.global_position = pos + player.get_aim_direction() * 0.6  # 총 자체가 하얗게 타지 않게 앞쪽에서 비춘다
	var hushed := not kit.get_part(player.equipped_id, "muzzle").is_empty()  # 소음기는 불꽃도 가린다
	_muzzle_light.light_energy = 0.25 if hushed else 1.2
	_muzzle_light.visible = true
	_muzzle_flash.position = ModelLibrary.fitted_muzzle(player.equipped_id, kit.parts_of(player.equipped_id)) + Vector3(0, 0, -0.05)
	var parts := ModelLibrary.held_parts(player.equipped_id)
	var gun_len := ModelLibrary.parts_aabb(parts).size.z if not parts.is_empty() else 0.5
	_muzzle_flash.scale = Vector3(1.0, 1.0, 2.2) * clampf(gun_len / 0.7, 0.5, 1.2) * randf_range(0.8, 1.2) * (0.45 if hushed else 1.0)  # 작은 총은 불꽃도 작게
	_muzzle_flash.rotation.z = randf() * TAU
	_muzzle_flash.visible = true
	_muzzle_light_left = 0.06


func is_muzzle_flash_visible() -> bool:
	return _muzzle_flash.visible


func get_weapon_stats() -> Dictionary:
	var w := ItemDB.get_weapon(player.equipped_id) if not player.equipped_id.is_empty() else {}
	return w if not w.is_empty() else FISTS


## 나무·바위·광맥을 휘둘러 캔다(E). 왼쪽 클릭으로 맞힌 것과 같고, 든 도구의 간격을 따른다.
func swing_at(node: ResourceNode) -> int:
	if player.stats.dead or player.attack_cooldown_left > 0.0:
		return 0
	var cooldown := float(get_weapon_stats()["cooldown"])
	player.attack_cooldown_left = cooldown
	if not ItemDB.is_gun(player.equipped_id):
		player.acts += 1
		player.view_model.play_attack(cooldown)
	return GameCommands.gather.request_harvest(player, node)


## 장착한 무기·도구의 [남은 내구도, 최대 내구도](내구도 없는 물건·맨손이면 [-1, 0]).
func equipped_durability() -> Array:
	if player.equipped_id.is_empty() or not ItemDB.has_durability(player.equipped_id):
		return [-1, 0]
	var slot := player.inventory.first_slot_of(player.equipped_id)
	return [player.inventory.get_durability(slot), ItemDB.get_max_durability(player.equipped_id)] if slot >= 0 else [-1, 0]

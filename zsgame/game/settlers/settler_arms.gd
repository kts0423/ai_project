## 전투 동료의 무기: 짐에 든 총과 근접 무기 가운데 거리와 탄약에 맞는 것을 스스로 골라 쏘고, 장전하고, 닳게 한다.
## 수치는 플레이어의 총(items.json)을 그대로 쓰고 settlers.json의 escort로 약하게 만든다.
class_name SettlerArms
extends RefCounted

const MASK := Creature.LAYER_WORLD | SettlerBody.LAYER_PLAYER | Creature.LAYER_BODY | Creature.LAYER_STRUCTURE | ZombieHitbox.LAYER
const SAFE_GAP := 0.7  # 사람이 사선에서 이만큼 떨어져 있어야 쏜다
const SWITCH := 1.35  # 이만큼은 더 나아야 다른 총으로 바꾼다
const TARGET_HALF := 0.35  # 맞히려는 몸의 반지름(어림)
const FLASH_SEC := 0.05
const AUTO := 0.2  # 쏘는 간격이 이보다 짧은 총은 끊어 쏜다

var me: SettlerBody
var held := ""  ## 손에 든 무기("" = 맨손)
var reload_left := 0.0
var _reloading := ""
var cool := 0.0
var _burst := 0
var _warned := ""  # 탄이 떨어졌다고 알린 총


func _init(o: SettlerBody) -> void:
	me = o


## 총알이 나가는 총인가(석궁은 쓰지 않는다).
static func is_firearm(id: String) -> bool:
	return ItemDB.is_gun(id) and ItemDB.get_gun(id).has("damage")


static func _c(key: String) -> float:
	return SettlerDB.num("escort", key)


## 퍼지는 각도(도). 조준경이 달린 총은 겨누고 쏘는 것으로 친다.
static func spread_of(g: Dictionary) -> float:
	return 0.4 if float(g.get("aim", {}).get("zoom", 1.0)) >= 3.0 else float(g["spread_deg"])


func tick(delta: float) -> void:
	cool = maxf(0.0, cool - delta)
	if reload_left > 0.0:
		reload_left -= delta
		if reload_left <= 0.0:
			_fill()


func is_reloading() -> bool:
	return reload_left > 0.0


func mag(id: String) -> int:
	return int(me.who.mags.get(id, 0))


## 이 총에 남은 탄(탄창 + 짐).
static func rounds_left(s: Settler, id: String) -> int:
	return int(s.mags.get(id, 0)) + int(s.bag.inputs.get(str(ItemDB.get_gun(id).get("ammo", "")), 0))


# ---------------------------------------------------------------- 고르기

## 이 거리에서 1초에 줄 수 있는 피해(어림): 맞힐 가능성과 장전 시간까지 친다.
static func worth(id: String, far: float) -> float:
	var g := ItemDB.get_gun(id)
	if far > float(g["range"]):
		return 0.0
	var spread := tan(deg_to_rad(maxf(0.2, spread_of(g) * (_c("spread") if int(g.get("pellets", 1)) == 1 else 1.0)))) * maxf(far, 1.0)
	var lands := clampf(pow(TARGET_HALF / spread, 1.5), 0.0, 1.0)
	var n := float(g["magazine"])
	var sec := (n * float(g["cooldown"]) * _c("pace") + float(g["reload"])) / n
	return float(g["damage"]) * int(g.get("pellets", 1)) * lands * GunKit.reach_ratio(g, far) / sec


## 이 거리에서 쓸 무기를 든다. 총을 쓸 수 있으면 총, 아니면 가장 센 근접 무기.
func pick(far: float) -> void:
	if is_reloading() or _burst > 0:
		return
	var best := ""
	var most := 0.0
	for id: String in me.who.bag.inputs:
		if is_firearm(id) and rounds_left(me.who, id) > 0:
			var w := worth(id, far) * (SWITCH if id == held else 1.0) * (1.0 if mag(id) > 0 else 0.7)
			if w > most:
				most = w
				best = id
	held = best if best != "" else best_blade(me.who)


static func best_blade(s: Settler) -> String:
	var best := ""
	var most := 0.0
	for id: String in s.bag.inputs:
		var w := ItemDB.get_weapon(id)
		if not w.is_empty() and float(w["damage"]) / float(w["cooldown"]) > most and float(w["damage"]) >= 20.0:
			most = float(w["damage"]) / float(w["cooldown"])
			best = id
	return best


func has_gun() -> bool:
	return is_firearm(held)


## 싸우지 않을 때 드는 것: 들던 것이 아직 있으면 그대로.
func rest() -> void:
	_burst = 0
	if held != "" and not me.who.bag.inputs.has(held):
		held = ""
		reload_left = 0.0
	if held == "":
		pick(20.0)
	if has_gun() and not is_reloading() and mag(held) < int(ItemDB.get_gun(held)["magazine"]) * 0.6:
		start_reload()


# ---------------------------------------------------------------- 쏘기

## 겨눈 것을 쏜다. 쏠 수 있는 때가 아니거나 사람이 사선에 있으면 false.
func shoot(foe: Creature, steady: float) -> bool:
	if cool > 0.0 or is_reloading() or not has_gun():
		return false
	if not me.who.bag.inputs.has(held):
		rest()
		return false
	if mag(held) <= 0:
		if not start_reload():
			_tell_empty()
			held = ""
		return false
	var from := me.global_position + Vector3.UP * SettlerBody.EYE
	var g := ItemDB.get_gun(held)
	var aim := BulletFlight.lead(from, foe.global_position + Vector3.UP * foe.aim_height(), BulletFlight.pace_of(foe) - BulletFlight.carried(me), float(g["speed"]))
	if not is_safe(from, aim):
		return false
	me.who.mags[held] = mag(held) - 1
	me.shots += 1
	_pace(g)
	var pellets := int(g.get("pellets", 1))
	var spread := deg_to_rad(spread_of(g) * (_c("spread") if pellets == 1 else 1.0) * steady)
	var dir := (aim - from).normalized()
	var dirs: Array = []
	for i in pellets:
		dirs.append(_scatter(dir, spread))
	BulletFlight.fire(me, from, dirs, float(g["speed"]), float(g["range"]), me.muzzle(), _trace, func(hits: Array) -> void: _land(hits, g, from, dir))
	me.show_shot(held)
	Net.foes.shot(me, dirs[0])
	EventBus.noise_emitted.emit(me.global_position, float(g["noise"]))
	_wear()
	return true


func _trace(from: Vector3, to: Vector3) -> Dictionary:
	return me.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, to, MASK, [me.get_rid()]))


## 한 프레임에 닿은 총알들. 사람과 같은 편은 다치지 않는다.
func _land(hits: Array, g: Dictionary, from: Vector3, dir: Vector3) -> void:
	var sum: Dictionary = {}  # 맞은 몸 -> [피해, 자리, 법선]
	for hit: Dictionary in hits:
		var target := ZombieHitbox.owner_of(hit["collider"])
		if target is Creature and not is_friend(target):
			if not sum.has(target):
				sum[target] = [0.0, hit["position"], hit["normal"]]
			sum[target][0] += float(g["damage"]) * GunKit.reach_ratio(g, from.distance_to(hit["position"])) * _c("damage")
		elif not target is Creature and not target is Player:
			Net.world.burst("impact", hit["position"], hit["normal"])
	for target: Creature in sum:
		var e: Array = sum[target]
		target.note_hit(e[1], dir * float(e[0]) * Creature.HIT_PUSH)
		me.dealt += target.take_damage(e[0], me)
		target.hit_fx(e[1], e[2])


## 다음에 쏠 때까지: 연사하는 총은 몇 발씩 끊어 쏜다.
func _pace(g: Dictionary) -> void:
	var perk := _c("perk") if SettlerDB.has_perk(me.who.role, "escort") else 1.0
	if float(g["cooldown"]) >= AUTO:
		cool = float(g["cooldown"]) * _c("pace") * perk
		return
	var c: Dictionary = SettlerDB.cfg()["escort"]
	if _burst <= 0:
		_burst = me._rng.randi_range(int(c["burst"][0]), int(c["burst"][1]))
	_burst -= 1
	cool = float(g["cooldown"]) if _burst > 0 else me._rng.randf_range(float(c["rest"][0]), float(c["rest"][1])) * perk


## 사선에 사람(플레이어·식구·마을 사람·거점 경비)이 없는가.
func is_safe(from: Vector3, aim: Vector3) -> bool:
	var hit := me.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, aim, MASK, [me.get_rid()]))
	if is_friend(ZombieHitbox.owner_of(hit.get("collider"))):
		return false
	for p in Players.living():
		var chest := p.global_position + Vector3.UP * 1.2
		if Geometry3D.get_closest_point_to_segment(chest, from, aim).distance_to(chest) < SAFE_GAP and chest.distance_to(from) > 0.9:
			return false
	return true


static func is_friend(who: Object) -> bool:
	return who is Player or who is SettlerBody or who is Survivor or who is Scientist and (who as Scientist).is_ally()


func _scatter(dir: Vector3, spread: float) -> Vector3:
	var side := dir.cross(Vector3.UP)
	side = side.normalized() if side.length() > 0.01 else Vector3.RIGHT
	var a := me._rng.randf() * TAU
	var r := tan(spread) * sqrt(me._rng.randf())
	return (dir + side * cos(a) * r + side.cross(dir) * sin(a) * r).normalized()


func start_reload() -> bool:
	var g := ItemDB.get_gun(held)
	if int(me.who.bag.inputs.get(str(g["ammo"]), 0)) <= 0:
		return false
	if not is_reloading():
		_burst = 0
		_reloading = held
		reload_left = float(g["reload"]) * 1.25
		Net.world.sound("reload", me.global_position + Vector3.UP)
	return true


func _fill() -> void:
	var g := ItemDB.get_gun(_reloading)
	if not me.who.bag.inputs.has(_reloading):
		return
	var need := int(g["magazine"]) - mag(_reloading)
	me.who.mags[_reloading] = mag(_reloading) + me.sys.sim().take(me.who.pack(), str(g["ammo"]), need)
	_warned = ""


func _tell_empty() -> void:
	if _warned == held:
		return
	_warned = held
	var ammo := str(ItemDB.get_gun(held)["ammo"])
	_tell(func() -> String: return L.t("%s: %s이(가) 떨어졌어!") % [me.who.display_name(), ItemDB.get_display_name(ammo)])


func _tell(say: Callable) -> void:
	var lead := SettlerCrew.leader_of(me.who)
	if lead != null:
		lead.tell_with(func(_p: Player) -> String: return L.josa(say.call()))


# ---------------------------------------------------------------- 근접

func blade() -> Dictionary:
	return ItemDB.get_weapon(held) if held != "" and not is_firearm(held) else SettlerDB.cfg()["escort"]["fists"]


func strike(foe: Creature) -> void:
	var w := blade()
	if w.is_empty():
		w = SettlerDB.cfg()["escort"]["fists"]
	cool = float(w["cooldown"]) * _c("melee_pace") * (_c("perk") if SettlerDB.has_perk(me.who.role, "escort") else 1.0)
	me._start_oneshot("swing")
	Net.world.sound("swing", me.global_position + Vector3.UP * 1.3, 0.0)
	var from := (me.global_position - foe.global_position).normalized()
	me.dealt += foe.take_damage(float(w["damage"]), me)
	foe.hit_fx(foe.global_position + Vector3.UP * 1.2, from)
	_wear()


## 한 번 쓸 때마다 플레이어의 것과 똑같이 닳는다.
func _wear() -> void:
	if not ItemDB.has_durability(held) or not me.who.bag.inputs.has(held):
		return
	var id := held
	var bag := me.who.pack()
	var list: Array = bag.wear.get(id, [])
	var left := (int(list[-1]) if not list.is_empty() else ItemDB.get_max_durability(id)) - 1
	if left > 0:
		if list.is_empty():
			bag.wear[id] = [left]
		else:
			list[-1] = left
		return
	me.sys.sim().take(bag, id, 1)
	if not bag.inputs.has(id):
		me.who.unload_mags(id)
	held = ""
	Net.world.sound("break", me.global_position + Vector3.UP)
	_tell(func() -> String: return L.t("%s의 %s이(가) 부서졌습니다") % [me.who.display_name(), ItemDB.get_display_name(id)])

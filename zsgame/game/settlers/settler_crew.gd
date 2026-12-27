## 따라다니는 전투 동료의 규칙(몸이 있든 없든): 누구를 따르는지, 명령, 끼니와 치료, 뒤따라오기, 돌아가기, 일으키기.
## 눈에 보이는 몸이 걷고 싸우는 일은 SettlerEscort, 무기는 SettlerArms가 한다.
class_name SettlerCrew
extends RefCounted

const ASKS := ["follow", "stay", "free", "quiet", "home"]
const CRUMB_GAP := 2.0  # 발자취를 이만큼마다 적는다
const CRUMBS := 40
const WALK_IN := 40.0  # 몸 없이 뒤따라올 때 이만큼까지 다가온다
const PART_SEC := 12.0  # 기지로 떠나는 모습을 보이는 시간
const CALL_RANGE := 45.0  # 휘파람이 기지에서 쉬는 동료에게 들리는 거리
const MEDICINE := ["bandage", "first_aid_kit"]
const PACK_BANDAGES := 4
const PACK_AMMO := 60

static var _trails: Dictionary = {}  # 앞서가는 사람(인스턴스 번호) -> 지나온 자리들(오래된 것부터)


# ---------------------------------------------------------------- 누구의 동료인가

## 이 동료가 따르는 사람. 게임에 없으면 null.
static func leader_of(s: Settler) -> Player:
	if Net.is_guest():
		return Players.me() if s.lead_seat == Net.my_seat else null
	if s.leader.is_empty():
		return Players.me()
	for p in Net.guests():
		if p.key == s.leader and is_instance_valid(p.body):
			return p.body
	return null


static func key_of(p: Player) -> String:
	for g in Net.guests():
		if g.body == p:
			return g.key
	return ""


## 그 사람의 자리 번호(손님에게는 열쇠 대신 이것을 알린다). 게임에 없으면 -1.
static func seat_of(key: String) -> int:
	for g in Net.guests():
		if g.key == key:
			return g.seat
	return 0 if key.is_empty() else -1


static func is_mine(s: Settler, p: Player) -> bool:
	return s.is_escorting() and p != null and leader_of(s) == p


## p가 데리고 다니는 동료들.
static func mates(sys: SettlerSystem, p: Player) -> Array[Settler]:
	return sys.people.filter(func(s: Settler) -> bool: return is_mine(s, p) and s.parting <= 0.0)


## 따라다니는 동료들의 몸: 플레이어의 총알과 무기는 이들을 지나간다.
static func friend_rids() -> Array[RID]:
	var out: Array[RID] = []
	for b in SettlerBody.everyone:
		if b.who.is_escorting():
			out.append(b.get_rid())
	return out


## p가 가진 붕대와 구급상자의 수.
static func bandages(p: Player, _s: Settler = null) -> int:
	return MEDICINE.reduce(func(sum: int, id: String) -> int: return sum + p.inventory.count_item(id), 0)


# ---------------------------------------------------------------- 명령

## 명령을 따를 수 없는 까닭("" = 따름).
static func order_block(sys: SettlerSystem, s: Settler, p: Player, what: String) -> String:
	if s.job != "escort" or not ASKS.has(what):
		return L.t("전투 동료가 아닙니다")
	if not s.is_here() or s.is_down():
		return L.t("%s: 지금은 움직일 수 없어") % s.display_name()
	if what == "follow" and s.order == "home":
		if mates(sys, p).size() >= int(SettlerDB.num("escort", "per_leader")):
			return L.t("한 번에 %d명까지 데리고 다닐 수 있습니다") % int(SettlerDB.num("escort", "per_leader"))
		return ""
	if not is_mine(s, p):
		return L.t("%s: 지금은 다른 사람과 함께 다니고 있어") % s.display_name() if s.is_escorting() else L.t("먼저 함께 나서자고 하세요")
	return ""


static func give_order(sys: SettlerSystem, s: Settler, p: Player, what: String) -> bool:
	if order_block(sys, s, p, what) != "":
		return false
	match what:
		"follow":
			if s.order == "home":
				s.leader = key_of(p)
				s.clear_steps()
				s.hiding = false
			s.order = "follow"
			s.parting = 0.0
		"stay":
			s.order = "stay"
			s.post = s.pos
		"free", "quiet":
			s.quiet = what == "quiet"
		"home":
			go_home(sys, s)
	return true


## 대답 한마디.
static func answer(s: Settler, what: String) -> String:
	var said: String = {"follow": "알았어, 따라갈게", "stay": "여기서 기다릴게", "free": "보이는 대로 쏠게", "quiet": "먼저 쏘지 않을게", "home": "기지로 돌아갈게"}[what]
	return "%s: %s" % [s.display_name(), L.t(said)]


## 기지로 돌려보낸다. 멀면 떠나는 모습을 잠깐 보이고 걸어서 걸릴 시간 뒤에 닿는다.
static func go_home(sys: SettlerSystem, s: Settler) -> void:
	s.order = "home"
	s.mood = ""
	s.clear_steps()
	if s.pos.distance_to(s.home) < float(SettlerDB.cfg()["work_radius"]) * 1.5 and s.body != null:
		s.body.escort.stop()
		return
	s.parting = PART_SEC
	if s.body == null:
		_set_out(sys, s)


static func _set_out(sys: SettlerSystem, s: Settler) -> void:
	s.parting = 0.0
	s.arrive_left = clampf(s.pos.distance_to(s.home) / SettlerDB.num("escort", "travel_speed"), 5.0, SettlerDB.num("invite", "travel_max"))
	s.pos = s.home
	sys._drop_body(s)


# ---------------------------------------------------------------- 시간

static func tick(sys: SettlerSystem, s: Settler, dt: float, skipping: bool) -> void:
	if s.fallen_left > 0.0:
		s.fallen_left -= dt
		if s.fallen_left <= 0.0:
			s.fallen_left = 0.0
			s.order = "home"
			sys._drop_body(s)
			s.pos = s.home
			sys.knock_down(s)
		return
	if s.parting > 0.0:
		s.parting -= dt
		if s.body == null or s.parting <= 0.0 or s.parting < PART_SEC - 3.0 and not is_seen(sys, s.pos):
			_set_out(sys, s)
		return
	var lead := leader_of(s)
	if lead == null:  # 따르던 사람이 게임에서 나갔다
		go_home(sys, s)
		return
	var calm := s.body == null or s.body.escort.is_calm()
	if calm and s.is_hungry():
		_eat(sys, s)
		if s.is_starving():
			lead.tell(L.t("%s: 배가 너무 고파서 기지로 돌아갈게") % s.display_name())
			go_home(sys, s)
			return
	s.health = minf(SettlerDB.num("health", "max"), s.health + SettlerDB.num("health", "regen") * dt)
	if s.body == null and s.order == "follow" and not skipping:
		_trail_after(sys, s, lead, dt)


## 짐의 음식, 없으면 곁 보관함의 음식을 먹는다.
static func _eat(sys: SettlerSystem, s: Settler) -> void:
	var c: Dictionary = SettlerDB.cfg()["meal"]
	var bag: Array[FactorySim.Machine] = [s.pack()]
	var need := float(c["points"])
	for item: String in c["eats"]:
		while need > 0.0 and int(s.bag.inputs.get(item, 0)) > 0:
			sys.sim().take(bag[0], item, 1)
			need -= SettlerDB.food_points(item)
	if need > 0.0:
		var stores := StorageNet.near(sys.sim(), s.pos)
		var food := SettlerJobs.meal_items(stores)
		for item: String in food:
			for m in stores:
				while need > 0.0 and sys.sim().take(m, item, 1) > 0:
					need -= SettlerDB.food_points(item)
	var share := clampf(1.0 - need / float(c["points"]), 0.0, 1.0)
	if share > 0.0:
		s.fed = maxf(0.0, s.fed) + float(c["every"]) * share


## 플레이어가 멀리 있어 몸이 없을 때: 사람보다 조금 빠르게 땅 위로 뒤따라온다.
static func _trail_after(sys: SettlerSystem, s: Settler, lead: Player, dt: float) -> void:
	var to := lead.global_position
	var far := Vector2(to.x - s.pos.x, to.z - s.pos.z).length()
	if far < WALK_IN and not s.adrift or lead.stats.dead or MovingFloor.under(lead) != MovingFloor.NONE:
		return
	var step := SettlerDB.num("escort", "travel_speed") * dt
	var on := Vector2(s.pos.x, s.pos.z).move_toward(Vector2(to.x, to.z), step)
	s.pos = Vector3(on.x, s.pos.y, on.y)
	var cm := sys.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		s.pos.y = cm.gen.height(on.x, on.y)
		s.adrift = cm.gen.island != null and cm.gen.water_level(on.x, on.y) > s.pos.y + 0.6


# ---------------------------------------------------------------- 발자취

## 동료가 따라다니는 사람마다 지나온 자리를 적는다.
static func note_trails(sys: SettlerSystem) -> void:
	for p in Players.all():
		if mates(sys, p).is_empty():
			_trails.erase(p.get_instance_id())
			continue
		if not p.is_on_floor() or p.seat.is_mounted() or p.water.swimming or MovingFloor.under(p) != MovingFloor.NONE:
			continue
		var trail: PackedVector3Array = _trails.get(p.get_instance_id(), PackedVector3Array())
		var at := p.global_position
		if not trail.is_empty():
			var gap := trail[-1].distance_to(at)
			if gap < CRUMB_GAP:
				continue
			if gap > 30.0:  # 다른 곳에서 일어났거나 탈것으로 멀리 왔다
				trail.clear()
		trail.append(at)
		if trail.size() > CRUMBS:
			trail.remove_at(0)
		_trails[p.get_instance_id()] = trail


## 앞서가는 사람의 뒤쪽 발자취 가운데 아무도 보지 않는 가장 가까운 자리. 없으면 Vector3.INF.
static func hidden_crumb(sys: SettlerSystem, lead: Player, nearest := 5.0) -> Vector3:
	var trail: PackedVector3Array = _trails.get(lead.get_instance_id(), PackedVector3Array())
	for i in range(trail.size() - 1, -1, -1):
		if trail[i].distance_to(lead.global_position) >= nearest and not is_seen(sys, trail[i]):
			return trail[i]
	return Vector3.INF


## 이 자리에 선 사람이 누군가의 눈에 보이는가.
static func is_seen(sys: SettlerSystem, at: Vector3) -> bool:
	var space := sys.get_world_3d().direct_space_state
	for p in Players.all():
		var eye := p.get_eye_position()
		var to := at + Vector3.UP * 1.2 - eye
		if to.length() < 3.0 or to.length() < 60.0 and to.normalized().dot(p.get_aim_direction()) > 0.35 and not AreaHit.is_covered(space, eye, at + Vector3.UP * 1.2):
			return true
	return false


# ---------------------------------------------------------------- 쓰러짐과 치료

static func fall(s: Settler) -> void:
	s.health = 1.0
	s.fallen_left = SettlerDB.num("escort", "held_sec")
	Players.tell_all(func(_p: Player) -> String: return L.josa(L.t("%s이(가) 쓰러졌습니다! %d초 안에 붕대로 일으켜 주세요") % [s.display_name(), int(s.fallen_left)]))


static func revive(s: Settler) -> void:
	s.fallen_left = 0.0
	s.health = SettlerDB.num("health", "max") * SettlerDB.num("escort", "revive")


## 짐의 붕대나 구급상자 하나를 쓴다. 없으면 false.
static func use_medicine(sys: SettlerSystem, s: Settler) -> bool:
	for id: String in MEDICINE:
		if int(s.bag.inputs.get(id, 0)) > 0:
			sys.sim().take(s.pack(), id, 1)
			var heals := SettlerDB.num("escort", "heal") * (2.0 if id == "first_aid_kit" else 1.0)
			s.health = minf(SettlerDB.num("health", "max"), s.health + heals)
			return true
	return false


static func has_medicine(s: Settler) -> bool:
	return MEDICINE.any(func(id: String) -> bool: return int(s.bag.inputs.get(id, 0)) > 0)


## 동료가 쓸 수 있는 물건인가: 무기, 가진 총의 탄약, 치료, 음식.
static func is_useful(s: Settler, item: String) -> bool:
	if is_firearm_ammo(s, item) or MEDICINE.has(item) or SettlerDB.food_points(item) > 0.0:
		return true
	return SettlerArms.is_firearm(item) or float(ItemDB.get_weapon(item).get("damage", 0.0)) >= 20.0


static func is_firearm_ammo(s: Settler, item: String) -> bool:
	return s.bag.inputs.keys().any(func(id: String) -> bool: return SettlerArms.is_firearm(id) and str(ItemDB.get_gun(id)["ammo"]) == item)


# ---------------------------------------------------------------- 기지에서

## 쉬는 동안 짐을 채운다: 가진 총의 탄약과 붕대. 보관함에 있는 것의 절반까지만 가져간다.
static func restock(sys: SettlerSystem, s: Settler, stores: Array[FactorySim.Machine]) -> Array:
	s.note = "함께 나설 때를 기다림"
	var want := {}
	var room := sys.sim().room_for(s.pack(), "")
	var goals := {"bandage": PACK_BANDAGES}
	for id: String in s.bag.inputs:
		if SettlerArms.is_firearm(id):
			goals[str(ItemDB.get_gun(id)["ammo"])] = PACK_AMMO
	for item: String in goals:
		var n := mini(int(goals[item]) - int(s.bag.inputs.get(item, 0)), SettlerJobs.stock(stores, item) / 2)
		n = mini(mini(n, room), int(SettlerDB.cfg()["carry_max"]) - FactorySim._total(want))
		if n > 0:
			want[item] = n
			room -= n
	if want.is_empty():
		return []
	s.note = ""
	var out := SettlerJobs._fetch(sys, stores, want)
	var st := sys.bed_step(s)
	st.merge({"act": "busy", "sec": 2.0, "do": "pack"}, true)
	out.append(st)
	return out


static func finish_restock(s: Settler) -> void:
	for item: String in s.carry.keys():
		s.drop_carry(item, Vehicle.sim().insert(s.pack(), item, int(s.carry[item]), s.worn.get(item, [])))


## 하는 일 한 줄(status_key).
static func status_key(s: Settler) -> String:
	if s.is_fallen():
		return "쓰러짐! 붕대로 일으켜야 함"
	if s.parting > 0.0:
		return "기지로 돌아가는 중"
	if s.body != null and s.body.foe != null:
		return "싸우는 중"
	if s.mood != "":
		return s.mood
	if s.order == "stay":
		return "여기서 기다리는 중"
	return "따라다니는 중" if s.body != null else "멀리서 뒤따라오는 중"

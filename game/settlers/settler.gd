## 기지에 사는 생존자 한 사람의 상태(모습 없음). 할 일은 걸음(step)의 목록이고, SettlerSystem이 시간을 흘려 준다.
## 플레이어가 멀리 있어 몸(SettlerBody)이 없을 때도 같은 걸음을 같은 속도로 밟는다.
class_name Settler
extends RefCounted

## 마을에서의 이름표(SurvivorRegistry의 key). 돌려보내면 이 자리로 간다.
var key := ""
var seed_value := 0
var character := ""
var role := ""
var job := "haul"
var bed_id := 0
## 침대 자리(일하는 범위와 보관함을 찾는 가운데)
var home := Vector3.ZERO
var pos := Vector3.ZERO
var health := 1.0
## 다음 끼니까지 남은 시간(초). 0보다 작으면 배고픔
var fed := 0.0
var down_left := 0.0
var arrive_left := 0.0
## 들고 있는 것
var carry: Dictionary = {}
## 들고 있는 무기·도구의 남은 내구도(아이템 → [수, …], 앞에서부터. 없으면 새것)
var worn: Dictionary = {}
## 수리할 때 재료마다 아직 치르지 않은 소수 몫
var debt: Dictionary = {}
## 보초: 총에 든 탄
var rounds := 0
## 오늘 한 일: 아이템 → 개수, "repair" → 고친 곳
var tally: Dictionary = {}

# 전투 동료(job = escort)
const ORDERS := ["follow", "stay", "home"]
## 누구를 따르는가: "" = 방장(혼자 하는 게임의 나), 아니면 손님의 열쇠(GuestBook)
var leader := ""
var lead_seat := 0  ## 그 사람의 자리 번호(방장이 손님에게 알려 줌)
var order := "home"
## 조용히: 먼저 쏘지 않는다
var quiet := false
## 기다리는 자리(order = stay)
var post := Vector3.ZERO
## 짐: 총·탄약·붕대·음식. 차의 짐칸처럼 넣고 뺀다
var bag := FactorySim.Machine.new()
## 총마다 탄창에 든 탄
var mags: Dictionary = {}
## 쓰러져 버티는 남은 시간. 이 안에 일으켜 주면 다시 싸운다
var fallen_left := 0.0
## 기지로 돌아가려고 떠나는 모습을 보이는 남은 시간
var parting := 0.0
## 몸 없이 뒤따라오다 물 위에 있음(몸을 세우지 않는다)
var adrift := false

## 밟을 걸음들 {at, reach, act, sec, do, …}. 저장하지 않는다(불러오면 다시 정함)
var steps: Array = []
var working := false
var work_left := 0.0
## 못 하고 있는 까닭(일할 것이 없거나 재료가 없음). 화면에 보인다
var note := ""
var asleep := false
## 위험을 피해 침대 곁에 숨어 있음
var hiding := false
## 많이 다쳐서 나을 때까지 쉬는 중(danger.weak 밑으로 떨어지면 켜지고 danger.well까지 나으면 꺼짐)
var weary := false
var cozy := 0.0
var body: SettlerBody = null
## 밖에서 싸우는 동료의 처지 한 줄(SettlerCrew)
var mood := ""
var told := ""  ## 손님의 화면: 방장이 알려 준 하는 일(SettlerSystem.status_key)


func _init() -> void:
	bag.type = "pack"
	bag.def = {"capacity": int(SettlerDB.num("escort", "bag"))}


## 짐을 넣고 뺄 때 쓰는 보관함.
func pack() -> FactorySim.Machine:
	bag.pos = pos
	return bag


## 지금 밖에서 누군가를 따라다니거나 기다리는가(기지에서 쉬는 동료는 아님).
func is_escorting() -> bool:
	return job == "escort" and (order != "home" or parting > 0.0)


func step() -> Dictionary:
	return steps[0] if not steps.is_empty() else {}


func clear_steps() -> void:
	steps.clear()
	working = false
	work_left = 0.0
	asleep = false


func is_down() -> bool:
	return down_left > 0.0 or fallen_left > 0.0


func is_fallen() -> bool:
	return fallen_left > 0.0


func update_weary() -> void:
	var full := SettlerDB.num("health", "max")
	weary = health < full * SettlerDB.num("danger", "well" if weary else "weak")


func is_here() -> bool:
	return arrive_left <= 0.0


func is_hungry() -> bool:
	return fed <= 0.0


func is_starving() -> bool:
	return fed <= -SettlerDB.num("meal", "starve_after")


func display_name() -> String:
	return L.t(str(SurvivorDB.character(character).get("name", character)))


func offers() -> Array:
	return SurvivorDB.role(role).get("offers", [])


## 거래 창구(마을에 있을 때와 같은 물건, 같은 하루 횟수).
func counter(tree: SceneTree) -> TradeCounter:
	var c := TradeCounter.new()
	c.attach(key, offers(), tree.get_first_node_in_group(SurvivorRegistry.GROUP) as SurvivorRegistry)
	return c


## 거래 창 내용.
func panel_info(tree: SceneTree, inv: Inventory) -> Dictionary:
	return {"title": full_name(), "note": "", "actions": counter(tree).rows(inv)}


func prompt(sys: SettlerSystem) -> String:
	if is_fallen():
		var p := Players.viewer()
		return L.t("[E] %s 일으키기 (붕대 %d개)") % [display_name(), SettlerCrew.bandages(p, self) if p != null else 0]
	return L.t("[E] %s · %s") % [full_name(), sys.status_text(self)]


func full_name() -> String:
	return "%s (%s)" % [display_name(), L.t(str(SurvivorDB.role(role).get("title", role)))]


## 일하는 빠르기. 잘하는 일이면 빠르고, 침대 둘레가 아늑할수록 빠르고, 배고프면 느리다.
func work_rate() -> float:
	var r := 1.0 + SettlerDB.num("rate", "comfort") * cozy / 100.0
	if SettlerDB.has_perk(role, job):
		r *= SettlerDB.num("rate", "perk")
	return r * (SettlerDB.num("meal", "hungry_rate") if is_hungry() else 1.0)


func add_carry(item: String, n: int, wear: Array = []) -> void:
	if n > 0:
		carry[item] = int(carry.get(item, 0)) + n
		if not wear.is_empty():
			worn[item] = worn.get(item, []) + wear


func drop_carry(item: String, n: int) -> void:
	carry[item] = int(carry.get(item, 0)) - n
	if worn.has(item):
		worn[item] = (worn[item] as Array).slice(n)
	if int(carry[item]) <= 0:
		carry.erase(item)
	if worn.has(item) and (not carry.has(item) or (worn[item] as Array).is_empty()):
		worn.erase(item)


## 짐과 탄창에 든 것을 손에 옮긴다(동료 일을 그만둘 때: 보관함에 넣으러 간다).
func unpack() -> void:
	unload_mags()
	for item: String in bag.inputs.keys():
		var n := Vehicle.sim().take(bag, item, int(bag.inputs[item]))
		add_carry(item, n, Vehicle.sim().last_taken_wear)


## 탄창에 든 탄을 짐으로 도로 뺀다. gun이 있으면 그 총만.
func unload_mags(gun := "") -> void:
	for id: String in mags.keys():
		if gun.is_empty() or id == gun:
			var ammo := str(ItemDB.get_gun(id).get("ammo", ""))
			if ItemDB.has_item(ammo):
				bag.inputs[ammo] = int(bag.inputs.get(ammo, 0)) + int(mags[id])
			mags.erase(id)


func count_done(what: String, n: int) -> void:
	if n > 0:
		tally[what] = int(tally.get(what, 0)) + n


func to_dict() -> Dictionary:
	var d := {
		"key": key, "seed": seed_value, "character": character, "role": role, "job": job, "bed": bed_id,
		"home": [home.x, home.y, home.z], "pos": [pos.x, pos.y, pos.z], "health": health, "fed": fed,
		"down": down_left, "arrive": arrive_left, "carry": carry.duplicate(), "debt": debt.duplicate(),
		"rounds": rounds, "tally": tally.duplicate(),
	}
	if not worn.is_empty():
		d["worn"] = worn.duplicate(true)
	if job == "escort":
		d["escort"] = {"leader": leader, "order": order, "quiet": quiet, "post": [post.x, post.y, post.z], "mags": mags.duplicate(), "fallen": fallen_left}
	if not bag.inputs.is_empty():
		d["bag"] = {"items": bag.inputs.duplicate(), "wear": bag.wear.duplicate(true)}
	return d


## 저장에서 되살린다. 모르는 사람이면 null.
static func from_dict(d: Dictionary) -> Settler:
	var s := Settler.new()
	s.key = str(d.get("key", ""))
	s.seed_value = int(d.get("seed", 0))
	s.character = str(d.get("character", ""))
	s.role = str(d.get("role", ""))
	if s.key == "" or SurvivorDB.character(s.character).is_empty() or SurvivorDB.role(s.role).is_empty():
		return null
	s.job = str(d.get("job", "haul"))
	if not SettlerDB.jobs().has(s.job):
		s.job = "haul"
	s.bed_id = int(d.get("bed", 0))
	s.home = _vec(d.get("home"))
	s.pos = _vec(d.get("pos"))
	s.health = clampf(float(d.get("health", 1.0)), 1.0, SettlerDB.num("health", "max"))
	s.fed = float(d.get("fed", 0.0))
	s.down_left = maxf(0.0, float(d.get("down", 0.0)))
	s.arrive_left = maxf(0.0, float(d.get("arrive", 0.0)))
	s.carry = _counts(d.get("carry"))
	s.rounds = maxi(0, int(d.get("rounds", 0)))
	s.tally = _counts(d.get("tally"), false)
	s.worn = _wears(d.get("worn"), s.carry)
	if d.get("bag") is Dictionary:
		s.bag.inputs = _counts(d["bag"].get("items"))
		s.bag.wear = _wears(d["bag"].get("wear"), s.bag.inputs)
	if s.job == "escort" and d.get("escort") is Dictionary:
		s._load_escort(d["escort"])
	var owed: Variant = d.get("debt")
	if owed is Dictionary:
		for k: String in owed:
			s.debt[k] = clampf(float(owed[k]), 0.0, 1.0)
	return s


func _load_escort(d: Dictionary) -> void:
	leader = str(d.get("leader", ""))
	lead_seat = int(d.get("seat", 0))
	order = str(d.get("order", "home"))
	if not ORDERS.has(order):
		order = "home"
	quiet = bool(d.get("quiet", false))
	post = _vec(d.get("post"))
	mags = _counts(d.get("mags"))
	for id: String in mags.keys():
		if not bag.inputs.has(id):
			mags.erase(id)
		else:
			mags[id] = mini(int(mags[id]), int(ItemDB.get_gun(id).get("magazine", 0)))
	fallen_left = clampf(float(d.get("fallen", 0.0)), 0.0, SettlerDB.num("escort", "held_sec"))


static func _vec(v: Variant) -> Vector3:
	return Vector3(v[0], v[1], v[2]) if v is Array and (v as Array).size() == 3 else Vector3.ZERO


static func _counts(v: Variant, items_only := true) -> Dictionary:
	var out := {}
	if v is Dictionary:
		for k: String in v:
			if int(v[k]) > 0 and (not items_only or ItemDB.has_item(k)):
				out[k] = int(v[k])
	return out


## 내구도 기록: 가진 물건의 것만, 가진 수만큼.
static func _wears(v: Variant, items: Dictionary) -> Dictionary:
	var out := {}
	if v is Dictionary:
		for k: String in v:
			if items.has(k) and v[k] is Array and ItemDB.has_durability(k):
				var list: Array = (v[k] as Array).map(func(w: Variant) -> int: return clampi(int(w), 1, ItemDB.get_max_durability(k))).slice(0, int(items[k]))
				if not list.is_empty():
					out[k] = list
	return out

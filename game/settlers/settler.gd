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
## 수리할 때 재료마다 아직 치르지 않은 소수 몫
var debt: Dictionary = {}
## 보초: 총에 든 탄
var rounds := 0
## 오늘 한 일: 아이템 → 개수, "repair" → 고친 곳
var tally: Dictionary = {}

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
var told := ""  ## 손님의 화면: 방장이 알려 준 하는 일(SettlerSystem.status_key)


func step() -> Dictionary:
	return steps[0] if not steps.is_empty() else {}


func clear_steps() -> void:
	steps.clear()
	working = false
	work_left = 0.0
	asleep = false


func is_down() -> bool:
	return down_left > 0.0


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
	return L.t("[E] %s · %s") % [full_name(), sys.status_text(self)]


func full_name() -> String:
	return "%s (%s)" % [display_name(), L.t(str(SurvivorDB.role(role).get("title", role)))]


## 일하는 빠르기. 잘하는 일이면 빠르고, 침대 둘레가 아늑할수록 빠르고, 배고프면 느리다.
func work_rate() -> float:
	var r := 1.0 + SettlerDB.num("rate", "comfort") * cozy / 100.0
	if SettlerDB.has_perk(role, job):
		r *= SettlerDB.num("rate", "perk")
	return r * (SettlerDB.num("meal", "hungry_rate") if is_hungry() else 1.0)


func add_carry(item: String, n: int) -> void:
	if n > 0:
		carry[item] = int(carry.get(item, 0)) + n


func drop_carry(item: String, n: int) -> void:
	carry[item] = int(carry.get(item, 0)) - n
	if int(carry[item]) <= 0:
		carry.erase(item)


func count_done(what: String, n: int) -> void:
	if n > 0:
		tally[what] = int(tally.get(what, 0)) + n


func to_dict() -> Dictionary:
	return {
		"key": key, "seed": seed_value, "character": character, "role": role, "job": job, "bed": bed_id,
		"home": [home.x, home.y, home.z], "pos": [pos.x, pos.y, pos.z], "health": health, "fed": fed,
		"down": down_left, "arrive": arrive_left, "carry": carry.duplicate(), "debt": debt.duplicate(),
		"rounds": rounds, "tally": tally.duplicate(),
	}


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
	var owed: Variant = d.get("debt")
	if owed is Dictionary:
		for k: String in owed:
			s.debt[k] = clampf(float(owed[k]), 0.0, 1.0)
	return s


static func _vec(v: Variant) -> Vector3:
	return Vector3(v[0], v[1], v[2]) if v is Array and (v as Array).size() == 3 else Vector3.ZERO


static func _counts(v: Variant, items_only := true) -> Dictionary:
	var out := {}
	if v is Dictionary:
		for k: String in v:
			if int(v[k]) > 0 and (not items_only or ItemDB.has_item(k)):
				out[k] = int(v[k])
	return out

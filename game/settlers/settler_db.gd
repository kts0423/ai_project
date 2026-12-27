## 기지에 데려온 생존자의 규칙(data/settlers.json) 읽기·확인.
class_name SettlerDB
extends RefCounted

const PATH := "res://data/settlers.json"
const ICON := "res://assets/icons/crew/%s.png"

static var _cfg: Dictionary = {}


static func cfg() -> Dictionary:
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(PATH)
	return _cfg


## 묶음(section)의 숫자 하나.
static func num(section: String, key: String) -> float:
	return float((cfg()[section] as Dictionary)[key])


static func jobs() -> Array:
	return (cfg()["jobs"] as Dictionary).keys()


static func job_name(id: String) -> String:
	return L.t(str(cfg()["jobs"][id]["name"])) if cfg()["jobs"].has(id) else ""


## 부를 때 고르는 맡은 일 셋.
static func roles() -> Array:
	return cfg()["roles"]


static func job_desc(id: String) -> String:
	return L.t(str(cfg()["jobs"][id]["desc"]))


## 맡은 일·명령의 그림(흰색이라 쓰는 쪽에서 색을 곱한다).
static func icon(id: String) -> Texture2D:
	return load(ICON % id) as Texture2D


static func job_icon(id: String) -> Texture2D:
	return icon(str(cfg()["jobs"][id]["icon"])) if cfg()["jobs"][id].has("icon") else null


static func has_perk(role: String, job: String) -> bool:
	return (cfg()["perks"].get(role, []) as Array).has(job)


static func validate() -> PackedStringArray:
	var errors: PackedStringArray = []
	var c := cfg()
	if c.is_empty():
		return PackedStringArray(["파일 없음 " + PATH])
	var items: Array = (c["meal"]["eats"] as Array) + (c["farm"]["waters"] as Array) + [c["guard"]["ammo"]]
	for k: String in c["gather"]["kinds"]:
		var g: Dictionary = c["gather"]["kinds"][k]
		items.append(g["item"])
		if g["tool"] != "":
			items.append(g["tool"])
	for m: String in c["haul"]["feed"]:
		items.append(c["haul"]["feed"][m]["item"])
		if MachineDB.get_def(m).is_empty():
			errors.append("모르는 기계: %s" % m)
	for id: String in items:
		if not ItemDB.has_item(id):
			errors.append("모르는 아이템: %s" % id)
	for id: String in c["meal"]["eats"]:
		if food_points(id) <= 0.0:
			errors.append("음식이 아님: %s" % id)
	for r: Dictionary in c["cook"]["recipes"]:
		if CraftingDB.get_recipe(str(r["id"])).is_empty():
			errors.append("모르는 제작법: %s" % r["id"])
	for id: String in c["roles"]:
		if not c["jobs"].has(id) or not ResourceLoader.exists(ICON % str(c["jobs"][id].get("icon", ""))):
			errors.append("맡은 일이 없거나 그림이 없음: %s" % id)
	for role: String in SurvivorDB.roles():
		if not c["perks"].has(role):
			errors.append("잘하는 일 없음: %s" % role)
	for role: String in c["perks"]:
		for j: String in c["perks"][role]:
			if not c["jobs"].has(j):
				errors.append("모르는 일: %s" % j)
	return errors


static func food_points(item: String) -> float:
	return float(ItemDB.get_item(item).get("use", {}).get("hunger", 0.0))

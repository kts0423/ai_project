## 채집 대상 정의(data/harvest.json): 나무·바위·광맥·고철 더미·덤불의 양, 필요한 도구, 약점 규칙.
class_name HarvestDB
extends RefCounted

## 바위처럼 둥근 것(충돌 공, 캘수록 작아짐)
const ROCKS := ["rock", "iron", "sulfur", "iron_rich", "copper"]

## 베면 쓰러지는 것(기둥 모양 충돌, 옆에서 치는 약점, 화살이 박힘)
const TREES := ["tree", "tree_snow", "palm", "dead_tree", "cactus"]

const PATH := "res://data/harvest.json"

static var _cfg: Dictionary = {}


static func cfg() -> Dictionary:
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(PATH)
	return _cfg


static func kinds() -> PackedStringArray:
	return PackedStringArray((cfg()["nodes"] as Dictionary).keys())


static func def(kind: String) -> Dictionary:
	return cfg()["nodes"].get(kind, {})


static func weak(key: String) -> float:
	return float(cfg()["weak_spot"][key])


static func is_tree(kind: String) -> bool:
	return kind in TREES


## 베어서 나무를 얻는 것인가(벌목기와 생존자가 찾는 것).
static func gives_wood(kind: String) -> bool:
	return is_tree(kind) and str(def(kind).get("item", "")) == "wood"


## 생존자가 채집할 때 같은 일로 치는 종류(눈 덮인 나무·야자수·마른 나무도 "tree").
static func gather_as(kind: String) -> String:
	return "tree" if gives_wood(kind) else kind


## 휘둘러 캐는 대상인가(나무·바위·광맥). 아니면 E로 줍듯이 모은다(고철 더미·덤불).
static func is_strike(kind: String) -> bool:
	return bool(def(kind).get("strike", false))


## 이 도구(장착한 아이템 id, "" = 맨손)로 kind를 캐는 힘. 0이면 못 캔다.
static func power(kind: String, item_id: String) -> float:
	var d := def(kind)
	var hand := float(d.get("hand", 1.0))
	if item_id.is_empty():
		return hand
	return maxf(hand, float(ItemDB.get_tool(item_id).get(str(d.get("skill", "none")), hand)))


static func can_harvest(kind: String, item_id: String) -> bool:
	return power(kind, item_id) >= maxf(float(def(kind).get("min_power", 0.0)), 0.01)


## 한 번 칠 때 얻는 양(남은 양은 따지지 않음).
static func amount(kind: String, item_id: String, bonus := 0.0) -> int:
	if not can_harvest(kind, item_id):
		return 0
	return maxi(1, roundi(float(def(kind).get("per_hit", 1)) * power(kind, item_id) * (1.0 + bonus)))


## 데이터 검사(시험·자체 점검용): 문제 설명 목록.
static func validate() -> PackedStringArray:
	var out: PackedStringArray = []
	for kind in kinds():
		var d := def(kind)
		var items: Array = [str(d.get("item", ""))]
		items.append_array((d.get("finish", {}) as Dictionary).keys())
		items.append_array((d.get("chance", {}) as Dictionary).keys())
		for id: String in items:
			if not ItemDB.has_item(id):
				out.append("%s: 없는 아이템 %s" % [kind, id])
		if int(d.get("capacity", 0)) <= 0 or int(d.get("per_hit", 0)) <= 0 or float(d.get("respawn", 0.0)) <= 0.0:
			out.append("%s: capacity·per_hit·respawn은 0보다 커야 함" % kind)
		if not Fx.KINDS.has(str(d.get("fx", ""))):
			out.append("%s: 없는 입자 %s" % [kind, d.get("fx", "")])
		var doable := can_harvest(kind, "")
		for id in ItemDB.get_all_ids():
			doable = doable or can_harvest(kind, id)
		if not doable:
			out.append("%s: 캘 수 있는 도구가 없음" % kind)
	return out

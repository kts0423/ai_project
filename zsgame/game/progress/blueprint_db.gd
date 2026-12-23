## 설계도(data/blueprints.json): 기술 연구에 들어 있지 않은 제작법 하나를 여는 물건. 플레이어가 배운 것은 TechState.blueprints.
## 배우는 길 두 가지: 설계도를 구해서 쓰기, 작업대에서 같은 물건을 뜯어보기(analyze = 드는 고철).
class_name BlueprintDB
extends RefCounted

const PATH := "res://data/blueprints.json"
const CURRENCY := "scrap_metal"

static var _list: Dictionary = {}
static var _by_item: Dictionary = {}


static func all() -> Dictionary:
	if _list.is_empty():
		_list = DataFiles.load_dict(PATH).get("blueprints", {})
		for id: String in _list:
			_by_item[str(_list[id]["item"])] = id
	return _list


## 설계도로만 열리는 제작법인가
static func has(recipe: String) -> bool:
	return all().has(recipe)


## 이 물건(설계도)이 가르치는 제작법. 설계도가 아니면 "".
static func recipe_of(item: String) -> String:
	all()
	return str(_by_item.get(item, ""))


static func item_of(recipe: String) -> String:
	return str(all()[recipe]["item"]) if has(recipe) else ""


## 뜯어볼 물건 = 제작법의 결과물
static func sample_of(recipe: String) -> String:
	var out: Dictionary = CraftingDB.get_recipe(recipe).get("outputs", {})
	return str(out.keys()[0]) if not out.is_empty() else ""


## 뜯어보는 데 드는 것 {아이템: 수}
static func analyze_cost(recipe: String) -> Dictionary:
	return {sample_of(recipe): 1, CURRENCY: int(all()[recipe]["analyze"])} if has(recipe) else {}


static func validate() -> PackedStringArray:
	var out: PackedStringArray = []
	if all().is_empty():
		out.append("설계도 없음 " + PATH)
	for id: String in all():
		if not CraftingDB.is_hand_recipe(id):
			out.append("%s: 손으로 만드는 제작법이 아님" % id)
		if not ItemDB.has_item(item_of(id)):
			out.append("%s: 없는 설계도 아이템 %s" % [id, item_of(id)])
		if not TechDB.unlocked_by("recipes", id).is_empty():
			out.append("%s: 기술 연구와 겹침" % id)
		if int(all()[id].get("analyze", 0)) <= 0:
			out.append("%s: analyze는 1 이상" % id)
	return out

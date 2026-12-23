## 자판기가 파는 것(data/shops.json) 읽기·확인. 교환 형식은 생존자(survivors.json)와 같다.
class_name ShopDB
extends RefCounted

const PATH := "res://data/shops.json"

static var _shops: Dictionary = {}


static func shops() -> Dictionary:
	if _shops.is_empty():
		_shops = DataFiles.load_dict(PATH).get("shops", {})
	return _shops


static func get_shop(id: String) -> Dictionary:
	return shops().get(id, {})


static func validate() -> PackedStringArray:
	var out: PackedStringArray = []
	if shops().is_empty():
		out.append("파일 없음 " + PATH)
	for id: String in shops():
		for k: String in ["name", "sign", "color"]:
			if str(get_shop(id).get(k, "")).is_empty():
				out.append("%s: %s 없음" % [id, k])
		out.append_array(TradeCounter.validate_offers(id, get_shop(id).get("offers", [])))
	return out


## 상점과 상인의 모든 교환(되팔기 고리 확인용).
static func every_offer() -> Array:
	var out: Array = []
	for id: String in shops():
		out.append_array(get_shop(id)["offers"])
	for id: String in SurvivorDB.roles() + SurvivorDB.outpost_roles():
		out.append_array(SurvivorDB.role(id)["offers"])
	return out

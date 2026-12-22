## 교환 창구 하나: 교환 목록(give를 내고 get을 받음), 하루 횟수, 매일 아침 다시 채우기. 상인(Survivor)과 자판기(VendingMachine)가 함께 쓴다.
## 상태 {"stock": [남은 횟수…], "day": 마지막으로 채운 날, "met": 만났는지}는 SurvivorRegistry에 같은 객체로 두어 청크가 내려가도, 저장해도 남는다.
class_name TradeCounter
extends RefCounted

var offers: Array = []
var state: Dictionary = {}


## 저장소의 상태를 잇는다(없으면 새로 만든다). 저장소가 없으면 혼자 쓰는 상태.
func attach(key: String, list: Array, reg: SurvivorRegistry) -> void:
	offers = list
	var s: Variant = reg.state_of(key) if reg != null else null
	if s == null:
		s = {"stock": full_stock(), "day": WorldTime.day, "met": false}
		if reg != null:
			reg.put(key, s)
	state = s
	if (state.get("stock", []) as Array).size() != offers.size():
		state["stock"] = full_stock()  # 데이터가 바뀐 예전 저장
	restock_if_new_day()


func full_stock() -> Array:
	var out: Array = []
	for o: Dictionary in offers:
		out.append(int(o.get("stock", 1)))
	return out


## 새 날 restock_hour시가 지났으면 횟수를 다시 채운다.
func restock_if_new_day() -> void:
	if WorldTime.day > int(state.get("day", 0)) and WorldTime.hour >= float(SurvivorDB.value("restock_hour", 6.0)):
		state["stock"] = full_stock()
		state["day"] = WorldTime.day


func left(i: int) -> int:
	var stock: Array = state.get("stock", [])
	return int(stock[i]) if i >= 0 and i < stock.size() else 0


## 교환 i를 할 수 없는 이유("" = 가능).
func block(inv: Inventory, i: int) -> String:
	if i < 0 or i >= offers.size():
		return L.t("없는 교환")
	if left(i) <= 0:
		return L.t("오늘은 다 바꿈")
	var give: Dictionary = offers[i]["give"]
	for item: String in give:
		if inv.count_item(item) < int(give[item]):
			return L.t("재료 부족")
	return ""


## 교환 i: 주는 것을 빼고 받는 것을 넣는다. 가방이 넘치면 되돌린다. 결과 문구("" = 성공).
func trade(inv: Inventory, i: int) -> String:
	restock_if_new_day()
	var why := block(inv, i)
	if why != "":
		return why
	var before := inv.to_dict()
	var give: Dictionary = offers[i]["give"]
	var get_items: Dictionary = offers[i]["get"]
	for item: String in give:
		inv.remove_item(item, int(give[item]))
	for item: String in get_items:
		if inv.add_item(item, int(get_items[item])) > 0:
			inv.from_dict(before)
			return L.t("가방이 가득 참")
	(state["stock"] as Array)[i] = left(i) - 1
	return ""


static func items_text(items: Dictionary, times := 1) -> String:
	var parts: PackedStringArray = []
	for item: String in items:
		parts.append("%s %d" % [ItemDB.get_display_name(item), int(items[item]) * times])
	return ", ".join(parts)


## 거래 창의 줄 [{give, get, left, ok, why}]
func rows(inv: Inventory) -> Array:
	var out: Array = []
	for i in offers.size():
		var o: Dictionary = offers[i]
		var why := block(inv, i) if inv != null else ""
		out.append({
			"give": o["give"], "get": o["get"], "left": left(i), "ok": why == "", "why": why,
		})
	return out


static func validate_offers(tag: String, list: Array) -> PackedStringArray:
	var errors: PackedStringArray = []
	if list.is_empty():
		errors.append("교환 없음: %s" % tag)
	for i in list.size():
		var o: Dictionary = list[i]
		for side: String in ["give", "get"]:
			var items: Dictionary = o.get(side, {})
			if items.is_empty():
				errors.append("%s %d: %s 없음" % [tag, i, side])
			for item: String in items:
				if not ItemDB.has_item(item) or int(items[item]) <= 0:
					errors.append("%s %d: 모르는 아이템·수량 %s" % [tag, i, item])
		if int(o.get("stock", 0)) <= 0:
			errors.append("%s %d: stock 0" % [tag, i])
	return errors

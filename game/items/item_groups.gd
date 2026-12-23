## 물건의 갈래(재료·음식·의료 …): 보관함을 나누고 목록을 늘어놓는 기준. 아이템의 category(items.json)에서 정한다.
class_name ItemGroups
extends RefCounted

## 늘어놓는 순서
const IDS := ["material", "food", "medical", "weapon", "ammo", "wear", "other"]
const NAMES := {"material": "재료", "food": "음식", "medical": "의료", "weapon": "무기·도구", "ammo": "탄약류", "wear": "옷", "other": "기타"}
const OF_CATEGORY := {"resource": "material", "food": "food", "drink": "food", "medical": "medical", "weapon": "weapon", "tool": "weapon", "part": "weapon", "ammo": "ammo", "wear": "wear"}
const SPECIAL := {"ammo": "ammo", "lab_keycard": "other", "keycard_guard": "other", "keycard_admin": "other", "keycard_control": "other", "tissue_sample": "other"}


static func of(item: String) -> String:
	return SPECIAL.get(item, OF_CATEGORY.get(str(ItemDB.get_item(item).get("category", "")), "other"))


static func group_name(id: String) -> String:
	return L.t(str(NAMES[id]))


## 목록에서 a가 b보다 앞인가: 갈래, 그다음 아이템 목록(items.json)의 순서.
static func before(a: String, b: String) -> bool:
	var ga := IDS.find(of(a))
	var gb := IDS.find(of(b))
	return ga < gb if ga != gb else ItemDB.order_of(a) < ItemDB.order_of(b)


static func sorted(items: Array) -> Array:
	var out := items.duplicate()
	out.sort_custom(before)
	return out


## 갈래들을 한 줄로("음식·의료", 셋부터는 "음식 외 2").
static func names_text(groups: Dictionary) -> String:
	var ids := IDS.filter(func(g: String) -> bool: return groups.has(g))
	if ids.size() > 2:
		return L.t("%s 외 %d") % [group_name(ids[0]), ids.size() - 1]
	return ", ".join(ids.map(group_name))

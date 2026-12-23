## 플레이어 한 명의 기술 해금 상태(멀티플레이에서도 플레이어마다 따로).
## enabled = false면 진행 요소 없이 모두 해금(예전 세이브·시험용 기본값). 새 게임은 start_new()로 시작 기술만.
class_name TechState
extends RefCounted

var enabled := false
var unlocked: Dictionary = {}  # 기술 id -> true
var blueprints: Dictionary = {}  # 설계도로 배운 제작법 -> true
var paints: Dictionary = {}  # 페인트 통으로 배운 색 -> true(처음부터 아는 색은 뺌)


func start_new() -> void:
	enabled = true
	unlocked.clear()
	blueprints.clear()
	paints.clear()
	for id in TechDB.start_techs():
		unlocked[id] = true


func has_tech(id: String) -> bool:
	return not enabled or unlocked.has(id)


## 제작법·부품·기계·등급(kind = "recipes" | "pieces" | "machines" | "tiers")을 지금 쓸 수 있는가.
func is_unlocked(kind: String, id: String) -> bool:
	if not enabled:
		return true
	if kind == "recipes" and BlueprintDB.has(id):
		return blueprints.has(id)
	var t := TechDB.unlocked_by(kind, id)
	return t.is_empty() or unlocked.has(t)


## 잠겨 있으면 필요한 기술 이름, 쓸 수 있으면 "".
func lock_reason(kind: String, id: String) -> String:
	if is_unlocked(kind, id):
		return ""
	if kind == "recipes" and BlueprintDB.has(id):
		return ItemDB.get_display_name(BlueprintDB.item_of(id))
	return TechDB.tech_name(TechDB.unlocked_by(kind, id))


## 잠긴 까닭을 화면에 쓸 한 줄("연구 필요: …" 또는 "설계도 필요: …"). 쓸 수 있으면 "".
func lock_text(kind: String, id: String) -> String:
	var need := lock_reason(kind, id)
	if need.is_empty():
		return ""
	return (L.t("설계도 필요: %s") if kind == "recipes" and BlueprintDB.has(id) else L.t("연구 필요: %s")) % need


## 설계도로 배울 것이 남았는가(진행 요소가 꺼져 있으면 모두 아는 셈).
func can_learn(recipe: String) -> bool:
	return enabled and BlueprintDB.has(recipe) and not blueprints.has(recipe)


func knows_paint(color_id: String) -> bool:
	return not enabled or paints.has(color_id) or DecorDB.start_colors().has(color_id)


## 아직 모르는 색들.
func unknown_paints() -> Array:
	return DecorDB.color_ids().filter(func(id: String) -> bool: return not knows_paint(id))


func learn(recipe: String) -> void:
	blueprints[recipe] = true


## 연구할 수 없는 이유(재료·작업대 제외). 연구 가능하면 "".
func research_block(id: String) -> String:
	if not TechDB.has_tech(id):
		return L.t("없는 기술")
	if not enabled or unlocked.has(id):
		return L.t("이미 연구함")
	var missing: PackedStringArray = []
	for r: String in TechDB.get_tech(id)["requires"]:
		if not unlocked.has(r):
			missing.append(TechDB.tech_name(r))
	if not missing.is_empty():
		return L.t("먼저 연구: ") + ", ".join(missing)
	return ""


func unlock(id: String) -> void:
	unlocked[id] = true


func to_dict() -> Dictionary:
	var ids: Array = unlocked.keys()
	ids.sort()
	var learned: Array = blueprints.keys()
	learned.sort()
	return {"enabled": enabled, "unlocked": ids, "blueprints": learned, "paints": paints.keys()}


## 세이브에서 복원. 정보가 없으면(예전 세이브) 모두 해금 상태.
func from_dict(d: Variant) -> void:
	unlocked.clear()
	blueprints.clear()
	paints.clear()
	enabled = false
	if typeof(d) != TYPE_DICTIONARY:
		return
	enabled = bool(d.get("enabled", false))
	for id: Variant in d.get("unlocked", []):
		if TechDB.has_tech(str(id)):
			unlocked[str(id)] = true
	for id: Variant in d.get("blueprints", []):
		if BlueprintDB.has(str(id)):
			blueprints[str(id)] = true
	for id: Variant in d.get("paints", []):
		if DecorDB.has_color(str(id)):
			paints[str(id)] = true
	if enabled:
		for id in TechDB.start_techs():
			unlocked[id] = true

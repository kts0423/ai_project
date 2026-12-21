## 슬롯 기반 인벤토리. 노드가 아니라 데이터 객체라서 플레이어·상자·기계가 함께 쓸 수 있다.
## 아이템 정의는 생성자로 받은 item_db(has_item, get_max_stack 제공)에서만 조회한다.
class_name Inventory
extends RefCounted

signal changed

var slot_count: int
## 각 원소는 null(빈칸) 또는 {"id": String, "count": int}
var slots: Array = []
var _db: Object


func _init(p_slot_count: int = 24, p_item_db: Object = null) -> void:
	slot_count = maxi(1, p_slot_count)
	_db = p_item_db
	slots.resize(slot_count)
	slots.fill(null)


func get_slot(index: int) -> Variant:
	if index < 0 or index >= slot_count:
		return null
	return slots[index]


func is_slot_empty(index: int) -> bool:
	return get_slot(index) == null


## 넣고 남은 개수를 돌려준다(0이면 전부 들어감). 모르는 아이템은 하나도 넣지 않는다.
func add_item(id: String, quantity: int) -> int:
	if quantity <= 0:
		return 0
	if _db == null or not _db.has_item(id):
		push_warning("Inventory.add_item: 알 수 없는 아이템 '%s'" % id)
		return quantity
	var max_stack: int = _db.get_max_stack(id)
	var remaining := quantity
	# 1) 같은 아이템의 기존 묶음부터 채운다.
	for i in slot_count:
		if remaining == 0:
			break
		var s: Variant = slots[i]
		if s != null and s["id"] == id and s["count"] < max_stack:
			var moved := mini(remaining, max_stack - int(s["count"]))
			s["count"] += moved
			remaining -= moved
	# 2) 빈 슬롯에 새 묶음을 만든다.
	for i in slot_count:
		if remaining == 0:
			break
		if slots[i] == null:
			var moved := mini(remaining, max_stack)
			slots[i] = {"id": id, "count": moved}
			remaining -= moved
	if remaining != quantity:
		changed.emit()
	return remaining


## 전부 뺄 수 있을 때만 빼고 true. 모자라면 아무것도 바꾸지 않고 false.
func remove_item(id: String, quantity: int) -> bool:
	if quantity <= 0:
		return true
	if count_item(id) < quantity:
		return false
	var remaining := quantity
	for i in range(slot_count - 1, -1, -1):
		if remaining == 0:
			break
		var s: Variant = slots[i]
		if s != null and s["id"] == id:
			var taken := mini(remaining, int(s["count"]))
			s["count"] -= taken
			remaining -= taken
			if s["count"] == 0:
				slots[i] = null
	changed.emit()
	return true


func count_item(id: String) -> int:
	var total := 0
	for s: Variant in slots:
		if s != null and s["id"] == id:
			total += int(s["count"])
	return total


func is_empty() -> bool:
	for s: Variant in slots:
		if s != null:
			return false
	return true


## 슬롯 이동. 같은 아이템이면 합치고(넘치는 양은 원래 칸에 남김), 다르면 맞바꾼다.
func move_slot(from: int, to: int) -> bool:
	if from == to or from < 0 or to < 0 or from >= slot_count or to >= slot_count:
		return false
	var a: Variant = slots[from]
	if a == null:
		return false
	var b: Variant = slots[to]
	if b != null and b["id"] == a["id"]:
		var max_stack: int = _db.get_max_stack(a["id"])
		var moved := mini(int(a["count"]), max_stack - int(b["count"]))
		if moved <= 0:
			return false
		b["count"] += moved
		a["count"] -= moved
		if a["count"] == 0:
			slots[from] = null
	else:
		slots[from] = b
		slots[to] = a
	changed.emit()
	return true


func clear() -> void:
	slots.fill(null)
	changed.emit()


func to_dict() -> Dictionary:
	var out: Array = []
	for s: Variant in slots:
		out.append(null if s == null else {"id": s["id"], "count": int(s["count"])})
	return {"slot_count": slot_count, "slots": out}


## 저장 데이터 복원. 모르는 아이템은 버리고, 묶음 한도를 넘는 수량은 한도로 자른다.
## 버리거나 자른 건수를 돌려준다(0이면 손실 없음).
func from_dict(data: Dictionary) -> int:
	var dropped := 0
	slots.fill(null)
	var raw: Variant = data.get("slots", [])
	if typeof(raw) != TYPE_ARRAY:
		changed.emit()
		return 1
	for i in mini(raw.size(), slot_count):
		var s: Variant = raw[i]
		if typeof(s) != TYPE_DICTIONARY:
			continue
		var id := str(s.get("id", ""))
		var count := int(s.get("count", 0))
		if count <= 0:
			continue
		if _db == null or not _db.has_item(id):
			dropped += 1
			continue
		var max_stack: int = _db.get_max_stack(id)
		if count > max_stack:
			count = max_stack
			dropped += 1
		slots[i] = {"id": id, "count": count}
	if raw.size() > slot_count:
		for j in range(slot_count, raw.size()):
			if raw[j] != null:
				dropped += 1
	changed.emit()
	return dropped

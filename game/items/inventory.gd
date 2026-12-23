## 슬롯 기반 인벤토리. 노드가 아니라 데이터 객체라서 플레이어·상자·기계가 함께 쓸 수 있다.
## 아이템 정의는 생성자로 받은 item_db(has_item, get_max_stack 제공)에서만 조회한다.
class_name Inventory
extends RefCounted

signal changed

## 앞쪽 몇 칸이 화면 아래 빠른 칸인가(플레이어 인벤토리)
const HOTBAR_SLOTS := 6

var slot_count: int
## 앞의 이만큼은 빠른 칸: 재료·탄약처럼 바로 쓰지 않는 것은 뒤 칸이 다 찼을 때만 들어간다. 0 = 구분 없음(상자 등).
var reserved := 0
## 각 원소는 null(빈칸) 또는 {"id": String, "count": int}. 내구도가 있는 물건(무기·도구, 한 칸에 1개)은 "dur": int도 가진다.
var slots: Array = []
## 마지막 remove_item으로 뺀 내구도 있는 물건들의 내구도(뺀 순서). 보관함·기계로 옮길 때 그대로 넘긴다.
var last_removed_wear: Array = []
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
## wear = 내구도 있는 물건의 내구도 목록(새 칸마다 앞에서부터 하나씩, 없으면 최대 내구도).
func add_item(id: String, quantity: int, wear: Array = []) -> int:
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
	var max_dur := _max_dur(id)
	var wi := 0
	var bag_from := reserved if reserved < slot_count and _db.has_method("is_handy") and not _db.is_handy(id) else 0
	for k in slot_count:
		if remaining == 0:
			break
		var i := (k + bag_from) % slot_count
		if slots[i] == null:
			var moved := mini(remaining, max_stack)
			slots[i] = {"id": id, "count": moved}
			if max_dur > 0:
				var w := int(wear[wi]) if wi < wear.size() else max_dur
				slots[i]["dur"] = clampi(w if w > 0 else max_dur, 1, max_dur)
				wi += 1
			remaining -= moved
	if remaining != quantity:
		changed.emit()
	return remaining


## 전부 뺄 수 있을 때만 빼고 true. 모자라면 아무것도 바꾸지 않고 false.
func remove_item(id: String, quantity: int) -> bool:
	last_removed_wear = []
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
			if s.has("dur"):
				for k in taken:
					last_removed_wear.append(int(s["dur"]))
			if s["count"] == 0:
				slots[i] = null
	changed.emit()
	return true


## 그 칸에서만 quantity개를 뺀다. 실제로 뺀 수.
func take_from_slot(index: int, quantity: int) -> int:
	var s: Variant = get_slot(index)
	if s == null or quantity <= 0:
		return 0
	var taken := mini(quantity, int(s["count"]))
	s["count"] -= taken
	if s["count"] == 0:
		slots[index] = null
	changed.emit()
	return taken


func count_item(id: String) -> int:
	var total := 0
	for s: Variant in slots:
		if s != null and s["id"] == id:
			total += int(s["count"])
	return total


## remove_item(id, qty)이 뺄 물건들의 내구도(빼는 순서 = 뒤 칸부터). 내구도 없는 물건은 빈 배열.
func peek_wear(id: String, qty: int) -> Array:
	var out: Array = []
	for i in range(slot_count - 1, -1, -1):
		if out.size() >= qty:
			break
		var s: Variant = slots[i]
		if s != null and s["id"] == id and s.has("dur"):
			out.append(int(s["dur"]))
	return out


## 이 물건을 몇 개 더 넣을 수 있는가.
func room_for(id: String) -> int:
	if _db == null or not _db.has_item(id):
		return 0
	var max_stack: int = _db.get_max_stack(id)
	var n := 0
	for s: Variant in slots:
		if s == null:
			n += max_stack
		elif s["id"] == id:
			n += maxi(0, max_stack - int(s["count"]))
	return n


## 이 물건이 든 첫 칸(없으면 -1). 장착한 무기는 이 칸의 물건이 닳는다.
func first_slot_of(id: String) -> int:
	for i in slot_count:
		var s: Variant = slots[i]
		if s != null and s["id"] == id:
			return i
	return -1


## 칸 물건의 남은 내구도(내구도 없는 물건·빈칸은 -1).
func get_durability(index: int) -> int:
	var s: Variant = get_slot(index)
	return int(s["dur"]) if s != null and s.has("dur") else -1


func set_durability(index: int, value: int) -> void:
	var s: Variant = get_slot(index)
	if s == null or not s.has("dur"):
		return
	s["dur"] = clampi(value, 0, maxi(1, _max_dur(s["id"])))
	changed.emit()


func _max_dur(id: String) -> int:
	return int(_db.get_max_durability(id)) if _db != null and _db.has_method("get_max_durability") else 0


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


## from 칸의 묶음에서 qty개를 떼어 to 칸(빈칸이나 같은 물건)에 놓는다. to가 -1이면 빈칸을 찾는다(가방 칸 먼저, 없으면 빠른 칸).
## 놓은 칸 번호, 못 했으면 -1.
func split_slot(from: int, qty: int, to := -1) -> int:
	var a: Variant = get_slot(from)
	if a == null or qty <= 0 or qty >= int(a["count"]) or a.has("dur"):
		return -1
	if to < 0:
		for k in slot_count:
			var i := (k + reserved) % slot_count
			if slots[i] == null:
				to = i
				break
	if to < 0 or to >= slot_count or to == from:
		return -1
	var b: Variant = slots[to]
	if b == null:
		slots[to] = {"id": a["id"], "count": qty}
	elif b["id"] == a["id"]:
		qty = mini(qty, int(_db.get_max_stack(a["id"])) - int(b["count"]))
		if qty <= 0:
			return -1
		b["count"] += qty
	else:
		return -1
	a["count"] -= qty
	changed.emit()
	return to


## 빠른 칸(앞 from칸) 뒤를 정리한다: 나뉜 묶음을 합치고 갈래(ItemGroups)·이름 순서로 앞에서부터 채운다.
## 같은 무기·도구끼리의 앞뒤는 그대로 두어 들고 있던 것이 바뀌지 않는다.
func sort_bag(from := 0) -> void:
	var bag: Array = []
	for i in range(from, slot_count):
		var s: Variant = slots[i]
		slots[i] = null
		if s == null:
			continue
		var max_stack: int = _db.get_max_stack(s["id"])
		for e: Dictionary in bag:
			if e["id"] == s["id"] and int(e["count"]) < max_stack and not s.has("dur"):
				var moved := mini(int(s["count"]), max_stack - int(e["count"]))
				e["count"] += moved
				s["count"] -= moved
		if int(s["count"]) > 0:
			bag.append(s)
	var idx := range(bag.size())
	idx.sort_custom(func(a: int, b: int) -> bool:
		var x: String = bag[a]["id"]
		var y: String = bag[b]["id"]
		return ItemGroups.before(x, y) if x != y else a < b)
	for k in idx.size():
		slots[from + k] = bag[idx[k]]
	changed.emit()


func used_slots() -> int:
	return slots.filter(func(s: Variant) -> bool: return s != null).size()


## 칸 수를 바꾼다(배낭을 메고 벗을 때). 줄어들면 잘려 나갈 칸의 물건을 앞의 빈칸으로 옮기고, 그래도 넘치는 것을 돌려준다.
func resize(n: int) -> Array:
	n = maxi(1, n)
	if n == slot_count:
		return []
	var rest: Array = slots.slice(n).filter(func(s: Variant) -> bool: return s != null)
	var had := slot_count
	slot_count = n
	slots.resize(n)
	for i in range(had, n):
		slots[i] = null
	for k in n:
		var i := (k + reserved) % n
		if rest.is_empty():
			break
		if slots[i] == null:
			slots[i] = rest.pop_front()
	changed.emit()
	return rest


func clear() -> void:
	slots.fill(null)
	changed.emit()


func to_dict() -> Dictionary:
	var out: Array = []
	for s: Variant in slots:
		if s == null:
			out.append(null)
			continue
		var e := {"id": s["id"], "count": int(s["count"])}
		if s.has("dur"):
			e["dur"] = int(s["dur"])
		out.append(e)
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
		var max_dur := _max_dur(id)
		if max_dur > 0:  # 예전 저장(내구도 없음)은 새것으로
			var d := int(s.get("dur", max_dur))
			slots[i]["dur"] = clampi(d if d > 0 else max_dur, 1, max_dur)
	if raw.size() > slot_count:
		for j in range(slot_count, raw.size()):
			if raw[j] != null:
				dropped += 1
	changed.emit()
	return dropped

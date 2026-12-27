## 방에 왔던 손님들의 몸과 가방. 방장의 저장 파일에 guests 칸으로 들어가, 다음에 같은 사람이 오면 이어진다.
## 사람은 이름이 아니라 그 컴퓨터가 처음 켰을 때 만든 열쇠(key)로 가린다.
class_name GuestBook
extends RefCounted

const MOST := 16
const KEY_PATH := "user://player_id"

static var _my_key := ""

var pages: Dictionary = {}  # 열쇠 -> {name, look, at, state, place}


func note(person: NetPerson) -> void:
	if not is_instance_valid(person.body):
		return
	var state := person.body.save_state()
	state.erase("objectives")  # 목표는 방 전체가 함께 쓴다
	if not Net.own_tech():  # 연구도 함께 쓰는 방이면, 예전에 각자 익힌 것이 있을 때만 그대로 둔다
		state.erase("tech")
		if state_of(person.key).has("tech"):
			state["tech"] = state_of(person.key)["tech"]
	pages[person.key] = {"name": person.name, "look": person.look, "at": int(Time.get_unix_time_from_system()), "state": state, "place": GuestPlace.note(person.body) if person.here else person.place}
	while pages.size() > MOST:  # 가장 오래 안 온 사람부터 잊는다
		var oldest: String = pages.keys()[0]
		for k: String in pages:
			if int(pages[k]["at"]) < int(pages[oldest]["at"]):
				oldest = k
		pages.erase(oldest)


## 지난번 상태. 처음 온 사람이면 {}.
func state_of(key: String) -> Dictionary:
	return pages[key]["state"] if pages.has(key) else {}


## 떠난 자리에 대해 적어 둔 것(GuestPlace.note).
func place_of(key: String) -> Dictionary:
	return pages[key].get("place", {}) if pages.has(key) else {}


## 방장: 지금 없는 사람이 맡겨 둔 것(가방, 입은 것, 총에 단 것과 든 탄)을 모두 꺼내 host 곁의 가방에 담고 그 사람을 잊는다.
## 그 사람이 다시 오면 처음 온 사람처럼 빈손으로 시작한다. 꺼낸 물건의 수(칸).
func empty_out(key: String, host: Player) -> int:
	if not pages.has(key):
		return 0
	var it := Players.add_body(host.get_parent(), "Leaver", host.global_position)
	it.unnoticed = true
	it.load_state(state_of(key))
	var items: Array = (it.inventory.to_dict()["slots"] as Array).filter(func(s: Variant) -> bool: return s != null)
	for slot: String in WornGear.SLOTS:
		var worn := it.gear.take_off(slot)
		if not worn.is_empty():
			items.append({"id": worn["id"], "count": 1, "dur": int(worn["dur"])})
	for gun: String in it.arms.gun_mag:
		if int(it.arms.gun_mag[gun]) > 0:
			items.append({"id": it.arms.loaded_bolt if not it.arms.loaded_bolt.is_empty() and ItemDB.get_gun(gun).has("bolts") else str(ItemDB.get_gun(gun).get("ammo", "")), "count": int(it.arms.gun_mag[gun])})
	for gun: String in it.arms.kit.fitted.keys():
		for part: String in it.arms.kit.strip(gun):
			items.append({"id": part, "count": 1})
	it.remove_from_group(Players.GROUP)
	it.queue_free()
	pages.erase(key)
	var bags := DeathBags.find(host.get_tree())
	if not items.is_empty() and bags != null:
		bags.leave(items, bags.resting_place(host.global_position + host.global_basis * Vector3(0, 0.2, -0.9)))
	return items.size()


## 지금 방에 없는, 왔던 사람들 [{key, name, at(마지막으로 있던 때)}]. 최근 사람부터.
func absent(here: Array) -> Array:
	var out: Array = pages.keys().filter(func(k: String) -> bool: return not here.has(k)).map(func(k: String) -> Dictionary: return {"key": k, "name": pages[k]["name"], "at": pages[k]["at"]})
	out.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return a["at"] > b["at"])
	return out


## 저장에서 읽는다. 모양이 다른 것은 버린다.
func load_pages(d: Variant) -> void:
	pages = {}
	if d is Dictionary:
		for k: Variant in d:
			if k is String and d[k] is Dictionary and d[k].get("state") is Dictionary:
				pages[k] = {"name": str(d[k].get("name", "")), "look": str(d[k].get("look", "")), "at": int(d[k].get("at", 0)), "state": d[k]["state"],
					"place": d[k]["place"] if d[k].get("place") is Dictionary else {}}


## 이 컴퓨터의 열쇠. 없으면 만들어 남긴다. 남에게 보이는 이름과 상관없다.
static func my_key() -> String:
	if _my_key.is_empty() and FileAccess.file_exists(KEY_PATH):
		_my_key = FileAccess.get_file_as_string(KEY_PATH).strip_edges()
	if _my_key.length() != RoomDoor.KEY_CHARS or not _my_key.is_valid_hex_number():
		_my_key = Crypto.new().generate_random_bytes(RoomDoor.KEY_CHARS / 2).hex_encode()
		var f := FileAccess.open(KEY_PATH, FileAccess.WRITE)
		if f != null:
			f.store_string(_my_key)
	return _my_key

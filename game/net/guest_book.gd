## 방에 왔던 손님들의 몸과 가방. 방장의 저장 파일에 guests 칸으로 들어가, 다음에 같은 사람이 오면 이어진다.
## 사람은 이름이 아니라 그 컴퓨터가 처음 켰을 때 만든 열쇠(key)로 가린다.
class_name GuestBook
extends RefCounted

const MOST := 16
const KEY_PATH := "user://player_id"

static var _my_key := ""

var pages: Dictionary = {}  # 열쇠 -> {name, look, at, state}


func note(person: NetPerson) -> void:
	if not is_instance_valid(person.body):
		return
	var state := person.body.save_state()
	for shared: String in ["tech", "objectives"]:  # 연구와 목표는 방 전체가 함께 쓴다
		state.erase(shared)
	pages[person.key] = {"name": person.name, "look": person.look, "at": int(Time.get_unix_time_from_system()), "state": state}
	while pages.size() > MOST:  # 가장 오래 안 온 사람부터 잊는다
		var oldest: String = pages.keys()[0]
		for k: String in pages:
			if int(pages[k]["at"]) < int(pages[oldest]["at"]):
				oldest = k
		pages.erase(oldest)


## 지난번 상태. 처음 온 사람이면 {}.
func state_of(key: String) -> Dictionary:
	return pages[key]["state"] if pages.has(key) else {}


## 저장에서 읽는다. 모양이 다른 것은 버린다.
func load_pages(d: Variant) -> void:
	pages = {}
	if d is Dictionary:
		for k: Variant in d:
			if k is String and d[k] is Dictionary and d[k].get("state") is Dictionary:
				pages[k] = {"name": str(d[k].get("name", "")), "look": str(d[k].get("look", "")), "at": int(d[k].get("at", 0)), "state": d[k]["state"]}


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

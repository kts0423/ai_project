## 저장·불러오기. "persist" 그룹의 노드가 get_persist_key / save_state / load_state를 구현하면 자동으로 포함된다.
## 파일은 user://saves/<slot>.json. 버전 번호를 넣고, 예전 버전은 migrate()로 올린다.
extends Node

const SAVE_VERSION := 1
const GAME_ID := "zsgame"
const SAVE_DIR := "user://saves"
const QUICK_SLOT := "quicksave"
const AUTOSAVE_SLOT := "autosave"
## 플레이어가 이름 붙은 칸에 따로 남긴 저장("save_1" …)과, 다른 판이 덮어쓰기 전에 옮겨 둔 저장("kept_1" …)
const MANUAL := "save_"
const KEPT := "kept_"
## 시작 메뉴 "이어하기": 다음에 열리는 월드가 이 슬롯을 불러온다
var pending_load_slot := ""
## 시작 메뉴의 "새 게임"으로 들어왔음(월드가 기술 진행·첫 목표를 켠다).
var pending_new_game := false
## 새 게임의 섬 시드(-1이면 기본 섬). 시작 메뉴가 정하고 월드가 만들어질 때 한 번 쓰인다.
## 새 게임의 규칙: 쓰러지면 가방의 물건을 그 자리에 떨어뜨린다(DeathBags)
var pending_drop_on_death := false
var pending_seed := -1
## 남의 방에 들어가는 중: 방장이 보낸 섬 상태. 다음에 열리는 월드가 이것을 펼친다
var pending_island: Dictionary = {}
## 지금 하는 판의 이름표. 새 게임마다 새로 정해지고 저장에 적혀, 다른 판의 자동 저장을 덮어쓰지 않게 가린다.
var run_id := ""
## 이 판에서 지금까지 논 시간(초). 월드가 돌아가는 동안 늘어난다.
var play_sec := 0.0
var _info_cache: Dictionary = {}  # 슬롯 -> [파일 시각, 크기, 요약]


func get_save_path(slot: String) -> String:
	return "%s/%s.json" % [SAVE_DIR, slot.validate_filename()]


func has_save(slot: String) -> bool:
	return FileAccess.file_exists(get_save_path(slot))


func build_save_data() -> Dictionary:
	var nodes := {}
	for n in get_tree().get_nodes_in_group("persist"):
		if n.has_method("get_persist_key") and n.has_method("save_state"):
			var key: String = n.get_persist_key()
			if nodes.has(key):
				push_error("SaveSystem: 중복 저장 키 '%s'" % key)
				continue
			nodes[key] = n.save_state()
	var out := {
		"game": GAME_ID,
		"version": SAVE_VERSION,
		"engine": Engine.get_version_info()["string"],
		"saved_at_unix": int(Time.get_unix_time_from_system()),
		"run": run_id,
		"play_sec": roundi(play_sec),
		"nodes": nodes,
	}
	var guests := Net.guests_state()
	if not guests.is_empty():
		out["guests"] = guests
	return out


func save_game(slot: String = "quicksave", auto := false) -> Error:
	if Net.is_guest():
		EventBus.notification.emit(L.t("이 섬은 방장의 게임에 저장됩니다"))
		return ERR_UNAVAILABLE
	_keep_other_run(slot)
	var err := _write_atomic(get_save_path(slot), JSON.stringify(build_save_data(), "\t"))
	EventBus.game_saved.emit(slot, err == OK)
	if err == OK:
		EventBus.notification.emit(L.t("자동 저장했습니다") if auto else L.t("저장했습니다"))
	else:
		EventBus.notification.emit(L.t("저장 실패: %s") % error_string(err))
	return err


## 새 게임: 새 이름표와 0부터 세는 시간.
func begin_run() -> void:
	run_id = "%d-%d" % [int(Time.get_unix_time_from_system()), randi() % 100000]
	play_sec = 0.0
	Net.book.load_pages(null)


## 자동·빠른 저장이 다른 판의 저장을 덮어쓰려 하면 그 저장을 "보관" 칸으로 옮겨 둔다.
## 같은 판의 더 새로운 저장이 다른 칸에 남아 있으면 옮기지 않는다.
func _keep_other_run(slot: String) -> void:
	if slot != QUICK_SLOT and slot != AUTOSAVE_SLOT:
		return
	var old := info(slot)
	if not old.get("ok", false) or str(old["run"]).is_empty() or old["run"] == _run_of(run_id, _world_seed()):
		return
	for other in slots():
		if other != slot and info(other).get("run", "") == old["run"] and int(info(other)["at"]) >= int(old["at"]):
			return
	DirAccess.copy_absolute(get_save_path(slot), get_save_path(free_slot(KEPT)))


func _world_seed() -> int:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen.seed_value if cm != null and cm.gen != null else -1


## 이름표가 없던 때의 저장은 섬 시드로 판을 가린다.
static func _run_of(run: String, island_seed: int) -> String:
	return run if not run.is_empty() or island_seed < 0 else "seed:%d" % island_seed


## 아직 안 쓴 칸 이름(prefix = MANUAL 또는 KEPT).
func free_slot(prefix: String) -> String:
	var n := 1
	while has_save("%s%d" % [prefix, n]):
		n += 1
	return "%s%d" % [prefix, n]


## 플레이어에게 보일 저장 칸들(시험·도구가 만든 다른 이름은 뺀다). 최근 것부터.
func slots() -> PackedStringArray:
	var out: Array = []
	if not DirAccess.dir_exists_absolute(SAVE_DIR):  # 처음 켠 때
		return PackedStringArray()
	for f in DirAccess.get_files_at(SAVE_DIR):
		var s := f.trim_suffix(".json")
		if f.ends_with(".json") and (s == QUICK_SLOT or s == AUTOSAVE_SLOT or s.begins_with(MANUAL) or s.begins_with(KEPT)):
			out.append(s)
	out.sort_custom(func(a: String, b: String) -> bool:
		var ta := int(info(a).get("at", 0))
		var tb := int(info(b).get("at", 0))
		return ta > tb or (ta == tb and a > b))
	return PackedStringArray(out)


## 저장 칸의 이름.
static func slot_name(slot: String) -> String:
	if slot == QUICK_SLOT:
		return L.t("빠른 저장")
	if slot == AUTOSAVE_SLOT:
		return L.t("자동 저장")
	if slot.begins_with(KEPT):
		return L.t("이전 게임 %s") % slot.trim_prefix(KEPT)
	return L.t("저장 %s") % slot.trim_prefix(MANUAL)


## 저장 하나의 요약 {ok, at, day, hour, seed, play_sec, run}. 파일이 없으면 빈 Dictionary, 못 읽으면 ok = false.
func info(slot: String) -> Dictionary:
	var path := get_save_path(slot)
	if not FileAccess.file_exists(path):
		_info_cache.erase(slot)
		return {}
	var f := FileAccess.open(path, FileAccess.READ)
	var stamp := FileAccess.get_modified_time(path)
	var bytes := f.get_length() if f != null else 0
	var known: Array = _info_cache.get(slot, [])
	if not known.is_empty() and known[0] == stamp and known[1] == bytes:
		return known[2]
	var out := {"ok": false, "at": 0, "run": ""}
	var reader := JSON.new()  # 망가진 파일도 조용히 넘긴다(parse_string은 오류를 찍는다)
	if f != null and reader.parse(f.get_as_text()) == OK and typeof(reader.data) == TYPE_DICTIONARY and (reader.data as Dictionary).get("game") == GAME_ID:
		var d: Dictionary = reader.data
		var nodes: Dictionary = d["nodes"] if typeof(d.get("nodes")) == TYPE_DICTIONARY else {}
		var clock: Dictionary = nodes.get(WorldTime.PERSIST_KEY, {})
		var island_seed := int((nodes.get(ChunkManager.PERSIST_KEY, {}) as Dictionary).get("seed", -1))
		out = {"ok": true, "at": int(d.get("saved_at_unix", 0)), "day": int(clock.get("day", 1)), "hour": float(clock.get("hour", 0.0)), "seed": island_seed,
			"play_sec": float(d.get("play_sec", 0.0)), "run": _run_of(str(d.get("run", "")), island_seed)}
	_info_cache[slot] = [stamp, bytes, out]
	return out


## "4일째 10:20 · 플레이 3시간 12분 · 섬 20261217"
func describe(slot: String) -> String:
	var i := info(slot)
	if not i.get("ok", false):
		return L.t("읽을 수 없는 저장 파일")
	var parts: PackedStringArray = [L.t("%d일째 %02d:%02d") % [i["day"], int(i["hour"]), int(fmod(i["hour"], 1.0) * 60.0)]]
	if i["play_sec"] >= 60.0:
		parts.append(L.t("플레이 %s") % UiTheme.span(i["play_sec"]))
	if i["seed"] >= 0:
		parts.append(L.t("섬 %d") % i["seed"])
	return " · ".join(parts)


## 저장 시각(유닉스 초). 없거나 읽을 수 없으면 0.
func saved_at(slot: String) -> int:
	return int(info(slot).get("at", 0))


## 가장 최근 저장 칸(읽을 수 있는 것만). 없으면 "".
func latest_slot() -> String:
	for s in slots():
		if info(s)["ok"]:
			return s
	return ""


func load_game(slot: String = "quicksave") -> Error:
	if Net.is_shared():  # 함께 있는 사람들의 섬이 갑자기 바뀌지 않게
		EventBus.notification.emit(L.t("함께 하는 중에는 불러올 수 없습니다"))
		return ERR_UNAVAILABLE
	var err := _load(slot)
	EventBus.game_loaded.emit(slot, err == OK)
	var msg := L.t("불러왔습니다")
	if err == ERR_FILE_NOT_FOUND:
		msg = L.t("저장 파일이 없습니다")
	elif err != OK:
		msg = L.t("불러오기 실패: %s") % error_string(err)
	EventBus.notification.emit(msg)
	return err


func _load(slot: String) -> Error:
	var path := get_save_path(slot)
	if not FileAccess.file_exists(path):
		return ERR_FILE_NOT_FOUND
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(path))
	if typeof(data) != TYPE_DICTIONARY:
		return ERR_FILE_CORRUPT
	return apply_save_data(data)


## 검증·변환을 먼저 끝낸 뒤에만 게임 상태를 바꾼다(실패 시 상태 그대로).
func apply_save_data(data: Dictionary) -> Error:
	if data.get("game") != GAME_ID or not data.has("version"):
		return ERR_FILE_UNRECOGNIZED
	var migrated := migrate(data)
	if migrated.is_empty():
		return ERR_FILE_UNRECOGNIZED
	var nodes: Variant = migrated.get("nodes")
	if typeof(nodes) != TYPE_DICTIONARY:
		return ERR_FILE_CORRUPT
	for n in _persist_nodes_in_load_order():
		if n.has_method("get_persist_key") and n.has_method("load_state"):
			var key: String = n.get_persist_key()
			if nodes.has(key) and typeof(nodes[key]) == TYPE_DICTIONARY:
				n.load_state(nodes[key])
			elif n.has_method("reset_state"):
				n.reset_state()  # 이 항목이 생기기 전 저장: 지금 세션의 기록을 남기지 않는다
	run_id = str(migrated.get("run", ""))
	play_sec = float(migrated.get("play_sec", 0.0))
	Net.book.load_pages(migrated.get("guests"))
	return OK


## 불러오는 순서: persist_order가 작은 것부터(없으면 0), 같으면 트리 순서.
## 예) 기계(FactorySystem, 10)는 건축물(BuildingSystem, 0)이 다시 만들어진 뒤에 불러온다.
func _persist_nodes_in_load_order() -> Array:
	var nodes := get_tree().get_nodes_in_group("persist")
	var keyed: Array = []
	for i in nodes.size():
		var o: Variant = nodes[i].get("persist_order")
		keyed.append([int(o) if o != null else 0, i, nodes[i]])
	keyed.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1]))
	var out: Array = []
	for k: Array in keyed:
		out.append(k[2])
	return out


## 예전 버전 세이브를 현재 형식으로 올린다. 처리할 수 없으면 빈 Dictionary.
func migrate(data: Dictionary) -> Dictionary:
	var v := int(data.get("version", 0))
	if v > SAVE_VERSION or v < 1:
		push_error("SaveSystem: 지원하지 않는 세이브 버전 %d (현재 %d)" % [v, SAVE_VERSION])
		return {}
	var d := data.duplicate(true)
	# 예: if v == 1: d = _migrate_1_to_2(d); v = 2
	d["version"] = SAVE_VERSION
	return d


func delete_save(slot: String) -> void:
	var path := get_save_path(slot)
	_info_cache.erase(slot)
	for p in [path, path + ".bak", path + ".tmp"]:
		if FileAccess.file_exists(p):
			DirAccess.remove_absolute(p)


## 임시 파일에 다 쓴 다음 바꿔 끼운다. 쓰는 도중 꺼져도 기존 세이브가 남는다.
func _write_atomic(path: String, text: String) -> Error:
	var dir_err := DirAccess.make_dir_recursive_absolute(path.get_base_dir())
	if dir_err != OK:
		return dir_err
	_info_cache.erase(path.get_file().get_basename())
	var tmp := path + ".tmp"
	var f := FileAccess.open(tmp, FileAccess.WRITE)
	if f == null:
		return FileAccess.get_open_error()
	f.store_string(text)
	f.close()
	if FileAccess.get_file_as_string(tmp) != text:
		return ERR_FILE_CANT_WRITE
	var bak := path + ".bak"
	if FileAccess.file_exists(path):
		if FileAccess.file_exists(bak):
			DirAccess.remove_absolute(bak)
		var e := DirAccess.rename_absolute(path, bak)
		if e != OK:
			return e
	return DirAccess.rename_absolute(tmp, path)


## 처음 만들 월드 [판(0 = 최신), 섬 시드(-1 = 기본)]: 새 게임이면 고른 시드(한 번만 쓰임), 이어하기면 저장에 적힌 월드.
## 이어하기에서 못 읽으면 기본 월드로 시작하고, 곧이어 load_game이 저장에 맞게 다시 만든다.
func take_start_world() -> Array[int]:
	var out: Array[int] = [0, pending_seed if pending_new_game else -1]
	pending_seed = -1
	if not pending_island.is_empty():
		return _world_of(pending_island, out)
	if pending_load_slot.is_empty() or not FileAccess.file_exists(get_save_path(pending_load_slot)):
		return out
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(get_save_path(pending_load_slot)))
	return _world_of(data, out)


## 저장 묶음에 적힌 월드 [판, 시드]. 없으면 fallback.
static func _world_of(data: Variant, fallback: Array[int]) -> Array[int]:
	var nodes: Variant = data.get("nodes") if typeof(data) == TYPE_DICTIONARY else null
	var world: Variant = nodes.get(ChunkManager.PERSIST_KEY) if typeof(nodes) == TYPE_DICTIONARY else null
	if typeof(world) == TYPE_DICTIONARY and world.has("world"):
		return [int(world["world"]), int(world.get("seed", -1))]
	return fallback

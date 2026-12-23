## 저장·불러오기. "persist" 그룹의 노드가 get_persist_key / save_state / load_state를 구현하면 자동으로 포함된다.
## 파일은 user://saves/<slot>.json. 버전 번호를 넣고, 예전 버전은 migrate()로 올린다.
extends Node

const SAVE_VERSION := 1
const GAME_ID := "zsgame"
const SAVE_DIR := "user://saves"
const QUICK_SLOT := "quicksave"
const AUTOSAVE_SLOT := "autosave"
## 시작 메뉴 "이어하기": 다음에 열리는 월드가 이 슬롯을 불러온다
var pending_load_slot := ""
## 시작 메뉴의 "새 게임"으로 들어왔음(월드가 기술 진행·첫 목표를 켠다).
var pending_new_game := false
## 새 게임의 섬 시드(-1이면 기본 섬). 시작 메뉴가 정하고 월드가 만들어질 때 한 번 쓰인다.
var pending_seed := -1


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
	return {
		"game": GAME_ID,
		"version": SAVE_VERSION,
		"engine": Engine.get_version_info()["string"],
		"saved_at_unix": int(Time.get_unix_time_from_system()),
		"nodes": nodes,
	}


func save_game(slot: String = "quicksave", auto := false) -> Error:
	var err := _write_atomic(get_save_path(slot), JSON.stringify(build_save_data(), "\t"))
	EventBus.game_saved.emit(slot, err == OK)
	if err == OK:
		EventBus.notification.emit(L.t("자동 저장했습니다") if auto else L.t("저장했습니다"))
	else:
		EventBus.notification.emit(L.t("저장 실패: %s") % error_string(err))
	return err


## 저장 시각(유닉스 초). 없거나 읽을 수 없으면 0.
func saved_at(slot: String) -> int:
	if not has_save(slot):
		return 0
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(get_save_path(slot)))
	return int(data.get("saved_at_unix", 0)) if typeof(data) == TYPE_DICTIONARY else 0


## 가장 최근 저장 슬롯(빠른 저장·자동 저장 중). 없으면 "".
func latest_slot() -> String:
	var best := ""
	var best_t := -1
	for s: String in [QUICK_SLOT, AUTOSAVE_SLOT]:
		var t := saved_at(s)
		if has_save(s) and t > best_t:
			best = s
			best_t = t
	return best


func load_game(slot: String = "quicksave") -> Error:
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
	for p in [path, path + ".bak", path + ".tmp"]:
		if FileAccess.file_exists(p):
			DirAccess.remove_absolute(p)


## 임시 파일에 다 쓴 다음 바꿔 끼운다. 쓰는 도중 꺼져도 기존 세이브가 남는다.
func _write_atomic(path: String, text: String) -> Error:
	var dir_err := DirAccess.make_dir_recursive_absolute(path.get_base_dir())
	if dir_err != OK:
		return dir_err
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
	if pending_load_slot.is_empty() or not FileAccess.file_exists(get_save_path(pending_load_slot)):
		return out
	var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(get_save_path(pending_load_slot)))
	var nodes: Variant = data.get("nodes") if typeof(data) == TYPE_DICTIONARY else null
	var world: Variant = nodes.get(ChunkManager.PERSIST_KEY) if typeof(nodes) == TYPE_DICTIONARY else null
	if typeof(world) == TYPE_DICTIONARY and world.has("world"):
		return [int(world["world"]), int(world.get("seed", -1))]
	return out

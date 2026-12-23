## 배경 음악(autoload "Music"). 곡 목록·규칙은 data/music.json, 파일은 assets/music/(tools/gen_music.py로 직접 작곡·합성).
## - enter_menu(): 시작 메뉴 곡을 반복한다.
## - enter_world(): 월드에서는 낮·밤 곡을 쉬는 시간을 두고 가끔 틀고, 습격 중에는 습격 곡을 반복한다.
##   낮↔밤이 바뀌면 지금 곡을 줄이고 잠시 뒤 맞는 곡을, 죽으면 멈추고 부활하면 잠시 뒤 다시 튼다.
## 곡 길이·쉬는 시간은 자체 시계(실제 초)로 센다(소리 섞기를 멈춘 시험에서도 같게 동작).
## 음량 버스: Master > Music(설정 "음악").
class_name MusicDirector
extends Node

const PATH := "res://data/music.json"
const DIR := "res://assets/music/"
const BUS := "Music"
const SILENT_DB := -80.0
## 재생기 수: 새 곡 + 줄어드는 곡 둘까지 겹쳐도 끊지 않게
const PLAYERS := 4

var cfg: Dictionary = {}
var load_errors: PackedStringArray = []
var enabled := true
## "silent"(아직 아무 곳도 아님) / "menu" / "world"
var mode := "silent"
## 지금 곡 id와 그 상황("" = 없음)
var current := ""
var current_mood := ""
## world: 다음 곡까지 남은 시간(초)
var wait_left := 0.0
## 지금 곡을 튼 지 지난 시간(초)
var track_time := 0.0
## 시험용: 곡 id별 시작 횟수
var start_count: Dictionary = {}

var _streams: Dictionary = {}
var _players: Array[AudioStreamPlayer] = []
var _gain: Array[float] = []
var _target: Array[float] = []
var _rate: Array[float] = []
var _track_db: Array[float] = []
var _active := 0
var _last: Dictionary = {}
var _dead := false
var _rng := RandomNumberGenerator.new()


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	_rng.seed = 1221
	cfg = DataFiles.load_dict(PATH)
	if AudioServer.get_bus_index(BUS) < 0:
		AudioServer.add_bus()
		var i := AudioServer.bus_count - 1
		AudioServer.set_bus_name(i, BUS)
		AudioServer.set_bus_send(i, "Master")
	_load_streams()
	for i in PLAYERS:
		var p := AudioStreamPlayer.new()
		Sfx.give_own_bus(p, "%s %d" % [BUS, i], BUS)
		add_child(p)
		_players.append(p)
		_gain.append(0.0)
		_target.append(0.0)
		_rate.append(1.0)
		_track_db.append(0.0)
	EventBus.player_died.connect(_on_player_died)
	EventBus.player_respawned.connect(_on_player_respawned)


func _load_streams() -> void:
	var tracks: Dictionary = cfg.get("tracks", {})
	for id: String in tracks:
		var t: Dictionary = tracks[id]
		var path: String = DIR + str(t.get("file", id)) + ".ogg"
		var s: AudioStream = load(path) if ResourceLoader.exists(path) else null
		if s == null:
			load_errors.append("%s: 파일 없음 %s" % [id, path])
			continue
		if s is AudioStreamOggVorbis:
			(s as AudioStreamOggVorbis).loop = bool(t.get("loop", false))
		_streams[id] = s
	var moods: Dictionary = cfg.get("moods", {})
	for m: String in ["menu", "day", "night", "raid"]:
		var list: Array = moods.get(m, [])
		if list.is_empty():
			load_errors.append("상황 %s: 곡 없음" % m)
		for id: Variant in list:
			if not _streams.has(str(id)):
				load_errors.append("상황 %s: 모르는 곡 %s" % [m, id])


func _process(delta: float) -> void:
	step(delta)


## 시작 메뉴에 들어옴: 메뉴 곡으로 바꾼다.
func enter_menu() -> void:
	mode = "menu"
	_dead = false


## 월드에 들어옴: 메뉴 곡을 줄이고 잠시 뒤 상황에 맞는 곡을 튼다.
func enter_world() -> void:
	mode = "world"
	_dead = false
	if current != "":
		_fade_out_current(float(cfg.get("fade_out", 4.0)))
	wait_left = _range("first_delay", 20.0)


## 한 번 갱신(실제 초). _process가 부르고, 시험은 직접 부른다.
func step(delta: float) -> void:
	_update_fades(delta)
	if current != "":
		track_time += delta
	if not enabled:
		if current != "":
			_fade_out_current(float(cfg.get("quick_fade_out", 1.2)))
		return
	match mode:
		"menu":
			if current_mood != "menu":
				_start("menu", float(cfg.get("fade_in", 3.0)), float(cfg.get("fade_out", 4.0)))
		"world":
			_step_world(delta)


func _step_world(delta: float) -> void:
	if _dead:
		if current != "":
			_fade_out_current(float(cfg.get("quick_fade_out", 1.2)) * 2.0)
		return
	if raid_active():
		if current_mood != "raid":
			_start("raid", float(cfg.get("raid_fade_in", 1.0)), float(cfg.get("quick_fade_out", 1.2)))
		return
	var want := "night" if WorldTime.is_night() else "day"
	if current != "":
		if current_mood == "raid":
			_fade_out_current(float(cfg.get("fade_out", 4.0)))
			wait_left = _range("after_raid_gap", 45.0)
		elif current_mood != want:
			_fade_out_current(float(cfg.get("fade_out", 4.0)))
			wait_left = _range("switch_gap", 12.0)
		elif track_time >= track_length(current):
			# 낮·밤 곡은 반복하지 않는다(곡 끝에 스스로 잦아듦)
			_stop_current()
			wait_left = _range("gap", 150.0)
		return
	wait_left -= delta
	if wait_left <= 0.0:
		_start(want, float(cfg.get("fade_in", 3.0)), 0.0)


## 상황(mood)의 곡 하나를 골라 틀고, 틀던 곡은 old_fade초 동안 줄인다.
func _start(mood: String, fade_in: float, old_fade: float) -> void:
	var id := pick(mood)
	if id == "":
		return
	if current != "":
		_fade_out_current(old_fade)
	var k := _free_player()
	var p := _players[k]
	p.stop()
	p.stream = _streams[id]
	_track_db[k] = float(cfg.get("tracks", {}).get(id, {}).get("volume_db", 0.0))
	_gain[k] = 0.0
	_target[k] = 1.0
	_rate[k] = 1.0 / maxf(0.01, fade_in)
	_apply_volume(k)
	p.play()
	_active = k
	current = id
	current_mood = mood
	track_time = 0.0
	_last[mood] = id
	start_count[id] = int(start_count.get(id, 0)) + 1


## 쉬는 재생기, 없으면 가장 작게 들리는 것(_start가 지금 곡을 먼저 줄이기 시작한 뒤에 부름).
func _free_player() -> int:
	var best := -1
	for k in PLAYERS:
		if not _players[k].playing:
			return k
		if best < 0 or _gain[k] < _gain[best]:
			best = k
	return best


## 상황의 곡 목록에서 하나(곡이 둘 이상이면 바로 앞 곡은 피함).
func pick(mood: String) -> String:
	var list: Array = []
	for id: Variant in cfg.get("moods", {}).get(mood, []):
		if _streams.has(str(id)):
			list.append(str(id))
	if list.is_empty():
		return ""
	if list.size() > 1 and _last.has(mood):
		list.erase(_last[mood])
	return list[_rng.randi() % list.size()]


func _fade_out_current(seconds: float) -> void:
	if current == "":
		return
	_target[_active] = 0.0
	_rate[_active] = 1.0 / maxf(0.01, seconds)
	current = ""
	current_mood = ""
	track_time = 0.0


func _stop_current() -> void:
	_players[_active].stop()
	_gain[_active] = 0.0
	_target[_active] = 0.0
	_apply_volume(_active)
	current = ""
	current_mood = ""
	track_time = 0.0


func _update_fades(delta: float) -> void:
	for k in PLAYERS:
		if _gain[k] == _target[k]:
			continue
		_gain[k] = move_toward(_gain[k], _target[k], _rate[k] * delta)
		_apply_volume(k)
		if _gain[k] <= 0.0 and _target[k] <= 0.0:
			_players[k].stop()


func _apply_volume(k: int) -> void:
	Sfx.set_level(_players[k], SILENT_DB if _gain[k] <= 0.0001 else _track_db[k] + linear_to_db(_gain[k]))


func _range(key: String, fallback: float) -> float:
	var r: Variant = cfg.get(key, [fallback, fallback])
	if r is Array and (r as Array).size() == 2:
		return _rng.randf_range(float(r[0]), float(r[1]))
	return fallback


func raid_active() -> bool:
	var rd := get_tree().get_first_node_in_group("raid_director")
	return rd != null and rd.get("active") == true


## 곡 길이(초). 반복 곡은 무한.
func track_length(id: String) -> float:
	var s: AudioStream = _streams.get(id)
	if s == null:
		return 0.0
	if bool(cfg.get("tracks", {}).get(id, {}).get("loop", false)):
		return INF
	return s.get_length()


func _on_player_died() -> void:
	_dead = true


func _on_player_respawned() -> void:
	if _dead:
		_dead = false
		wait_left = _range("after_raid_gap", 45.0)


## 지금 상태(시험·자체 점검용).
func state() -> Dictionary:
	return {
		"mode": mode, "current": current, "mood": current_mood, "wait_left": wait_left, "track_time": track_time,
		"playing": _players.map(func(p: AudioStreamPlayer) -> bool: return p.playing), "gain": _gain.duplicate(), "active": _active,
	}


## 종료 직전: 모든 곡을 멈춘다.
func shutdown() -> void:
	set_process(false)
	for p in _players:
		p.stop()


## 데이터 확인(테스트·자체 점검용).
func validate() -> PackedStringArray:
	var errors := load_errors.duplicate()
	if AudioServer.get_bus_index(BUS) < 0:
		errors.append("버스 없음 %s" % BUS)
	return errors

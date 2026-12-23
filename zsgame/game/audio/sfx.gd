## 효과음·환경음(autoload "Sfx"). 소리 목록은 data/sfx.json, 파일은 assets/sfx/(tools/gen_sfx.py로 직접 합성).
## - play(id, pos): 3D 위치 소리(재사용 풀). 듣는 사람(카메라)에서 max_distance 밖이면 재생하지 않는다.
## - play_ui(id): 위치 없는 소리(플레이어 자신·UI).
## - loop_at(id, parent): 기계 소음처럼 물체에 붙는 반복 소리.
## - 바람·비 소리는 날씨에 따라 스스로 조절한다.
## 음량 버스: Master > SFX(효과음) / Ambient(환경음) / UI.
extends Node

const PATH := "res://data/sfx.json"
const DIR := "res://assets/sfx/"
const BUSES := ["SFX", "Ambient", "UI"]
const SETTINGS_KEYS := {"Master": "master", "SFX": "sfx", "Ambient": "ambient", "UI": "ui"}

var cfg: Dictionary = {}
var load_errors: PackedStringArray = []
## 시험용 기록: 소리 id별 재생 횟수(거리 때문에 건너뛴 것은 skipped)
var play_count: Dictionary = {}
var skipped_count: Dictionary = {}
var enabled := true

var _streams: Dictionary = {}
var _pool: Array[AudioStreamPlayer3D] = []
var _ui_pool: Array[AudioStreamPlayer] = []
var _next := 0
var _next_ui := 0
var _rng := RandomNumberGenerator.new()
var _wind: AudioStreamPlayer
var _rain: AudioStreamPlayer
var _waves: AudioStreamPlayer
var _river: AudioStreamPlayer
var _hurt_left := 0.0
var _sheltered := false


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	_rng.seed = 4711
	cfg = DataFiles.load_dict(PATH)
	_ensure_buses()
	_load_streams()
	var n := int(cfg.get("pool_size", 24))
	for i in n:
		var p := AudioStreamPlayer3D.new()
		p.bus = "SFX"
		p.attenuation_model = AudioStreamPlayer3D.ATTENUATION_INVERSE_DISTANCE
		p.unit_size = 4.0
		p.max_polyphony = 1
		add_child(p)
		_pool.append(p)
	for i in 8:
		var u := AudioStreamPlayer.new()
		u.bus = "UI"
		add_child(u)
		_ui_pool.append(u)
	_wind = _make_ambient("wind")
	_rain = _make_ambient("rain")
	_waves = _make_ambient("waves")
	_river = _make_ambient("river")
	EventBus.zombie_killed.connect(func(_t: String, pos: Vector3) -> void: play("zombie_death", pos))
	EventBus.zombie_screamed.connect(func(pos: Vector3, _c: int, source: Node) -> void:
		play("boss_roar" if source is Zombie and (source as Zombie).is_boss() else "scream", pos))
	EventBus.player_damaged.connect(_on_player_damaged)
	EventBus.player_died.connect(func() -> void: play_ui("player_death"))
	EventBus.item_picked_up.connect(func(_i: String, _q: int) -> void: play_ui("pickup"))
	EventBus.raid_state_changed.connect(_on_raid_state)


func _ensure_buses() -> void:
	for b: String in BUSES:
		if AudioServer.get_bus_index(b) < 0:
			AudioServer.add_bus()
			var i := AudioServer.bus_count - 1
			AudioServer.set_bus_name(i, b)
			AudioServer.set_bus_send(i, "Master")


func _load_streams() -> void:
	var sounds: Dictionary = cfg.get("sounds", {})
	for id: String in sounds:
		var list: Array = []
		for f: Variant in sounds[id].get("files", []):
			var path: String = DIR + str(f) + ".wav"
			var s: AudioStream = load(path) if ResourceLoader.exists(path) else null
			if s == null:
				load_errors.append("%s: 파일 없음 %s" % [id, path])
				continue
			if bool(sounds[id].get("loop", false)) and s is AudioStreamWAV and (s as AudioStreamWAV).loop_mode == AudioStreamWAV.LOOP_DISABLED:
				load_errors.append("%s: 반복 설정 안 됨(%s.wav.import의 edit/loop_mode)" % [id, f])
			list.append(s)
		if list.is_empty():
			load_errors.append("%s: 소리 없음" % id)
		_streams[id] = list


func has_sound(id: String) -> bool:
	return not _streams.get(id, []).is_empty()


func sound_cfg(id: String) -> Dictionary:
	return cfg.get("sounds", {}).get(id, {})


func _pick(id: String) -> AudioStream:
	var list: Array = _streams.get(id, [])
	if list.is_empty():
		return null
	return list[_rng.randi() % list.size()]


## 스스로 재생할 곳(차 엔진)에 줄 소리.
func stream_of(id: String) -> AudioStream:
	return _pick(id)


func _count(id: String, dict: Dictionary) -> void:
	dict[id] = int(dict.get(id, 0)) + 1


func listener_position() -> Variant:
	var vp := get_viewport()
	var cam := vp.get_camera_3d() if vp != null else null
	return cam.global_position if cam != null else null


## 3D 위치 소리. 재생한 플레이어(없으면 null).
func play(id: String, pos: Vector3, volume_offset := 0.0) -> AudioStreamPlayer3D:
	if not enabled:
		return null
	var c := sound_cfg(id)
	var stream := _pick(id)
	if stream == null:
		push_warning("Sfx: 모르는 소리 %s" % id)
		return null
	var max_d := float(c.get("max_distance", 30.0))
	var lp: Variant = listener_position()
	if lp != null and (lp as Vector3).distance_to(pos) > max_d:
		_count(id, skipped_count)
		return null
	var p := _free_player()
	p.stream = stream
	p.max_distance = max_d
	p.volume_db = float(c.get("volume_db", 0.0)) + volume_offset
	p.pitch_scale = 1.0 + _rng.randf_range(-1.0, 1.0) * float(c.get("pitch_var", 0.0))
	p.global_position = pos
	p.play()
	_count(id, play_count)
	return p


## 쉬는 플레이어를 고르고, 모두 쓰는 중이면 가장 오래된 것을 빼앗는다.
func _free_player() -> AudioStreamPlayer3D:
	for i in _pool.size():
		var k := (_next + i) % _pool.size()
		if not _pool[k].playing:
			_next = (k + 1) % _pool.size()
			return _pool[k]
	var p := _pool[_next]
	_next = (_next + 1) % _pool.size()
	p.stop()
	return p


## 위치 없는 소리(플레이어 자신의 소리, UI).
func play_ui(id: String, volume_offset := 0.0) -> AudioStreamPlayer:
	if not enabled:
		return null
	var stream := _pick(id)
	if stream == null:
		push_warning("Sfx: 모르는 소리 %s" % id)
		return null
	var c := sound_cfg(id)
	var u := _ui_pool[_next_ui]
	_next_ui = (_next_ui + 1) % _ui_pool.size()
	u.stop()
	u.stream = stream
	u.volume_db = float(c.get("volume_db", 0.0)) + volume_offset
	u.pitch_scale = 1.0 + _rng.randf_range(-1.0, 1.0) * float(c.get("pitch_var", 0.0))
	u.play()
	_count(id, play_count)
	return u


## 물체에 붙는 반복 소리(기계 소음). 켜고 끄기는 돌려받은 플레이어의 playing으로.
func loop_at(id: String, parent: Node3D) -> AudioStreamPlayer3D:
	var p := AudioStreamPlayer3D.new()
	p.stream = _pick(id)
	p.bus = "SFX"
	var c := sound_cfg(id)
	p.volume_db = float(c.get("volume_db", 0.0))
	p.max_distance = float(c.get("max_distance", 20.0))
	p.unit_size = 3.0
	parent.add_child(p)
	return p


## 종료 직전에 부른다: 모든 소리를 멈추고 환경음 갱신도 끈다.
## 부른 뒤 잠시(실제 시간) 기다리면 재생 중이던 스트림이 남지 않아 종료 시 누수 경고가 없다.
func shutdown() -> void:
	set_process(false)
	for p in _pool:
		p.stop()
	for u in _ui_pool:
		u.stop()
	_wind.stop()
	_rain.stop()
	_waves.stop()
	_river.stop()
	Music.shutdown()


## 소리를 정리하고 잠시(실제 시간 0.2초) 기다린 뒤 게임을 끝낸다.
func quit_game(code := 0) -> void:
	shutdown()
	var until := Time.get_ticks_msec() + 200
	while Time.get_ticks_msec() < until:
		await get_tree().process_frame
	get_tree().quit(code)


func _make_ambient(id: String) -> AudioStreamPlayer:
	var a := AudioStreamPlayer.new()
	give_own_bus(a, "Ambient " + id, "Ambient")
	a.stream = _pick(id)
	add_child(a)
	return a


func _process(delta: float) -> void:
	_hurt_left = maxf(0.0, _hurt_left - delta)
	update_ambient()


## 날씨·밤·지붕 아래에 맞춰 바람·비 소리 음량을 정한다(목표 값으로 천천히).
func update_ambient(instant := false) -> void:
	var amb: Dictionary = cfg.get("ambient", {})
	var w := WorldTime.weather
	var wind_db := float(amb.get("wind_db", {}).get(w, -24.0))
	if WorldTime.is_night():
		wind_db += float(amb.get("night_wind_db", 0.0))
	var rain_db := float(amb.get("rain_db", {}).get(w, -80.0))
	var pl := get_tree().get_first_node_in_group("player")
	if rain_db > -80.0 and pl != null and pl.has_method("is_sheltered") and pl.is_inside_tree() and Engine.get_process_frames() % 20 == 0:
		_sheltered = pl.is_sheltered()
	if _sheltered and rain_db > -80.0:
		rain_db += float(amb.get("sheltered_db", -8.0))
	if pl is Player and pl.is_inside_tree() and (pl as Player).is_underground():  # 바깥 바람·비 소리는 지하까지 안 들린다
		rain_db = -80.0
		wind_db = -80.0
	_set_ambient(_wind, wind_db if enabled else -80.0, instant)
	_set_ambient(_rain, rain_db if enabled else -80.0, instant)
	# 바닷가 파도·강물 소리: 가까울수록 크게(크기는 WaterSense가 0.4초마다 잼)
	var water: WaterSense = (pl as Player).water if pl is Player and pl.is_inside_tree() else null
	_set_ambient(_waves, _near_db(water.shore if water != null else 0.0, float(amb.get("waves_db", -16.0))), instant)
	_set_ambient(_river, _near_db(water.stream if water != null else 0.0, float(amb.get("river_db", -18.0))), instant)


## 가까운 정도(0~1)를 음량으로. 0이면 꺼짐.
func _near_db(amount: float, full_db: float) -> float:
	return full_db + linear_to_db(maxf(amount * amount, 0.001)) if enabled and amount > 0.03 else -80.0



func _set_ambient(a: AudioStreamPlayer, target_db: float, instant: bool) -> void:
	if a == null or a.stream == null:
		return
	var db := target_db if instant else move_toward(level(a), target_db, 20.0 * get_process_delta_time())
	set_level(a, db)
	var want := db > -60.0
	if want and not a.playing:
		a.play()
	elif not want and a.playing:
		a.stop()


## 서서히 커지고 작아지는 소리(환경음·음악)는 자기만의 버스를 두고 그 버스의 음량을 바꾼다.
## 재생 중인 플레이어의 volume_db를 바꾸면 Godot 4.7.2는 재생 정보를 새로 만들고 앞의 것을 두 프레임 뒤에 지우는데,
## 소리 스레드가 아직 읽고 있는지는 보지 않아 드물게 게임이 꺼졌다(signal 11, AudioServer::_mix_step). 버스 음량은 숫자 하나라 안전하다.
static func give_own_bus(p: AudioStreamPlayer, bus_name: String, send: String) -> void:
	var i := AudioServer.get_bus_index(bus_name)
	if i < 0:
		AudioServer.add_bus()
		i = AudioServer.bus_count - 1
		AudioServer.set_bus_name(i, bus_name)
		AudioServer.set_bus_send(i, send)
	p.bus = bus_name
	set_level(p, -80.0)


static func set_level(p: AudioStreamPlayer, db: float) -> void:
	AudioServer.set_bus_volume_db(AudioServer.get_bus_index(p.bus), db)


static func level(p: AudioStreamPlayer) -> float:
	return AudioServer.get_bus_volume_db(AudioServer.get_bus_index(p.bus))


func ambient_state() -> Dictionary:
	return {"wind_db": level(_wind), "wind_playing": _wind.playing, "rain_db": level(_rain), "rain_playing": _rain.playing}


func _on_player_damaged(_amount: float) -> void:
	if _hurt_left > 0.0:
		return
	_hurt_left = 0.3
	play_ui("player_hurt")


func _on_raid_state(state: String) -> void:
	if state in ["warning", "started"]:
		play_ui("raid_horn")


## 건축물·자원 재질에 맞는 타격음 id.
static func hit_sound_for_tier(tier: String) -> String:
	match tier:
		"stone":
			return "hit_stone"
		"metal", "machine":
			return "hit_metal"
	return "hit_wood"


# --- 음량 설정(0~1) ---

func set_volume(bus: String, linear: float) -> void:
	var i := AudioServer.get_bus_index(bus)
	if i < 0:
		return
	linear = clampf(linear, 0.0, 1.0)
	AudioServer.set_bus_volume_db(i, linear_to_db(maxf(linear, 0.0001)))
	AudioServer.set_bus_mute(i, linear <= 0.0001)


func get_volume(bus: String) -> float:
	var i := AudioServer.get_bus_index(bus)
	if i < 0 or AudioServer.is_bus_mute(i):
		return 0.0
	return clampf(db_to_linear(AudioServer.get_bus_volume_db(i)), 0.0, 1.0)


## 데이터 확인(테스트·자체 점검용).
func validate() -> PackedStringArray:
	var errors := load_errors.duplicate()
	for b: String in BUSES:
		if AudioServer.get_bus_index(b) < 0:
			errors.append("버스 없음 %s" % b)
	return errors

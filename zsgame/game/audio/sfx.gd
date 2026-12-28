## 효과음·환경음(autoload "Sfx"). 소리 목록은 data/sfx.json, 파일은 assets/sfx/(tools/gen_sfx.py로 직접 합성).
## - play(id, pos): 3D 위치 소리(재사용 풀). 듣는 사람(카메라)에서 max_distance 밖이면 재생하지 않는다.
## - play_ui(id): 위치 없는 소리(플레이어 자신·UI).
## - loop_at(id, parent): 기계 소음처럼 물체에 붙는 반복 소리.
## - 장소·날씨에 따른 환경음과 굴속 울림은 Ambience(ambience.gd)가 맡는다.
## 음량 버스: Master > SFX(효과음) / Ambient(환경음) / UI.
extends Node

## 자막이 있는 소리가 들렸다(pos = 난 곳, 없으면 null)
signal heard(id: String, pos: Variant)

const PATH := "res://data/sfx.json"
const DIR := "res://assets/sfx/"
const SAY_RANGE := 30.0  # 제 소리가 따로 없는 자막이 들리는 거리(m)
const BUSES := ["SFX", "Ambient", "UI"]
const QUIT_WAIT_MS := 10000  # 끌 때 엔진의 남은 일을 기다리는 한도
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
var ambience: Ambience
var _hurt_left := 0.0
var _quitting := false


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	get_tree().auto_accept_quit = false  # 창의 X도 quit_game으로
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
	ambience = Ambience.new()
	ambience.name = "Ambience"
	add_child(ambience)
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


## 시험용 기록에 남긴다(환경음처럼 play를 거치지 않는 소리).
func note_played(id: String) -> void:
	_count(id, play_count)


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
	say(id, pos)
	return p


## 자막으로 알린다. 소리 id 대신 captions에만 있는 이름(bash 등)도 쓸 수 있다: 같은 효과음이 뜻이 다른 곳에 쓰일 때.
func say(id: String, pos: Variant = null) -> void:
	if not cfg.get("captions", {}).has(id):
		return
	var lp: Variant = listener_position()
	if pos == null or lp == null or (lp as Vector3).distance_to(pos) <= float(sound_cfg(id).get("max_distance", SAY_RANGE)):
		heard.emit(id, pos)


func caption(id: String) -> String:
	return L.t(str(cfg.get("captions", {}).get(id, "")))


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
	u.bus = str(c.get("bus", "UI"))  # 발소리·장전처럼 몸에서 나는 소리는 효과음 음량을 따르고 굴에서 울린다
	u.stream = stream
	u.volume_db = float(c.get("volume_db", 0.0)) + volume_offset
	u.pitch_scale = 1.0 + _rng.randf_range(-1.0, 1.0) * float(c.get("pitch_var", 0.0))
	u.play()
	_count(id, play_count)
	say(id)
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
	ambience.stop()
	Music.shutdown()


func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST:
		quit_game()


## 소리를 정리하고, 화면용 셰이더를 뒤에서 준비하는 일이 비기를 기다린 뒤(적어도 0.2초) 게임을 끝낸다.
## Godot 4.7.2는 그 줄이 남은 채로 끄면 쉬는 일꾼을 다시 깨우지 않아 창이 닫히지 않는다.
func quit_game(code := 0) -> void:
	if _quitting:
		return
	_quitting = true
	Net.leave()
	shutdown()
	RenderingServer.render_loop_enabled = false  # 마지막 화면을 둔 채로, 새 일이 줄에 서지 않게
	var start := Time.get_ticks_msec()
	var last := WorkerThreadPool.add_task(func() -> void: pass, false, "quit")
	while Time.get_ticks_msec() < start + 200 or not WorkerThreadPool.is_task_completed(last):
		if Time.get_ticks_msec() > start + QUIT_WAIT_MS:
			OS.kill(OS.get_process_id())  # 저장은 부르는 쪽이 이미 마쳤다
			return
		await get_tree().process_frame
	WorkerThreadPool.wait_for_task_completion(last)
	get_tree().quit(code)


func _process(delta: float) -> void:
	_hurt_left = maxf(0.0, _hurt_left - delta)
	ambience.update(delta)


## 서 있는 곳과 날씨에 맞춰 환경음을 갱신한다(instant = 서서히가 아니라 바로).
func update_ambient(instant := false) -> void:
	ambience.update(get_process_delta_time(), instant)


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
	var out := {}
	for id: String in ambience.players:
		out[id + "_db"] = level(ambience.players[id])
		out[id + "_playing"] = ambience.players[id].playing
	return out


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

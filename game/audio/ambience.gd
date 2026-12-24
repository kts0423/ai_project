## 장소별 환경음(Sfx의 자식): 서 있는 곳·바이옴·시각·날씨에 맞춰 깔리는 소리(bed)와 가끔 나는 소리(call)를 고른다.
## 수치는 data/sfx.json "ambient".
## - read(): 지금 서 있는 곳을 사전 하나로 읽는다. beds()·calls(): 그 사전만 보고 크기(0~1)와 잦기(0~1)를 정한다(순수 계산이라 시험하기 쉽다).
## - 버스: Ambient > Outside(바깥 소리. 지붕 밑에서는 작고 먹먹하게) / Inside(굴·지하. 울림). 총소리 같은 효과음도 굴에서는 울린다(SFX 버스).
## - 총소리·폭발처럼 큰 소리가 나면 새와 풀벌레가 한동안 조용해진다.
## 재생 중인 플레이어의 음량·버스는 바꾸지 않는다(Sfx.give_own_bus의 설명). 버스 음량과 효과의 값만 바꾼다.
class_name Ambience
extends Node

const OUTSIDE := "Outside"
const INSIDE := "Inside"
const OFF_DB := -80.0
const READ_SEC := 0.4
const VOICES := 6
const OPEN_HZ := 20000.0
## 깔리는 소리마다의 버스(어디서 나는 소리인지)
const BEDS := {
	"wind": OUTSIDE, "rain": OUTSIDE, "waves": OUTSIDE, "river": OUTSIDE, "lap": OUTSIDE, "leaves": OUTSIDE,
	"crickets": OUTSIDE, "meadow": OUTSIDE, "high_wind": OUTSIDE, "ruin_air": OUTSIDE, "cave_air": INSIDE, "room_hum": INSIDE,
}
const NATURE := ["bird", "crow", "gull", "owl", "frog"]  # 큰 소리에 놀라 그치는 것

var here: Dictionary = {}
var players: Dictionary = {}  # 소리 id -> AudioStreamPlayer
## 큰 소리 뒤 새·풀벌레가 다시 울 때까지(초)
var hush_left := 0.0
## 지붕 밑에 든 정도 0~1(서서히)
var indoors := 0.0
var room := ""  # 지금 걸린 울림("" = 없음)
var wet := 0.0

var _voices: Array[AudioStreamPlayer3D] = []
var _next := 0
var _wait: Dictionary = {}  # 소리 id -> 다음 소리까지 남은 시간(잦기 1일 때의 초)
var _read_left := 0.0
var _goal: Dictionary = {}  # 마지막으로 살핀 곳에서의 목표 음량과 잦기(매 프레임 다시 정하지 않게)
var _rates: Dictionary = {}
var _rng := RandomNumberGenerator.new()
var _muffle := AudioEffectLowPassFilter.new()
var _reverbs: Array = []  # [[버스 이름, 울림], …]


func _ready() -> void:
	_rng.seed = 7701
	for b: String in [OUTSIDE, INSIDE]:
		if AudioServer.get_bus_index(b) < 0:
			AudioServer.add_bus()
			AudioServer.set_bus_name(AudioServer.bus_count - 1, b)
			AudioServer.set_bus_send(AudioServer.bus_count - 1, "Ambient")
	_muffle.cutoff_hz = OPEN_HZ
	_add_effect(OUTSIDE, _muffle)
	for b: String in ["SFX", INSIDE]:
		var r := AudioEffectReverb.new()
		r.wet = 0.0
		r.dry = 1.0
		_add_effect(b, r)
		_reverbs.append([b, r])
	for id: String in BEDS:
		var a := AudioStreamPlayer.new()
		Sfx.give_own_bus(a, "Ambient " + id, BEDS[id])
		a.stream = Sfx.stream_of(id)
		add_child(a)
		players[id] = a
	for i in VOICES:
		var v := AudioStreamPlayer3D.new()
		v.attenuation_model = AudioStreamPlayer3D.ATTENUATION_DISABLED  # 멀고 가까움은 음량으로 정하고, 자리는 방향만 준다
		v.attenuation_filter_cutoff_hz = 20500.0
		v.bus = OUTSIDE
		add_child(v)
		_voices.append(v)
	EventBus.noise_emitted.connect(_on_noise)


static func _add_effect(bus: String, e: AudioEffect) -> void:
	var i := AudioServer.get_bus_index(bus)
	AudioServer.add_bus_effect(i, e)
	AudioServer.set_bus_effect_enabled(i, AudioServer.get_bus_effect_count(i) - 1, false)


func cfg() -> Dictionary:
	return Sfx.cfg.get("ambient", {})


func stop() -> void:
	for id: String in players:
		players[id].stop()
	for v in _voices:
		v.stop()


# ---------------------------------------------------------------- 서 있는 곳

## 지금 서 있는 곳. 월드가 없으면(메뉴·시험장) 탁 트인 빈 땅으로 본다.
static func read(pl: Node) -> Dictionary:
	var c := {"where": "outside", "biome": "", "ruin": 0.0, "mine": false, "dark": WorldTime.darkness(), "weather": WorldTime.here_id(),
		"wind": WorldTime.wind_strength(), "shore": 0.0, "stream": 0.0, "sea": 0.0, "roof": false}
	var p := pl as Player
	if p == null or not p.is_inside_tree():
		return c
	c["roof"] = p.senses.is_sheltered()
	c["shore"] = p.water.shore
	c["stream"] = p.water.stream
	var g := _gen_of(p)
	if g == null:
		return c
	var at := p.global_position
	var space := g.atlas.basement_at(at)
	if not space.is_empty():
		c["where"] = "cave" if space.has("cave") else ("tunnel" if space.has("metro") or (space["facility"] as Dictionary).has("metro") else "lab")
		c["mine"] = space.has("cave") and bool(space["facility"]["def"]["cave"].get("timber", false))
		return c
	c["biome"] = g.biome(at.x, at.z)
	if g.island != null:
		c["sea"] = clampf((-g.island.inland(at.x, at.z) - 15.0) / 60.0, 0.0, 1.0)
	var f := g.atlas.facility_at(at.x, at.z)
	if not f.is_empty():
		c["ruin"] = 0.0 if bool(f["def"].get("safe", false)) else 1.0
	elif g.atlas.in_town(at.x, at.z):
		c["ruin"] = 0.6
	return c


static func _gen_of(p: Player) -> TerrainGen:
	var cm := p.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


static func _by_biome(c: Dictionary, amounts: Dictionary) -> float:
	return float(amounts.get(c["biome"], 0.0))


## 비·눈·모래바람처럼 새와 풀벌레가 숨는 날씨인가.
static func _is_wet(c: Dictionary) -> bool:
	return c["weather"] in ["rain", "storm", "snow", "blizzard", "sandstorm"]


## 해가 진 정도 0~1(해질녘에 서서히)과 해가 떠 있는 정도.
static func _night(c: Dictionary) -> float:
	return smoothstep(0.45, 0.85, c["dark"])


static func _day(c: Dictionary) -> float:
	return 1.0 - smoothstep(0.25, 0.6, c["dark"])


# ---------------------------------------------------------------- 고르기(순수 계산)

## 날씨·물 소리를 뺀 깔리는 소리마다의 크기 0~1. 없는 것은 안 난다.
static func beds(c: Dictionary) -> Dictionary:
	match str(c["where"]):
		"cave":
			return {"cave_air": 1.0}
		"tunnel":
			return {"cave_air": 0.55, "room_hum": 0.4}
		"lab":
			return {"room_hum": 1.0}
	var land := 1.0 - float(c["sea"])
	var gust := 0.35 + 0.65 * float(c["wind"])
	var wild := 1.0 - 0.7 * float(c["ruin"])
	var dry := 0.0 if _is_wet(c) else 1.0
	return {
		"leaves": _by_biome(c, {"forest": 1.0, "plains": 0.35, "hills": 0.4, "taiga": 0.7, "scrub": 0.3, "palm_beach": 0.4}) * gust * land * wild,
		"crickets": _by_biome(c, {"forest": 0.9, "plains": 1.0, "hills": 0.45, "beach": 0.3, "desert": 0.45, "scrub": 0.8, "badlands": 0.4, "palm_beach": 0.45}) * _night(c) * dry * land * wild,
		"meadow": _by_biome(c, {"plains": 1.0, "forest": 0.35, "hills": 0.3, "scrub": 0.35}) * _day(c) * float({"clear": 1.0, "cloudy": 0.5}.get(c["weather"], 0.0)) * land * wild,
		"high_wind": _by_biome(c, {"snow": 1.0, "hills": 0.55, "snowfield": 0.8, "taiga": 0.35, "desert": 0.4, "badlands": 0.65, "deadland": 0.5}) * (0.45 + 0.55 * float(c["wind"])),
		"ruin_air": float(c["ruin"]) * gust,
		"lap": float(c["sea"]),
	}


## 가끔 나는 소리마다의 잦기 0~1(1 = 데이터에 적힌 사이만큼).
static func calls(c: Dictionary) -> Dictionary:
	match str(c["where"]):
		"cave":
			return {"drip": 1.0, "rock_settle": 1.0, "timber": 1.0 if c["mine"] else 0.0}
		"tunnel":
			return {"drip": 0.35, "metal_creak": 0.4}
		"lab":
			return {"metal_creak": 0.25}
	var land := 1.0 - float(c["sea"])
	var dry := 0.15 if _is_wet(c) else 1.0
	var wild := 1.0 - 0.8 * float(c["ruin"])
	var gust := 0.35 + 0.65 * float(c["wind"])
	return {
		"bird": _by_biome(c, {"forest": 1.0, "plains": 0.6, "hills": 0.35, "beach": 0.15, "taiga": 0.3, "scrub": 0.3, "palm_beach": 0.35}) * _day(c) * dry * land * wild,
		"crow": maxf(float(c["ruin"]), _by_biome(c, {"plains": 0.3, "hills": 0.6, "snow": 0.3, "snowfield": 0.4, "taiga": 0.5, "desert": 0.35, "scrub": 0.5, "badlands": 0.6, "deadland": 0.8})) * _day(c) * dry * land,
		"gull": clampf(float(c["shore"]) * 1.4 - 0.4, 0.0, 1.0) * _day(c) * (0.3 if _is_wet(c) else 1.0),
		"owl": _by_biome(c, {"forest": 1.0, "plains": 0.3, "hills": 0.4, "taiga": 0.7, "scrub": 0.35}) * _night(c) * dry * wild,
		"frog": float(c["stream"]) * _night(c) * (0.0 if c["biome"] in ["snow", "snowfield", "taiga"] else 1.0),
		"metal_creak": float(c["ruin"]) * gust,
		"metal_bang": float(c["ruin"]) * maxf(gust - 0.4, 0.0) / 0.6,
		"thunder": 1.0 if c["weather"] == "storm" else 0.0,
	}


## 날씨와 물의 소리(dB). 예전부터 있던 네 가지.
func _weather_db(c: Dictionary) -> Dictionary:
	if c["where"] != "outside":  # 바깥 소리는 지하까지 안 들린다
		return {"wind": OFF_DB, "rain": OFF_DB, "waves": OFF_DB, "river": OFF_DB}
	var a := cfg()
	return {
		"wind": float(a.get("wind_db", {}).get(c["weather"], -24.0)) + (float(a.get("night_wind_db", 0.0)) if WorldTime.is_night() else 0.0),
		"rain": float(a.get("rain_db", {}).get(c["weather"], OFF_DB)),
		"waves": _near_db(float(c["shore"]) * (1.0 - 0.45 * float(c["sea"])), float(a.get("waves_db", -16.0))),
		"river": _near_db(c["stream"], float(a.get("river_db", -18.0))),
	}


## 가까운 정도(0~1)를 음량으로. 0이면 꺼짐.
static func _near_db(amount: float, full_db: float) -> float:
	return full_db + linear_to_db(maxf(amount * amount, 0.001)) if amount > 0.03 else OFF_DB


## 깔리는 소리마다의 목표 음량(dB).
func targets(c: Dictionary) -> Dictionary:
	var out := _weather_db(c)
	var full: Dictionary = cfg().get("beds", {})
	var now := beds(c)
	for id: String in BEDS:
		if not out.has(id):
			var amount := float(now.get(id, 0.0))
			if hush_left > 0.0 and id in ["crickets", "meadow"]:
				amount = 0.0
			out[id] = float(full.get(id, -20.0)) + linear_to_db(amount) if amount > 0.03 else OFF_DB
	return out


# ---------------------------------------------------------------- 갱신

func update(delta: float, instant := false) -> void:
	hush_left = maxf(0.0, hush_left - delta)
	_read_left -= delta
	if instant or _read_left <= 0.0 or here.is_empty():
		_read_left = READ_SEC
		settle(read(get_tree().get_first_node_in_group("player")))
	for id: String in _goal:
		_fade(players[id], _goal[id] if Sfx.enabled else OFF_DB, delta, instant)
	_set_indoors(1.0 if here["roof"] or here["where"] != "outside" else 0.0, delta, instant)  # 굴로 들어가며 줄어드는 바깥 소리도 먹먹하게
	_set_room(str(here["where"]), delta, instant)
	if Sfx.enabled and not instant:
		_tick_calls(delta)


## 서 있는 곳을 정하고 거기에 맞는 소리를 고른다.
func settle(c: Dictionary) -> void:
	here = c
	_goal = targets(c)
	_rates = calls(c)


func _fade(a: AudioStreamPlayer, target_db: float, delta: float, instant: bool) -> void:
	if a.stream == null or target_db <= OFF_DB and not a.playing and not instant:  # 이미 꺼져 있음
		return
	# 아주 작은 데서 시작하면 들리기까지 오래 걸리므로 -50dB부터 올린다
	var from := maxf(Sfx.level(a), -50.0) if target_db > -50.0 else Sfx.level(a)
	var db := target_db if instant else move_toward(from, target_db, float(cfg().get("fade_db_per_sec", 14.0)) * delta)
	if not instant and target_db <= OFF_DB and db < -56.0:
		db = OFF_DB
	Sfx.set_level(a, db)
	var want := db > -60.0
	if want and not a.playing:
		a.play()
	elif not want and a.playing:
		a.stop()


## 지붕 밑: 바깥 소리가 작아지고 높은 소리가 먼저 죽는다.
func _set_indoors(goal: float, delta: float, instant: bool) -> void:
	indoors = goal if instant else move_toward(indoors, goal, delta * 2.0)
	var d: Dictionary = cfg().get("indoors", {})
	var bus := AudioServer.get_bus_index(OUTSIDE)
	AudioServer.set_bus_volume_db(bus, float(d.get("db", -7.0)) * indoors)
	_muffle.cutoff_hz = OPEN_HZ * pow(float(d.get("cutoff_hz", 1500.0)) / OPEN_HZ, indoors)
	_enable(OUTSIDE, _muffle, indoors > 0.001)


## 굴·터널·지하 시설의 울림. 다른 방으로 바로 옮기면 잦아든 뒤 새 울림을 건다.
func _set_room(where: String, delta: float, instant: bool) -> void:
	var rooms: Dictionary = cfg().get("rooms", {})
	var goal := float(rooms[where]["wet"]) if rooms.has(where) and (room == where or wet <= 0.001 or instant) else 0.0
	if rooms.has(where) and room != where and (wet <= 0.001 or instant):
		room = where
		for e: Array in _reverbs:
			var r: AudioEffectReverb = e[1]
			r.room_size = float(rooms[where]["size"])
			r.damping = float(rooms[where]["damp"])
			r.hipass = float(rooms[where].get("hipass", 0.1))
	wet = goal if instant else move_toward(wet, goal, delta * 0.5)
	if wet <= 0.001 and goal <= 0.0:
		room = ""
	for e: Array in _reverbs:
		(e[1] as AudioEffectReverb).wet = wet
		_enable(e[0], e[1], wet > 0.001)


static func _enable(bus: String, effect: AudioEffect, on: bool) -> void:
	var b := AudioServer.get_bus_index(bus)
	for i in AudioServer.get_bus_effect_count(b):
		if AudioServer.get_bus_effect(b, i) == effect:
			if AudioServer.is_bus_effect_enabled(b, i) != on:
				AudioServer.set_bus_effect_enabled(b, i, on)
			return


# ---------------------------------------------------------------- 가끔 나는 소리

func _tick_calls(delta: float) -> void:
	var spec: Dictionary = cfg().get("calls", {})
	for id: String in _rates:
		var rate := float(_rates[id])
		if rate <= 0.03 or hush_left > 0.0 and id in NATURE:
			continue
		if not _wait.has(id):
			_wait[id] = _gap(spec[id]) * _rng.randf()
		_wait[id] -= delta * rate
		if _wait[id] <= 0.0:
			_wait[id] = _gap(spec[id])
			call_out(id)


func _gap(s: Dictionary) -> float:
	return _rng.randf_range(s["every"][0], s["every"][1])


## 둘레 어딘가에서 소리 하나. 듣는 사람(카메라)이 없으면 null.
func call_out(id: String) -> AudioStreamPlayer3D:
	var ear: Variant = Sfx.listener_position()
	var s: Dictionary = cfg()["calls"][id]
	var stream := Sfx.stream_of(str(s.get("sound", id)))
	if ear == null or stream == null:
		return null
	var v := _voices[_next]
	_next = (_next + 1) % VOICES
	v.stop()
	var far := _rng.randf()
	var a := _rng.randf() * TAU
	v.bus = OUTSIDE if here.get("where", "outside") == "outside" else INSIDE
	v.stream = stream
	v.volume_db = float(s["db"]) - far * float(s.get("far_db", 8.0))
	v.pitch_scale = 1.0 + _rng.randf_range(-1.0, 1.0) * float(s.get("pitch_var", 0.06))
	v.global_position = (ear as Vector3) + Vector3(sin(a), float(s.get("up", 0.1)), cos(a)) * lerpf(6.0, 25.0, far)
	v.play()
	Sfx.note_played(id)
	Sfx.say(id, v.global_position)
	return v


## 큰 소리가 가까이에서 나면 새와 풀벌레가 그친다.
func _on_noise(at: Vector3, radius: float) -> void:
	var h: Dictionary = cfg().get("hush", {})
	var ear: Variant = Sfx.listener_position()
	if radius >= float(h.get("noise", 25.0)) and ear != null and (ear as Vector3).distance_to(at) < radius + float(h.get("extra", 30.0)):
		hush_left = float(h.get("sec", 25.0))

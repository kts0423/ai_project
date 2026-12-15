extends Node
## 효과음·배경음악. 소리 파일 없이 시작할 때 코드로 합성합니다(파형 + 음 높이 변화 + 감쇠).
## 사용: Sound.play("coin"), Sound.music("battle")

const RATE := 22050
const POOL := 14

var sfx := {}          # 이름 -> AudioStreamWAV
var players: Array[AudioStreamPlayer] = []
var bgm_player: AudioStreamPlayer
var tracks := {}       # "menu" / "battle" -> AudioStreamWAV
var current_track := ""
var _last_play := {}   # 이름 -> 마지막 재생 시각(ms), 같은 소리 연타 방지
var _next := 0
var _task := -1

## 같은 소리 최소 간격(ms)과 기본 음량(dB)
const LIMIT := {"hit": 45, "kill": 40, "xp": 35, "coin": 50, "crit": 60}
const VOL := {"hit": -14.0, "kill": -10.0, "xp": -16.0, "coin": -9.0, "crit": -9.0, "click": -8.0,
	"levelup": -4.0, "evolve": -3.0, "hurt": -6.0, "boss": -3.0, "boss_kill": -3.0, "win": -4.0,
	"lose": -5.0, "reward": -5.0, "chest": -5.0, "heal": -8.0, "dash": -9.0, "heart": -4.0,
	"buzz": -8.0, "ice": -8.0}


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	for i in POOL:
		var p := AudioStreamPlayer.new()
		add_child(p)
		players.append(p)
	bgm_player = AudioStreamPlayer.new()
	add_child(bgm_player)
	_build_sfx()
	# 배경음악 합성은 1초 정도 걸리므로 별도 스레드에서 만들고, 끝나면 재생합니다.
	_task = WorkerThreadPool.add_task(_gen_songs)
	get_tree().node_added.connect(_on_node_added)
	apply_volume()


func apply_volume() -> void:
	var sv: float = GameData.sfx_volume
	var mv: float = GameData.music_volume
	bgm_player.volume_db = linear_to_db(maxf(0.0001, mv)) - 10.0
	bgm_player.stream_paused = mv <= 0.001
	for p in players:
		p.set_meta("vol", sv)


## UI 버튼은 누르면 자동으로 '톡' 소리
func _on_node_added(n: Node) -> void:
	if n is BaseButton:
		n.pressed.connect(play.bind("click"))


func play(name: String, pitch: float = 1.0) -> void:
	if not sfx.has(name) or GameData.sfx_volume <= 0.001:
		return
	var now := Time.get_ticks_msec()
	if LIMIT.has(name) and now - int(_last_play.get(name, -10000)) < int(LIMIT[name]):
		return
	_last_play[name] = now
	var p := players[_next]
	_next = (_next + 1) % POOL
	p.stream = sfx[name]
	p.pitch_scale = pitch * randf_range(0.95, 1.05)
	p.volume_db = float(VOL.get(name, -8.0)) + linear_to_db(maxf(0.0001, GameData.sfx_volume))
	p.play()


func _exit_tree() -> void:
	if _task >= 0:
		WorkerThreadPool.wait_for_task_completion(_task)
		_task = -1


func _gen_songs() -> void:
	var d := {"menu": _song(false), "battle": _song(true), "boss": _song(true, true)}
	_songs_ready.call_deferred(d)


func _songs_ready(d: Dictionary) -> void:
	if _task >= 0:
		WorkerThreadPool.wait_for_task_completion(_task)
		_task = -1
	tracks = d
	var want := current_track
	current_track = ""
	if want != "":
		music(want)


func music(track: String) -> void:
	if track == current_track:
		return
	current_track = track
	if not tracks.has(track):
		return  # 아직 합성 중: 끝나면 _songs_ready 에서 재생
	bgm_player.stream = tracks[track]
	bgm_player.play()
	apply_volume()


# ---------------------------------------------------------------- 합성

static func _wave(kind: String, ph: float) -> float:
	match kind:
		"sq":
			return 1.0 if fmod(ph, 1.0) < 0.5 else -1.0
		"sq25":
			return 1.0 if fmod(ph, 1.0) < 0.25 else -1.0
		"tri":
			var f := fmod(ph, 1.0)
			return 4.0 * f - 1.0 if f < 0.5 else 3.0 - 4.0 * f
		"saw":
			return 2.0 * fmod(ph, 1.0) - 1.0
	return sin(ph * TAU)


## 음 여러 개를 이어 붙인 효과음. notes = [[주파수 시작, 끝, 길이(초), 파형, 음량], ...]
static func _tone(notes: Array, noise: float = 0.0, decay: float = 6.0) -> AudioStreamWAV:
	var total := 0.0
	for n in notes:
		total += float(n[2])
	var count := int(total * RATE) + 1
	var data := PackedByteArray()
	data.resize(count * 2)
	var i := 0
	var ph := 0.0
	for n in notes:
		var len_s := int(float(n[2]) * RATE)
		for j in len_s:
			var k := float(j) / float(len_s)
			var f: float = lerpf(n[0], n[1], k)
			ph += f / RATE
			var env := exp(-decay * k) * minf(1.0, j / 60.0)
			var v: float = _wave(n[3], ph) * float(n[4]) * env
			if noise > 0.0:
				v += randf_range(-1.0, 1.0) * noise * env
			data.encode_s16(i * 2, int(clampf(v, -1.0, 1.0) * 26000.0))
			i += 1
	var w := AudioStreamWAV.new()
	w.format = AudioStreamWAV.FORMAT_16_BITS
	w.mix_rate = RATE
	w.stereo = false
	w.data = data
	return w


func _build_sfx() -> void:
	sfx["hit"] = _tone([[900, 500, 0.05, "sq25", 0.35]], 0.25, 8.0)
	sfx["crit"] = _tone([[1400, 700, 0.07, "sq", 0.4]], 0.3, 6.0)
	sfx["kill"] = _tone([[300, 900, 0.07, "sine", 0.7], [900, 1200, 0.04, "sine", 0.4]], 0.0, 5.0)
	sfx["xp"] = _tone([[1500, 1900, 0.04, "sine", 0.5]], 0.0, 5.0)
	sfx["coin"] = _tone([[1318, 1318, 0.05, "sq25", 0.35], [1976, 1976, 0.14, "sq25", 0.35]], 0.0, 4.0)
	sfx["click"] = _tone([[700, 1000, 0.04, "sine", 0.6]], 0.0, 6.0)
	sfx["heal"] = _tone([[660, 660, 0.06, "tri", 0.5], [880, 880, 0.06, "tri", 0.5], [1320, 1320, 0.12, "tri", 0.5]], 0.0, 3.0)
	sfx["levelup"] = _tone([[523, 523, 0.07, "sq25", 0.4], [659, 659, 0.07, "sq25", 0.4], [784, 784, 0.07, "sq25", 0.4], [1046, 1046, 0.25, "sq25", 0.45]], 0.0, 2.5)
	sfx["evolve"] = _tone([[392, 392, 0.06, "tri", 0.6], [523, 523, 0.06, "tri", 0.6], [659, 659, 0.06, "tri", 0.6], [784, 784, 0.06, "tri", 0.6],
		[1046, 1046, 0.06, "tri", 0.6], [1318, 1318, 0.06, "tri", 0.6], [1568, 2093, 0.4, "sq25", 0.45]], 0.0, 2.0)
	sfx["hurt"] = _tone([[220, 90, 0.16, "sq", 0.55]], 0.35, 4.0)
	sfx["boss"] = _tone([[110, 110, 0.25, "saw", 0.5], [98, 98, 0.25, "saw", 0.5], [82, 70, 0.6, "saw", 0.55]], 0.08, 1.5)
	sfx["boss_kill"] = _tone([[523, 523, 0.1, "sq25", 0.5], [659, 659, 0.1, "sq25", 0.5], [784, 784, 0.1, "sq25", 0.5],
		[1046, 1046, 0.1, "sq25", 0.5], [784, 784, 0.1, "sq25", 0.5], [1046, 1046, 0.5, "sq25", 0.55]], 0.0, 1.5)
	sfx["win"] = sfx["boss_kill"]
	sfx["lose"] = _tone([[392, 392, 0.18, "tri", 0.55], [330, 330, 0.18, "tri", 0.55], [262, 220, 0.5, "tri", 0.55]], 0.0, 2.0)
	sfx["reward"] = _tone([[1046, 1046, 0.06, "sine", 0.6], [1318, 1318, 0.06, "sine", 0.6], [1568, 1568, 0.06, "sine", 0.6], [2093, 2093, 0.25, "sine", 0.6]], 0.0, 2.5)
	sfx["dash"] = _tone([[500, 1400, 0.09, "sine", 0.45]], 0.3, 5.0)
	sfx["heart"] = _tone([[70, 50, 0.09, "sine", 0.9], [0, 0, 0.08, "sine", 0.0], [65, 45, 0.11, "sine", 0.8]], 0.0, 3.0)
	# 새 보스 패턴 신호음: 벌집 장군 소환(낮은 붕붕), 눈꽃 요정 얼음 가시(높은 쨍)
	sfx["buzz"] = _tone([[180, 220, 0.09, "saw", 0.4], [220, 180, 0.09, "saw", 0.4], [180, 230, 0.14, "saw", 0.4]], 0.05, 3.0)
	sfx["ice"] = _tone([[2100, 1500, 0.08, "sine", 0.5], [1760, 1760, 0.05, "tri", 0.45], [2637, 2637, 0.16, "sine", 0.4]], 0.0, 3.0)
	sfx["chest"] = _tone([[300, 600, 0.12, "sq25", 0.45], [784, 784, 0.08, "sq25", 0.4], [1046, 1046, 0.2, "sq25", 0.4]], 0.1, 2.5)


## 간단한 8마디 반복곡. battle=true 면 빠르고 통통 튀는 박자 + 드럼.
static func _song(battle: bool, boss: bool = false) -> AudioStreamWAV:
	var bpm := 148.0 if boss else (132.0 if battle else 96.0)
	var step := 60.0 / bpm / 2.0  # 8분음표
	var steps := 64
	var n := int(step * steps * RATE)
	# 화음 진행 (근음 반음 번호, A4=0 기준): C - Am - F - G
	var chords := [[-9, -5, -2], [-12, -9, -5], [-16, -12, -9], [-14, -10, -7]]
	if battle:
		chords = [[-9, -5, -2], [-14, -10, -7], [-12, -9, -5], [-16, -12, -9]]
	if boss:
		# 보스전: 단조 진행 Am - F - Dm - E (긴장감)
		chords = [[-12, -9, -5], [-16, -12, -9], [-19, -16, -12], [-17, -13, -10]]
	# 멜로디 (8분음표 64칸, -99 = 쉼표)
	var mel_a := [3, -99, 7, 3, 10, -99, 7, -99, 3, 5, 7, -99, 5, 3, 0, -99]
	var mel_b := [0, -99, 3, 0, 8, -99, 7, 5, 3, -99, 5, 7, 10, -99, -99, -99]
	var melody: Array = mel_a + mel_b + mel_a + [12, -99, 10, 7, 8, -99, 7, 5, 7, -99, 3, -99, 0, -99, -99, -99]
	var data := PackedByteArray()
	data.resize(n * 2)
	var ph_m := 0.0
	var ph_b := 0.0
	var ph_c := 0.0
	var seed_v := 12345
	for i in n:
		var t := float(i) / RATE
		var si := int(t / step) % steps
		var st := fmod(t, step) / step  # 칸 안 진행도 0..1
		var bar := int(si / 16) % 4
		var ch: Array = chords[bar]
		var v := 0.0
		# 멜로디
		var note: int = melody[si]
		if note != -99:
			var f := 440.0 * pow(2.0, (note + 3) / 12.0) / 2.0 * (2.0 if battle else 1.0)
			ph_m += f / RATE
			v += _wave("saw" if boss else ("sq25" if battle else "tri"), ph_m) * (0.12 if boss else 0.16) * exp(-st * 2.2)
		# 베이스: 4분음표마다
		var bf := 440.0 * pow(2.0, (ch[0] - 12) / 12.0)
		ph_b += bf / RATE
		var bst := fmod(t, step * (1.0 if boss else 2.0)) / (step * (1.0 if boss else 2.0))
		v += _wave("sq" if boss else "tri", ph_b) * (0.12 if boss else 0.22) * (1.0 - 0.6 * bst)
		# 반주 아르페지오
		var cf := 440.0 * pow(2.0, ch[si % 3] / 12.0)
		ph_c += cf / RATE
		v += _wave("sine", ph_c) * 0.07 * exp(-st * 3.0)
		if battle:
			# 킥(1·3박) + 하이햇(8분)
			var beat := fmod(t, step * 4.0)
			if beat < 0.12:
				v += sin(TAU * (60.0 + 140.0 * exp(-beat * 40.0)) * beat) * 0.35 * exp(-beat * 25.0)
			seed_v = (seed_v * 1103515245 + 12345) & 0x7fffffff
			var nz := float(seed_v) / float(0x7fffffff) * 2.0 - 1.0
			v += nz * 0.05 * exp(-st * 18.0)
		data.encode_s16(i * 2, int(clampf(v, -1.0, 1.0) * 24000.0))
	var w := AudioStreamWAV.new()
	w.format = AudioStreamWAV.FORMAT_16_BITS
	w.mix_rate = RATE
	w.stereo = false
	w.data = data
	w.loop_mode = AudioStreamWAV.LOOP_FORWARD
	w.loop_begin = 0
	w.loop_end = n
	return w

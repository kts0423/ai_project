## 거대 굴착기 돌리기(facilities.json power.dig): 기관실에 연료를 채우고, 캘 광석을 고르고, 조작대로 켜고 끈다.
## 다른 시설의 "버티기"와 달리 정해진 시간이 없다: 연료가 있는 동안 광석이 저장통에 쌓이고, 소리를 듣고 좀비 물결이 되풀이해서 온다.
## 상태는 FacilitySystem.state_of(id)에 든다: fuel(남은 연료, 소수), pick(고른 광석), bin{광석: 수}, dug(이번에 돈 시간, 초), wave(지금까지 온 물결 수).
## 도는 동안 power = POWER_STARTING(다른 장치·소리·조명이 "돌고 있음"으로 여긴다).
class_name DigWork
extends RefCounted

const TELL_AT := [60, 20]  # 연료가 이만큼(초) 남으면 알린다


static func cfg(f: Dictionary) -> Dictionary:
	return f["def"].get("power", {}).get("dig", {}) if not f.is_empty() else {}


static func is_dig(f: Dictionary) -> bool:
	return not cfg(f).is_empty()


static func ores(f: Dictionary) -> Array:
	return (cfg(f)["ores"] as Dictionary).keys()


static func picked(sys: FacilitySystem, f: Dictionary) -> String:
	var p := str(sys.state_of(f["id"]).get("pick", ""))
	return p if p in ores(f) else str(ores(f)[0])


## 다음 광석으로 바꾼다. 도는 중에도 된다.
static func pick_next(sys: FacilitySystem, f: Dictionary) -> String:
	var list := ores(f)
	var next := str(list[(list.find(picked(sys, f)) + 1) % list.size()])
	sys.state_of(f["id"])["pick"] = next
	sys.changed(f["id"])
	return next


static func fuel(sys: FacilitySystem, f: Dictionary) -> float:
	return float(sys.state_of(f["id"]).get("fuel", 0.0))


## 탱크에 더 들어가는 연료 수.
static func room(sys: FacilitySystem, f: Dictionary) -> int:
	return maxi(int(cfg(f)["fuel"]["max"]) - ceili(fuel(sys, f)), 0)


static func add_fuel(sys: FacilitySystem, f: Dictionary, n: int) -> void:
	sys.state_of(f["id"])["fuel"] = fuel(sys, f) + n
	sys.changed(f["id"])


## 남은 연료로 도는 시간(초).
static func seconds_left(sys: FacilitySystem, f: Dictionary) -> float:
	return fuel(sys, f) * float(cfg(f)["fuel"]["seconds"])


static func bin(sys: FacilitySystem, f: Dictionary) -> Dictionary:
	return sys.state_of(f["id"]).get_or_add("bin", {})


## 저장통에 든 광석(다 캐지 않은 조각은 빼고).
static func bin_count(sys: FacilitySystem, f: Dictionary) -> int:
	var n := 0
	for k: String in bin(sys, f):
		n += int(bin(sys, f)[k])
	return n


static func running(sys: FacilitySystem, f: Dictionary) -> bool:
	return sys.power(f["id"]) != FacilitySystem.POWER_OFF


## 조작대: 서 있으면 켜고, 돌고 있으면 끈다. who = 조작한 사람(켤 수 없는 까닭을 볼 사람).
static func toggle(sys: FacilitySystem, f: Dictionary, who: Player = Players.me()) -> bool:
	if running(sys, f):
		stop(sys, f, "halt")
		return true
	if fuel(sys, f) <= 0.0:
		who.tell(L.t("기관실에 연료를 먼저 채워야 합니다"))
		return false
	if bin_count(sys, f) >= int(cfg(f)["bin"]):
		who.tell(L.t(str(f["def"]["power"]["texts"]["full"])))
		return false
	var st := sys.state_of(f["id"])
	st["power"] = FacilitySystem.POWER_STARTING
	st["ran"] = true
	st["dug"] = 0.0
	st["wave"] = 0
	sys.changed(f["id"])
	Players.tell_all(func(_p: Player) -> String: return L.t(str(f["def"]["power"]["texts"]["start"])))
	return true


## why = 알릴 글(texts의 이름).
static func stop(sys: FacilitySystem, f: Dictionary, why: String) -> void:
	sys.state_of(f["id"])["power"] = FacilitySystem.POWER_OFF
	sys.changed(f["id"])
	Players.tell_all(func(_p: Player) -> String: return L.t(str(f["def"]["power"]["texts"][why])))


## 도는 동안 물리 프레임마다.
static func run(sys: FacilitySystem, f: Dictionary, player: Player, delta: float) -> void:
	var st := sys.state_of(f["id"])
	var c := cfg(f)
	var pc: Dictionary = f["def"]["power"]
	var at := sys.generator_position(f)
	if player.stats.dead or player.global_position.distance_to(at) > float(pc["leave_distance"]):
		stop(sys, f, "stop")
		return
	var before := seconds_left(sys, f)
	var burnt := minf(delta, before)
	burn(sys, f, burnt)
	var was := float(st.get("dug", 0.0))
	st["dug"] = was + delta
	var due := float(c["first"]) + int(st.get("wave", 0)) * float(c["every"])
	if float(st["dug"]) >= due:
		sys.send_wave(f, at, wave(f, int(st.get("wave", 0))), player)
		st["wave"] = int(st.get("wave", 0)) + 1
	if fmod(was, 4.0) > fmod(float(st["dug"]), 4.0) or was == 0.0:  # 4초마다 큰 소리
		EventBus.noise_emitted.emit(at, float(pc["noise"]))
	for t: int in TELL_AT:
		if before > t and before - burnt <= t:
			Players.tell_all(func(_p: Player) -> String: return L.t(str(pc["texts"]["tick"])) % t)
	if float(st["fuel"]) <= 0.0:
		stop(sys, f, "done")
	elif bin_count(sys, f) >= int(c["bin"]):
		stop(sys, f, "full")


## sec초 동안 연료를 태우고 그만큼 광석을 쌓는다.
static func burn(sys: FacilitySystem, f: Dictionary, sec: float) -> void:
	var c := cfg(f)
	var part := sec / float(c["fuel"]["seconds"])
	sys.state_of(f["id"])["fuel"] = maxf(fuel(sys, f) - part, 0.0)
	var ore := picked(sys, f)
	bin(sys, f)[ore] = float(bin(sys, f).get(ore, 0.0)) + float(c["ores"][ore]) * part


## n번째(0부터) 물결. 목록 끝까지 가면 loop번째부터 되풀이한다.
static func wave(f: Dictionary, n: int) -> Dictionary:
	var list: Array = f["def"]["power"]["waves"]
	var loop := mini(int(cfg(f)["loop"]), list.size() - 1)
	return list[n if n < list.size() else loop + (n - loop) % (list.size() - loop)]


## 저장통에서 가방에 들어가는 만큼 꺼낸다. 꺼낸 것 {광석: 수}.
static func take(sys: FacilitySystem, f: Dictionary, inventory: Inventory) -> Dictionary:
	var got := {}
	var b := bin(sys, f)
	for k: String in b.keys():
		var want := int(b[k])
		var n := want - inventory.add_item(k, want) if want > 0 else 0
		if n > 0:
			got[k] = n
			b[k] = float(b[k]) - n
	if not got.is_empty():
		sys.changed(f["id"])
	return got


## 저장에서 온 값을 고친다(모르는 광석·음수는 버림).
static func load_into(st: Dictionary, e: Dictionary) -> void:
	st["fuel"] = clampf(float(e.get("fuel", 0.0)), 0.0, 999.0)
	st["pick"] = str(e.get("pick", ""))
	st["dug"] = maxf(float(e.get("dug", 0.0)), 0.0)
	st["wave"] = maxi(int(e.get("wave", 0)), 0)
	var b := {}
	if typeof(e.get("bin")) == TYPE_DICTIONARY:
		for k: String in e["bin"]:
			if ItemDB.has_item(k):
				b[k] = maxf(float(e["bin"][k]), 0.0)
	st["bin"] = b

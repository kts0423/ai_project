## 시설 사건(열린 월드의 "SiteEvents" 노드, 저장됨. 설정 data/world_events.json events): 이틀쯤마다 큰 시설 한 곳에서 하루 동안 벌어진다.
## - cargo 물자 반출: 과학자들이 잠긴 상자를 지킨다. 열기 시작하면 경보가 울리고 좀비가 몰려온다.
## - swarm 감염체 무리: 좀비 무리 한가운데에 열린 군용 상자가 있다.
## - blackout 보안 장애: 하루 동안 보안 창고가 카드 없이 열린다.
class_name SiteEvents
extends Node3D

const PERSIST_KEY := "site_events"
const GROUP := "site_events"
const TICK := 0.5
const NEAR := 200.0
const ALARM_EVERY := 6.0
## 상자가 사라져도 되는 플레이어와의 거리
const LEAVE := 70.0

var persist_order := -15
## 다음 사건이 생길 때(일 단위)
var next_at := 0.0
## 지금까지 생긴 사건 수(다음 사건의 시드)
var count := 0
## 지금 벌어진 사건 {kind, facility, at: [x, y, z], until, left(잠금 시간), state(상자)} 또는 {}
var now: Dictionary = {}
var _box: LootContainer
var _left := 0.0
var _alarm := 0.0


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	add_to_group(ExtraSites.GROUP)
	next_at = float(cfg()["first_day"])


static func find(tree: SceneTree) -> SiteEvents:
	return tree.get_first_node_in_group(GROUP) as SiteEvents


static func cfg() -> Dictionary:
	return ExtraSites.cfg()["events"]


func kind_cfg() -> Dictionary:
	return cfg()["kinds"].get(str(now.get("kind", "")), {})


func is_blackout(facility: String) -> bool:
	return now.get("kind", "") == "blackout" and now["facility"] == facility


## 감염체 무리가 차지한 시설인가(그동안 그곳의 과학자는 새로 서지 않는다).
func is_overrun(facility: String) -> bool:
	return now.get("kind", "") == "swarm" and now["facility"] == facility


func at() -> Vector3:
	var p: Array = now["at"]
	return Vector3(p[0], p[1], p[2])


func site_id() -> String:
	return "x_event%d" % count


func extra_sites() -> Array:
	if now.is_empty():
		return []
	var k := kind_cfg()
	return [ExtraSites.make(site_id(), k["name"], at(), k["guards"], k["residents"], hash([count, now["facility"]]))]


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


func _physics_process(delta: float) -> void:
	_run_lock(delta)
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	var gen := _gen()
	var spots := Players.spots()
	if spots.is_empty() or gen == null:
		return
	if Net.is_guest():
		if _box == null and not now.is_empty() and k_box() != "" and Players.gap(spots, at()) < NEAR:
			_place_box()
		return
	var today := FacilitySystem.now_days()
	if now.is_empty():
		if today >= next_at:
			begin(gen, spots[0])
		return
	var d := Players.gap(spots, at())
	if _box == null and k_box() != "" and d < NEAR:
		_place_box()
	if today >= float(now["until"]) and d > LEAVE and float(now["left"]) <= 0.0:
		end()


func k_box() -> String:
	return str(kind_cfg().get("box", ""))


## 사건을 하나 벌인다. kind·facility를 비우면 고른다. 알맞은 시설이 없으면 다음 번에 다시 본다.
func begin(gen: TerrainGen, here: Vector3, kind := "", facility := "") -> bool:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([gen.seed_value, count, "site event"])
	var spots: Dictionary = cfg()["spots"]
	var list := gen.atlas.facilities().filter(func(f: Dictionary) -> bool:
		return spots.has(f["kind"]) and (f["id"] == facility if not facility.is_empty() else (f["center"] as Vector2).distance_to(Vector2(here.x, here.z)) > float(cfg()["away"]) and Players.all().all(func(p: Player) -> bool: return p.is_local or (f["center"] as Vector2).distance_to(Vector2(p.global_position.x, p.global_position.z)) > float(cfg()["away"]))))
	if list.is_empty():
		return false
	var f: Dictionary = list[rng.randi() % list.size()]
	var names: Array = cfg()["kinds"].keys()
	if kind.is_empty():
		kind = names[rng.randi() % names.size()]
	var spot: Array = spots[f["kind"]]
	if bool(cfg()["kinds"][kind].get("at_vault", false)):
		for b: Dictionary in f["def"]["buildings"]:
			if SecureShapes.TIERS.has(b["type"]):  # 창고 문 앞
				var out := Vector2(0, 6.0).rotated(-deg_to_rad(float(b["yaw_deg"])))
				spot = [b["pos"][0] + out.x, b["pos"][1] + out.y]
	var w := FacilityGen.to_world(f, Vector2(spot[0], spot[1]))
	count += 1
	now = {"kind": kind, "facility": f["id"], "at": [w.x, float(f["pad_h"]), w.y], "until": FacilitySystem.now_days() + float(cfg()["last_days"]), "left": -1.0, "state": {}}
	Players.tell_all(func(_p: Player) -> String: return L.t(str(kind_cfg()["text"])) % L.t(f["name"]))
	Players.hear_all("radio_alert")
	EventBus.vault_changed.emit(f["id"])
	return true


func end() -> void:
	var id := site_id()
	var facility: String = now["facility"]
	now = {}
	next_at = FacilitySystem.now_days() + float(cfg()["every_days"])
	_drop_box()
	ExtraSites.forget(get_tree(), id)
	EventBus.vault_changed.emit(facility)


# ---------------------------------------------------------------- 상자와 잠금

func _place_box() -> void:
	var locked := kind_cfg().has("unlock_sec")
	_box = LockedCrate.new() if locked else LootContainer.new()
	_box.kind = k_box()
	_box.node_id = "event_%d" % count
	_box.loot_seed = hash([_gen().seed_value if _gen() != null else 0, count, "event box"])
	_box.position = at()
	_box.rotation.y = float(posmod(_box.loot_seed, 628)) * 0.01
	if locked:
		(_box as LockedCrate).unlock_left = float(now["left"])
	if not (now["state"] as Dictionary).is_empty():
		_box.preset_state(now["state"])
	add_child(_box)
	_box.contents_changed.connect(_on_box_changed)


func _drop_box() -> void:
	if _box != null:
		_box.queue_free()
		_box = null


func _on_box_changed(lc: LootContainer) -> void:
	if now.is_empty() or not lc.searched or Net.is_guest():  # 손님은 방장이 적은 것을 받는다
		return
	now["state"] = lc.save_state()
	if lc.is_empty_looted():
		now["until"] = minf(float(now["until"]), FacilitySystem.now_days())  # 다 챙겼으면 떠날 때 끝난다


## 잠금을 풀기 시작한다(GameCommands.sites.request_unlock_crate).
func start_unlock() -> bool:
	if now.is_empty() or float(now["left"]) >= 0.0 or not kind_cfg().has("unlock_sec"):
		return false
	now["left"] = float(kind_cfg()["unlock_sec"])
	_alarm = 0.0
	Players.tell_all(func(_p: Player) -> String: return L.t("잠금을 푸는 데 %d초가 걸립니다. 버티세요!") % int(now["left"]))
	return true


func _run_lock(delta: float) -> void:
	if now.is_empty() or float(now["left"]) <= 0.0:
		return
	if Net.is_guest():
		now["left"] = maxf(float(now["left"]) - delta, 0.1)
		if _box is LockedCrate:
			(_box as LockedCrate).unlock_left = float(now["left"])
		return
	var total := float(kind_cfg()["unlock_sec"])
	var before := total - float(now["left"])
	now["left"] = maxf(float(now["left"]) - delta, 0.0)
	var after := total - float(now["left"])
	if _box is LockedCrate:
		(_box as LockedCrate).unlock_left = float(now["left"])
	var player := Players.nearest(at())
	_alarm -= delta
	if _alarm <= 0.0:
		_alarm = ALARM_EVERY
		Net.world.sound("klaxon", at() + Vector3.UP * 1.5)
		EventBus.noise_emitted.emit(at(), float(kind_cfg()["alarm_noise"]))
		var sc := ScientistSystem.find(get_tree())
		if sc != null and player != null and player.global_position.distance_to(at()) < 60.0:
			sc.alarm(site_id(), player.global_position)
	for w: Array in kind_cfg()["waves"]:
		if float(w[0]) >= before and float(w[0]) < after and player != null and player.global_position.distance_to(at()) < 90.0:
			send_wave(get_tree(), at(), w[1], player.global_position)
	if float(now["left"]) <= 0.0:
		Net.world.sound("card_ok", at() + Vector3.UP)
		Players.tell_all(func(_p: Player) -> String: return L.t("잠금이 풀렸습니다"))


## 둘레에서 좀비가 몰려온다.
static func send_wave(tree: SceneTree, center: Vector3, types: Dictionary, target: Vector3) -> int:
	var sp := tree.get_first_node_in_group("zombie_spawner") as ZombieSpawner
	var n := 0
	for t: String in types if sp != null else {}:
		for i in int(types[t]):
			var z := sp.try_spawn_ring(center, 28.0, 45.0, t)
			if z != null:
				z.hunting = true
				z.last_known_pos = target
				n += 1
	return n


# ---------------------------------------------------------------- 지도·나침반

func map_markers() -> Array:
	if now.is_empty():
		return []
	var k := kind_cfg()
	return [{"pos": Vector2(at().x, at().z), "color": Color.from_string(k["color"], Color.WHITE), "size": 7.0, "glyph": k["glyph"], "label": L.t(k["name"])}]


func compass_marks(from: Vector2) -> Array:
	return map_markers().filter(func(m: Dictionary) -> bool: return from.distance_to(m["pos"]) < PlaceSystem.COMPASS_RANGE).map(func(m: Dictionary) -> Dictionary: return PlaceSystem._mark(from, m["pos"], m["glyph"], m["color"]))


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"next": next_at, "count": count, "now": now.duplicate(true)}


## 사건이 없던 때의 저장: 오늘부터 하루쯤 뒤에 첫 사건.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	_drop_box()
	next_at = float(d.get("next", cfg()["first_day"]))
	count = int(d.get("count", 0))
	_read(d.get("now"))
	EventBus.vault_changed.emit("")


func _read(n: Variant) -> void:
	now = {}
	if n is Dictionary and cfg()["kinds"].has(str(n.get("kind", ""))) and n.get("at") is Array and (n["at"] as Array).size() == 3:
		now = {"kind": str(n["kind"]), "facility": str(n.get("facility", "")), "at": (n["at"] as Array).duplicate(), "until": float(n.get("until", 0.0)),
			"left": float(n.get("left", -1.0)), "state": n["state"] if n.get("state") is Dictionary else {}}


# ---------------------------------------------------------------- 함께 하기(NetSites)

func net_parts() -> Dictionary:
	return {} if now.is_empty() else {"now": now.merged({"n": count})}


func follow(_name: String, d: Variant, _at: float) -> void:
	if not d is Dictionary or int(d.get("n", 0)) != count:
		_drop_box()
	var was := now
	_read(d)
	if now.is_empty():
		if not was.is_empty():
			ExtraSites.forget(get_tree(), site_id())
	else:
		count = int(d["n"])
		if _box != null:
			_box.follow(now["state"])
		if _box is LockedCrate:
			(_box as LockedCrate).unlock_left = float(now["left"])
	if was.get("kind") != now.get("kind"):
		EventBus.vault_changed.emit("")

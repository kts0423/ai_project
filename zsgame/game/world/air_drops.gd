## 보급품 투하(열린 월드의 "AirDrops" 노드, 저장됨. 설정 data/world_events.json drops).
## - 사흘쯤마다 낮에 비행기가 지나가며 둘레의 빈 들판에 상자를 떨어뜨린다. 낙하산으로 내려오는 동안 주황 연기가 자리를 알리고, 좀비와 무장 과학자가 모여든다.
## - 신호 연막탄(signal_smoke)을 하늘이 트인 땅에 던지면 그 자리로 비행기를 부른다.
## 비행기·상자의 자리는 부른 뒤로 흐른 시간(t)만으로 정해지므로 저장은 숫자 몇 개뿐이다.
class_name AirDrops
extends Node3D

const PERSIST_KEY := "air_drops"
const GROUP := "air_drops"
const TICK := 0.5
const NEAR := 420.0
const FAR := 480.0
## 비행기 모습을 만드는 거리(카메라가 보는 끝보다 조금 멀리)
const PLANE_SEEN := 460.0
const PLANE_LEAVE_SEC := 16.0
const LEAVE := 70.0
const SMOKE := Color(1.0, 0.48, 0.12)
const MARK := Color(1.0, 0.62, 0.2)
## 상자 윗면에서 낙하산 줄이 모이는 곳
const CHUTE_Y := 1.29
const PROPS := [Vector3(4.6, 1.75, 4.55), Vector3(-4.6, 1.75, 4.55)]

var persist_order := -15
var next_at := 0.0
var count := 0
## [{n, at: [x, y, z], heading(라디안), t(부른 뒤 초), called(연막탄으로 부름), waved(좀비가 몰려왔음), until(일), state(상자)}]
var drops: Array = []
var _looks: Dictionary = {}  # n -> {box, chute, plane, props, loop, smoke}
var _left := 0.0


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	add_to_group(ExtraSites.GROUP)
	next_at = float(cfg()["first_day"])


static func find(tree: SceneTree) -> AirDrops:
	return tree.get_first_node_in_group(GROUP) as AirDrops


static func cfg() -> Dictionary:
	return ExtraSites.cfg()["drops"]


## 상자가 비행기에서 나와 땅에 닿기까지(초).
static func fall_sec() -> float:
	return float(cfg()["height"]) / float(cfg()["fall_speed"])


static func land_at_sec() -> float:
	return float(cfg()["approach_sec"]) + fall_sec()


static func ground(d: Dictionary) -> Vector3:
	return Vector3(d["at"][0], d["at"][1], d["at"][2])


static func is_landed(d: Dictionary) -> bool:
	return float(d["t"]) >= land_at_sec()


## 지금 상자의 높이(땅 위 m). 아직 비행기 안이면 INF.
static func height_of(d: Dictionary) -> float:
	var fell := float(d["t"]) - float(cfg()["approach_sec"])
	return INF if fell < 0.0 else maxf(float(cfg()["height"]) - fell * float(cfg()["fall_speed"]), 0.0)


static func plane_position(d: Dictionary) -> Vector3:
	var along := Vector3(sin(d["heading"]), 0.0, cos(d["heading"]))
	return ground(d) + Vector3.UP * (float(cfg()["height"]) + 6.0) + along * (float(d["t"]) - float(cfg()["approach_sec"])) * float(cfg()["plane_speed"])


static func site_id(d: Dictionary) -> String:
	return "x_drop%d" % int(d["n"])


## 저절로 떨어진 상자는 무장 과학자가 먼저 와서 지킨다(연막탄으로 부른 것은 아무도 모른다). 좀비는 어느 쪽이든 소리를 듣고 몰려온다.
func extra_sites() -> Array:
	var out: Array = []
	for d: Dictionary in drops:
		if not bool(d["called"]) and height_of(d) < INF:
			out.append(ExtraSites.make(site_id(d), "보급품", ground(d), cfg()["guards"], [], hash([int(d["n"]), "drop posts"])))
	return out


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


func _physics_process(delta: float) -> void:
	if Players.all().is_empty():
		return
	for d: Dictionary in drops:
		if float(d["t"]) < land_at_sec() + PLANE_LEAVE_SEC:
			_advance(d, delta)
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	for d: Dictionary in drops.duplicate():
		var dist := Players.distance(ground(d))
		if Net.is_guest():
			_refresh_look(d, dist)
			continue
		if is_landed(d) and FacilitySystem.now_days() >= float(d["until"]) and dist > LEAVE:
			_remove(d)
			continue
		_refresh_look(d, dist)
		if is_landed(d) and not bool(d["waved"]) and dist < float(cfg()["wave_near"]) and not Players.nearest(ground(d)).stats.dead:
			d["waved"] = SiteEvents.send_wave(get_tree(), ground(d), cfg()["wave"], ground(d)) > 0
	if Net.is_guest():
		return
	var gen := _gen()
	var hours: Array = cfg()["hours"]
	var people := Players.living()
	if gen != null and FacilitySystem.now_days() >= next_at and WorldTime.hour >= float(hours[0]) and WorldTime.hour <= float(hours[1]) and not people.is_empty():
		var here := people[count % people.size()].global_position  # 여럿이면 돌아가며 가까이에 떨어뜨린다
		var at := pick_spot(gen, Vector2(here.x, here.z))
		if at == Vector2.INF:
			next_at = FacilitySystem.now_days() + 0.1  # 바다 한가운데 등: 조금 뒤에 다시
			return
		next_at = FacilitySystem.now_days() + float(cfg()["every_days"])
		call_plane(Vector3(at.x, gen.height(at.x, at.y), at.y))


## 상자가 떨어질 빈 들판. 기지 가까이는 피한다. 없으면 INF.
func pick_spot(gen: TerrainGen, from: Vector2) -> Vector2:
	var bases := get_tree().get_nodes_in_group("structures")
	for k in 6:
		var at := PlaceGen.field_spot(gen, from, hash([gen.seed_value, count, k, "drop"]), cfg()["distance"])
		if at != Vector2.INF and not bases.any(func(n: Node3D) -> bool: return Vector2(n.global_position.x, n.global_position.z).distance_to(at) < float(cfg()["base_clear"])):
			return at
	return Vector2.INF


func call_plane(at: Vector3, called := false) -> Dictionary:
	count += 1
	var d := {"n": count, "at": [at.x, at.y, at.z], "heading": fposmod(float(hash([count, "heading"])) * 0.001, TAU), "t": 0.0, "called": called, "waved": false, "until": 0.0, "state": {}}
	drops.append(d)
	if not Players.all().is_empty() and not called:
		Players.tell_all(func(p: Player) -> String: return L.t("비행기 소리가 들립니다. %s쪽에 보급품이 떨어집니다") % GuardSystem.compass(at - p.global_position))
	else:
		Players.tell_all(func(_p: Player) -> String: return L.t("비행기가 연기를 보고 다가옵니다"))
	return d


func _advance(d: Dictionary, delta: float) -> void:
	var was := height_of(d)
	d["t"] = float(d["t"]) + delta
	var h := height_of(d)
	var here := Players.me().global_position if Players.me() != null else ground(d)
	if was == INF and h < INF:
		Sfx.play("parachute_open", ground(d) + Vector3.UP * h)
	if h <= 0.0 and was > 0.0:
		_land(d)
	var look: Dictionary = _looks.get(int(d["n"]), {})
	_move_plane(d, look, here)
	if not look.is_empty() and look["chute"] != null:
		var hang: Node3D = look["chute"]
		hang.position = ground(d) + Vector3.UP * h
		hang.rotation = Vector3(0.05 * sin(float(d["t"]) * 1.3), float(d["heading"]), 0.05 * cos(float(d["t"]) * 1.1))
		if h <= 0.0:
			hang.queue_free()
			look["chute"] = null
			_place_box(d, look)


func _land(d: Dictionary) -> void:
	var at := ground(d)
	Sfx.play("crate_land", at)  # 떨어지는 것은 저마다의 화면에서 세므로 소리도 저마다 낸다
	Fx.burst("dust", at + Vector3.UP * 0.2)
	if Net.is_guest():
		return
	d["until"] = FacilitySystem.now_days() + float(cfg()["last_days"])
	EventBus.noise_emitted.emit(at, float(cfg()["noise"]))
	Players.tell_all(func(_p: Player) -> String: return L.t("보급품이 땅에 닿았습니다"))


# ---------------------------------------------------------------- 모습

func _refresh_look(d: Dictionary, dist: float) -> void:
	var n := int(d["n"])
	if dist > FAR and _looks.has(n):
		_drop_look(n)
		return
	if dist > NEAR or height_of(d) == INF:
		return
	if not _looks.has(n):
		_looks[n] = {"box": null, "chute": null, "smoke": null}
	var look: Dictionary = _looks[n]
	if is_landed(d):
		if look["box"] == null:
			_place_box(d, look)
	elif look["chute"] == null:
		look["chute"] = _make_chute()
		add_child(look["chute"])
		look["chute"].position = ground(d) + Vector3.UP * height_of(d)
	if look["smoke"] == null and not _is_emptied(d):
		look["smoke"] = smoke_column()
		add_child(look["smoke"])
		look["smoke"].position = ground(d) + Vector3(1.4, 0.1, 0.6)
		Sfx.loop_at("smoke_hiss_loop", look["smoke"]).play()
	elif look["smoke"] != null and _is_emptied(d):
		look["smoke"].queue_free()
		look["smoke"] = null


static func _is_emptied(d: Dictionary) -> bool:
	var st: Dictionary = d["state"]
	return bool(st.get("searched", false)) and (st.get("items", []) as Array).is_empty()


func _make_chute() -> Node3D:
	var root := Node3D.new()
	root.name = "SupplyFalling"
	for e: Array in [["drop/supply_crate", 0.0], ["drop/parachute", CHUTE_Y]]:
		var m := MeshInstance3D.new()
		m.mesh = load(ModelLibrary.MESH_PATH % e[0])
		m.position.y = e[1]
		root.add_child(m)
	return root


func _place_box(d: Dictionary, look: Dictionary) -> void:
	var lc := LootContainer.new()
	lc.kind = str(cfg()["box"])
	lc.node_id = "drop_%d" % int(d["n"])
	lc.loot_seed = hash([_gen().seed_value if _gen() != null else 0, int(d["n"]), "drop box"])
	lc.position = ground(d)
	lc.rotation.y = float(d["heading"])
	if not (d["state"] as Dictionary).is_empty():
		lc.preset_state(d["state"])
	add_child(lc)
	lc.contents_changed.connect(func(c: LootContainer) -> void:
		if c.searched:
			d["state"] = c.save_state()
			if c.is_empty_looted():
				d["until"] = minf(float(d["until"]), FacilitySystem.now_days()))
	look["box"] = lc


## 비행기는 플레이어가 볼 수 있는 동안에만 있다.
func _move_plane(d: Dictionary, look: Dictionary, here: Vector3) -> void:
	var flying := float(d["t"]) < float(cfg()["approach_sec"]) + PLANE_LEAVE_SEC
	var p := plane_position(d)
	var plane := get_node_or_null("Plane%d" % int(d["n"])) as Node3D
	if not flying or p.distance_to(here) > PLANE_SEEN:
		if plane != null:
			plane.queue_free()
		return
	if plane == null:
		plane = _make_plane()
		plane.name = "Plane%d" % int(d["n"])
		add_child(plane)
	plane.position = p
	plane.rotation.y = float(d["heading"])
	for i in PROPS.size():
		(plane.get_child(i + 1) as Node3D).rotation.z = float(d["t"]) * 34.0


static func _make_plane() -> Node3D:
	var root := Node3D.new()
	var list: Array = [["drop/cargo_plane", Vector3.ZERO]]
	for at: Vector3 in PROPS:
		list.append(["drop/propeller", at])
	for e: Array in list:
		var m := MeshInstance3D.new()
		m.mesh = load(ModelLibrary.MESH_PATH % e[0])
		m.position = e[1]
		m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		root.add_child(m)
	var loop := Sfx.loop_at("plane_loop", root)
	loop.unit_size = 45.0
	loop.autoplay = true
	return root


## 하늘로 오르는 주황 연기.
static func smoke_column(amount := 46, life := 10.0) -> CPUParticles3D:
	var p := CPUParticles3D.new()
	p.name = "Smoke"
	p.amount = amount
	p.lifetime = life
	p.preprocess = life * 0.3
	p.direction = Vector3.UP
	p.spread = 7.0
	p.initial_velocity_min = 2.6
	p.initial_velocity_max = 3.6
	p.gravity = Vector3(0.2, 0.04, 0.12)
	p.scale_amount_min = 2.2
	p.scale_amount_max = 5.2
	var grow := Curve.new()
	grow.add_point(Vector2(0.0, 0.4))
	grow.add_point(Vector2(1.0, 1.0))
	p.scale_amount_curve = grow
	var fade := Gradient.new()
	fade.set_color(0, Color(SMOKE.srgb_to_linear(), 0.95))
	fade.set_color(1, Color(SMOKE.srgb_to_linear(), 0.0))
	p.color_ramp = fade
	p.mesh = Fx.puff_mesh(1.0)
	p.local_coords = false
	p.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	p.visibility_aabb = AABB(Vector3(-12, -2, -12), Vector3(30, 45, 30))
	return p


func _drop_look(n: int) -> void:
	for node: Variant in (_looks[n] as Dictionary).values():
		if node != null and is_instance_valid(node):
			(node as Node).queue_free()
	_looks.erase(n)


func _remove(d: Dictionary) -> void:
	drops.erase(d)
	if _looks.has(int(d["n"])):
		_drop_look(int(d["n"]))
	var plane := get_node_or_null("Plane%d" % int(d["n"]))
	if plane != null:
		plane.queue_free()
	ExtraSites.forget(get_tree(), site_id(d))


# ---------------------------------------------------------------- 연막탄

## 연막탄이 멈춘 자리로 비행기를 부를 수 있는가. 안 되면 까닭 한 줄.
static func why_not(space: PhysicsDirectSpaceState3D, gen: TerrainGen, at: Vector3) -> String:
	if gen != null and (not gen.atlas.basement_at(at).is_empty() or gen.water_depth(at.x, at.z) > 0.3 and at.y < gen.water_level(at.x, at.z) + 0.5):
		return "물이나 땅속에서는 비행기가 연기를 보지 못합니다"
	var q := PhysicsRayQueryParameters3D.create(at + Vector3.UP * 0.3, at + Vector3.UP * 60.0, 1 | 16)
	if not space.intersect_ray(q).is_empty():
		return "하늘이 막힌 곳에서는 비행기가 연기를 보지 못합니다"
	if gen != null and SafeZone.covers(gen, at):
		return "안전 거점 위로는 보급품을 떨어뜨리지 않습니다"
	return ""


# ---------------------------------------------------------------- 지도·나침반

func map_markers() -> Array:
	return drops.filter(func(d: Dictionary) -> bool: return not _is_emptied(d)).map(func(d: Dictionary) -> Dictionary:
		return {"pos": Vector2(d["at"][0], d["at"][2]), "color": MARK, "size": 7.0, "glyph": "▼", "label": L.t("보급품")})


func compass_marks(from: Vector2) -> Array:
	return map_markers().map(func(m: Dictionary) -> Dictionary: return PlaceSystem._mark(from, m["pos"], m["glyph"], m["color"]))


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	return {"next": next_at, "count": count, "drops": drops.duplicate(true)}


func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	for e: Dictionary in drops:
		if _looks.has(int(e["n"])):
			_drop_look(int(e["n"]))
		var plane := get_node_or_null("Plane%d" % int(e["n"]))
		if plane != null:
			plane.free()
	drops = []
	next_at = float(d.get("next", cfg()["first_day"]))
	count = int(d.get("count", 0))
	var list: Variant = d.get("drops")
	for e: Variant in list if list is Array else []:
		if e is Dictionary and e.get("at") is Array and (e["at"] as Array).size() == 3:
			drops.append(_read(e))


static func _read(e: Dictionary) -> Dictionary:
	return ({"n": int(e.get("n", 0)), "at": (e["at"] as Array).duplicate(), "heading": float(e.get("heading", 0.0)), "t": float(e.get("t", 0.0)),
				"called": bool(e.get("called", false)), "waved": bool(e.get("waved", false)), "until": float(e.get("until", 0.0)), "state": e["state"] if e.get("state") is Dictionary else {}})


# ---------------------------------------------------------------- 함께 하기(NetSites)

func net_parts() -> Dictionary:
	var out := {}
	for d: Dictionary in drops:
		out[str(d["n"])] = d.duplicate()
	return out


func follow(n: String, d: Variant, _at: float) -> void:
	var mine: Dictionary = {}
	for e: Dictionary in drops:
		if str(e["n"]) == n:
			mine = e
	if not d is Dictionary or not d.get("at") is Array or (d["at"] as Array).size() != 3:
		if not mine.is_empty():
			_remove(mine)
		return
	var told := _read(d)
	if mine.is_empty():
		drops.append(told)
		return
	if absf(float(told["t"]) - float(mine["t"])) < 1.0:  # 조금 어긋난 것은 그대로 두어 상자가 튀지 않게
		told["t"] = mine["t"]
	mine.merge(told, true)
	var look: Dictionary = _looks.get(int(mine["n"]), {})
	if look.get("box") != null:
		(look["box"] as LootContainer).follow(mine["state"])

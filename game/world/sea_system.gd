## 바다의 큰 것들(열린 월드의 "SeaSystem" 노드, 저장됨. 설정 data/sea.json).
## - 화물선: 며칠마다 아침에 먼바다에서 와서 섬 둘레의 깊은 물에 몇 번 멈췄다 떠난다. 길(ShipRoute)은 작업 스레드에서 찾고,
##   그 뒤 배의 자리는 떠난 뒤 흐른 시간 t만으로 정해진다. 플레이어가 타고 있으면 마지막 자리에서 떠나지 않고 기다린다.
## - 대형 시추대의 봉인된 상자. 두 곳 모두 잠금을 풀면 CrateHold가 경보를 울리고 지원 병력을 부른다.
class_name SeaSystem
extends Node3D

const PERSIST_KEY := "sea"
const GROUP := "sea_system"
const TICK := 0.5
const DATA_PATH := "res://data/sea.json"
const RIG := "sea_platform"
## 배의 모습을 세우고 거두는 거리(먼 풍경보다 멀리)
const BUILD := 900.0
const DROP := 1000.0
const HEAR := 700.0
const MARK := Color("7fc4ff")
const SKIP_SEC := 3.0  # 이보다 많이 건너뛴 시간은 잠잔 것으로 본다

static var _cfg: Dictionary = {}

var persist_order := -15
var next_at := 0.0
var count := 0
## 다니는 배 {n, t(떠난 뒤 초)} 또는 {}
var voyage: Dictionary = {}
var route: ShipRoute
var ship: CargoShip
var hold: CrateHold
## 배의 상자 상태(id -> LootContainer.save_state)
var boxes: Dictionary = {}
## 대형 시추대 id -> CrateHold
var rigs: Dictionary = {}
var _left := 0.0
var _seen_day := -1.0
var _task := -1
var _found: Array = []
var _warned := false


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	add_to_group(ExtraSites.GROUP)
	process_physics_priority = -10  # 배가 먼저 움직이고, 그 위의 사람들이 움직인다
	next_at = float(cfg()["ship"]["first_day"])
	CrateHold.called.clear()


func _exit_tree() -> void:
	_wait_route()


static func find(tree: SceneTree) -> SeaSystem:
	return tree.get_first_node_in_group(GROUP) as SeaSystem


static func cfg() -> Dictionary:
	if _cfg.is_empty():
		_cfg = DataFiles.load_dict(DATA_PATH)
	return _cfg


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


func _player() -> Player:
	return get_tree().get_first_node_in_group("player") as Player


func site_id() -> String:
	return "x_ship%d" % int(voyage.get("n", 0))


func extra_sites() -> Array:
	if ship == null:
		return []
	var p := ship.global_position
	return [{
		"id": site_id(), "kind": "cargo_ship", "name": cfg()["ship"]["name"], "center": Vector2(p.x, p.z), "lhalf": Vector2(ShipShapes.HALF_W, ShipShapes.BOW),
		"yaw": ship.global_rotation.y, "pad_h": p.y, "def": {"guards": cfg()["ship"]["guards"], "residents": []}, "xform": ship.global_transform, "deck": ship,
	}]


func _physics_process(delta: float) -> void:
	var gen := _gen()
	var player := _player()
	if gen == null or gen.island == null or player == null:
		return
	if not voyage.is_empty():
		_sail(gen, player, delta)
	for id: String in rigs:
		(rigs[id] as CrateHold).run(get_tree(), _rig_spot(gen, id), delta)
	_left -= delta
	if _left > 0.0:
		return
	_left = TICK
	if _task >= 0 and WorkerThreadPool.is_task_completed(_task):
		_wait_route()
		if _found[0] != null:
			launch(_found[0])
		else:
			next_at = FacilitySystem.now_days() + 0.1
	_watch_rigs(gen, player.global_position)
	var hours: Array = cfg()["ship"]["hours"]
	if voyage.is_empty() and _task < 0 and FacilitySystem.now_days() >= next_at and WorldTime.hour >= float(hours[0]) and WorldTime.hour <= float(hours[1]):
		_seek(gen, player.global_position)


# ---------------------------------------------------------------- 화물선

func _seek(gen: TerrainGen, here: Vector3) -> void:
	var avoid: Array = []
	for p: Dictionary in gen.atlas.places():
		if str(p["def"].get("where", "")) in ["sea", "islet"]:
			avoid.append([p["center"], (p["lhalf"] as Vector2).length()])
	var isl := gen.island
	var at := Vector2(here.x, here.z)
	var seed_v := hash([gen.seed_value, count, "ship route"])
	_found = [null]
	var out := _found
	_task = WorkerThreadPool.add_task(func() -> void:
		out[0] = ShipRoute.compute(isl, cfg()["ship"], at, avoid, seed_v)
		CargoShip.prepare(), false, "ship route")


func _wait_route() -> void:
	if _task >= 0:
		WorkerThreadPool.wait_for_task_completion(_task)
		_task = -1


## 이 길로 배가 떠난다(t = 떠난 뒤 이미 지난 시간).
func launch(r: ShipRoute, t := 0.0) -> void:
	route = r
	count += 1
	voyage = {"n": count, "t": t}
	boxes = {}
	_warned = false
	hold = CrateHold.new(site_id(), cfg()["ship"]["crate"])
	next_at = FacilitySystem.now_days() + float(cfg()["ship"]["every_days"])
	_seen_day = -1.0
	var player := _player()
	if player != null and not route.stops.is_empty():
		var p := route.point(route.stops[0])
		EventBus.notification.emit(L.t("무전: 화물선이 섬으로 옵니다. 곧 %s쪽 앞바다에 멈춥니다") % GuardSystem.compass(Vector3(p.x, 0, p.y) - player.global_position))
		Sfx.play_ui("radio_alert")


## 배가 지금 있는 자리.
func ship_pose(gen: TerrainGen) -> Transform3D:
	return route.pose(route.when(float(voyage["t"]))["s"], gen.island.sea)


func _sail(gen: TerrainGen, player: Player, delta: float) -> void:
	var today := FacilitySystem.now_days()
	var step := delta
	if _seen_day >= 0.0:
		var jumped := (today - _seen_day) * float(WorldTime.cfg["time"]["day_length_sec"])
		if jumped > SKIP_SEC:
			step = jumped
	_seen_day = today
	var before := route.when(float(voyage["t"]))
	var aboard := ship != null and ship.has_aboard(player) and not player.stats.dead
	var last := route.stops.size() - 1
	if int(before["stop"]) == last and float(before["left"]) <= maxf(step, 0.1) and (aboard or (hold.is_running() and ship != null)):
		step = 0.0  # 누가 타고 있으면 떠나지 않는다
		if not _warned:
			_warned = true
			ship.horn()
			EventBus.notification.emit(L.t("화물선이 섬을 떠나려 합니다. 배에서 내리면 출발합니다"))
	voyage["t"] = float(voyage["t"]) + step
	var info := route.when(float(voyage["t"]))
	var leaving := int(info["legs"]) > last and int(info["stop"]) < 0
	var pose := route.pose(info["s"], gen.island.sea)
	var dist := player.global_position.distance_to(pose.origin)
	if ship == null and dist < BUILD:
		_raise(pose)
	elif ship != null and dist > DROP and not aboard:
		_lower()
	if ship != null:
		if leaving and int(before["stop"]) >= 0:
			ship.leave_bags()
		ship.move_to(pose, delta, leaving)
		hold.run(get_tree(), ship.to_global(ShipShapes.CRATE), delta)
	else:
		hold.run(get_tree(), pose * ShipShapes.CRATE, delta)
	if int(info["stop"]) != int(before["stop"]) and step < 60.0 and dist < HEAR:
		if ship != null:
			ship.horn()
		if int(info["stop"]) >= 0:
			EventBus.notification.emit(L.t("화물선이 멈췄습니다. %d초 뒤에 다시 떠납니다") % int(info["left"]))
	if float(voyage["t"]) >= route.total_sec() and not aboard:
		end()


func _raise(at: Transform3D) -> void:
	ship = CargoShip.new()
	ship.setup(site_id(), at, boxes)
	add_child(ship)
	for c in ship.containers:
		c.contents_changed.connect(func(b: LootContainer) -> void:
			if b.searched:
				boxes[b.node_id] = b.save_state())
	hold.place(ship, ShipShapes.CRATE, PI, "ship_cargo%d" % int(voyage["n"]), hash([int(voyage["n"]), "ship cargo", _gen().seed_value if _gen() != null else 0]))
	for c in ship.containers:  # 배가 올 때마다 다른 물건
		if not c.searched:
			c.loot_seed = hash([c.loot_seed, int(voyage["n"])])


func _lower() -> void:
	if ship == null:
		return
	var sc := ScientistSystem.find(get_tree())
	if sc != null:
		sc.dismiss(site_id())
	hold.remove_crate()
	ship.queue_free()
	ship = null


## 배가 먼바다로 사라졌다.
func end() -> void:
	if ship != null:
		ship.drop_riders()
	_lower()
	if hold != null:
		hold.reset()
	if not voyage.is_empty():
		ExtraSites.forget(get_tree(), site_id())
	voyage = {}
	route = null
	hold = null
	boxes = {}


# ---------------------------------------------------------------- 대형 시추대

func _rig(gen: TerrainGen, id: String) -> Dictionary:
	for p: Dictionary in gen.atlas.places():
		if p["id"] == id:
			return p
	return {}


func _rig_spot(gen: TerrainGen, id: String) -> Vector3:
	var f := _rig(gen, id)
	if f.is_empty():
		return Vector3.ZERO
	var w := FacilityGen.to_world(f, Vector2(RigShapes.CRATE.x, RigShapes.CRATE.z))
	return Vector3(w.x, float(f["pad_h"]) + RigShapes.CRATE.y, w.y)


func _watch_rigs(gen: TerrainGen, here: Vector3) -> void:
	var c: Dictionary = cfg()["platform"]
	for p: Dictionary in gen.atlas.places():
		if p["kind"] != RIG:
			continue
		var id: String = p["id"]
		if not rigs.has(id):
			rigs[id] = CrateHold.new(id, c["crate"])
		var h: CrateHold = rigs[id]
		var d := here.distance_to(_rig_spot(gen, id))
		if h.opened_at >= 0.0 and FacilitySystem.now_days() - h.opened_at >= float(c["again_days"]) and d > float(c["away"]):
			h.reset()
		if d < float(c["near"]) and not is_instance_valid(h.crate):
			h.place(self, _rig_spot(gen, id), float(p["yaw"]), "rig_cargo_" + id, hash([gen.seed_value, id, floori(FacilitySystem.now_days())]))
		elif d > float(c["near"]) + 40.0 and is_instance_valid(h.crate):
			h.remove_crate()


# ---------------------------------------------------------------- 지도·나침반

func map_markers() -> Array:
	var gen := _gen()
	if voyage.is_empty() or gen == null:
		return []
	var info := route.when(float(voyage["t"]))
	var p := route.point(info["s"])
	var text := L.t(cfg()["ship"]["name"])
	if int(info["stop"]) >= 0:
		text += "\n" + L.t("%d초 뒤 떠남") % ceili(info["left"])
	return [{"pos": p, "color": MARK, "size": 7.0, "glyph": "■", "label": text}]


func compass_marks(from: Vector2) -> Array:
	return map_markers().filter(func(m: Dictionary) -> bool: return from.distance_to(m["pos"]) < HEAR).map(func(m: Dictionary) -> Dictionary: return PlaceSystem._mark(from, m["pos"], m["glyph"], m["color"]))


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var out := {"next": next_at, "count": count, "rigs": {}}
	for id: String in rigs:
		out["rigs"][id] = (rigs[id] as CrateHold).save_state()
	if not voyage.is_empty():
		out["voyage"] = {"n": voyage["n"], "t": voyage["t"], "route": route.save(), "hold": hold.save_state(), "boxes": boxes.duplicate(true)}
	return out


## 화물선이 없던 때(v0.89 이전)의 저장: 하루쯤 뒤에 첫 배가 온다.
func reset_state() -> void:
	load_state({"next": FacilitySystem.now_days() + 1.0})


func load_state(d: Dictionary) -> void:
	_wait_route()
	_lower()
	for h: CrateHold in rigs.values():
		h.remove_crate()
	rigs.clear()
	CrateHold.called.clear()
	voyage = {}
	route = null
	hold = null
	boxes = {}
	_seen_day = -1.0
	next_at = float(d.get("next", cfg()["ship"]["first_day"]))
	count = int(d.get("count", 0))
	var list: Variant = d.get("rigs")
	if list is Dictionary:
		for id: String in list:
			if list[id] is Dictionary:
				rigs[id] = CrateHold.new(id, cfg()["platform"]["crate"])
				rigs[id].load_state(list[id])
	var v: Variant = d.get("voyage")
	if not v is Dictionary or not v.get("route") is Dictionary:
		return
	route = ShipRoute.restore(cfg()["ship"], v["route"])
	if route == null:
		return
	voyage = {"n": int(v.get("n", count)), "t": maxf(float(v.get("t", 0.0)), 0.0)}
	_warned = false
	hold = CrateHold.new(site_id(), cfg()["ship"]["crate"])
	if v.get("hold") is Dictionary:
		hold.load_state(v["hold"])
	if v.get("boxes") is Dictionary:
		boxes = (v["boxes"] as Dictionary).duplicate(true)
	var gen := _gen()
	if gen != null and gen.island != null:
		_raise(ship_pose(gen))  # 갑판에 서 있던 사람이 빠지지 않게 바로 세운다

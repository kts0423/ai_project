## 기지에 데려온 생존자들(열린 월드의 "Settlers" 노드, 저장됨): 부르기, 잠자리 정하기, 시간 흘리기, 몸 세우고 거두기.
## 할 일의 규칙은 SettlerJobs, 한 사람의 상태는 Settler, 눈에 보이는 몸은 SettlerBody.
## 플레이어가 멀면 몸 없이 같은 일을 한다(기계도 멀리서 계속 도는 것과 같다).
class_name SettlerSystem
extends Node3D

const GROUP := "settler_system"
const PERSIST_KEY := "settlers"
const SCAN_SEC := 6.0
const IDLE_SEC := 12.0  # 할 일이 없을 때 다시 찾아보는 간격
const BODY_SEC := 0.25
const STAND_GAP := 0.5  # 기계·침대에서 이만큼 떨어져 선다
const HOLD := 12.0  # 이만큼 더 멀어져야 몸을 거둔다
const ROOMY := 3.0  # 서는 자리에서 적어도 이만큼은 걸어 나갈 수 있어야 한다(가구와 벽, 침대와 침대 사이에 갇힌 조각이 아니게)
const STAND_KEEP := 5.0  # 고른 자리를 이만큼(초) 다시 쓴다
const STAND_RETRY := 1.0  # 설 자리를 못 찾았으면 이만큼(초) 뒤에 다시 찾는다(달아나는 동안에는 매 프레임 묻는다)

var persist_order := 20  # 건축물(0)과 기계(10) 다음
var people: Array[Settler] = []
## 채집할 자리: 종류 → [Vector3]. 땅이 내려가 있을 때도 쓰도록 기억한다
var spots: Dictionary = {}
## 시험용: 몸을 세우지 않는다
var bodies_allowed := true

## 비질해 둔 자리 [{at, until(시각, 시)}]
var swept: Array[Dictionary] = []

var _lying := {}  # 바닥 물건의 번호 → 처음 본 때(_clock)
var _stand := {}  # 기계·침대의 번호 → {at, center, until}
var _clock := 0.0
var _scan_left := 0.0
var _body_left := 0.0
var _skipping := false
var _rng := RandomNumberGenerator.new()


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")
	WorldTime.day_started.connect(_on_day)
	EventBus.structure_nav_changed.connect(func(_area: Rect2) -> void: _stand.clear())


static func find(tree: SceneTree) -> SettlerSystem:
	return tree.get_first_node_in_group(GROUP) as SettlerSystem


func factory() -> FactorySystem:
	return get_tree().get_first_node_in_group("factory_system") as FactorySystem


func sim() -> FactorySim:
	return factory().sim


func buildings() -> BuildingSystem:
	return get_tree().get_first_node_in_group("building_system") as BuildingSystem


func piece(id: int) -> StructurePiece:
	var bs := buildings()
	return bs.get_piece(id) if bs != null else null


func knows(kind: String, id: String) -> bool:
	var all := Players.all()  # 누구든 아는 것이면 함께 안다
	return all.is_empty() or all.any(func(p: Player) -> bool: return str(p.tech.lock_reason(kind, id)).is_empty())


func by_key(key: String) -> Settler:
	for s in people:
		if s.key == key:
			return s
	return null


# ---------------------------------------------------------------- 부르고 돌려보내기

## 플레이어의 침대가 아니고 주인도 없는 침대들.
func free_beds() -> Array[StructurePiece]:
	var out: Array[StructurePiece] = []
	var bs := buildings()
	if bs == null:
		return out
	var own := Players.all().map(func(p: Player) -> StructurePiece: return bs.get_piece(p.waking.home_bed))
	if own.all(func(q: StructurePiece) -> bool: return q == null) and Players.me() != null:  # 정한 침대가 없으면 일어날 침대 하나만 남긴다
		own = [Players.me().waking.home_bed_piece()]
	for q: StructurePiece in bs.pieces.values():
		if q.is_bed() and not q.is_camp() and not own.has(q) and not people.any(func(s: Settler) -> bool: return s.bed_id == q.piece_id):
			out.append(q)
	return out


## 음식이 든 보관함이 가까이 있는 빈 침대(없으면 null).
func ready_bed() -> StructurePiece:
	for b in free_beds():
		if SettlerJobs.meals_in(StorageNet.near(sim(), b.global_position)) >= SettlerDB.num("invite", "meals"):
			return b
	return null


## 이 생존자를 부를 수 없는 이유("" = 부를 수 있음).
func invite_block(who: Survivor) -> String:
	var need := int(SettlerDB.num("invite", "trades"))
	var done := int(who.state.get("trades", 0))
	if done < need:
		return L.t("조금 더 친해져야 함 (교환 %d/%d번)") % [done, need]
	if people.size() >= int(SettlerDB.cfg()["max"]):
		return L.t("기지에는 %d명까지 함께 살 수 있음") % int(SettlerDB.cfg()["max"])
	if free_beds().is_empty():
		return L.t("기지에 내 침대 말고 빈 침대가 하나 더 필요함")
	if ready_bed() == null:
		return L.t("빈 침대에서 %dm 안에 음식을 넣은 보관함이 필요함") % int(StorageNet.RADIUS)
	return ""


## 기지로 부른다. 스스로 걸어와 travel 뒤에 도착한다.
func invite(who: Survivor, job := "") -> Settler:
	if invite_block(who) != "":
		return null
	var s := Settler.new()
	s.key = who.key
	s.seed_value = who.seed_value
	s.character = who.character
	s.role = who.role
	s.job = job if SettlerDB.jobs().has(job) else str(SettlerDB.cfg()["perks"][who.role][0])
	s.health = SettlerDB.num("health", "max")
	s.fed = SettlerDB.num("meal", "every") * 0.5
	_give_bed(s, ready_bed())
	s.pos = s.home
	s.arrive_left = clampf(who.global_position.distance_to(s.home) / SettlerDB.num("invite", "travel_speed"), SettlerDB.num("invite", "travel_min"), SettlerDB.num("invite", "travel_max"))
	people.append(s)
	who.state["joined"] = true
	who.reload_state()
	Players.tell_all(func(_p: Player) -> String: return L.t("%s: 기지로 갈게. %d분쯤 뒤에 보자") % [s.display_name(), ceili(s.arrive_left / 60.0)])
	return s


## 마을로 돌려보낸다. 들고 있던 것과 짐은 보관함에 두고 간다.
func dismiss(s: Settler) -> void:
	s.unpack()
	if s.rounds > 0:
		s.add_carry(str(SettlerDB.cfg()["guard"]["ammo"]), s.rounds)
	for item: String in s.carry.keys():
		for m in stores_of(s):
			s.drop_carry(item, sim().insert(m, item, int(s.carry.get(item, 0)), s.worn.get(item, [])))
	if not s.carry.is_empty():
		factory()._drop(s.carry, s.pos + Vector3.UP * 0.5)
	_drop_body(s)
	people.erase(s)
	_return_to_town(s.key)
	Players.tell_all(func(_p: Player) -> String: return L.t("%s: 신세 졌어. 마을에서 또 보자") % s.display_name())


func _return_to_town(key: String) -> void:
	var reg := get_tree().get_first_node_in_group(SurvivorRegistry.GROUP) as SurvivorRegistry
	var st: Variant = reg.state_of(key) if reg != null else null
	if st is Dictionary:
		st.erase("joined")
	for n in get_tree().get_nodes_in_group(Survivor.GROUP):
		if (n as Survivor).key == key:
			(n as Survivor).reload_state()


func set_job(s: Settler, job: String) -> bool:
	if not SettlerDB.jobs().has(job) or s.job == job:
		return false
	if s.job == "escort":  # 밖에 있었으면 기지로 돌아가 짐부터 보관함에 넣는다
		if s.body != null:
			s.body.escort.stop()
		s.unpack()
		if s.is_escorting():
			s.order = "home"
			if s.pos.distance_to(s.home) > float(SettlerDB.cfg()["work_radius"]) * 1.5:
				SettlerCrew._set_out(self, s)
	s.job = job
	s.order = "home"
	s.parting = 0.0
	s.clear_steps()
	return true


# ---------------------------------------------------------------- 침대와 둘레

func _give_bed(s: Settler, bed: StructurePiece) -> void:
	s.bed_id = bed.piece_id
	s.home = bed.global_position


## 침대가 그대로 있고 다른 사람이 차지하지 않았는가. 아니면 다른 빈 침대로 옮긴다.
func _has_bed(s: Settler) -> bool:
	var bed := piece(s.bed_id) if s.bed_id > 0 else null
	if bed != null and bed.is_bed() and not Players.all().any(func(p: Player) -> bool: return p.waking.home_bed == s.bed_id):
		return true
	s.bed_id = 0
	for b in free_beds():
		if s.home == Vector3.ZERO or b.global_position.distance_to(s.home) < 60.0:
			_give_bed(s, b)
			s.clear_steps()
			return true
	return false


func stores_of(s: Settler) -> Array[FactorySim.Machine]:
	return StorageNet.near(sim(), s.home)


func machines_near(s: Settler) -> Array[FactorySim.Machine]:
	var out: Array[FactorySim.Machine] = []
	var r := float(SettlerDB.cfg()["work_radius"])
	for m: FactorySim.Machine in sim().machines.values():
		if m.pos.distance_to(s.home) <= r:
			out.append(m)
	return out


func has_link_in(id: int) -> bool:
	return sim().links.values().any(func(l: FactorySim.Link) -> bool: return l.to_id == id)


func has_link_out(id: int) -> bool:
	return sim().links.values().any(func(l: FactorySim.Link) -> bool: return l.from_id == id)


func is_claimed(me: Settler, claim: String) -> bool:
	for s in people:
		if s != me and s.steps.any(func(st: Dictionary) -> bool: return str(st.get("claim", "")) == claim):
			return true
	return false


## 많이 부서진 것부터.
func damaged_near(s: Settler) -> Array[StructurePiece]:
	var out: Array[StructurePiece] = []
	var r := float(SettlerDB.cfg()["work_radius"])
	for p: StructurePiece in buildings().pieces.values():
		if p.hp > 0.0 and p.hp < p.max_hp() - 0.01 and p.global_position.distance_to(s.home) <= r:
			out.append(p)
	out.sort_custom(func(a: StructurePiece, b: StructurePiece) -> bool: return a.hp / a.max_hp() < b.hp / b.max_hp())
	return out


func since_hit(piece_id: int) -> float:
	return factory()._since_hit(piece_id)


# ---------------------------------------------------------------- 갈 자리

## 기계 곁에 서는 걸음(기계의 앞은 -Z). 앞이 벽에 붙어 있으면 옆이나 뒤에 선다.
func machine_step(id: int) -> Dictionary:
	var m := sim().get_machine(id)
	var p := piece(id)
	var size := MachineDB.size_of(m.type)
	var b := p.global_transform.basis.orthonormalized() if p != null else Basis.IDENTITY
	var side := size.x * 0.5 + STAND_GAP
	var front := size.z * 0.5 + STAND_GAP
	return {"at": _standing_place(p, m.pos, [-b.z * front, b.x * side, -b.x * side, b.z * front]), "look": m.pos, "reach": 0.7, "machine": id}


func bed_step(s: Settler) -> Dictionary:
	var bed := piece(s.bed_id)
	var at := s.home
	if bed != null:
		var size := MachineDB.size_of(bed.type)
		var b := bed.global_transform.basis.orthonormalized()
		var side := b.x * (size.x * 0.5 + STAND_GAP)
		at = _standing_place(bed, s.home, [side, -side, -b.z * (size.z * 0.5 + STAND_GAP), b.z * (size.z * 0.5 + STAND_GAP)])
	return {"at": at, "look": s.home, "reach": 0.7, "act": "lie", "sec": 20.0, "fixed": true, "do": ""}


## 후보 가운데 걸어서 설 수 있고 벽 너머가 아니며 걸어 나갈 수도 있는 첫 자리(모두 좁으면 가장 넓은 곳). 길찾기 바닥이 없으면(멀리 있을 때) 첫 후보.
func _standing_place(p: StructurePiece, center: Vector3, offsets: Array) -> Vector3:
	var id := p.piece_id if p != null else 0
	var kept: Dictionary = _stand.get(id, {})
	if not kept.is_empty() and _clock < kept["until"] and kept["center"] == center:
		return kept["at"]
	var world_3d := get_world_3d()
	var best := Vector3.INF
	var widest := -1.0
	var mapped := NavigationServer3D.map_get_iteration_id(world_3d.navigation_map) > 0
	if mapped:
		for o: Vector3 in offsets:
			var at := center + o
			var on := NavigationServer3D.map_get_closest_point(world_3d.navigation_map, at + Vector3.UP * 0.3)
			if Vector2(on.x - at.x, on.z - at.z).length() > 0.35 or absf(on.y - at.y) > 1.2:
				continue
			var ray := PhysicsRayQueryParameters3D.create(center + Vector3.UP * 0.4, at + Vector3.UP * 0.4, SettlerBody.LAYER_STRUCTURE)
			if p != null:
				ray.exclude = [p.get_rid()]
			if not world_3d.direct_space_state.intersect_ray(ray).is_empty():
				continue
			var wide := room_at(on)
			if wide > widest:
				widest = wide
				best = Vector3(on.x, at.y, on.z)
			if wide >= ROOMY:
				break
	var found := best != Vector3.INF
	if not found:
		best = center + offsets[0]
	if id > 0 and mapped:
		_stand[id] = {"at": best, "center": center, "until": _clock + (STAND_KEEP if found else STAND_RETRY)}
	return best


## 이 자리에서 걸어서 얼마나 멀리 나갈 수 있는가(ROOMY에 이르면 그만 잰다). 가구와 벽 사이에는 둘레와 이어지지 않은 길찾기 조각이 남는다.
func room_at(at: Vector3) -> float:
	var map := get_world_3d().navigation_map
	var out := 0.0
	for i in 8:
		var path := NavigationServer3D.map_get_path(map, at, at + Vector3.FORWARD.rotated(Vector3.UP, i * TAU / 8.0) * (ROOMY + 0.5), true)
		if not path.is_empty():
			out = maxf(out, Vector2(path[-1].x - at.x, path[-1].z - at.z).length())
			if out >= ROOMY:
				break
	return out


## 쉬는 자리: 가까운 의자·소파·불 곁 가운데 하나, 없으면 침대 곁.
func rest_step(s: Settler) -> Dictionary:
	var near: Array[int] = []
	for m in machines_near(s):
		if m.pos.distance_to(s.home) < 9.0 and (m.type in ["chair", "sofa", "table"] or sim().is_burning(m)):
			near.append(m.id)
	var st := bed_step(s) if near.is_empty() else machine_step(near[_rng.randi() % near.size()])
	st.merge({"act": "idle", "sec": IDLE_SEC, "fixed": true, "do": ""}, true)
	return st


func guard_spot(s: Settler) -> Vector3:
	var a := _rng.randf() * TAU
	var at := s.home + Vector3(cos(a), 0, sin(a)) * (SettlerDB.num("guard", "ring") + _rng.randf() * 3.0)
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:  # 침대가 위층에 있어도 땅에서 돈다
		at.y = cm.gen.height(at.x, at.z)
		if _land_ready(at):
			var on := NavigationServer3D.map_get_closest_point(get_world_3d().navigation_map, at + Vector3.UP * 0.5)
			if on.distance_to(at) < 5.0:
				at = on
	return at


func spots_near(s: Settler, kind: String) -> Array:
	var r := SettlerDB.num("gather", "radius")
	return (spots.get(kind, []) as Array).filter(func(p: Vector3) -> bool: return p.distance_to(s.home) <= r)


func pick_spot(s: Settler, kind: String) -> Vector3:
	var list := spots_near(s, kind)
	var calm := list.filter(func(p: Vector3) -> bool: return not _zombie_near(p, SettlerDB.num("danger", "flee")))
	if not calm.is_empty():
		list = calm
	return list[_rng.randi() % list.size()]


func _zombie_near(at: Vector3, r: float) -> bool:
	return get_tree().get_nodes_in_group("zombies").any(func(n: Node) -> bool: return n is Zombie and n.is_active() and not n.is_dead() and n.global_position.distance_to(at) < r)


## 둘레의 채집할 자리를 다시 적는다. 땅이 올라와 있는 동안만(아니면 기억한 것을 그대로 쓴다).
func scan_spots() -> void:
	if people.is_empty():
		return
	var kinds: Dictionary = SettlerDB.cfg()["gather"]["kinds"]
	var keep := int(SettlerDB.cfg()["gather"]["spots"])
	var r := SettlerDB.num("gather", "radius")
	var found := {}
	for n in get_tree().get_nodes_in_group("resource_nodes"):
		var node := n as ResourceNode
		if node == null or node.remaining <= 0:
			continue
		var kind := HarvestDB.gather_as(node.kind)
		if not kinds.has(kind):
			continue
		for s in people:
			if node.global_position.distance_to(s.home) <= r:
				if not found.has(kind):
					found[kind] = []
				found[kind].append(node.global_position)
				break
	if found.is_empty():
		return
	for k: String in found:
		var home := people[0].home
		(found[k] as Array).sort_custom(func(a: Vector3, b: Vector3) -> bool: return a.distance_squared_to(home) < b.distance_squared_to(home))
		found[k] = (found[k] as Array).slice(0, keep * people.size())
	spots = found


# ---------------------------------------------------------------- 집안일

const LIE_SEC := 20.0  # 바닥에 놓인 지 이만큼 지난 물건부터 치운다


## 집 둘레에 놓인 지 얼마 지난 물건들.
func lying_near(root: Node, home: Vector3, r: float) -> Array[Pickup]:
	var out: Array[Pickup] = []
	var seen := {}
	for p: Pickup in root.get_children():
		if p.quantity <= 0 or p.is_moving() or p.global_position.distance_to(home) > r:
			continue
		seen[p.pickup_id] = _lying.get(p.pickup_id, _clock)
		if _clock - seen[p.pickup_id] >= LIE_SEC:
			out.append(p)
	_lying = seen
	return out


## 그 곁까지 걸어가 허리를 굽힐 수 있는가(길찾기 바닥이 없으면 그렇다고 친다).
func can_stand_by(at: Vector3) -> bool:
	var map := get_world_3d().navigation_map
	if NavigationServer3D.map_get_iteration_id(map) == 0:
		return true
	var on := NavigationServer3D.map_get_closest_point(map, at)
	return Vector2(on.x - at.x, on.z - at.z).length() < 1.0 and absf(on.y - at.y) < 1.6


## 침대 둘레의 비질할 자리들: 걸어서 설 수 있고 침대와 벽으로 나뉘지 않은 곳.
func floor_spots(s: Settler, n: int) -> Array[Vector3]:
	var map := get_world_3d().navigation_map
	var mapped := NavigationServer3D.map_get_iteration_id(map) > 0
	var out: Array[Vector3] = []
	var bed := piece(s.bed_id)
	var from: Vector3 = bed_step(s)["at"]
	for i in 24:
		if out.size() >= n:
			break
		var at := from + Vector3.FORWARD.rotated(Vector3.UP, _rng.randf() * TAU) * _rng.randf_range(0.6, 3.2)
		if mapped:
			var on := NavigationServer3D.map_get_closest_point(map, at)
			if Vector2(on.x - at.x, on.z - at.z).length() > 0.3 or absf(on.y - at.y) > 1.0:
				continue
			var ray := PhysicsRayQueryParameters3D.create(from + Vector3.UP * 0.5, at + Vector3.UP * 0.5, SettlerBody.LAYER_STRUCTURE)
			if bed != null:
				ray.exclude = [bed.get_rid()]
			if not get_world_3d().direct_space_state.intersect_ray(ray).is_empty():
				continue
		if out.all(func(p: Vector3) -> bool: return p.distance_to(at) > 1.0):
			out.append(at)
	if out.is_empty():
		out.append(from)
	return out


static func _hour_now() -> float:
	return WorldTime.day * 24.0 + WorldTime.hour


func mark_swept(at: Vector3) -> void:
	swept = swept.filter(func(e: Dictionary) -> bool: return float(e["until"]) > _hour_now() and (e["at"] as Vector3).distance_to(at) > 1.0)
	swept.append({"at": at, "until": _hour_now() + SettlerDB.num("chores", "sweep_hours")})


## 비질한 자리 곁이면 더해지는 아늑함.
func swept_at(at: Vector3) -> float:
	for e in swept:
		if float(e["until"]) > _hour_now() and (e["at"] as Vector3).distance_to(at) < SettlerChores.SWEPT_RANGE:
			return SettlerDB.num("chores", "sweep_comfort")
	return 0.0


# ---------------------------------------------------------------- 시간

func _physics_process(delta: float) -> void:
	if people.is_empty() or factory() == null:
		return
	_clock += delta
	_scan_left -= delta
	if _scan_left <= 0.0:
		_scan_left = SCAN_SEC
		if bodies_allowed:
			scan_spots()
		_measure_comfort()
	_body_left -= delta
	if _body_left <= 0.0:
		_body_left = BODY_SEC
		_update_bodies()
		if not Net.is_guest():
			SettlerCrew.note_trails(self)
	for s in people.duplicate():
		_tick(s, delta)


## 플레이어가 자는 동안: 몸 없이 dt초를 보낸다. 끝나면 end_skip으로 몸을 제자리에 둔다.
func skip(dt: float) -> void:
	if people.is_empty() or factory() == null:
		return
	_skipping = true
	_clock += dt
	for s in people.duplicate():
		_tick(s, dt)
	_skipping = false


func end_skip() -> void:
	for s in people:
		if s.body != null:
			s.body.route.snap_to(s.pos)


func _measure_comfort() -> void:
	for s in people:
		s.cozy = factory().comfort_at(s.home + Vector3.UP * 0.3)


func _tick(s: Settler, dt: float) -> void:
	if not s.is_here():
		s.arrive_left -= dt
		if s.is_here():
			_arrive(s)
		return
	s.fed = maxf(s.fed - dt, -SettlerDB.num("meal", "starve_after"))
	if s.is_escorting() or s.is_fallen():
		SettlerCrew.tick(self, s, dt, _skipping)
		return
	if s.is_down():
		s.down_left -= dt
		s.note = "다쳐서 쉬는 중"
		if not s.is_down():
			s.health = SettlerDB.num("health", "max")
			Players.tell_all(func(_p: Player) -> String: return L.josa(L.t("%s이(가) 다시 일어났습니다") % s.display_name()))
		return
	s.health = minf(SettlerDB.num("health", "max"), s.health + SettlerDB.num("health", "regen_rest" if s.weary else "regen") * dt)
	s.update_weary()
	if not _has_bed(s):
		if not s.steps.is_empty():
			s.clear_steps()
		if s.note != "잘 침대가 없음":  # 침대가 부서지거나 치워진 때 한 번만 알린다
			Players.tell_all(func(_p: Player) -> String: return L.josa(L.t("%s의 침대가 없어져 일을 멈췄습니다. 빈 침대를 놓아 주세요") % s.display_name()))
		s.note = "잘 침대가 없음"
		return
	if not _skipping and s.body != null and s.body.is_busy_with_danger():
		if s.working:
			s.working = false  # 돌아와서 처음부터
		return
	if s.steps.is_empty():
		s.steps = SettlerJobs.plan(self, s)
		if s.steps.is_empty():
			s.steps = [rest_step(s)]
	_do_step(s, dt)


func _do_step(s: Settler, dt: float) -> void:
	var st := s.step()
	if not s.working:
		if s.body != null and not _skipping:
			if not s.body.route.has_reached(st):
				return
		else:
			var speed := float(SettlerDB.cfg()["walk_speed"])
			var at: Vector3 = st["at"]
			var left := maxf(0.0, s.pos.distance_to(at) - float(st["reach"]))
			s.pos = s.pos.move_toward(at, minf(left, speed * dt))
			if left > speed * dt + 0.01:
				return
		s.working = true
		s.work_left = float(st["sec"])
		s.asleep = str(st["act"]) == "lie"
	s.work_left -= dt * (1.0 if st.get("fixed", false) else s.work_rate())
	if s.work_left > 0.0:
		return
	s.working = false
	s.steps.pop_front()
	if not SettlerJobs.finish(self, s, st):
		s.steps.clear()
	if s.asleep:  # 아직 잘 시간이면 일어났다 눕지 않는다
		s.steps = SettlerJobs.plan(self, s)
		s.asleep = not s.steps.is_empty() and str(s.step()["act"]) == "lie"
		if s.asleep:
			s.working = true
			s.work_left = float(s.step()["sec"])


func _arrive(s: Settler) -> void:
	s.arrive_left = 0.0
	s.order = "home"
	if _has_bed(s):
		s.pos = bed_step(s)["at"]
	Players.tell_all(func(_p: Player) -> String: return L.josa(L.t("%s이(가) 기지에 도착했습니다. 말을 걸어 일을 맡기세요") % s.display_name()))
	EventBus.settlers_changed.emit()


## 쓰러졌다: 죽지는 않고 침대로 옮겨져 한동안 쉰다.
func knock_down(s: Settler) -> void:
	s.clear_steps()
	s.health = 1.0
	s.down_left = SettlerDB.num("health", "down_sec")
	Players.tell_all(func(_p: Player) -> String: return L.josa(L.t("%s이(가) 쓰러졌습니다! 침대에서 한동안 쉬어야 합니다") % s.display_name()))


## 아침마다 어제 한 일을 알린다.
func _on_day(_day: int) -> void:
	for s in people:
		if not s.is_here():
			continue
		var text := tally_text(s)
		if text != "":
			Players.tell_all(func(_p: Player) -> String: return L.t("%s 어제 한 일: %s") % [s.display_name(), text])
		s.tally.clear()
		if s.is_hungry():
			Players.tell_all(func(_p: Player) -> String: return L.josa(L.t("%s이(가) 배고파합니다. 보관함에 음식을 넣어 주세요") % s.display_name()))


static func tally_text(s: Settler) -> String:
	var parts: PackedStringArray = []
	for what: String in s.tally:
		var n := int(s.tally[what])
		match what:
			"repair":
				parts.append(L.t("수리 %d곳") % n)
			"pick":
				parts.append(L.t("주운 물건 %d개") % n)
			"tidy":
				parts.append(L.t("정리한 물건 %d개") % n)
			"sweep":
				parts.append(L.t("비질 %d번") % n)
			_:
				parts.append("%s %d" % [ItemDB.get_display_name(what), n])
	return ", ".join(parts)


## 지금 무엇을 하는지 한 줄.
func status_text(s: Settler) -> String:
	var text := s.told if Net.is_guest() else status_key(s)
	return L.t(text) % SettlerDB.job_name(s.job) if text.contains("%s") else L.t(text)


## 그 글의 원문(사람마다 자기 말로 읽게). %s = 맡은 일.
func status_key(s: Settler) -> String:
	if not s.is_here():
		return "기지로 오는 중"
	if s.is_escorting() or s.is_fallen():
		return SettlerCrew.status_key(s)
	if s.is_down():
		return "다쳐서 쉬는 중"
	if s.hiding:
		return "위험을 피하는 중"
	if s.body != null and s.body.foe != null:
		return "좀비와 싸우는 중"
	if s.asleep:
		return "자는 중"
	if s.note != "":
		return s.note
	var st := s.step()
	if str(st.get("do", "")) == "eat":
		return "밥 먹는 중"
	if str(st.get("do", "")) == "store":
		return "보관함에 넣는 중"
	if s.job == "chores" and DOING.has(_goal_of(s)):
		return DOING[_goal_of(s)]
	return "일하는 중: %s"


## 집안일 담당이 하고 있는 일의 이름: 마지막 걸음의 할 일로 안다.
const DOING := {"cook": "요리하는 중", "put": "기계를 채우는 중", "take": "물건을 나르는 중", "repair": "고치는 중", "pick": "바닥 물건을 줍는 중", "tidy": "보관함을 정리하는 중", "sweep": "비질하는 중"}


func _goal_of(s: Settler) -> String:
	if s.steps.is_empty():
		return ""
	var last: Dictionary = s.steps[-1]
	return "cook" if last.has("recipe") else ("tidy" if last.get("tidy", false) else str(last.get("do", "")))


# ---------------------------------------------------------------- 몸

func _update_bodies() -> void:
	var spots := Players.spots()
	for s in people:
		if not s.is_here() or spots.is_empty() or not bodies_allowed:
			_drop_body(s)
			continue
		var d := Players.gap(spots, s.pos)
		var see := float(SettlerDB.cfg()["see_distance"])
		if s.body == null and d < see and not s.adrift and _land_ready(s.pos):
			var b := SettlerBody.new()
			b.setup(self, s)
			add_child(b)
			s.body = b
			b.route.snap_to(s.pos)
		elif s.body != null and s.body.escort.riding == null and (d > see + HOLD or not _land_ready(s.pos)):
			_drop_body(s)


func _drop_body(s: Settler) -> void:
	if s.body != null and is_instance_valid(s.body):
		s.body.queue_free()
		s.body.leave()
	s.body = null
	s.hiding = false


func _land_ready(p: Vector3) -> bool:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null:
		return true
	var chunk := cm.chunk_at(p)
	return chunk != null and chunk.is_nav_synced()


# ---------------------------------------------------------------- 저장

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var list: Array = []
	for s in people:
		list.append(s.to_dict())
	var at := {}
	for k: String in spots:
		at[k] = (spots[k] as Array).map(func(p: Vector3) -> Array: return [snappedf(p.x, 0.1), snappedf(p.y, 0.1), snappedf(p.z, 0.1)])
	var out := {"people": list, "spots": at}
	if not swept.is_empty():
		out["swept"] = swept.map(func(e: Dictionary) -> Array: return [e["at"].x, e["at"].y, e["at"].z, e["until"]])
	return out


## 함께 사는 생존자가 없던 때(v0.67 이전)의 저장.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	for s in people:
		_drop_body(s)
	people.clear()
	spots.clear()
	var list: Variant = d.get("people")
	if list is Array:
		for e: Variant in list:
			var s := Settler.from_dict(e) if e is Dictionary else null
			if s != null and by_key(s.key) == null and people.size() < int(SettlerDB.cfg()["max"]):
				people.append(s)
	var at: Variant = d.get("spots")
	if at is Dictionary:
		for k: String in at:
			if SettlerDB.cfg()["gather"]["kinds"].has(k) and at[k] is Array:
				spots[k] = (at[k] as Array).map(func(v: Variant) -> Vector3: return Settler._vec(v))
	swept.clear()
	var clean: Variant = d.get("swept")
	if clean is Array:
		for e: Variant in clean:
			if e is Array and (e as Array).size() == 4:
				swept.append({"at": Vector3(float(e[0]), float(e[1]), float(e[2])), "until": float(e[3])})
	_lying.clear()
	_scan_left = 0.0
	EventBus.settlers_changed.emit()


# ---------------------------------------------------------------- 함께 하기(NetSites)

## 몸은 NetFoes가 알리므로 자리와 든 것은 뺀다. 늘 흐르는 수는 굵게 본다.
func net_parts() -> Dictionary:
	var out := {}
	for s in people:
		var d := s.to_dict()
		for k: String in ["pos", "carry", "debt", "rounds", "worn"]:
			d.erase(k)
		if d.has("escort"):  # 손님의 열쇠는 알리지 않고 자리 번호만
			(d["escort"] as Dictionary).erase("leader")
			d["escort"]["seat"] = s.lead_seat if Net.is_guest() else SettlerCrew.seat_of(s.leader)
			d["escort"]["fallen"] = ceilf(s.fallen_left / 5.0) * 5.0
			d["escort"]["post"] = [0.0, 0.0, 0.0]
		d["health"] = snappedf(s.health, 5.0)
		d["fed"] = snappedf(s.fed, 30.0)
		d["arrive"] = ceilf(s.arrive_left / 10.0) * 10.0
		d["down"] = ceilf(s.down_left / 10.0) * 10.0
		d["cozy"] = snappedf(s.cozy, 5.0)
		d["status"] = s.told if Net.is_guest() else status_key(s)
		out[s.key] = d
	return out


func follow(key: String, d: Variant, _at: float) -> void:
	var was := by_key(key)
	var now := Settler.from_dict(d) if d is Dictionary else null
	if now != null:
		now.cozy = float(d.get("cozy", 0.0))
		now.told = str(d.get("status", ""))
	if was != null and now != null:
		people[people.find(was)] = now
	elif now != null:
		people.append(now)
	elif was != null:
		people.erase(was)
	EventBus.settlers_changed.emit()

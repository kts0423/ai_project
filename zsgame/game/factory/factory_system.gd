## 자동화 장면 연결: 건축 시스템의 기계 부품을 FactorySim에 등록하고 매 물리 프레임 계산을 돌린다.
## 컨베이어 모양, 전선, 상태등, 포탑 사격, 기계 창 정보, 저장을 맡는다.
## 상태를 바꾸는 요청은 GameCommands를 거쳐 들어온다(서버 권한 구조).
class_name FactorySystem
extends Node3D
const PERSIST_KEY := "factory"
const PORT_HEIGHT := 0.55
const PATH_MASK := 1 | 16
## 빗물 받이·텃밭 위가 막혔는지(지붕·바닥·바위 등) 확인: 위로 쏘는 광선 길이와 주기
const SKY_MASK := 1 | 16
const SKY_RAY := 40.0
const SKY_CHECK_SEC := 2.0
const FARM_LOOK_SEC := 0.5
## 전력 기계 모습(바람개비 방향·배터리 눈금·전등)과 자동문을 살피는 주기
const POWER_LOOK_SEC := 0.4
const DOOR_SCAN_SEC := 0.15
const LIGHT_DARKNESS := 0.35

## SaveSystem: 건축물(0)보다 나중에 불러온다
var persist_order := 10
var sim := FactorySim.new()
var ground := FactoryGround.new(self)  ## 기계가 선 자리의 비·바람·나무·광맥
var panel := FactoryPanel.new(self)  ## 기계 창에 보일 글과 할 일
var turrets := FactoryTurrets.new(self)  ## 자동 포탑
var looks := FactoryLooks.new(self)  ## 등불·전선·텃밭의 겉모습

var bs: BuildingSystem
var _views: Dictionary = {}  # link id -> ConveyorView
var _last_pos: Dictionary = {}  # piece id -> 위치(부서진 뒤 내용물 떨어뜨릴 곳)
var _door_left := 0.0
var guards := GuardSystem.new()
var crops := CropField.new()
var _comfort_cfg: Dictionary = {}
var _elapsed := 0.0  # 계산한 시간의 합(초)
var _hit_at: Dictionary = {}  # 건축물 id -> 마지막으로 맞은 _elapsed
var doors: Dictionary = {}  # 자동문 장치 piece id -> 가까운 문 piece id 목록
var door_near: Dictionary = {}  # 문 piece id -> 사람이 없어진 뒤 지난 초(0 = 지금 가까이 있음)


func _ready() -> void:
	add_to_group("factory_system")
	add_to_group("persist")
	EventBus.structure_damaged.connect(_on_structure_damaged)
	looks.wire_mesh = ImmediateMesh.new()
	var wires := MeshInstance3D.new()
	wires.name = "Wires"
	wires.mesh = looks.wire_mesh
	var wm := StandardMaterial3D.new()
	wm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	wm.albedo_color = Color(0.08, 0.08, 0.08)
	wires.material_override = wm
	wires.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(wires)
	crops.name = "Crops"
	crops.top_level = true
	add_child(crops)
	_attach_building()
	if bs == null:
		_attach_building.call_deferred()


func _attach_building() -> void:
	if bs != null:
		return
	bs = get_tree().get_first_node_in_group("building_system") as BuildingSystem
	if bs == null:
		return
	bs.piece_placed.connect(_on_piece_placed)
	bs.piece_removed.connect(_on_piece_removed)
	bs.pieces_cleared.connect(_reset_from_pieces)
	bs.pieces_reloaded.connect(_reset_from_pieces)
	_reset_from_pieces()


func building() -> BuildingSystem:
	return bs


# --- 기계 등록 ---

func _on_piece_placed(piece: StructurePiece) -> void:
	if piece.is_machine():
		sim.add_machine(piece.piece_id, piece.type, piece.global_position)
		_last_pos[piece.piece_id] = piece.global_position
		looks.wires_dirty = true
		ground.sky_left = 0.0  # 새 빗물 받이·텃밭(또는 위를 막을 수 있는 것)이 생기면 바로 다시 확인
		looks.farm_look_left = 0.0
		looks.power_look_left = 0.0


func _on_piece_removed(id: int, _collapsed: bool) -> void:
	if not sim.machines.has(id):
		return
	var pos: Vector3 = _last_pos.get(id, global_position)
	var contents := detach_machine(id)
	if not Net.is_guest():  # 손님의 월드에는 방장이 떨어뜨린 것이 따로 온다
		_drop(contents, pos + Vector3.UP * 0.5, sim.last_removed_wear)


## 기계를 계산에서 빼고 안의 물건(붙은 컨베이어 위 물건 포함)을 돌려준다.
func detach_machine(id: int) -> Dictionary:
	var r := sim.remove_machine(id)
	for lid: int in r["links"]:
		_remove_view(lid)
	turrets.aimed.erase(id)
	looks.lamp_status.erase(id)
	looks.fire_on.erase(id)
	_last_pos.erase(id)
	looks.farm_look.erase(id)
	crops.forget(id)
	doors.erase(id)
	_hit_at.erase(id)
	guards.forget(id)
	looks.wires_dirty = true
	return r["contents"]


## 물건을 바닥에 떨어뜨린다. wear = 닳은 무기·도구의 내구도(아이템 -> [내구도, ...], 한 개씩 떨어짐).
func _drop(contents: Dictionary, pos: Vector3, wear: Dictionary = {}) -> void:
	var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
	if root == null:
		return
	var i := 0
	for item: String in contents:
		var left := int(contents[item])
		var worn: Array = (wear.get(item, []) as Array).duplicate()
		while left > 0:
			var n := mini(left, ItemDB.get_max_stack(item))
			var dur := int(worn.pop_front()) if n == 1 and not worn.is_empty() else -1
			root.toss(item, n, pos + Vector3(0.3 * (i % 3) - 0.3, 0.2, 0.3 * (i / 3 % 3) - 0.3), Vector3((i % 3) - 1.0, 2.0, (i / 3 % 3) - 1.0), dur)
			left -= n
			i += 1


## 건축물이 모두 바뀌었을 때(불러오기·전체 삭제): 계산을 새로 만들고 지금 있는 기계를 다시 등록한다.
func _reset_from_pieces() -> void:
	for lid: int in _views.keys():
		_remove_view(lid)
	sim = FactorySim.new()
	turrets.aimed.clear()
	looks.lamp_status.clear()
	looks.fire_on.clear()
	_last_pos.clear()
	looks.farm_look.clear()
	crops.clear()
	doors.clear()
	_hit_at.clear()
	guards.clear()
	door_near.clear()
	ground.sky_left = 0.0
	looks.farm_look_left = 0.0
	looks.power_look_left = 0.0
	if bs != null:
		var ids := bs.pieces.keys()
		ids.sort()
		for id: int in ids:
			_on_piece_placed(bs.pieces[id])
	looks.wires_dirty = true


## 전기가 충분한 무전기(상태 "listening")의 건축물 목록.
func listening_radios() -> Array:
	var out: Array = []
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		if m.status == "listening" and bool(m.def.get("radio", false)):
			var p := machine_piece(id)
			if p != null:
				out.append(p)
	return out


## 지어진 무전기 수(전기와 상관없이).
func radio_count() -> int:
	var n := 0
	for id: int in sim.machines:
		if bool((sim.machines[id] as FactorySim.Machine).def.get("radio", false)):
			n += 1
	return n


func machine_piece(id: int) -> StructurePiece:
	return bs.get_piece(id) if bs != null else null


# --- 컨베이어 ---

func _port(from: StructurePiece, toward: Vector3) -> Vector3:
	var sz := MachineDB.size_of(from.type)
	var c := from.global_position + Vector3.UP * PORT_HEIGHT
	var d := toward - c
	d.y = 0.0
	if d.length() < 0.01:
		return c
	return c + d.normalized() * (minf(sz.x, sz.z) * 0.5 + 0.05)


## 컨베이어 양 끝(출발 기계 → 도착 기계).
func link_ends(from: StructurePiece, to: StructurePiece) -> Array:
	var a := _port(from, to.global_position)
	var b := _port(to, from.global_position)
	return [a, b]


## 연결 판정: {ok, reason, length, cost, ends}
func evaluate_link(from: StructurePiece, to: StructurePiece) -> Dictionary:
	var res := {"ok": false, "reason": "", "length": 0.0, "cost": {}, "ends": []}
	if from == null or to == null or not is_instance_valid(from) or not is_instance_valid(to):
		res["reason"] = L.t("기계를 바라보세요")
		return res
	var problem := sim.link_problem(from.piece_id, to.piece_id)
	if not problem.is_empty():
		res["reason"] = problem
		return res
	var ends := link_ends(from, to)
	var length: float = (ends[0] as Vector3).distance_to(ends[1])
	res["length"] = length
	res["ends"] = ends
	res["cost"] = MachineDB.conveyor_cost(length)
	if length > float(MachineDB.conveyor.get("max_length", 24.0)):
		res["reason"] = L.t("너무 깁니다(최대 %dm)") % int(MachineDB.conveyor.get("max_length", 24.0))
		return res
	var q := PhysicsRayQueryParameters3D.create(ends[0], ends[1], PATH_MASK, [from.get_rid(), to.get_rid()])
	if not get_world_3d().direct_space_state.intersect_ray(q).is_empty():
		res["reason"] = L.t("중간이 막혔습니다")
		return res
	res["ok"] = true
	return res


## 판정은 이미 통과했다고 가정. 새 컨베이어 id.
func create_link(from: StructurePiece, to: StructurePiece, p_id := 0) -> int:
	var ends := link_ends(from, to)
	var length: float = (ends[0] as Vector3).distance_to(ends[1])
	var lid := sim.add_link(from.piece_id, to.piece_id, length, p_id)
	var v := ConveyorView.new()
	v.setup(lid, ends[0], ends[1], sim.spacing)
	add_child(v)
	_views[lid] = v
	Net.world.note(NetWorld.LINKS, lid)
	return lid


## 컨베이어를 없애고 그 위에 있던 물건을 돌려준다.
func remove_link(lid: int) -> Dictionary:
	var back := sim.remove_link(lid)
	_remove_view(lid)
	return back


func _remove_view(lid: int) -> void:
	var v: ConveyorView = _views.get(lid)
	if v != null:
		v.queue_free()
		_views.erase(lid)
		Net.world.note(NetWorld.LINKS, lid)


func link_view(lid: int) -> ConveyorView:
	return _views.get(lid)


func link_cost(lid: int) -> Dictionary:
	var l: FactorySim.Link = sim.links.get(lid)
	return MachineDB.conveyor_cost(l.length) if l != null else {}


# --- 매 프레임 ---

func solar_now() -> float:
	return clampf((1.0 - WorldTime.darkness()) * float(WorldTime.weather_cfg().get("light", 1.0)), 0.0, 1.0)


## 지금 비 세기(0 = 안 옴, 비 1, 폭풍 1.6): world.json 날씨 상태의 rain.
func rain_now() -> float:
	return maxf(0.0, float(WorldTime.weather_cfg().get("rain", 0.0)))


## 지금 바람 세기 0~1.
func wind_now() -> float:
	return WorldTime.wind_strength()


## 지금 날씨와 시각으로 계산만 dt초 진행한다(매 프레임, 그리고 잠자는 동안).
func advance(dt: float) -> void:
	var dark := WorldTime.darkness() > LIGHT_DARKNESS
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		if m.def.has("light"):
			m.wanted = dark
	if dt >= 1.0:
		guards.set_quiet(sim)
	var fs := FacilitySystem.find(get_tree()) if is_inside_tree() else null
	sim.grid_on = fs != null and fs.grid_on()
	sim.hour = WorldTime.hour
	sim.tick(dt, solar_now(), rain_now(), wind_now())
	_elapsed += dt
	if bs != null and not Net.is_guest():
		for id: int in sim.machines:
			if (sim.machines[id] as FactorySim.Machine).def.has("caretaker"):
				Caretaker.run(sim.machines[id], dt, bs, _since_hit)


func _on_structure_damaged(piece: Node, _amount: float) -> void:
	_hit_at[(piece as StructurePiece).piece_id] = _elapsed


func _since_hit(piece_id: int) -> float:
	return _elapsed - float(_hit_at.get(piece_id, -INF))


func _physics_process(delta: float) -> void:
	if looks.wires_dirty:
		looks.rebuild_wires()
	if sim.machines.is_empty():
		return
	ground.sky_left -= delta
	if ground.sky_left <= 0.0:
		ground.sky_left = SKY_CHECK_SEC
		ground.update_cover()
	advance(delta)
	if not Net.is_guest():  # 문을 여닫고 쏘고 울리는 것은 방장이 정한다
		turrets.update_turrets(delta)
		guards.update(self, delta)
		_door_left -= delta
		if _door_left <= 0.0:
			_update_doors(DOOR_SCAN_SEC)
			_door_left = DOOR_SCAN_SEC
	else:
		turrets.fade_flashes(delta)
	looks.update_lamps()
	looks.farm_look_left -= delta
	if looks.farm_look_left <= 0.0:
		looks.farm_look_left = FARM_LOOK_SEC
		looks.update_farm_looks()
	looks.power_look_left -= delta
	if looks.power_look_left <= 0.0:
		looks.power_look_left = POWER_LOOK_SEC
		looks.update_power_looks()
	for lid: int in _views:
		var l: FactorySim.Link = sim.links.get(lid)
		if l != null:
			_views[lid].update_items(l.items)


# --- 자동문 ---

const GARAGE_SENSE := 9.0  # 차를 타고 이만큼 다가오면 차고 문과 대문을 연다(m)

func doors_near(m: FactorySim.Machine) -> Array:
	var out: Array = []
	var reach := float(m.def["door_opener"]["reach"])
	for id: int in bs.pieces:
		var p: StructurePiece = bs.pieces[id]
		if p.is_door() and not p.has_ladder() and p.closest_point(m.pos).distance_to(m.pos) <= reach:
			out.append(id)
	return out


## 전기가 들어온 장치 곁의 문: 사람이 다가오면 열고, 멀어지고 close_after초 뒤 닫는다.
## 다가온 순간과 떠난 순간에만 움직이므로, 곁에 선 채 손으로 닫으면 그대로 닫혀 있다.
func _update_doors(dt: float) -> void:
	var people := Players.living()
	for id: int in doors:
		var m: FactorySim.Machine = sim.machines.get(id)
		if m == null or m.status != "watching":
			continue
		var spec: Dictionary = m.def["door_opener"]
		for door_id: int in doors[id]:
			var door := machine_piece(door_id)
			if door == null:
				continue
			var near := people.any(func(p: Player) -> bool: return _is_near_door(p.global_position, door.closest_point(p.global_position), GARAGE_SENSE if door.is_drive_door() and p.seat.driving != null else float(spec["sense"])))
			if near:
				if not door_near.has(door_id):
					_move_door(door, true)
				door_near[door_id] = 0.0
			elif door_near.has(door_id):
				door_near[door_id] += dt
				if door_near[door_id] >= float(spec["close_after"]) and not (door.is_drive_door() and door.is_hole_blocked()):
					door_near.erase(door_id)
					_move_door(door, false)


static func _is_near_door(who: Vector3, door: Vector3, sense: float) -> bool:
	return Vector2(who.x - door.x, who.z - door.z).length() <= sense and absf(who.y - door.y) < 2.2


func _move_door(door: StructurePiece, open: bool) -> void:
	if door.is_open == open:
		return
	var player := Players.nearest(door.global_position)
	var who: Variant = player.global_position if player != null else null
	if open and door.is_outer_gate() and who != null and door.is_sweep_blocked(door.swing_from(who)):
		return
	door.set_open(open, who)
	EventBus.noise_emitted.emit(door.global_position, 3.0)
	Net.world.sound(door.door_sound(), door.global_position + Vector3.UP)
	looks.power_look_left = 0.0


## 보관함 앞에 맡은 갈래를 적는다.
func refresh_sign(id: int) -> void:
	var m := sim.get_machine(id)
	var piece := machine_piece(id)
	if piece != null and StorageNet.is_store(m):
		piece.fittings.set_sign("" if m.keeps.is_empty() else ItemGroups.names_text(m.keeps))


func _notification(what: int) -> void:
	if what == NOTIFICATION_TRANSLATION_CHANGED and is_node_ready():
		for id: int in sim.machines:
			if not sim.machines[id].keeps.is_empty():
				refresh_sign(id)


# --- 저장 ---

func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var ms := {}
	for id: int in sim.machines:
		ms[str(id)] = FactorySave.machine_state(sim, sim.machines[id])
	var ls: Array = []
	var ids := sim.links.keys()
	ids.sort()
	for lid: int in ids:
		ls.append(FactorySave.link_state(sim.links[lid]))
	return {"machines": ms, "links": ls, "next_link_id": sim.next_link_id}


func load_state(d: Dictionary) -> void:
	_reset_from_pieces()
	var ms: Variant = d.get("machines", {})
	if typeof(ms) == TYPE_DICTIONARY:
		for k: Variant in ms:
			var m: FactorySim.Machine = sim.machines.get(int(str(k)))
			if m != null and typeof(ms[k]) == TYPE_DICTIONARY:
				FactorySave.apply_machine_state(sim, m, ms[k])
				if not m.keeps.is_empty():
					refresh_sign(m.id)
	var ls: Variant = d.get("links", [])
	if typeof(ls) == TYPE_ARRAY:
		for e: Variant in ls:
			_lay_link(e)
	sim.next_link_id = maxi(sim.next_link_id, int(d.get("next_link_id", 1)))
	looks.wires_dirty = true


func _lay_link(e: Variant) -> void:
	if typeof(e) != TYPE_DICTIONARY:
		return
	var a := machine_piece(int(e.get("from", 0)))
	var b := machine_piece(int(e.get("to", 0)))
	if a == null or b == null or not sim.link_problem(a.piece_id, b.piece_id).is_empty():
		return
	var lid := create_link(a, b, int(e.get("id", 0)))
	FactorySave.apply_link_items(sim, sim.links[lid], e.get("items", []))
	FactorySave.apply_link_picks(sim, sim.links[lid], e)


# --- 함께 하기: 손님은 방장이 보낸 것을 따른다 ---

func follow_machines(part: Dictionary) -> void:
	for id: Variant in part:
		var m := sim.get_machine(int(id))
		if m != null and part[id] is Dictionary:
			var kept := m.keeps
			FactorySave.apply_machine_state(sim, m, part[id])
			if m.keeps != kept:
				refresh_sign(m.id)


func follow_links(part: Dictionary) -> void:
	for id: Variant in part:
		var e: Variant = part[id]
		var l: FactorySim.Link = sim.links.get(int(id))
		if l != null and e is Dictionary and l.from_id == int(e.get("from", 0)) and l.to_id == int(e.get("to", 0)) and l.picks == e.get("picks", {}):
			FactorySave.apply_link_items(sim, l, e.get("items", []))
			FactorySave.apply_link_picks(sim, l, e)
			continue
		if l != null:
			remove_link(int(id))
		_lay_link(e)


## 이 위치가 켜진 전등이나 타는 불 곁인가(밤에만 다니는 좀비가 싫어하는 밝은 자리).
func is_lit(pos: Vector3) -> bool:
	for m: FactorySim.Machine in sim.machines.values():
		var reach := 0.0
		if m.def.has("light"):
			reach = float(m.def["light"]["range"]) * LightMap.LAMP_REACH if m.on and m.wanted and m.power > 0.0 else 0.0
		elif sim.is_burning(m):
			reach = float(m.def.get("warmth_radius", 0.0))
		if reach > 0.0 and Vector2(pos.x - m.pos.x, pos.z - m.pos.z).length() <= reach and absf(pos.y - m.pos.y) <= 4.0:
			return true
	return false


## 이 위치가 받는 모닥불 온기(°C, 주변 기온에 더한다). 가까울수록 크고 반경 밖은 0.
func warmth_at(pos: Vector3) -> float:
	var best := 0.0
	for m: FactorySim.Machine in sim.machines.values():
		if not sim.is_burning(m):
			continue
		var r := float(m.def.get("warmth_radius", 0.0))
		var d := Vector2(pos.x - m.pos.x, pos.z - m.pos.z).length()
		if r <= 0.0 or d > r or absf(pos.y - m.pos.y) > 3.0:
			continue
		var k := clampf((r - d) / (r * 0.6), 0.0, 1.0)  # 반경의 40% 안쪽은 최대
		best = maxf(best, float(m.def.get("warmth_c", 0.0)) * k)
	return best


## 이 자리의 아늑함 0~100: 둘레의 서로 다른 가구 값을 더한다(같은 것을 여러 개 놓아도 한 번). 불과 등은 켜져 있을 때만.
func comfort_at(pos: Vector3, sheltered := true) -> float:
	var c: Dictionary = DataFiles.load_dict(SurvivalStats.CONFIG_PATH)["comfort"] if _comfort_cfg.is_empty() else _comfort_cfg
	_comfort_cfg = c
	var seen := {}
	var sum := 0.0
	for m: FactorySim.Machine in sim.machines.values():
		var v := float(m.def.get("comfort", 0.0))
		if v <= 0.0 or seen.has(m.type) or absf(pos.y - m.pos.y) > float(c["height"]) or Vector2(pos.x - m.pos.x, pos.z - m.pos.z).length() > float(c["radius"]):
			continue
		if sim.is_burner(m) and not sim.is_burning(m):
			continue
		if m.def.has("light") and m.def.has("power_in") and not (m.on and m.power > 0.0):
			continue
		seen[m.type] = true
		sum += v
	var home := SettlerSystem.find(get_tree())
	if home != null and sum > 0.0:
		sum += home.swept_at(pos)
	return minf(float(c["max"]), sum * (1.0 if sheltered else float(c["outdoors"])))


## pos에서 range_m 안에 있는 가장 좋은 작업대. 없으면 null.
func bench_near(pos: Vector3, range_m := TechDB.workbench_range) -> StructurePiece:
	var best: FactorySim.Machine = null
	for m: FactorySim.Machine in sim.machines.values():
		if MachineDB.bench_level(m.type) > 0 and m.pos.distance_to(pos) <= range_m and (best == null or MachineDB.bench_level(m.type) > MachineDB.bench_level(best.type)):
			best = m
	return machine_piece(best.id) if best != null else null


## 가까운 작업대의 단계(없으면 0).
func bench_level(pos: Vector3) -> int:
	var b := bench_near(pos)
	return MachineDB.bench_level(b.type) if b != null else 0


## pos에서 range_m 안에 이 종류의 기계가 있는가(작업대 근처 연구 등).
func has_machine_near(type: String, pos: Vector3, range_m: float) -> bool:
	for m: FactorySim.Machine in sim.machines.values():
		if m.type == type and m.pos.distance_to(pos) <= range_m:
			return true
	return false

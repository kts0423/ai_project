## 자동화 장면 연결: 건축 시스템의 기계 부품을 FactorySim에 등록하고 매 물리 프레임 계산을 돌린다.
## 컨베이어 모양, 전선, 상태등, 포탑 사격, 기계 창 정보, 저장을 맡는다.
## 상태를 바꾸는 요청은 GameCommands를 거쳐 들어온다(서버 권한 구조).
class_name FactorySystem
extends Node3D

## 자폭꾼 거리 점수 배율(작을수록 먼저 노림): 2배 거리까지는 자폭꾼 우선
const TURRET_BLOATER_PRIORITY := 0.25
const PERSIST_KEY := "factory"
const RECIPE_ROWS := 3  # 제작법이 이보다 많으면 기계 창에 바로 늘어놓지 않는다
const PORT_HEIGHT := 0.55
const TURRET_SCAN_SEC := 0.25
const TURRET_SIGHT_MASK := 1 | 16
const PATH_MASK := 1 | 16
const FLASH_SEC := 0.06
## 빗물 받이·텃밭 위가 막혔는지(지붕·바닥·바위 등) 확인: 위로 쏘는 광선 길이와 주기
const SKY_MASK := 1 | 16
const SKY_RAY := 40.0
const SKY_CHECK_SEC := 2.0
const FARM_LOOK_SEC := 0.5
## 전력 기계 모습(바람개비 방향·배터리 눈금·전등)과 자동문을 살피는 주기
const POWER_LOOK_SEC := 0.4
const DOOR_SCAN_SEC := 0.15
## 실제 빛을 켜는 전등 수(가까운 것부터). 나머지는 갓만 빛난다.
const REAL_LIGHTS := 6
const LIGHT_DARKNESS := 0.35
## 풍력: 이 거리 안에서 옆이 막힌 만큼 바람을 덜 받고, 높은 곳일수록 더 받는다
const WIND_CLEAR := 8.0
const WIND_RAYS := 8
const WIND_LOW := 0.8
const WIND_HIGH := 1.4
const WIND_HIGH_Y := 90.0

## SaveSystem: 건축물(0)보다 나중에 불러온다
var persist_order := 10
var sim := FactorySim.new()
var shots_fired := 0

var _bs: BuildingSystem
var _views: Dictionary = {}  # link id -> ConveyorView
var _wire_mesh: ImmediateMesh
var _wires_dirty := true
var _turrets: Dictionary = {}  # piece id -> {"cool", "scan", "target", "flash"}
var _lamp_status: Dictionary = {}  # piece id -> 마지막 상태
var _fire_on: Dictionary = {}  # 모닥불 piece id -> 불 켜짐
var _last_pos: Dictionary = {}  # piece id -> 위치(부서진 뒤 내용물 떨어뜨릴 곳)
var _sky_left := 0.0
var _farm_look_left := 0.0
var _farm_look: Dictionary = {}  # piece id -> 마지막 모습 키
var _power_look_left := 0.0
var _door_left := 0.0
var guards := GuardSystem.new()
var crops := CropField.new()
var _comfort_cfg: Dictionary = {}
var _elapsed := 0.0  # 계산한 시간의 합(초)
var _hit_at: Dictionary = {}  # 건축물 id -> 마지막으로 맞은 _elapsed
var _doors: Dictionary = {}  # 자동문 장치 piece id -> 가까운 문 piece id 목록
var _door_near: Dictionary = {}  # 문 piece id -> 사람이 없어진 뒤 지난 초(0 = 지금 가까이 있음)


func _ready() -> void:
	add_to_group("factory_system")
	add_to_group("persist")
	EventBus.structure_damaged.connect(_on_structure_damaged)
	_wire_mesh = ImmediateMesh.new()
	var wires := MeshInstance3D.new()
	wires.name = "Wires"
	wires.mesh = _wire_mesh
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
	if _bs == null:
		_attach_building.call_deferred()


func _attach_building() -> void:
	if _bs != null:
		return
	_bs = get_tree().get_first_node_in_group("building_system") as BuildingSystem
	if _bs == null:
		return
	_bs.piece_placed.connect(_on_piece_placed)
	_bs.piece_removed.connect(_on_piece_removed)
	_bs.pieces_cleared.connect(_reset_from_pieces)
	_bs.pieces_reloaded.connect(_reset_from_pieces)
	_reset_from_pieces()


func building() -> BuildingSystem:
	return _bs


# --- 기계 등록 ---

func _on_piece_placed(piece: StructurePiece) -> void:
	if piece.is_machine():
		sim.add_machine(piece.piece_id, piece.type, piece.global_position)
		_last_pos[piece.piece_id] = piece.global_position
		_wires_dirty = true
		_sky_left = 0.0  # 새 빗물 받이·텃밭(또는 위를 막을 수 있는 것)이 생기면 바로 다시 확인
		_farm_look_left = 0.0
		_power_look_left = 0.0


func _on_piece_removed(id: int, _collapsed: bool) -> void:
	if not sim.machines.has(id):
		return
	var pos: Vector3 = _last_pos.get(id, global_position)
	var contents := detach_machine(id)
	_drop(contents, pos + Vector3.UP * 0.5, sim.last_removed_wear)


## 기계를 계산에서 빼고 안의 물건(붙은 컨베이어 위 물건 포함)을 돌려준다.
func detach_machine(id: int) -> Dictionary:
	var r := sim.remove_machine(id)
	for lid: int in r["links"]:
		_remove_view(lid)
	_turrets.erase(id)
	_lamp_status.erase(id)
	_fire_on.erase(id)
	_last_pos.erase(id)
	_farm_look.erase(id)
	crops.forget(id)
	_doors.erase(id)
	_hit_at.erase(id)
	guards.forget(id)
	_wires_dirty = true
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
	_turrets.clear()
	_lamp_status.clear()
	_fire_on.clear()
	_last_pos.clear()
	_farm_look.clear()
	crops.clear()
	_doors.clear()
	_hit_at.clear()
	guards.clear()
	_door_near.clear()
	_sky_left = 0.0
	_farm_look_left = 0.0
	_power_look_left = 0.0
	if _bs != null:
		var ids := _bs.pieces.keys()
		ids.sort()
		for id: int in ids:
			_on_piece_placed(_bs.pieces[id])
	_wires_dirty = true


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
	return _bs.get_piece(id) if _bs != null else null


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
	if _bs != null:
		for id: int in sim.machines:
			if (sim.machines[id] as FactorySim.Machine).def.has("caretaker"):
				Caretaker.run(sim.machines[id], dt, _bs, _since_hit)


func _on_structure_damaged(piece: Node, _amount: float) -> void:
	_hit_at[(piece as StructurePiece).piece_id] = _elapsed


func _since_hit(piece_id: int) -> float:
	return _elapsed - float(_hit_at.get(piece_id, -INF))


func _physics_process(delta: float) -> void:
	if _wires_dirty:
		_rebuild_wires()
	if sim.machines.is_empty():
		return
	_sky_left -= delta
	if _sky_left <= 0.0:
		_sky_left = SKY_CHECK_SEC
		update_cover()
	advance(delta)
	_update_turrets(delta)
	guards.update(self, delta)
	_door_left -= delta
	if _door_left <= 0.0:
		_update_doors(DOOR_SCAN_SEC)
		_door_left = DOOR_SCAN_SEC
	_update_lamps()
	_farm_look_left -= delta
	if _farm_look_left <= 0.0:
		_farm_look_left = FARM_LOOK_SEC
		_update_farm_looks()
	_power_look_left -= delta
	if _power_look_left <= 0.0:
		_power_look_left = POWER_LOOK_SEC
		_update_power_looks()
	for lid: int in _views:
		var l: FactorySim.Link = sim.links.get(lid)
		if l != null:
			_views[lid].update_items(l.items)


func _update_lamps() -> void:
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		var was: String = _lamp_status.get(id, "?")
		if was == m.status:
			continue
		_lamp_status[id] = m.status
		if m.def.has("control") and [was, m.status] in [["feeding", "holding"], ["holding", "feeding"]] and PowerControl.kind(m) != "switch":  # 손으로 켠 스위치의 소리는 명령이 낸다
			Sfx.play("timer_ding" if PowerControl.kind(m) == "timer" and m.feeding else "relay_click", m.pos + Vector3.UP)
		var p := machine_piece(id)
		if p != null:
			p.set_lamp(lamp_color(m.status))
			if m.type == "generator":
				_set_hum(p, m.status == "working", "generator", 0.8)
			elif bool(m.def.get("wind", false)):
				_set_hum(p, m.status == "working", "turbine", PowerLook.HUB_HEIGHT)
			elif m.def.has("sprinkler"):
				_set_hum(p, m.status == "spraying", "sprinkler_loop", 1.3)
			elif str(m.def.get("station", "")) == "kitchen":
				_set_hum(p, m.job and m.power > 0.0, "pot_boil_loop", 0.9)
			_power_look_left = 0.0
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		if sim.is_burner(m):
			var on := sim.is_burning(m)
			if _fire_on.get(id, not on) != on:
				_fire_on[id] = on
				var p := machine_piece(id)
				if p != null:
					p.set_fire(on)


## 빗물 받이·텃밭마다 위로 광선을 쏴서 지붕(바닥·건물·바위 등)에 가렸는지 정한다. 풍력 발전기의 자리와 자동문 장치 곁의 문도 함께 살핀다.
func update_cover() -> void:
	if not is_inside_tree():
		return
	var space := get_world_3d().direct_space_state
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		if bool(m.def.get("wind", false)):
			m.site = _wind_site(m, space)
			continue
		if m.def.has("trees"):
			_update_tree_site(m, space)
			continue
		if m.def.has("vein"):
			_update_vein_site(m, space)
			continue
		if m.def.has("grid"):
			m.site = 1.0 if _road_near(m.pos, float(m.def["grid"]["range"])) else 0.0
			continue
		if m.def.has("river"):
			m.site = 1.0 if _river_near(m.pos, float(m.def["river"]["range"])) else 0.0
			continue
		if m.def.has("door_opener"):
			_doors[id] = _doors_near(m)
			m.wanted = not (_doors[id] as Array).is_empty()
			continue
		if not (m.def.has("rain") or m.def.has("garden")):
			continue
		var p := machine_piece(id)
		if p == null or not p.is_inside_tree():
			continue
		var from := p.global_position + Vector3.UP * (MachineDB.size_of(m.type).y + 0.05)
		var q := PhysicsRayQueryParameters3D.create(from, from + Vector3.UP * SKY_RAY, SKY_MASK, [p.get_rid()])
		m.covered = not space.intersect_ray(q).is_empty()
		m.rain_share = _rain_share(m.pos)
		if m.def.has("garden"):
			m.chilly = _is_snowy(m.pos)


## 비가 올 때 이 자리에 떨어지는 몫: 눈 지대는 눈이라 절반만 모이고, 마른 땅에는 내리지 않는다.
func _rain_share(pos: Vector3) -> float:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null or cm.gen == null:
		return 1.0
	return float({"snow": 0.5, "dry": 0.0}.get(cm.gen.falls_as(pos.x, pos.z), 1.0))


## 눈 덮인 곳인가(바깥 텃밭이 더디게 자란다).
func _is_snowy(pos: Vector3) -> bool:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm != null and cm.gen != null and (cm.gen.biome(pos.x, pos.z) == "snow" or cm.gen.climate(pos.x, pos.z).x > 0.5)


## 풍력 발전기가 놓인 자리의 바람: 높을수록 세고, 바람개비 높이에서 둘레가 막힌 만큼 약하다. 위가 막히면 거의 돌지 않는다.
func _wind_site(m: FactorySim.Machine, space: PhysicsDirectSpaceState3D) -> float:
	var p := machine_piece(m.id)
	if p == null or not p.is_inside_tree():
		return 1.0
	var hub := p.global_position + Vector3.UP * PowerLook.HUB_HEIGHT
	var open := 0
	for i in WIND_RAYS:
		var dir := Vector3.RIGHT.rotated(Vector3.UP, TAU * i / WIND_RAYS)
		if space.intersect_ray(PhysicsRayQueryParameters3D.create(hub, hub + dir * WIND_CLEAR, SKY_MASK, [p.get_rid()])).is_empty():
			open += 1
	var high := lerpf(WIND_LOW, WIND_HIGH, clampf(p.global_position.y / WIND_HIGH_Y, 0.0, 1.0))
	if not space.intersect_ray(PhysicsRayQueryParameters3D.create(hub, hub + Vector3.UP * SKY_RAY, SKY_MASK, [p.get_rid()])).is_empty():
		return 0.1
	return high * lerpf(0.3, 1.0, float(open) / WIND_RAYS)


## 자동 벌목기: 둘레에 서 있는 나무 수(full그루면 가장 빠름). 지형이 내려가 있는 동안에는 마지막으로 센 값을 그대로 쓴다.
func _update_tree_site(m: FactorySim.Machine, space: PhysicsDirectSpaceState3D) -> void:
	var r := float(m.def["trees"]["range"])
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null:
		for corner: Vector3 in [Vector3(-r, 0, -r), Vector3(r, 0, -r), Vector3(-r, 0, r), Vector3(r, 0, r)]:
			if cm.chunk_at(m.pos + corner) == null:
				return
	var q := PhysicsShapeQueryParameters3D.new()
	var zone := CylinderShape3D.new()
	zone.radius = r
	zone.height = 24.0
	q.shape = zone
	q.transform = Transform3D(Basis.IDENTITY, m.pos)
	q.collision_mask = 2
	var trees := 0
	for hit in space.intersect_shape(q, 160):
		var node := hit["collider"] as ResourceNode
		if node != null and HarvestDB.gives_wood(node.kind) and node.remaining > 0:
			trees += 1
	m.site = clampf(float(trees) / float(m.def["trees"]["full"]), 0.0, 1.0)


## 광맥 채굴기: 둘레에서 가장 가까운 광맥의 광석을 캔다(광맥을 손으로 다 캐도 깊은 곳은 남아 있다). 지형이 내려가 있으면 마지막 값을 쓴다.
func _update_vein_site(m: FactorySim.Machine, space: PhysicsDirectSpaceState3D) -> void:
	var r := float(m.def["vein"]["range"])
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if m.vein != "" and cm != null and cm.chunk_at(m.pos) == null:
		return
	var q := PhysicsShapeQueryParameters3D.new()
	var zone := CylinderShape3D.new()
	zone.radius = r
	zone.height = 12.0
	q.shape = zone
	q.transform = Transform3D(Basis.IDENTITY, m.pos)
	q.collision_mask = 2
	var near := INF
	var found := ""
	for hit in space.intersect_shape(q, 64):
		var node := hit["collider"] as ResourceNode
		if node == null or not m.def["vein"]["kinds"].has(node.kind):
			continue
		var d := node.global_position.distance_to(m.pos)
		if d < near:
			near = d
			found = str(m.def["vein"]["kinds"][node.kind])
	if not found.is_empty():  # 한 번 뚫은 자리는 광맥이 다시 자라는 동안에도 계속 캔다
		m.vein = found
	m.site = 1.0 if m.vein != "" else 0.0


## 도로 가운데까지 reach(m) 안인지(전력 인입함).
func _road_near(pos: Vector3, reach: float) -> bool:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null or cm.gen == null or cm.gen.roads == null:
		return false
	var rn := cm.gen.roads
	for road in rn.roads_near(pos.x, pos.z, pos.x, pos.z, reach + 20.0):
		if rn.distance(road, pos.x, pos.z) <= reach:
			return true
	return false


## 이 둘레에 물이 흐르는 강이 있는가(바닷물은 못 쓴다).
func _river_near(pos: Vector3, reach: float) -> bool:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null or cm.gen == null or cm.gen.island == null:
		return false
	for ring: float in [0.0, 0.5, 1.0]:
		for i in 12:
			var p := pos + Vector3.RIGHT.rotated(Vector3.UP, TAU * i / 12.0) * reach * ring
			var w := cm.gen.island.river_surface(p.x, p.z)
			if w > pos.y - 6.0 and cm.gen.height(p.x, p.z) < w - 0.1:
				return true
	return false


# --- 자동문 ---

const GARAGE_SENSE := 9.0  # 차를 타고 이만큼 다가오면 차고 문과 대문을 연다(m)

func _doors_near(m: FactorySim.Machine) -> Array:
	var out: Array = []
	var reach := float(m.def["door_opener"]["reach"])
	for id: int in _bs.pieces:
		var p: StructurePiece = _bs.pieces[id]
		if p.is_door() and not p.has_ladder() and p.closest_point(m.pos).distance_to(m.pos) <= reach:
			out.append(id)
	return out


## 전기가 들어온 장치 곁의 문: 사람이 다가오면 열고, 멀어지고 close_after초 뒤 닫는다.
## 다가온 순간과 떠난 순간에만 움직이므로, 곁에 선 채 손으로 닫으면 그대로 닫혀 있다.
func _update_doors(dt: float) -> void:
	var player := get_tree().get_first_node_in_group("player") as Player
	for id: int in _doors:
		var m: FactorySim.Machine = sim.machines.get(id)
		if m == null or m.status != "watching":
			continue
		var spec: Dictionary = m.def["door_opener"]
		for door_id: int in _doors[id]:
			var door := machine_piece(door_id)
			if door == null:
				continue
			var near := player != null and not player.stats.dead and _is_near_door(player.global_position, door.closest_point(player.global_position), GARAGE_SENSE if door.is_drive_door() and player.seat.driving != null else float(spec["sense"]))
			if near:
				if not _door_near.has(door_id):
					_move_door(door, true)
				_door_near[door_id] = 0.0
			elif _door_near.has(door_id):
				_door_near[door_id] += dt
				if _door_near[door_id] >= float(spec["close_after"]) and not (door.is_drive_door() and door.is_hole_blocked()):
					_door_near.erase(door_id)
					_move_door(door, false)


static func _is_near_door(who: Vector3, door: Vector3, sense: float) -> bool:
	return Vector2(who.x - door.x, who.z - door.z).length() <= sense and absf(who.y - door.y) < 2.2


func _move_door(door: StructurePiece, open: bool) -> void:
	if door.is_open == open:
		return
	var player := get_tree().get_first_node_in_group("player") as Node3D
	var who: Variant = player.global_position if player != null else null
	if open and door.is_outer_gate() and who != null and door.is_sweep_blocked(door.swing_from(who)):
		return
	door.set_open(open, who)
	EventBus.noise_emitted.emit(door.global_position, 3.0)
	Sfx.play(door.door_sound(), door.global_position + Vector3.UP)
	_power_look_left = 0.0


# --- 전력 기계 모습 ---

## 다음 프레임에 모습을 다시 맞춘다(스위치를 막 움직였을 때).
func touch_looks() -> void:
	_power_look_left = 0.0


func _update_power_looks() -> void:
	var wind := wind_now()
	var toward := WorldTime.wind_direction()
	var lamps: Array = []  # [거리², 기계, 모습]
	var cam := get_viewport().get_camera_3d()
	var eye := cam.global_position if cam != null else Vector3.ZERO
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		var p := machine_piece(id)
		if p == null or p.power_look == null:
			continue
		var look := p.power_look
		match look.kind:
			"power_switch", "power_timer", "battery_gauge", "power_splitter":
				(look as ControlLook).show_control(sim, m)
			"wind_turbine":
				look.set_wind(clampf(wind * m.site, 0.0, 1.0) if m.on else 0.0, toward)
			"battery":
				look.set_charge(sim.charge_ratio(m))
			"logger":
				look.set_saw(m.status == "working")
			"electric_fence":
				look.set_live(m.status == "live")
			"grid_box":
				look.set_eye(m.status == "working", true)
			"sensor":
				look.set_eye(m.status in ["watching", "detected"], m.status == "detected")
			"alarm":
				look.set_beacon(m.status == "ringing", guards.is_sounding(id))
			"door_opener":
				var opened := (_doors.get(id, []) as Array).any(func(d: int) -> bool: return _door_near.has(d))
				look.set_eye(m.status == "watching", opened)
			"light", "lantern", "grow_lamp":
				lamps.append([p.global_position.distance_squared_to(eye), m, look])
			"sprinkler":
				(look as FarmLook).set_spray(m.status == "spraying")
			"kitchen_counter", "pot_tripod":
				(look as FarmLook).set_cooking(m.job)
	lamps.sort_custom(func(a: Array, b: Array) -> bool: return a[0] < b[0])
	var real := 0
	for e: Array in lamps:
		var m: FactorySim.Machine = e[1]
		var power := m.power if m.on and m.wanted else 0.0
		var spec: Dictionary = m.def.get("light", m.def.get("grow_light"))
		(e[2] as PowerLook).set_light(power, real < REAL_LIGHTS, float(spec.get("glow", spec["range"])), float(spec["energy"]))
		if power > 0.0:
			real += 1


## 텃밭(심은 것·자람·물기·거둘 것)과 빗물 받이(찬 정도) 모습을 상태에 맞춘다(바뀐 것만).
func _update_farm_looks() -> void:
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		var key: Variant = null
		if m.def.has("garden"):
			var p := machine_piece(id)
			if p == null:
				continue
			crops.show_bed(m, p.global_transform)
			key = m.fuel_left > 0.0
			if _farm_look.get(id) != key:
				p.set_soil(key)
		elif m.def.has("rain"):
			var cap := maxi(1, int(m.def.get("buffer", FactorySim.DEFAULT_BUFFER)))
			var fill := float(m.outputs.get(str(m.def["rain"].get("item", "")), 0)) / float(cap)
			key = roundi(fill * 20.0)
			if _farm_look.get(id) != key:
				var p := machine_piece(id)
				if p != null:
					p.set_collector_fill(fill)
		if key != null:
			_farm_look[id] = key
	crops.rebuild()


## 돌아가는 발전기·바람개비 소음(반복 소리를 기계에 붙여 두고 켜고 끈다).
func _set_hum(p: StructurePiece, on: bool, sound: String, height: float) -> void:
	var hum: AudioStreamPlayer3D = p.get_node_or_null("Hum")
	if hum == null:
		if not on:
			return
		hum = Sfx.loop_at(sound, p)
		hum.name = "Hum"
		hum.position = Vector3(0, height, 0)
	if on and not hum.playing:
		hum.play()
	elif not on and hum.playing:
		hum.stop()


static func lamp_color(status: String) -> Color:
	match status:
		"working", "ready", "listening", "growing", "collecting", "watching", "repairing", "live", "armed", "charging", "full", "discharging", "feeding", "sharing":
			return Color(0.2, 0.9, 0.3)
		"no_power", "no_fuel", "no_ammo", "empty", "no_door", "no_material", "no_tree", "no_river", "no_ore", "no_road", "detected", "ringing":
			return Color(0.95, 0.2, 0.15)
		"off", "cut", "holding", "no_targets", "":
			return Color(0.3, 0.3, 0.3)
	return Color(0.95, 0.75, 0.2)


func _rebuild_wires() -> void:
	_wires_dirty = false
	_wire_mesh.clear_surfaces()
	if sim.machines.is_empty():
		return
	sim.rebuild_networks()
	var any := false
	for e: Array in sim.power_edges:
		var a: FactorySim.Machine = sim.machines.get(e[0])
		var b: FactorySim.Machine = sim.machines.get(e[1])
		if a == null or b == null or (a.type != "power_pole" and b.type != "power_pole"):
			continue
		if not any:
			_wire_mesh.surface_begin(Mesh.PRIMITIVE_LINES)
			any = true
		_wire_mesh.surface_add_vertex(to_local(_wire_point(a)))
		_wire_mesh.surface_add_vertex(to_local(_wire_point(b)))
	if any:
		_wire_mesh.surface_end()


func _wire_point(m: FactorySim.Machine) -> Vector3:
	var h := MachineDB.size_of(m.type).y
	return m.pos + Vector3.UP * (h - 0.15 if m.type == "power_pole" else float(m.def.get("wire_y", h)))


# --- 포탑 ---

func _update_turrets(delta: float) -> void:
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		if not m.def.has("ammo"):
			continue
		var piece := machine_piece(id)
		if piece == null or piece.turret_head == null:
			continue
		if not _turrets.has(id):
			_turrets[id] = {"cool": 0.0, "scan": 0.0, "target": null, "flash": 0.0}
		var st: Dictionary = _turrets[id]
		st["cool"] = maxf(0.0, float(st["cool"]) - delta)
		st["scan"] = float(st["scan"]) - delta
		if float(st["flash"]) > 0.0:
			st["flash"] = float(st["flash"]) - delta
			if float(st["flash"]) <= 0.0 and piece.muzzle_flash != null:
				piece.muzzle_flash.visible = false
		if not sim.turret_ready(m):
			st["target"] = null
			continue
		var range_m := float(m.def.get("range", 18.0))
		if float(st["scan"]) <= 0.0:
			st["scan"] = TURRET_SCAN_SEC
			st["target"] = _find_target(piece, range_m)
		var z: Creature = st["target"] as Creature if is_instance_valid(st["target"]) else null
		if z == null or z.is_dead() or not z.is_active():
			st["target"] = null
			continue
		var aim := z.global_position + Vector3.UP * z.aim_height()
		_aim_head(piece, aim)
		if float(st["cool"]) > 0.0:
			continue
		if piece.turret_head.global_position.distance_to(aim) > range_m + 0.5 or not _clear_shot(piece, aim):
			st["target"] = null
			continue
		if sim.turret_consume(m):
			st["cool"] = sim.turret_interval(m)
			shots_fired += 1
			Sfx.play("turret_shot", piece.turret_head.global_position)
			z.take_damage(float(m.def.get("damage", 15.0)), piece)
			z.hit_fx(aim, (piece.turret_head.global_position - aim).normalized(), false)
			if piece.muzzle_flash != null:
				piece.muzzle_flash.visible = true
				st["flash"] = FLASH_SEC
			EventBus.noise_emitted.emit(piece.global_position, float(m.def.get("noise", 12.0)))


func _find_target(piece: StructurePiece, range_m: float) -> Creature:
	var best: Creature = null
	var max_d := range_m * range_m
	var best_score := INF
	var eye := piece.turret_head.global_position
	for n in get_tree().get_nodes_in_group(Creature.GROUP):
		var z := n as Creature
		if z == null or z.is_dead() or not z.is_active() or not z.is_threat():
			continue
		var aim := z.global_position + Vector3.UP * z.aim_height()
		var d := eye.distance_squared_to(aim)
		if d > max_d:
			continue
		# 자폭꾼을 먼저 쏜다(멀리서 터뜨리면 곁의 좀비까지 다친다)
		var score := d * (TURRET_BLOATER_PRIORITY if z is Zombie and (z as Zombie).special_kind() == "explode" else 1.0)
		if score >= best_score:
			continue
		if _clear_shot(piece, aim):
			best = z
			best_score = score
	return best


func _clear_shot(piece: StructurePiece, aim: Vector3) -> bool:
	var q := PhysicsRayQueryParameters3D.create(piece.turret_head.global_position, aim, TURRET_SIGHT_MASK, [piece.get_rid()])
	return get_world_3d().direct_space_state.intersect_ray(q).is_empty()


func _aim_head(piece: StructurePiece, aim: Vector3) -> void:
	var local := piece.to_local(aim) - piece.turret_head.position
	piece.turret_head.rotation.y = atan2(-local.x, -local.z)


# --- 기계 창(HUD) ---

func short_status(id: int) -> String:
	var m: FactorySim.Machine = sim.machines.get(id)
	if m == null:
		return ""
	if m.def.has("outpost"):
		var os := OutpostSystem.find(get_tree()) if is_inside_tree() else null
		return os.info_text(machine_piece(id)) if os != null else ""
	if m.def.has("service"):
		return L.t("곁에 선 탈것 %d") % ServiceBay.cars_near(machine_piece(id)).size()
	if m.def.has("caretaker"):
		return FactorySim.status_text(m.status)
	if m.def.has("capacity"):
		var held := L.t("물건 %d/%d") % [FactorySim._total(m.inputs), int(m.def["capacity"])]
		return held if m.keeps.is_empty() else "%s · %s" % [ItemGroups.names_text(m.keeps), held]
	if m.def.has("battery"):
		return "%d%% · %s" % [roundi(sim.charge_ratio(m) * 100.0), FactorySim.status_text(m.status)]
	return FactorySim.status_text(m.status)


## 기계 창 내용: {title, lines, actions:[{label, kind, item, recipe}]}
## tech를 주면 잠긴 제작법은 바꾸기 순환에서 건너뛴다.
func panel_info(id: int, inv: Inventory, tech: TechState = null) -> Dictionary:
	var m: FactorySim.Machine = sim.machines.get(id)
	if m == null:
		return {}
	var lines: PackedStringArray = []
	var actions: Array = []
	var title := MachineDB.machine_name(m.type)
	if m.def.has("service"):
		ServiceBay.panel(self, m, lines, actions)
		return {"title": title, "lines": lines, "actions": actions}
	if m.def.has("outpost"):
		var os := OutpostSystem.find(get_tree()) if is_inside_tree() else null
		if os != null:
			lines.append("%s: %s" % [os.name_of(machine_piece(id)), os.info_text(machine_piece(id))])
		lines.append(L.t("지도와 나침반에 표시되고, 하루에 하나씩 %dm 안의 모르는 볼거리를 알아냅니다") % int(m.def["outpost"]["scout"]))
		lines.append(L.t("%dm 안에 침대나 야영 천막을 두면 쓰러졌을 때 여기서 일어날 수 있습니다") % int(m.def["outpost"]["radius"]))
		return {"title": title, "lines": lines, "actions": actions}
	if not m.def.has("capacity") and m.type != "power_pole":
		var st := FactorySim.status_text(m.status)
		if m.def.has("produce") or m.job or m.status == "collecting":
			var total := sim.cycle_total(m)
			if total > 0.0:
				st += L.t(" · 진행 %d%%") % roundi(clampf(m.progress / total, 0.0, 1.0) * 100.0)
		lines.append(L.t("상태: %s") % st)
	var net := sim.network_of(m)
	if net != null:
		lines.append(L.t("전력망: 공급 %dW / 사용 %dW%s") % [roundi(net.supply), roundi(net.demand), "" if net.satisfaction >= 0.999 else L.t(" (부족 %d%%)") % roundi((1.0 - net.satisfaction) * 100.0)])
		if net.capacity > 0.0:
			lines.append(_storage_text(net))
	if bool(m.def.get("wind", false)):
		lines.append(L.t("발전량: 지금 %dW (최대 %dW) · 바람 %d%%") % [roundi(sim.free_output(m, 0.0, wind_now())) if m.enabled else 0, int(m.def["power_out"]), roundi(wind_now() * 100.0)])
		lines.append(L.t("이 자리: 바람 %d%% 받음 · 높고 둘레가 트일수록 좋음") % roundi(m.site * 100.0))
	elif m.def.has("grid"):
		lines.append(L.t("도로에서 %dm 안에 있어야 하고, 발전소가 도는 동안 %dW를 냅니다") % [int(m.def["grid"]["range"]), int(m.def["power_out"])])
		var fs := FacilitySystem.find(get_tree()) if is_inside_tree() else null
		var left := fs.grid_days_left() if fs != null else 0.0
		lines.append(L.t("발전소: 앞으로 %d일 %d시간 가동") % [int(left), int(fposmod(left, 1.0) * 24.0)] if left > 0.0 else L.t("발전소: 멈춤. 지도에 표시된 발전소를 돌리세요"))
	elif m.def.has("power_out"):
		lines.append(L.t("발전량: %dW%s") % [int(m.def["power_out"]), L.t(" (햇빛에 따라)") if bool(m.def.get("solar", false)) else ""])
	if m.def.has("battery"):
		lines.append(L.t("이 배터리: %d%% 참 · 한꺼번에 최대 %dW") % [roundi(sim.charge_ratio(m) * 100.0), int(m.def["battery"]["rate"])])
		lines.append(L.t("햇빛과 바람에서 쓰고 남은 전기만 모읍니다"))
	if m.def.has("door_opener"):
		lines.append(L.t("맡은 문: %d개(%.1fm 안) · 전기가 끊기면 손으로 여닫습니다") % [(_doors.get(id, []) as Array).size(), float(m.def["door_opener"]["reach"])])
	if m.def.has("sensor"):
		lines.append(L.t("둘레 %dm 안의 좀비를 벽 너머로도 느낍니다. 같은 전력망의 경보기와 전기 울타리에 알립니다") % int(m.def["sensor"]["range"]))
	if m.def.has("fence"):
		lines.append(L.t("닿은 좀비에게 %.1f초마다 피해 %d, 잠깐 멈춤 · 사람은 다치지 않습니다") % [float(m.def["fence"]["every"]), int(m.def["fence"]["damage"])])
		lines.append(L.t("같은 전력망에 센서가 있으면 좀비가 가까울 때만 켜져 전기를 아낍니다"))
	if m.def.has("alarm"):
		lines.append(L.t("센서가 좀비를 느끼면 방향과 수를 알리고 울립니다 · 소리는 %dm까지 좀비도 듣습니다") % int(m.def["alarm"]["noise"]))
	if m.def.has("light"):
		lines.append(L.t("어두워지면 저절로 켜집니다 · 밝히는 거리 %dm") % int(m.def["light"]["range"]))
	if m.def.has("power_in"):
		lines.append(L.t("필요 전력: %dW") % int(m.def["power_in"]))
	if m.def.has("fuel"):
		var fuels: PackedStringArray = []
		var burn := m.fuel_left
		for f: String in m.def["fuel"]:
			fuels.append(L.t("%s(%d초)") % [ItemDB.get_display_name(f), int(m.def["fuel"][f])])
			burn += float(m.inputs.get(f, 0)) * float(m.def["fuel"][f])
		lines.append(L.t("연료: %s · 넣은 연료로 %s 더 탐") % [", ".join(fuels), _clock(burn)])
	if m.def.has("warmth_radius"):
		lines.append(L.t("온기: 불이 타는 동안 반경 %dm 안에서 +%d°C") % [int(m.def["warmth_radius"]), int(m.def.get("warmth_c", 0))])
	if m.def.has("trees"):
		var full := int(m.def["trees"]["full"])
		var count := roundi(m.site * full)
		lines.append(L.t("둘레 %dm 안의 나무: %s그루 · %d그루부터 가장 빠름") % [int(m.def["trees"]["range"]), str(count) + ("+" if count >= full else ""), full])
		if count > 0:
			lines.append(L.t("%s %d개에 %.1f초 · 나무는 베어 없어지지 않습니다") % [ItemDB.get_display_name("wood"), int(m.def["produce"]["wood"]), float(m.def["cycle"]) / m.site])
	elif m.def.has("river"):
		lines.append(L.t("강에서 %dm 안에 놓아야 합니다 · %d초마다 %s") % [int(m.def["river"]["range"]), int(m.def["cycle"]), _items_text(m.def["produce"])])
	elif m.def.has("vein"):
		if m.vein.is_empty():
			lines.append(L.t("철이나 유황 광맥에서 %dm 안에 놓아야 합니다") % int(m.def["vein"]["range"]))
		else:
			lines.append(L.t("채굴: %d초마다 %s · 광맥은 줄어들지 않습니다") % [int(m.def["cycle"]), _items_text(FactorySim.yield_of(m))])
	elif m.def.has("produce"):
		lines.append(L.t("채굴: %d초마다 %s, %d번마다 %s") % [int(m.def["cycle"]), _items_text(m.def["produce"]), int(m.def.get("bonus_every", 0)), _items_text(m.def.get("bonus", {}))])
	if m.def.has("station"):
		var r := CraftingDB.get_recipe(m.recipe)
		lines.append(L.t("제작법: %s ← %s (%d초)") % [CraftingDB.get_display_name(m.recipe), CraftingDB.describe_inputs(m.recipe), int(CraftingDB.recipe_time(m.recipe))])
		if not r.is_empty():
			var others := recipe_actions(id, inv, tech)
			if others.size() > RECIPE_ROWS:  # 많으면 따로 목록을 연다
				actions.append({"label": L.t("제작법 고르기 ▸ (%d가지)") % others.size(), "kind": "sub", "sub": "recipes"})
			else:
				actions.append_array(others)
	if m.def.has("ammo"):
		lines.append(L.t("사거리 %dm · 한 발 피해 %d · 탄약 1개/발") % [int(m.def.get("range", 0)), int(m.def.get("damage", 0))])
	if m.def.has("rain"):
		var r: Dictionary = m.def["rain"]
		lines.append(L.t("비가 오는 동안 %d초마다 %s 1개(폭풍 때 더 빨리) · 최대 %d개") % [int(r.get("sec_per_item", 0)), ItemDB.get_display_name(str(r.get("item", ""))), int(m.def.get("buffer", 0))])
		lines.append(L.t("지붕·바닥 아래에서는 비를 받지 못합니다. 빗물은 모닥불에 끓여 마시세요"))
	Garden.panel(sim, m, lines, actions)
	if bool(m.def.get("radio", false)):
		var eg := get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
		if eg != null:
			lines.append_array(eg.radio_lines(m.status == "listening"))
			var act := eg.radio_action(m.status == "listening")
			if not act.is_empty():
				actions.append(act)
	var ins := 0
	var outs := 0
	for l: FactorySim.Link in sim.links.values():
		if l.to_id == id:
			ins += 1
		if l.from_id == id:
			outs += 1
	if ins + outs > 0:
		lines.append(L.t("컨베이어: 들어옴 %d · 나감 %d") % [ins, outs])
	if m.def.has("caretaker") and _bs != null:
		var hurt := Caretaker.damaged(m, _bs)
		lines.append(L.t("상태: %s") % FactorySim.status_text(m.status))
		lines.append(L.t("둘레 %dm 안에서 고칠 곳: %d") % [int(m.def["caretaker"]["radius"]), hurt.size()])
		var lack := Caretaker.missing(m, _bs)
		if not lack.is_empty():
			lines.append(L.t("더 필요한 재료: %s") % _items_text(lack))
	if ControlPanel.has_panel(m):
		ControlPanel.panel(sim, m, lines, actions)
	ControlPanel.about(sim, m, lines)
	if m.def.has("capacity"):
		lines.append(L.t("보관: %d/%d") % [FactorySim._total(m.inputs), int(m.def["capacity"])])
	else:
		if not m.inputs.is_empty():
			lines.append(L.t("입력: %s") % _items_text(m.inputs))
		if not m.outputs.is_empty():
			lines.append(L.t("출력: %s") % _items_text(m.outputs))
	# 꺼내기
	for d: Dictionary in [m.outputs, m.inputs]:
		var keys := d.keys()
		keys.sort()
		for item: String in keys:
			actions.append({"label": L.t("꺼내기 ◀ %s x%d") % [ItemDB.get_display_name(item), int(d[item])], "kind": "take", "item": item})
	# 넣기(가진 것 중 받는 것)
	if inv != null:
		var bag := sim.bag_items_for(m, inv) if m.def.has("capacity") else PackedStringArray()
		if bag.size() > 1 and sim.room_for(m, bag[0]) > 0:
			actions.push_front({"label": L.t("모두 넣기 ▶ 빠른 칸 물건만 남김 (%d종)") % bag.size(), "kind": "insert_all"})
		var seen := {}
		for i in inv.slot_count:
			var s: Variant = inv.get_slot(i)
			if s == null:
				continue
			var item := str(s["id"])
			if seen.has(item):
				continue
			seen[item] = true
			if sim.accepts(m, item) and sim.room_for(m, item) > 0:
				actions.append({"label": L.t("넣기 ▶ %s (가진 것 %d)") % [ItemDB.get_display_name(item), inv.count_item(item)], "kind": "insert", "item": item})
	if m.type != "power_pole" and (not m.def.has("capacity") or m.def.has("caretaker")):
		var turn := {"label": L.t("끄기") if m.enabled else L.t("켜기"), "kind": "toggle"}
		if m.def.has("control"):
			actions.push_front(turn)
		else:
			actions.append(turn)
	return {"title": title, "lines": lines, "actions": actions}


## 기계 창에서 연 목록(제작법, 맡길 기계, 시각, 분류기에서 보낼 것 …). 첫 줄은 돌아가기.
func sub_actions(id: int, key: String, inv: Inventory, tech: TechState = null) -> Array:
	var out: Array = [{"label": L.t("◂ 돌아가기"), "kind": "sub", "sub": key.get_slice("/", 0) if key.contains("/") else ""}]
	if key == "recipes":
		out.append_array(recipe_actions(id, inv, tech))
	elif sim.machines.has(id):
		out.append_array(ControlPanel.sub(sim, sim.machines[id], key))
	return out


## 이 기계에서 고를 수 있는(연구한) 다른 제작법 줄. 가진 재료로 바로 되는 것이 위.
func recipe_actions(id: int, inv: Inventory, tech: TechState = null) -> Array:
	var m: FactorySim.Machine = sim.machines.get(id)
	var ready: Array = []
	var rest: Array = []
	if m == null:
		return ready
	for rid in MachineDB.recipes_for(m.type):
		if rid == m.recipe or (tech != null and not tech.is_unlocked("recipes", rid)):
			continue
		var out: Dictionary = CraftingDB.get_recipe(rid).get("outputs", {})
		var a := {"label": L.t("제작법 바꾸기 → %s  ←  %s") % [CraftingDB.get_display_name(rid), CraftingDB.describe_inputs(rid)], "kind": "recipe", "recipe": rid, "item": str(out.keys()[0]) if not out.is_empty() else ""}
		(ready if inv != null and CraftingDB.has_inputs(inv, rid) else rest).append(a)
	return ready + rest


## 전력망의 배터리: 모은 정도와, 지금대로면 얼마나 버티는지(또는 언제 가득 차는지).
static func _storage_text(net: FactorySim.Network) -> String:
	var text := L.t("모아 둔 전기: %d%%") % roundi(100.0 * net.stored / net.capacity)
	if net.flow < -0.5:
		text += L.t(" · 지금대로면 %s 버팀") % _clock(net.stored / -net.flow)
	elif net.flow > 0.5:
		text += L.t(" · %s 뒤 가득") % _clock((net.capacity - net.stored) / net.flow)
	return text


## 초 → "m:ss"
static func _clock(sec: float) -> String:
	var s := maxi(0, ceili(sec))
	return "%d:%02d" % [s / 60, s % 60]


static func _items_text(d: Dictionary) -> String:
	var parts: PackedStringArray = []
	var keys := d.keys()
	keys.sort()
	for k: String in keys:
		parts.append("%s %d" % [ItemDB.get_display_name(k), int(d[k])])
	return ", ".join(parts) if not parts.is_empty() else "-"


## 보관함 앞에 맡은 갈래를 적는다.
func refresh_sign(id: int) -> void:
	var m := sim.get_machine(id)
	var piece := machine_piece(id)
	if piece != null and StorageNet.is_store(m):
		piece.set_sign("" if m.keeps.is_empty() else ItemGroups.names_text(m.keeps))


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
		ms[str(id)] = sim.machine_state(sim.machines[id])
	var ls: Array = []
	var ids := sim.links.keys()
	ids.sort()
	for lid: int in ids:
		ls.append(sim.link_state(sim.links[lid]))
	return {"machines": ms, "links": ls, "next_link_id": sim.next_link_id}


func load_state(d: Dictionary) -> void:
	_reset_from_pieces()
	var ms: Variant = d.get("machines", {})
	if typeof(ms) == TYPE_DICTIONARY:
		for k: Variant in ms:
			var m: FactorySim.Machine = sim.machines.get(int(str(k)))
			if m != null and typeof(ms[k]) == TYPE_DICTIONARY:
				sim.apply_machine_state(m, ms[k])
				if not m.keeps.is_empty():
					refresh_sign(m.id)
	var ls: Variant = d.get("links", [])
	if typeof(ls) == TYPE_ARRAY:
		for e: Variant in ls:
			if typeof(e) != TYPE_DICTIONARY:
				continue
			var a := machine_piece(int(e.get("from", 0)))
			var b := machine_piece(int(e.get("to", 0)))
			if a == null or b == null or not sim.link_problem(a.piece_id, b.piece_id).is_empty():
				continue
			var lid := create_link(a, b, int(e.get("id", 0)))
			sim.apply_link_items(sim.links[lid], e.get("items", []))
			sim.apply_link_picks(sim.links[lid], e)
	sim.next_link_id = maxi(sim.next_link_id, int(d.get("next_link_id", 1)))
	_wires_dirty = true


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

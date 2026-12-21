## 자동화 장면 연결: 건축 시스템의 기계 부품을 FactorySim에 등록하고 매 물리 프레임 계산을 돌린다.
## 컨베이어 모양, 전선, 상태등, 포탑 사격, 기계 창 정보, 저장을 맡는다.
## 상태를 바꾸는 요청은 GameCommands를 거쳐 들어온다(서버 권한 구조).
class_name FactorySystem
extends Node3D

## 자폭꾼 거리 점수 배율(작을수록 먼저 노림): 2배 거리까지는 자폭꾼 우선
const TURRET_BLOATER_PRIORITY := 0.25
const PERSIST_KEY := "factory"
const PORT_HEIGHT := 0.55
const TURRET_SCAN_SEC := 0.25
const TURRET_SIGHT_MASK := 1 | 16
const PATH_MASK := 1 | 16
const FLASH_SEC := 0.06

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


func _ready() -> void:
	add_to_group("factory_system")
	add_to_group("persist")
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


func _on_piece_removed(id: int, _collapsed: bool) -> void:
	if not sim.machines.has(id):
		return
	var pos: Vector3 = _last_pos.get(id, global_position)
	var contents := detach_machine(id)
	_drop(contents, pos + Vector3.UP * 0.5)


## 기계를 계산에서 빼고 안의 물건(붙은 컨베이어 위 물건 포함)을 돌려준다.
func detach_machine(id: int) -> Dictionary:
	var r := sim.remove_machine(id)
	for lid: int in r["links"]:
		_remove_view(lid)
	_turrets.erase(id)
	_lamp_status.erase(id)
	_fire_on.erase(id)
	_last_pos.erase(id)
	_wires_dirty = true
	return r["contents"]


func _drop(contents: Dictionary, pos: Vector3) -> void:
	var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
	if root == null:
		return
	var i := 0
	for item: String in contents:
		var left := int(contents[item])
		while left > 0:
			var n := mini(left, ItemDB.get_max_stack(item))
			root.spawn(item, n, pos + Vector3(0.3 * (i % 3) - 0.3, 0, 0.3 * (i / 3 % 3) - 0.3))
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


func _physics_process(delta: float) -> void:
	if _wires_dirty:
		_rebuild_wires()
	if sim.machines.is_empty():
		return
	sim.tick(delta, solar_now())
	_update_turrets(delta)
	_update_lamps()
	for lid: int in _views:
		var l: FactorySim.Link = sim.links.get(lid)
		if l != null:
			_views[lid].update_items(l.items)


func _update_lamps() -> void:
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		if _lamp_status.get(id, "?") == m.status:
			continue
		_lamp_status[id] = m.status
		var p := machine_piece(id)
		if p != null:
			p.set_lamp(lamp_color(m.status))
			if m.type == "generator":
				_set_hum(p, m.status == "working")
	for id: int in sim.machines:
		var m: FactorySim.Machine = sim.machines[id]
		if sim.is_burner(m):
			var on := sim.is_burning(m)
			if _fire_on.get(id, not on) != on:
				_fire_on[id] = on
				var p := machine_piece(id)
				if p != null:
					p.set_fire(on)


## 돌아가는 발전기 소음(반복 소리를 기계에 붙여 두고 켜고 끈다).
func _set_hum(p: StructurePiece, on: bool) -> void:
	var hum: AudioStreamPlayer3D = p.get_node_or_null("Hum")
	if hum == null:
		if not on:
			return
		hum = Sfx.loop_at("generator", p)
		hum.name = "Hum"
		hum.position = Vector3(0, 0.8, 0)
	if on and not hum.playing:
		hum.play()
	elif not on and hum.playing:
		hum.stop()


static func lamp_color(status: String) -> Color:
	match status:
		"working", "ready", "listening":
			return Color(0.2, 0.9, 0.3)
		"no_power", "no_fuel", "no_ammo":
			return Color(0.95, 0.2, 0.15)
		"off", "":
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
	return m.pos + Vector3.UP * (h - 0.15 if m.type == "power_pole" else h)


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
		var z: Zombie = st["target"] as Zombie if is_instance_valid(st["target"]) else null
		if z == null or z.is_dead() or not z.is_active():
			st["target"] = null
			continue
		var aim := z.global_position + Vector3.UP * 1.1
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
			Fx.burst("blood", aim, (piece.turret_head.global_position - aim).normalized())
			if piece.muzzle_flash != null:
				piece.muzzle_flash.visible = true
				st["flash"] = FLASH_SEC
			EventBus.noise_emitted.emit(piece.global_position, float(m.def.get("noise", 12.0)))


func _find_target(piece: StructurePiece, range_m: float) -> Zombie:
	var best: Zombie = null
	var max_d := range_m * range_m
	var best_score := INF
	var eye := piece.turret_head.global_position
	for n in get_tree().get_nodes_in_group("zombies"):
		var z := n as Zombie
		if z == null or z.is_dead() or not z.is_active():
			continue
		var aim := z.global_position + Vector3.UP * 1.1
		var d := eye.distance_squared_to(aim)
		if d > max_d:
			continue
		# 자폭꾼을 먼저 쏜다(멀리서 터뜨리면 곁의 좀비까지 다친다)
		var score := d * (TURRET_BLOATER_PRIORITY if z.special_kind() == "explode" else 1.0)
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
	if m.def.has("capacity"):
		return L.t("물건 %d/%d") % [FactorySim._total(m.inputs), int(m.def["capacity"])]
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
	if not m.def.has("capacity") and m.type != "power_pole":
		var st := FactorySim.status_text(m.status)
		if m.def.has("produce") or m.job:
			var total := float(m.def.get("cycle", 0.0)) if m.def.has("produce") else CraftingDB.recipe_time(m.recipe)
			if total > 0.0:
				st += L.t(" · 진행 %d%%") % roundi(clampf(m.progress / total, 0.0, 1.0) * 100.0)
		lines.append(L.t("상태: %s") % st)
	var net := sim.network_of(m)
	if net != null:
		lines.append(L.t("전력망: 공급 %dW / 사용 %dW%s") % [roundi(net.supply), roundi(net.demand), "" if net.satisfaction >= 0.999 else L.t(" (부족 %d%%)") % roundi(net.satisfaction * 100.0)])
	if m.def.has("power_out"):
		lines.append(L.t("발전량: %dW%s") % [int(m.def["power_out"]), L.t(" (햇빛에 따라)") if bool(m.def.get("solar", false)) else ""])
	if m.def.has("power_in"):
		lines.append(L.t("필요 전력: %dW") % int(m.def["power_in"]))
	if m.def.has("fuel"):
		var fuels: PackedStringArray = []
		for f: String in m.def["fuel"]:
			fuels.append(L.t("%s(%d초)") % [ItemDB.get_display_name(f), int(m.def["fuel"][f])])
		lines.append(L.t("연료: %s · 타는 중 %d초 남음") % [", ".join(fuels), ceili(m.fuel_left)])
	if m.def.has("warmth_radius"):
		lines.append(L.t("온기: 불이 타는 동안 반경 %dm 안에서 +%d°C") % [int(m.def["warmth_radius"]), int(m.def.get("warmth_c", 0))])
	if m.def.has("produce"):
		lines.append(L.t("채굴: %d초마다 %s, %d번마다 %s") % [int(m.def["cycle"]), _items_text(m.def["produce"]), int(m.def.get("bonus_every", 0)), _items_text(m.def.get("bonus", {}))])
	if m.def.has("station"):
		var r := CraftingDB.get_recipe(m.recipe)
		lines.append(L.t("제작법: %s ← %s (%d초)") % [CraftingDB.get_display_name(m.recipe), CraftingDB.describe_inputs(m.recipe), int(CraftingDB.recipe_time(m.recipe))])
		if not r.is_empty() and MachineDB.recipes_for(m.type).size() > 1:
			var rs := MachineDB.recipes_for(m.type)
			var at := rs.find(m.recipe)
			for step in range(1, rs.size()):
				var nxt: String = rs[(at + step) % rs.size()]
				if tech == null or tech.is_unlocked("recipes", nxt):
					actions.append({"label": L.t("제작법 바꾸기 → %s") % CraftingDB.get_display_name(nxt), "kind": "recipe", "recipe": nxt})
					break
	if m.def.has("ammo"):
		lines.append(L.t("사거리 %dm · 한 발 피해 %d · 탄약 1개/발") % [int(m.def.get("range", 0)), int(m.def.get("damage", 0))])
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
	if m.type != "power_pole" and not m.def.has("capacity"):
		actions.append({"label": L.t("끄기") if m.enabled else L.t("켜기"), "kind": "toggle"})
	return {"title": title, "lines": lines, "actions": actions}


static func _items_text(d: Dictionary) -> String:
	var parts: PackedStringArray = []
	var keys := d.keys()
	keys.sort()
	for k: String in keys:
		parts.append("%s %d" % [ItemDB.get_display_name(k), int(d[k])])
	return ", ".join(parts) if not parts.is_empty() else "-"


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
	sim.next_link_id = maxi(sim.next_link_id, int(d.get("next_link_id", 1)))
	_wires_dirty = true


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


## pos에서 range_m 안에 이 종류의 기계가 있는가(작업대 근처 연구 등).
func has_machine_near(type: String, pos: Vector3, range_m: float) -> bool:
	for m: FactorySim.Machine in sim.machines.values():
		if m.type == type and m.pos.distance_to(pos) <= range_m:
			return true
	return false

## 플레이어가 지은 건축 부품 하나(토대·벽·바닥·계단·문·가시·자동화 기계).
## 충돌은 StructureDB.solids()로, 겉모습은 등급마다 PieceLook이 만든다.
## 기계의 동작(전력·생산)은 FactorySystem이 맡고, 여기서는 모양·내구도·상태등만 다룬다.
class_name StructurePiece
extends StaticBody3D

const LAYER_STRUCTURE := 16
const LAYER_INTERACT := 2

signal destroyed(piece: StructurePiece)

var piece_id := 0
var type := "wall"
var tier := "wood"
var hp := 1.0
var depth := 1.0  # 토대 깊이
var is_open := false  # 문
var supporters: Array[int] = []
var stability := 1.0  # 안정도 0~1(BuildingSystem이 계산)
var roof_sides := 0  # 지붕 옆 막이(1 왼쪽, 2 오른쪽). 철조망은 얹힌 담의 종류(OuterShapes.WIRE_FIT)
## 꾸미기(DecorDB): 겉면과 칠한 색. 빈 글이면 등급·가구 기본
var finish := ""
var mark := 0  # 간판·액자에 고른 그림(칸 번호)
var swing := 1  # 대문이 열린 쪽: 1 안(-Z), -1 밖
var color := ""
var grounded := false  # 땅에 바로 놓인 기계(토대 없이 섬)
var hit_from: Variant = null  # 마지막으로 때린 쪽(Vector3). 부서질 때 조각이 튀는 방향
## 기계: 상태등, 포탑 머리
var lamp: MeshInstance3D
var turret_head: Node3D
var muzzle_flash: MeshInstance3D
## 모닥불: 불꽃(빛·입자). 켜고 끄는 것은 FactorySystem이 set_fire로.
var fire_light: OmniLight3D
var fire_particles: CPUParticles3D
## 텃밭: 흙(젖으면 어둡게), 작물(자라면 커짐), 거둘 감자. 빗물 받이: 앞쪽 눈금(찬 만큼).
var garden_soil: MeshInstance3D
var garden_plants: Node3D
var garden_harvest: Node3D
var collector_gauge: Node3D
## 풍력 발전기·배터리·전등·자동문 장치의 겉모습
var power_look: PowerLook
## 색을 칠하면 바뀌는 조각(보관함 뚜껑, 침대 담요)과 그 원래 겉면
var _paint_part: MeshInstance3D
var _paint_coat := ""
var _paint_base := Color.WHITE
var _paint_dark := 0.0
var _model_parts: Array[MeshInstance3D] = []
var _shapes: Array[CollisionShape3D] = []
var _meshes: Array[MeshInstance3D] = []
var _closed_xforms: Array[Transform3D] = []
var _solids: Array = []
var _leaves: Array[int] = []  # 외곽 모델 조각마다 문짝 번호(-1 = 안 움직임)
var _part_xforms: Array[Transform3D] = []
var _nav_kept: Dictionary = {}  # 지난번 nav_solids 결과 {at, open, solids, rect}
var _area: Area3D
var _tick_left := 0.0



func setup(p_id: int, p_type: String, p_tier: String, p_depth := 1.0) -> void:
	piece_id = p_id
	type = p_type
	tier = p_tier
	depth = p_depth
	hp = max_hp()
	name = "Piece_%d_%s" % [piece_id, type]


func _ready() -> void:
	add_to_group("structures")
	if has_ladder():
		add_to_group("ladders")
	collision_layer = LAYER_STRUCTURE | (LAYER_INTERACT if is_door() or OuterShapes.is_sign(type) else 0)
	collision_mask = 0
	_build_shapes()
	if StructureDB.piece_class(type) == "spikes":
		_build_spikes()
	if is_machine():
		_build_machine_visual()
		if not color.is_empty():
			_paint_machine()
	_update_look()
	_apply_door()


func _build_shapes() -> void:
	for cs in _shapes:
		cs.queue_free()
	_shapes.clear()
	_closed_xforms.clear()
	_solids = StructureDB.solids(type, depth, roof_sides, tier)
	_nav_kept.clear()
	for s: Dictionary in _solids:
		var cs := PieceShapes.collision_shape(s)
		add_child(cs)
		_shapes.append(cs)
		_closed_xforms.append(cs.transform)
	if is_outer():
		_build_outer()
		return
	if not _meshes.is_empty():
		return
	# 겉모습: 문짝·기계는 덩어리마다, 나머지는 부품 하나로 합친 메시
	var count := _solids.size() if is_door() or is_machine() else 1
	for i in count:
		var mi := MeshInstance3D.new()
		if is_machine():
			mi.mesh = PieceShapes.mesh_of([_solids[i]])
		add_child(mi)
		_meshes.append(mi)


## 외곽 담·대문·철조망·간판인가(만들어 둔 모델을 쓴다).
func is_outer() -> bool:
	return StructureDB.piece_class(type) in ["outer", "wire", "sign"]


func _build_outer() -> void:
	for mi in _meshes:
		mi.queue_free()
	_meshes.clear()
	_leaves.clear()
	_part_xforms.clear()
	for p: Dictionary in OuterShapes.parts(type, tier, roof_sides):
		var mi := MeshInstance3D.new()
		mi.mesh = p["mesh"]
		mi.transform = p["xform"]
		mi.visibility_range_end = float(OuterShapes.VIEW_RANGE.get(StructureDB.piece_class(type), 0.0))
		if type == "wire_top":  # 철사 그림자는 그림자 그림의 점보다 가늘어 보이지 않는데 삼각형만 많이 쓴다
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(mi)
		_meshes.append(mi)
		_leaves.append(p["leaf"])
		_part_xforms.append(p["xform"])


## 이어진 지붕 쪽 옆 막이를 없애거나 다시 세운다.
func set_roof_sides(sides: int) -> void:
	if sides == roof_sides:
		return
	roof_sides = sides
	if is_node_ready():
		_build_shapes()
		_update_look()


func is_door() -> bool:
	return StructureDB.piece_class(type) == "door" or type == "outer_gate"


func has_ladder() -> bool:
	return type == "ladder_hatch"


## 사다리를 타고 내려가는 길이(LadderClimb).
func climb_height() -> float:
	return PieceShapes.H


func is_garage() -> bool:
	return type == "garage_door"


func is_outer_gate() -> bool:
	return type == "outer_gate"


## 차를 탄 채 여닫을 수 있는 넓은 문(차고 문, 대문)인가.
func is_drive_door() -> bool:
	return is_garage() or is_outer_gate()


## 여닫는 소리 이름.
func door_sound() -> String:
	if not is_outer_gate():
		return "door"
	return "gate_%s_%s" % ["metal" if tier == "stone" else "wood", "open" if is_open else "close"]


## 차고 문과 외곽 담·대문은 넓어서 가장 가까운 자리까지의 거리로 손이 닿는지 본다.
func closest_point(p: Vector3) -> Vector3:
	if StructureDB.piece_class(type) in ["outer", "wire"]:
		var l := to_local(p)
		return to_global(Vector3(clampf(l.x, -OuterShapes.W * 0.5, OuterShapes.W * 0.5), clampf(l.y, 0.0, 4.6) if type != "wire_top" else 0.0, 0.0))
	if not is_garage():
		return global_position
	var q := to_local(p)
	return to_global(Vector3(clampf(q.x, -2.7, 2.7), clampf(q.y, 0.0, 4.2), 0.0))


## 대문의 두 문짝이 쓸고 지나갈 자리(to_swing 쪽 문 앞)에 차가 있는가.
func is_sweep_blocked(to_swing: int) -> bool:
	var q := PhysicsShapeQueryParameters3D.new()
	var slab := BoxShape3D.new()
	slab.size = Vector3(OuterShapes.GATE_OPEN, 1.6, 2.2)
	q.shape = slab
	q.transform = global_transform * Transform3D(Basis(), Vector3(0, 1.2, -to_swing * 1.1))
	q.collision_mask = 1 | 2 | 4 | 8
	return get_world_3d().direct_space_state.intersect_shape(q, 16).any(func(r: Dictionary) -> bool: return r["collider"] is Vehicle)


## 해치 구멍에 사람이나 좀비가, 차고 문 밑이나 대문 자리에 차나 누가 있어 닫을 수 없는가.
func is_hole_blocked() -> bool:
	if is_outer_gate() and is_sweep_blocked(swing):
		return true
	if is_drive_door():
		var gate := PhysicsShapeQueryParameters3D.new()
		var slab := BoxShape3D.new()
		slab.size = Vector3(PieceShapes.GARAGE_W - 0.7 if is_garage() else OuterShapes.GATE_OPEN - 0.2, 3.8, 0.3)
		gate.shape = slab
		gate.transform = global_transform * Transform3D(Basis(), Vector3(0, 2.1, 0))
		gate.collision_mask = 1 | 2 | 4 | 8
		return get_world_3d().direct_space_state.intersect_shape(gate, 16).any(func(r: Dictionary) -> bool: return r["collider"] is Vehicle or r["collider"] is Player or r["collider"] is Creature)
	if not has_ladder():
		return false
	var q := PhysicsShapeQueryParameters3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(PieceShapes.HATCH_HOLE - 0.1, 0.5, PieceShapes.HATCH_HOLE - 0.1)
	q.shape = box
	q.transform = global_transform
	q.collision_mask = 4 | 8
	return not get_world_3d().direct_space_state.intersect_shape(q, 1).is_empty()


func max_hp() -> float:
	return StructureDB.max_hp(type, tier)


func display_name() -> String:
	if is_machine():
		return StructureDB.piece_name(type)
	if StructureDB.tiers_for(type).size() == 1:
		return StructureDB.piece_name(type)
	return "%s %s" % [StructureDB.tier_name(tier), StructureDB.piece_name(type)]


func is_machine() -> bool:
	return StructureDB.piece_class(type) == "machine"


func set_tier(new_tier: String) -> void:
	var frac := hp / max_hp() if max_hp() > 0.0 else 1.0
	tier = new_tier
	if not DecorDB.has_finish(finish, tier):
		finish = ""
	hp = max_hp() * frac
	if is_outer() and is_node_ready():  # 담·대문은 등급마다 모양이 다르다
		_build_shapes()
		_apply_door()
		if is_inside_tree():
			EventBus.structure_nav_changed.emit(nav_rect())
	_update_look()


## 겉면과 칠한 색을 바꾼다(맞지 않는 값은 기본으로).
func set_decor(p_finish: String, p_color: String) -> void:
	finish = p_finish if DecorDB.has_finish(p_finish, tier) else ""
	color = p_color if DecorDB.has_color(p_color) and DecorDB.can_paint(self) else ""
	if not is_node_ready():
		return
	if is_machine():
		_paint_machine()
	_update_look()


## 칠할 수 있는 가구: 구운 메시는 그 색으로 구운 것으로, 상자·침대는 조각 색을 바꾼다.
func _paint_machine() -> void:
	HomeLook.repaint(self, MachineDB.size_of(type))
	if _paint_part != null:
		_paint_part.material_override = SurfaceMaterials.coated(_paint_coat, _paint_base if color.is_empty() else DecorDB.color(color).darkened(_paint_dark))


func repair_full() -> void:
	hp = max_hp()
	_update_look()


func repair_by(amount: float) -> void:
	hp = minf(max_hp(), hp + amount)
	_update_look()


## 피해를 받는다. 0이 되면 BuildingSystem이 부순다(destroyed 신호).
func apply_damage(amount: float, from: Variant = null) -> void:
	if hp <= 0.0 or amount <= 0.0:
		return
	hit_from = from
	hp = maxf(0.0, hp - amount)
	_update_look()
	if type == "wire_top":
		Sfx.play("wire_rattle", global_position)
	EventBus.structure_damaged.emit(self, amount)
	if hp <= 0.0:
		destroyed.emit(self)


func _update_look() -> void:
	if _meshes.is_empty():
		return
	# 많이 부서질수록 어둡게
	var dmg := 1.0 - (hp / max_hp() if max_hp() > 0.0 else 1.0)
	if is_machine():
		var c := DecorDB.color(color) if type == "storage" and not color.is_empty() else MachineDB.color_of(type)
		var coat := str(MachineDB.get_def(type).get("coat", "paint"))
		for mi in _meshes:
			mi.material_override = SurfaceMaterials.coated(coat, c.darkened(int(dmg * 4.0) * 0.08))
		return
	if is_outer():
		for mi in _meshes:
			for i in mi.mesh.get_surface_count():
				mi.set_surface_override_material(i, OuterShapes.material(mi.mesh.surface_get_material(i), dmg, mark, color))
		return
	if is_door():
		for i in _meshes.size():
			_meshes[i].mesh = PieceLook.leaf_mesh(_solids[i], tier, "%s%d" % [type, i])
	else:
		_meshes[0].mesh = PieceLook.mesh_for(type, StructureDB.piece_class(type), tier, depth, roof_sides)
	var mats := PieceLook.materials(tier, dmg, 0.15 if is_door() else 0.0, finish, color)
	for mi in _meshes:
		for i in mi.mesh.get_surface_count():
			mi.set_surface_override_material(i, mats[i])


## 간판·액자의 그림을 바꾼다.
func set_mark(m: int) -> void:
	mark = clampi(m, 0, maxi(OuterShapes.marks_for(type).size() - 1, 0))
	if is_node_ready():
		_update_look()


# --- 문 ---

func can_interact() -> bool:
	return is_door() or OuterShapes.is_sign(type) or (type == "garage_frame" and gate() != null) or (is_machine() and type != "power_pole" and not bool(MachineDB.get_def(type).get("decor", false)))


func get_interaction_prompt() -> String:
	if is_machine():
		if bool(MachineDB.get_def(type).get("workbench", false)):
			return L.t("[E] %s · 제작·연구") % display_name()
		if is_bed():
			return L.t("[E] %s · 잠자기") % display_name()
		var fs := get_tree().get_first_node_in_group("factory_system") if is_inside_tree() else null
		var st: String = fs.short_status(piece_id) if fs != null else ""
		if quick_switch():
			return L.t("[E] %s %s · [%s] 설정") % [display_name(), L.t("끄기") if fs.sim.machines[piece_id].enabled else L.t("켜기"), InputSetup.first_key("reload")]
		return "[E] %s%s" % [display_name(), (" · " + st) if not st.is_empty() else ""]
	if type == "garage_frame":
		var g := gate()
		return g.get_interaction_prompt() if g != null else ""
	if OuterShapes.is_sign(type):
		return L.t("[E] %s · 그림 고르기") % display_name()
	if not is_door():
		return ""
	if is_outer_gate():
		return L.t("[E] 대문 %s") % (L.t("닫기") if is_open else L.t("열기"))
	if is_garage():
		return L.t("[E] 차고 문 %s") % (L.t("닫기") if is_open else L.t("열기"))
	return (L.t("[E] 해치 %s") if has_ladder() else L.t("[E] 문 %s")) % (L.t("닫기") if is_open else L.t("열기"))


func interact(player: Node) -> void:
	if is_bed():
		GameCommands.request_sleep(player, self)
		return
	if quick_switch():
		GameCommands.request_machine_toggle(player, self)
		return
	if is_machine():
		GameCommands.request_open_machine(player, self)
		return
	if OuterShapes.is_sign(type):
		if player is Player:
			(player as Player).build.open_sign_menu(self)
		return
	GameCommands.request_toggle_door(player, gate() if type == "garage_frame" else self)


## 기계를 맡긴 전기 스위치인가. 그러면 창을 열지 않고 바로 켜고 끈다(창은 설정 키로).
func quick_switch() -> bool:
	if type != "power_switch" or not is_inside_tree():
		return false
	var fs := get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var m := fs.sim.get_machine(piece_id) if fs != null else null
	return m != null and not m.targets.is_empty()


## 밖에 치는 잠자리(천막)인가. 생존자의 침대로는 쓰지 않는다.
func is_camp() -> bool:
	return is_machine() and MachineDB.get_def(type).has("camp")


## 이 문틀에 달린 차고 문(없으면 null). 열린 문은 머리 위에 누워 있어 문틀을 바라보고 닫는다.
func gate() -> StructurePiece:
	var bs := get_parent() as BuildingSystem
	if type != "garage_frame" or bs == null:
		return null
	for id: int in bs.pieces:
		var p: StructurePiece = bs.pieces[id]
		if p.is_garage() and p.supporters.has(piece_id):
			return p
	return null


## 잠자리에서 일어나 설 자리(월드). 천막은 들머리 앞, 침대는 그 위.
func wake_spot() -> Vector3:
	var sz := MachineDB.size_of(type)
	return global_transform * Vector3(0, 0.5, -sz.z * 0.5 - 0.8) if is_camp() else global_position + Vector3.UP * (sz.y + 0.3)


func is_bed() -> bool:
	return is_machine() and bool(MachineDB.get_def(type).get("bed", false))


## from = 여는 사람의 자리. 대문은 그 사람에게서 먼 쪽으로 열린다(차 앞을 치지 않게).
func set_open(open: bool, from: Variant = null) -> void:
	var before := nav_rect()
	if open and not is_open and from is Vector3:
		swing = swing_from(from)
	is_open = open
	_apply_door()
	if is_inside_tree():
		EventBus.structure_nav_changed.emit(before.merge(nav_rect()))  # 문짝이 떠난 자리까지


func swing_from(who: Vector3) -> int:
	return 1 if to_local(who).z > 0.0 else -1


## 길찾기에서 걸을 수 있는 면(토대·바닥·계단·경사로 윗면)인지. 아니면 좀비가 돌아가는 장애물.
func is_nav_walkable() -> bool:
	return StructureDB.piece_class(type) in ["foundation", "floor", "stairs", "ramp"]


## 길찾기 굽기용 충돌 덩어리들 [{verts(월드), n}](PieceShapes 형식). 문은 열린 모양 그대로.
## 자리와 문 상태가 그대로면 지난번 것을 돌려준다(문 하나만 여닫아도 둘레 기지 전체를 다시 묻기 때문). 받은 쪽에서 고치지 말 것.
func nav_solids() -> Array:
	var base := global_transform if is_inside_tree() else transform
	if not _nav_kept.is_empty() and _nav_kept["at"] == base and _nav_kept["open"] == is_open:
		return _nav_kept["solids"]
	var out := _make_nav_solids(base)
	_nav_kept = {"at": base, "open": is_open, "solids": out, "rect": _rect_of(out)}
	return out


func _make_nav_solids(base: Transform3D) -> Array:
	var out: Array = []
	if bool(MachineDB.get_def(type).get("flat", false)):  # 밟고 지나가는 양탄자
		return out
	if type == "wire_top" or OuterShapes.is_hung(type):  # 담 위와 벽에 걸린 것은 길을 막지 않는다
		return out
	for i in _solids.size():
		var verts: PackedVector3Array = _solids[i]["verts"]
		out.append({"verts": base * (_door_turn(i) * verts), "n": _solids[i]["n"]})
	return out


## 충돌 덩어리들이 차지하는 월드 XZ 범위.
func nav_rect() -> Rect2:
	nav_solids()
	return _nav_kept["rect"]


static func _rect_of(solids: Array) -> Rect2:
	var r := Rect2()
	var first := true
	for s: Dictionary in solids:
		for p: Vector3 in s["verts"]:
			if first:
				r = Rect2(Vector2(p.x, p.z), Vector2.ZERO)
				first = false
			else:
				r = r.expand(Vector2(p.x, p.z))
	return r.grow(0.01)


## i번째 문짝의 열림 회전(경첩 기준). 문이 아니거나 닫혀 있으면 그대로.
func _door_turn(i: int) -> Transform3D:
	if not is_open or not is_door():
		return Transform3D.IDENTITY
	var hinge: Dictionary = PieceShapes.hinges(type, tier, swing)[i]
	var pivot: Vector3 = hinge["pivot"]
	var b := Basis(hinge["axis"], hinge["turn"])
	return Transform3D(b, pivot - b * pivot)


func _apply_door() -> void:
	if not is_door():
		return
	for i in _shapes.size():
		_shapes[i].transform = _door_turn(i) * _closed_xforms[i]
		if not is_outer():
			_meshes[i].transform = _door_turn(i)
	for i in _leaves.size():
		if _leaves[i] >= 0:
			_meshes[i].transform = _door_turn(_leaves[i]) * _part_xforms[i]


# --- 가시 울타리: 닿은 좀비에게 주기적으로 피해, 그만큼 닳는다 ---

func _build_spikes() -> void:
	var def := StructureDB.piece_def(type)
	_area = Area3D.new()
	_area.collision_layer = 0
	_area.collision_mask = 8
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(2.9, 1.2, 1.3)
	cs.shape = box
	cs.position = Vector3(0, 0.6, 0)
	_area.add_child(cs)
	add_child(_area)
	_tick_left = float(def.get("interval", 0.5))
	# 뾰족한 말뚝 모양(보이기만 함)
	var stake := PrismMesh.new()
	stake.size = Vector3(0.18, 0.7, 0.18)
	for i in 6:
		for s: float in [-1.0, 1.0]:
			var mi := MeshInstance3D.new()
			mi.mesh = stake
			mi.transform = Transform3D(Basis(Vector3.RIGHT, s * 0.6), Vector3(-1.0 + i * 0.4, 0.85, s * 0.18))
			add_child(mi)
			_meshes.append(mi)


func _physics_process(delta: float) -> void:
	if _area == null:
		set_physics_process(false)
		return
	_tick_left -= delta
	if _tick_left > 0.0:
		return
	var def := StructureDB.piece_def(type)
	_tick_left = float(def.get("interval", 0.5))
	for b in _area.get_overlapping_bodies():
		if hp <= 0.0:
			return
		if b is Creature and not b.is_dead() and b.is_active():
			b.take_damage(spike_damage())
			apply_damage(float(def.get("wear_per_hit", 5.0)))


## 등급별 가시 피해(철 가시가 더 아프다).
func spike_damage() -> float:
	var def := StructureDB.piece_def(type)
	return float(def.get("damage_by_tier", {}).get(tier, def.get("damage", 10.0)))


# --- 기계 모양(보이기만 함) ---

static var _plain_mats: Dictionary = {}


## 무늬 없는 색 재질(흙·잎·불빛).
static func _flat_mat(c: Color, emissive := false) -> StandardMaterial3D:
	var key := "%s|%s" % [c.to_html(), emissive]
	if not _plain_mats.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.roughness = 0.8
		if emissive:
			m.emission_enabled = true
			m.emission = c
			m.emission_energy_multiplier = 1.5
		_plain_mats[key] = m
	return _plain_mats[key]


## 기계에 덧붙이는 조각. coat = 겉면(SurfaceMaterials.COATS, 빈 글이면 무늬 없는 색).
func _detail(mesh: Mesh, xf: Transform3D, c: Color, parent: Node3D = null, coat := "paint") -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.transform = xf
	mi.material_override = _flat_mat(c) if coat.is_empty() else SurfaceMaterials.coated(coat, c)
	(parent if parent != null else self).add_child(mi)
	return mi


func _paint_with(part: MeshInstance3D, coat: String, base: Color, dark := 0.0) -> void:
	_paint_part = part
	_paint_coat = coat
	_paint_base = base
	_paint_dark = dark


func _build_machine_visual() -> void:
	var sz := MachineDB.size_of(type)
	var dark := Color(0.16, 0.16, 0.17)
	var metal := Color(0.42, 0.45, 0.48)
	var parts := ModelLibrary.machine_parts(type)
	if not parts.is_empty():
		# 모델이 있는 기계(작업대·모닥불): 상자 대신 모델(충돌은 상자 그대로)
		for mi in _meshes:
			mi.visible = false
		for p: Dictionary in parts:
			var mi := MeshInstance3D.new()
			mi.mesh = p["mesh"]
			mi.transform = p["xform"]
			mi.material_override = p.get("material")
			add_child(mi)
			_model_parts.append(mi)
		if MachineDB.bench_level(type) > 1:
			HomeLook.grow_bench(self, sz, MachineDB.bench_level(type))
		elif type == "campfire":
			_build_fire(Vector3(0, sz.y * 0.6, 0), Vector3(0, sz.y + 0.5, 0))
		elif type == "rain_collector":
			_build_collector(sz)
		return
	if HomeLook.build(self, type, sz):
		for mi in _meshes:
			mi.visible = false
		if type == "fireplace":
			_build_fire(Vector3(0, 0.3, -0.16), Vector3(0, 0.6, -0.75))
			fire_particles.emission_sphere_radius = 0.2
		return
	power_look = PowerLook.make(type, sz)
	if power_look != null:
		for mi in _meshes:
			mi.visible = false
		add_child(power_look)
		if grounded:
			var base := BoxMesh.new()
			base.size = Vector3(maxf(sz.x, 0.24) + 0.04, 0.6, maxf(sz.z, 0.24) + 0.04)
			_detail(base, Transform3D(Basis(), Vector3(0, -0.29, 0)), dark)
		return
	if grounded:
		# 땅에 놓인 기계: 경사진 곳에서 바닥 틈이 보이지 않게 받침을 땅속까지
		var foot := BoxMesh.new()
		foot.size = Vector3(sz.x * 0.96, 0.7, sz.z * 0.96)
		_detail(foot, Transform3D(Basis(), Vector3(0, -0.3, 0)), dark)
	if type in ["generator", "drill", "smelter", "assembler"]:
		_detail(_frame_mesh(sz), Transform3D.IDENTITY, Color(0.2, 0.21, 0.21))
	match type:
		"generator":
			var pipe := CylinderMesh.new()
			pipe.radial_segments = 10
			pipe.rings = 1
			pipe.top_radius = 0.09
			pipe.bottom_radius = 0.09
			pipe.height = 0.7
			_detail(pipe, Transform3D(Basis(), Vector3(sz.x * 0.3, sz.y + 0.35, 0)), dark)
			var grill := BoxMesh.new()
			grill.size = Vector3(sz.x * 0.5, sz.y * 0.4, 0.04)
			_detail(grill, Transform3D(Basis(), Vector3(-sz.x * 0.15, sz.y * 0.5, sz.z * 0.5 + 0.02)), dark)
		"solar_panel":
			var cells := BoxMesh.new()
			cells.size = Vector3(sz.x * 0.94, 0.02, sz.z * 0.94)
			_detail(cells, Transform3D(Basis(), Vector3(0, sz.y + 0.005, 0)), Color(0.08, 0.13, 0.25), null, "")
		"power_pole":
			var bar := BoxMesh.new()
			bar.size = Vector3(1.2, 0.12, 0.12)
			_detail(bar, Transform3D(Basis(), Vector3(0, sz.y - 0.3, 0)), Color(0.35, 0.26, 0.17), null, "timber")
			var ins := CylinderMesh.new()
			ins.radial_segments = 10
			ins.rings = 1
			ins.top_radius = 0.05
			ins.bottom_radius = 0.07
			ins.height = 0.16
			for x: float in [-0.5, 0.5]:
				_detail(ins, Transform3D(Basis(), Vector3(x, sz.y - 0.16, 0)), Color(0.75, 0.75, 0.7))
		"drill":
			var bit := CylinderMesh.new()
			bit.radial_segments = 10
			bit.rings = 1
			bit.top_radius = 0.22
			bit.bottom_radius = 0.04
			bit.height = 0.9
			_detail(bit, Transform3D(Basis(), Vector3(0, -0.2, 0)), metal)
			var tower := BoxMesh.new()
			tower.size = Vector3(0.35, 1.0, 0.35)
			_detail(tower, Transform3D(Basis(), Vector3(0, sz.y + 0.5, 0)), Color(0.55, 0.44, 0.15))
		"furnace":
			_build_furnace(sz)
		"smelter":
			var chim := CylinderMesh.new()
			chim.radial_segments = 10
			chim.rings = 1
			chim.top_radius = 0.16
			chim.bottom_radius = 0.22
			chim.height = 1.0
			_detail(chim, Transform3D(Basis(), Vector3(-sz.x * 0.25, sz.y + 0.5, -sz.z * 0.25)), Color(0.35, 0.3, 0.27))
			var mouth := BoxMesh.new()
			mouth.size = Vector3(0.6, 0.45, 0.04)
			_detail(mouth, Transform3D(Basis(), Vector3(0, 0.6, sz.z * 0.5 + 0.02)), Color(0.9, 0.45, 0.1), null, "")
		"assembler":
			var top := BoxMesh.new()
			top.size = Vector3(sz.x * 0.6, 0.4, sz.z * 0.6)
			_detail(top, Transform3D(Basis(), Vector3(0, sz.y + 0.2, 0)), metal)
		"radio":
			# 무전기: 앞면(-Z, 지을 때 플레이어 쪽) 계기판, 뒤쪽 안테나 기둥과 꼭대기 붉은 등
			var panel := BoxMesh.new()
			panel.size = Vector3(sz.x * 0.8, sz.y * 0.45, 0.04)
			_detail(panel, Transform3D(Basis(), Vector3(0, sz.y * 0.6, -sz.z * 0.5 - 0.02)), Color(0.12, 0.16, 0.14))
			var dial := CylinderMesh.new()
			dial.radial_segments = 10
			dial.rings = 1
			dial.top_radius = 0.07
			dial.bottom_radius = 0.07
			dial.height = 0.05
			for x: float in [-0.25, 0.0, 0.25]:
				_detail(dial, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(x, sz.y * 0.6, -sz.z * 0.5 - 0.05)), Color(0.75, 0.72, 0.6))
			var mast := CylinderMesh.new()
			mast.radial_segments = 8
			mast.rings = 1
			mast.top_radius = 0.025
			mast.bottom_radius = 0.05
			mast.height = 2.6
			_detail(mast, Transform3D(Basis(), Vector3(sz.x * 0.35, sz.y + 1.3, sz.z * 0.3)), metal)
			var bar := BoxMesh.new()
			bar.size = Vector3(0.7, 0.04, 0.04)
			_detail(bar, Transform3D(Basis(), Vector3(sz.x * 0.35, sz.y + 2.0, sz.z * 0.3)), metal)
			var beacon := SphereMesh.new()
			beacon.radial_segments = 8
			beacon.rings = 4
			beacon.radius = 0.07
			beacon.height = 0.14
			var bmi := _detail(beacon, Transform3D(Basis(), Vector3(sz.x * 0.35, sz.y + 2.65, sz.z * 0.3)), Color(1.0, 0.2, 0.15))
			bmi.material_override = _flat_mat(Color(1.0, 0.2, 0.15), true)
			bmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		"garden":
			_build_garden(sz)
		"bed":
			_build_bed(sz)
		"storage":
			var lid := BoxMesh.new()
			lid.size = Vector3(sz.x + 0.04, 0.08, sz.z + 0.04)
			_paint_with(_detail(lid, Transform3D(Basis(), Vector3(0, sz.y - 0.1, 0)), Color(0.35, 0.25, 0.15), null, "timber"), "timber", Color(0.35, 0.25, 0.15), 0.4)
		"caretaker":
			_build_cabinet(sz)
		"turret":
			turret_head = Node3D.new()
			turret_head.name = "Head"
			turret_head.position = Vector3(0, sz.y + 0.2, 0)
			add_child(turret_head)
			var hb := BoxMesh.new()
			hb.size = Vector3(0.55, 0.38, 0.6)
			_detail(hb, Transform3D.IDENTITY, Color(0.3, 0.33, 0.36), turret_head)
			var barrel := CylinderMesh.new()
			barrel.radial_segments = 10
			barrel.rings = 1
			barrel.top_radius = 0.05
			barrel.bottom_radius = 0.06
			barrel.height = 0.8
			_detail(barrel, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 0.03, -0.65)), dark, turret_head)
			var flash := SphereMesh.new()
			flash.radial_segments = 8
			flash.rings = 4
			flash.radius = 0.14
			flash.height = 0.28
			muzzle_flash = MeshInstance3D.new()
			muzzle_flash.mesh = flash
			muzzle_flash.position = Vector3(0, 0.03, -1.1)
			muzzle_flash.material_override = _flat_mat(Color(1.0, 0.8, 0.3), true)
			muzzle_flash.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			muzzle_flash.visible = false
			turret_head.add_child(muzzle_flash)
	if type != "power_pole" and type != "bed":
		var top_y := sz.y + 0.07 if type != "turret" else sz.y * 0.6
		var at := Vector3(sz.x * 0.35, top_y, sz.z * 0.5 + 0.03) if type != "solar_panel" else Vector3(0.0, 0.6, 0.16)
		if type == "furnace":
			at = Vector3(0.0, 0.73, -0.71)  # 아궁이 위
		add_lamp(at)


## 보관함 앞면 글씨의 자리: [높이 비율, 앞으로 띄우는 거리(m)]
const SIGN_AT := {"storage": [0.55, 0.012], "storage_big": [0.9, 0.012], "shelf": [0.97, 0.0]}
const SIGN_VIEW := 14.0
var _sign: Label3D


## 앞면(-Z)에 글씨를 적는다. 빈 글이면 지운다.
func set_sign(text: String) -> void:
	if text.is_empty():
		if _sign != null:
			_sign.queue_free()
			_sign = null
		return
	if _sign == null:
		var sz := MachineDB.size_of(type)
		var at: Array = SIGN_AT.get(type, [0.6, 0.03])
		_sign = Label3D.new()
		_sign.name = "Sign"
		_sign.font_size = 48
		_sign.pixel_size = 0.13 / 48.0
		_sign.outline_size = 12
		_sign.modulate = Color(0.96, 0.93, 0.84)
		_sign.outline_modulate = Color(0.08, 0.07, 0.06, 0.85)
		_sign.double_sided = false
		_sign.shaded = true
		_sign.position = Vector3(0, sz.y * float(at[0]), -sz.z * 0.5 - float(at[1]))
		_sign.rotation.y = PI
		_sign.visibility_range_end = SIGN_VIEW
		add_child(_sign)
	_sign.text = text


## 상태등을 단다.
func add_lamp(at: Vector3) -> void:
	var lm := BoxMesh.new()
	lm.size = Vector3(0.14, 0.14, 0.06)
	lamp = MeshInstance3D.new()
	lamp.mesh = lm
	lamp.position = at
	lamp.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(lamp)
	set_lamp(Color(0.3, 0.3, 0.3))


static var _frames: Dictionary = {}  # 크기 -> 메시


## 큰 기계의 철제 틀: 모서리 기둥과 가로대, 옆면 가운데 보강대와 볼트, 뒷면 환기 살.
static func _frame_mesh(sz: Vector3) -> ArrayMesh:
	if _frames.has(sz):
		return _frames[sz]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var put := func(size: Vector3, at: Vector3) -> void:
		var b := BoxMesh.new()
		b.size = size
		st.append_from(b, 0, Transform3D(Basis(), at))
	var h := sz * 0.5
	const BAR := 0.08
	for x: float in [-1.0, 1.0]:
		for z: float in [-1.0, 1.0]:
			put.call(Vector3(BAR, sz.y + 0.04, BAR), Vector3(x * h.x, h.y, z * h.z))
	for y: float in [0.04, sz.y - 0.01]:
		for s: float in [-1.0, 1.0]:
			put.call(Vector3(sz.x, BAR, BAR), Vector3(0, y, s * h.z))
			put.call(Vector3(BAR, BAR, sz.z), Vector3(s * h.x, y, 0))
	for s: float in [-1.0, 1.0]:
		put.call(Vector3(0.03, 0.06, sz.z), Vector3(s * (h.x + 0.012), sz.y * 0.55, 0))
		for i in 5:
			put.call(Vector3(0.025, 0.025, 0.025), Vector3(s * (h.x + 0.035), sz.y * 0.55, (i / 4.0 - 0.5) * sz.z * 0.86))
	for i in 6:
		put.call(Vector3(sz.x * 0.5, 0.025, 0.05), Vector3(0, sz.y * (0.3 + i * 0.075), -h.z - 0.015))
	st.index()
	_frames[sz] = st.commit()
	return _frames[sz]


## 기지 관리함: 문 두 짝 달린 장, 위에 얹은 선반과 앞에 걸린 망치.
func _build_cabinet(sz: Vector3) -> void:
	var wood := Color(0.52, 0.38, 0.23)
	var steel := Color(0.55, 0.6, 0.63)
	for x: float in [-1.0, 1.0]:
		var leaf := BoxMesh.new()
		leaf.size = Vector3(sz.x * 0.46, sz.y * 0.8, 0.04)
		_detail(leaf, Transform3D(Basis(), Vector3(x * sz.x * 0.24, sz.y * 0.5, -sz.z * 0.5 - 0.02)), wood, null, "timber")
		var knob := BoxMesh.new()
		knob.size = Vector3(0.03, 0.16, 0.04)
		_detail(knob, Transform3D(Basis(), Vector3(x * 0.05, sz.y * 0.5, -sz.z * 0.5 - 0.05)), steel)
	var top := BoxMesh.new()
	top.size = Vector3(sz.x + 0.1, 0.06, sz.z + 0.1)
	_detail(top, Transform3D(Basis(), Vector3(0, sz.y + 0.03, 0)), wood.darkened(0.3), null, "timber")
	var tilt := Basis(Vector3.BACK, 0.6)
	var at := Vector3(-sz.x * 0.24, sz.y * 0.68, -sz.z * 0.5 - 0.06)
	var handle := BoxMesh.new()
	handle.size = Vector3(0.035, 0.34, 0.03)
	_detail(handle, Transform3D(tilt, at), Color(0.72, 0.55, 0.33), null, "timber")
	var head := BoxMesh.new()
	head.size = Vector3(0.18, 0.07, 0.05)
	_detail(head, Transform3D(tilt, at + tilt * Vector3(0, 0.17, 0)), steel)
	for i in 3:  # 위에 쌓아 둔 판자
		var plank := BoxMesh.new()
		plank.size = Vector3(sz.x * 0.8, 0.05, 0.14)
		_detail(plank, Transform3D(Basis(Vector3.UP, 0.05 * (i - 1)), Vector3(0, sz.y + 0.085 + i * 0.05, 0.02 * i)), Color(0.66, 0.5, 0.31), null, "timber")


## 침대: 나무 틀(기본 상자) 위에 매트리스·베개·담요, 머리 쪽(+Z) 머리판.
func _build_bed(sz: Vector3) -> void:
	var mat := BoxMesh.new()
	mat.size = Vector3(sz.x * 0.9, 0.16, sz.z * 0.92)
	_detail(mat, Transform3D(Basis(), Vector3(0, sz.y + 0.08, 0)), Color(0.86, 0.84, 0.78), null, "cloth")
	var blanket := BoxMesh.new()
	blanket.size = Vector3(sz.x * 0.94, 0.06, sz.z * 0.55)
	_paint_with(_detail(blanket, Transform3D(Basis(), Vector3(0, sz.y + 0.18, -sz.z * 0.2)), Color(0.36, 0.42, 0.3), null, "cloth"), "cloth", Color(0.36, 0.42, 0.3))
	var pillow := BoxMesh.new()
	pillow.size = Vector3(sz.x * 0.6, 0.1, 0.32)
	_detail(pillow, Transform3D(Basis(), Vector3(0, sz.y + 0.21, sz.z * 0.36)), Color(0.93, 0.92, 0.88), null, "cloth")
	var head := BoxMesh.new()
	head.size = Vector3(sz.x, 0.55, 0.08)
	_detail(head, Transform3D(Basis(), Vector3(0, sz.y + 0.2, sz.z * 0.5 - 0.04)), Color(0.36, 0.25, 0.15), null, "timber")


const SOIL_DRY := Color(0.47, 0.35, 0.23)
const SOIL_WET := Color(0.22, 0.15, 0.1)
const GARDEN_PLANT_SPOTS := [Vector2(-0.55, -0.45), Vector2(0.0, -0.45), Vector2(0.55, -0.45), Vector2(-0.55, 0.45), Vector2(0.0, 0.45), Vector2(0.55, 0.45)]


## 텃밭: 나무 테두리 + 흙 + 작물 6포기(잎 3장씩) + 거둘 감자 4개.
func _build_garden(sz: Vector3) -> void:
	var rim := BoxMesh.new()
	rim.size = Vector3(sz.x, 0.1, 0.1)
	var rim_c := Color(0.36, 0.25, 0.15)
	for zs: float in [-1.0, 1.0]:
		_detail(rim, Transform3D(Basis(), Vector3(0, sz.y + 0.03, zs * (sz.z * 0.5 - 0.05))), rim_c, null, "timber")
		_detail(rim, Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(zs * (sz.x * 0.5 - 0.05), sz.y + 0.03, 0)), rim_c, null, "timber")
	var soil := BoxMesh.new()
	soil.size = Vector3(sz.x - 0.2, 0.04, sz.z - 0.2)
	garden_soil = _detail(soil, Transform3D(Basis(), Vector3(0, sz.y + 0.005, 0)), SOIL_DRY, null, "")
	garden_soil.name = "Soil"
	garden_plants = Node3D.new()
	garden_plants.name = "Plants"
	garden_plants.visible = false
	add_child(garden_plants)
	# 잎: 얇고 넓은 판 5장이 바깥으로 벌어진 포기(감자 잎처럼)
	var leaf := BoxMesh.new()
	leaf.size = Vector3(0.16, 0.3, 0.025)
	var stem := BoxMesh.new()
	stem.size = Vector3(0.04, 0.2, 0.04)
	for i in GARDEN_PLANT_SPOTS.size():
		var spot: Vector2 = GARDEN_PLANT_SPOTS[i]
		var plant := Node3D.new()
		plant.name = "Plant%d" % i
		plant.position = Vector3(spot.x, sz.y + 0.02, spot.y)
		garden_plants.add_child(plant)
		_detail(stem, Transform3D(Basis(), Vector3(0, 0.1, 0)), Color(0.27, 0.45, 0.18), plant, "")
		for k in 5:
			var b := Basis(Vector3.UP, k * TAU / 5.0 + i * 0.9) * Basis(Vector3.RIGHT, 0.75)
			_detail(leaf, Transform3D(b, Vector3(0, 0.06, 0) + b * Vector3(0, 0.15, 0)), Color(0.33, 0.6, 0.22) if k % 2 == 0 else Color(0.28, 0.53, 0.19), plant, "")
	garden_harvest = Node3D.new()
	garden_harvest.name = "Harvest"
	garden_harvest.visible = false
	add_child(garden_harvest)
	var tuber := SphereMesh.new()
	tuber.radial_segments = 8
	tuber.rings = 4
	tuber.radius = 0.07
	tuber.height = 0.11
	for j in 4:
		_detail(tuber, Transform3D(Basis(), Vector3(-0.75 + 0.13 * j, sz.y + 0.07, -0.78 + 0.05 * (j % 2))), Color(0.69, 0.55, 0.34), garden_harvest, "")
	set_garden_look(0.0, false, false, 0)


## 텃밭 모습: frac = 자란 정도 0~1, planted = 심겨 있음, wet = 물기 있음, ready = 거둘 수 있는 개수.
func set_garden_look(frac: float, planted: bool, wet: bool, ready: int) -> void:
	if garden_plants == null:
		return
	garden_plants.visible = planted
	var s := lerpf(0.25, 1.0, clampf(frac, 0.0, 1.0))
	for plant: Node3D in garden_plants.get_children():
		plant.scale = Vector3(s, s, s)
	garden_soil.material_override = _flat_mat(SOIL_WET if wet else SOIL_DRY)
	garden_harvest.visible = ready > 0


## 빗물 받이: 통 위 깔때기와 수면, 앞쪽(-Z) 눈금.
func _build_collector(sz: Vector3) -> void:
	var funnel := CylinderMesh.new()
	funnel.radial_segments = 12
	funnel.rings = 1
	funnel.top_radius = 0.48
	funnel.bottom_radius = 0.26
	funnel.height = 0.22
	funnel.cap_top = false
	funnel.cap_bottom = false
	var fmi := _detail(funnel, Transform3D(Basis(), Vector3(0, sz.y + 0.1, 0)), Color(0.33, 0.37, 0.4))
	var fm := StandardMaterial3D.new()
	fm.albedo_color = Color(0.33, 0.37, 0.4)
	fm.roughness = 0.6
	fm.metallic = 0.4
	fm.cull_mode = BaseMaterial3D.CULL_DISABLED
	fmi.material_override = fm
	var water := CylinderMesh.new()
	water.radial_segments = 12
	water.rings = 1
	water.top_radius = 0.3
	water.bottom_radius = 0.3
	water.height = 0.02
	_detail(water, Transform3D(Basis(), Vector3(0, sz.y + 0.02, 0)), Color(0.18, 0.27, 0.32), null, "")
	var back := BoxMesh.new()
	back.size = Vector3(0.1, 0.72, 0.02)
	_detail(back, Transform3D(Basis(), Vector3(0, sz.y * 0.5, -sz.z * 0.5 + 0.01)), Color(0.12, 0.12, 0.12))
	collector_gauge = Node3D.new()
	collector_gauge.name = "Gauge"
	collector_gauge.position = Vector3(0, sz.y * 0.5 - 0.34, -sz.z * 0.5 - 0.005)
	add_child(collector_gauge)
	var fill := BoxMesh.new()
	fill.size = Vector3(0.06, 0.68, 0.02)
	var gmi := _detail(fill, Transform3D(Basis(), Vector3(0, 0.34, 0)), Color(0.25, 0.6, 0.95), collector_gauge)
	gmi.material_override = _flat_mat(Color(0.25, 0.6, 0.95), true)
	set_collector_fill(0.0)


## 빗물 받이가 찬 정도(0~1)를 앞쪽 눈금 높이로.
func set_collector_fill(fill: float) -> void:
	if collector_gauge == null:
		return
	var f := clampf(fill, 0.0, 1.0)
	collector_gauge.visible = f > 0.0
	collector_gauge.scale = Vector3(1, maxf(0.02, f), 1)


## 돌 화로: 아래가 넓은 팔각 돌 몸통, 앞(-Z) 아궁이, 테두리와 굴뚝. 충돌은 상자 그대로.
func _build_furnace(sz: Vector3) -> void:
	for mi in _meshes:
		mi.visible = false
	var stone := SurfaceMaterials.get_material("stone_wall", 0.12)
	var trim := SurfaceMaterials.get_material("stone_trim", 0.2)
	var turn := Basis(Vector3.UP, PI / 8.0)
	# [윗반지름, 밑반지름, 높이, 가운데 높이, 재질]
	for r: Array in [[0.74, 0.76, 0.5, -0.03, trim], [0.5, 0.72, 0.95, 0.68, stone], [0.56, 0.56, 0.12, 1.2, trim], [0.2, 0.34, 0.45, 1.46, stone]]:
		var ring := CylinderMesh.new()
		ring.radial_segments = 8
		ring.rings = 1
		ring.top_radius = r[0]
		ring.bottom_radius = r[1]
		ring.height = r[2]
		_detail(ring, Transform3D(turn, Vector3(0, r[3], 0)), Color.WHITE).material_override = r[4]
	var frame := BoxMesh.new()
	frame.size = Vector3(0.66, 0.56, 0.16)
	_detail(frame, Transform3D(Basis(), Vector3(0, 0.5, -0.62)), Color.WHITE).material_override = trim
	var hole := BoxMesh.new()
	hole.size = Vector3(0.44, 0.36, 0.02)
	_detail(hole, Transform3D(Basis(), Vector3(0, 0.46, -0.705)), Color(0.05, 0.045, 0.04))
	_build_fire(Vector3(0, 0.36, -0.74), Vector3(0, 0.6, -1.0))
	fire_particles.emission_sphere_radius = 0.11
	fire_particles.scale_amount_max = 1.0


## 불꽃과 불빛. flame_at = 불꽃 자리, light_at = 빛 자리(부품 기준).
func _build_fire(flame_at: Vector3, light_at: Vector3) -> void:
	fire_light = OmniLight3D.new()
	fire_light.name = "FireLight"
	fire_light.light_color = Color(1.0, 0.6, 0.25)
	fire_light.light_energy = 1.6
	fire_light.omni_range = 7.0
	fire_light.shadow_enabled = false
	fire_light.position = light_at
	fire_light.visible = false
	add_child(fire_light)
	fire_particles = CPUParticles3D.new()
	fire_particles.name = "Flames"
	fire_particles.amount = 24
	fire_particles.lifetime = 0.6
	fire_particles.direction = Vector3.UP
	fire_particles.spread = 10.0
	fire_particles.gravity = Vector3(0, 1.0, 0)
	fire_particles.initial_velocity_min = 0.3
	fire_particles.initial_velocity_max = 0.6
	fire_particles.emission_shape = CPUParticles3D.EMISSION_SHAPE_SPHERE
	fire_particles.emission_sphere_radius = 0.16
	fire_particles.scale_amount_min = 0.8
	fire_particles.scale_amount_max = 1.4
	var taper := Curve.new()  # 위로 갈수록 작아지는 불꽃
	taper.add_point(Vector2(0.0, 1.0))
	taper.add_point(Vector2(1.0, 0.25))
	fire_particles.scale_amount_curve = taper
	var ramp := Gradient.new()
	ramp.set_color(0, Color(1.0, 0.85, 0.35, 1.0))
	ramp.set_color(1, Color(0.9, 0.2, 0.05, 0.0))
	fire_particles.color_ramp = ramp
	var fm := BoxMesh.new()
	fm.size = Vector3(0.12, 0.12, 0.12)
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.vertex_color_use_as_albedo = true
	mat.vertex_color_is_srgb = true  # 색 띠는 sRGB 값(없으면 하얗게 바래 보임)
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.disable_fog = true
	fm.material = mat
	fire_particles.mesh = fm
	fire_particles.position = flame_at
	fire_particles.emitting = false
	fire_particles.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(fire_particles)


func set_fire(on: bool) -> void:
	if fire_light != null:
		fire_light.visible = on
		fire_particles.emitting = on


func is_fire_on() -> bool:
	return fire_light != null and fire_light.visible


## 상태등 색(초록 작동, 노랑 대기, 빨강 전력·연료 없음, 회색 꺼짐).
func set_lamp(c: Color) -> void:
	if lamp != null:
		lamp.material_override = _flat_mat(c, true)


# --- 저장 ---

func save_state() -> Dictionary:
	var xf := global_transform
	var out := {
		"id": piece_id, "type": type, "tier": tier, "hp": hp, "depth": depth, "open": is_open, "grounded": grounded,
		"basis": [xf.basis.x.x, xf.basis.x.y, xf.basis.x.z, xf.basis.y.x, xf.basis.y.y, xf.basis.y.z, xf.basis.z.x, xf.basis.z.y, xf.basis.z.z],
		"origin": [xf.origin.x, xf.origin.y, xf.origin.z],
	}
	if not finish.is_empty():
		out["finish"] = finish
	if not color.is_empty():
		out["color"] = color
	if mark > 0:
		out["mark"] = mark
	if swing < 0:
		out["swing"] = swing
	return out


static func xform_from_state(d: Dictionary) -> Transform3D:
	var b: Array = d.get("basis", [1, 0, 0, 0, 1, 0, 0, 0, 1])
	var o: Array = d.get("origin", [0, 0, 0])
	if b.size() != 9 or o.size() != 3:
		return Transform3D.IDENTITY
	var basis := Basis(Vector3(b[0], b[1], b[2]), Vector3(b[3], b[4], b[5]), Vector3(b[6], b[7], b[8]))
	return Transform3D(basis.orthonormalized(), Vector3(o[0], o[1], o[2]))

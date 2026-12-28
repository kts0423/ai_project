## 플레이어가 지은 건축 부품 하나(토대·벽·바닥·계단·문·가시·자동화 기계).
## 충돌은 StructureDB.solids()로, 겉모습은 등급마다 PieceLook이 만든다.
## 기계의 동작(전력·생산)은 FactorySystem이 맡고, 여기서는 모양·내구도·상태등만 다룬다.
class_name StructurePiece
extends StaticBody3D

const LAYER_STRUCTURE := 16
const LAYER_INTERACT := 2

signal destroyed(piece: StructurePiece)

var fittings := PieceFittings.new(self)  ## 달린 것의 겉모습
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
var collector_gauge: Node3D
## 풍력 발전기·배터리·전등·자동문 장치의 겉모습
var power_look: PowerLook
## 색을 칠하면 바뀌는 조각(보관함 뚜껑, 침대 담요)과 그 원래 겉면
var _paint_part: MeshInstance3D
var _paint_coat := ""
var _paint_base := Color.WHITE
var _paint_dark := 0.0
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
		fittings.build_machine_visual()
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
		SurfaceMat.scatter(mi, global_position)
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


## 함께 하는 사람들에게 알릴 것이 바뀌었다(등급·내구도·문·꾸미기·자리).
func tell_changed() -> void:
	if is_inside_tree():
		Net.world.note(NetWorld.PIECES, piece_id)


func set_tier(new_tier: String) -> void:
	tell_changed()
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
	tell_changed()
	if is_machine():
		_paint_machine()
	_update_look()


## 칠할 수 있는 가구: 구운 메시는 그 색으로 구운 것으로, 상자·침대는 조각 색을 바꾼다.
func _paint_machine() -> void:
	HomeLook.repaint(self, MachineDB.size_of(type))
	if _paint_part != null:
		_paint_part.material_override = SurfaceMaterials.coated(_paint_coat, _paint_base if color.is_empty() else DecorDB.color(color).darkened(_paint_dark))


func repair_full() -> void:
	tell_changed()
	hp = max_hp()
	_update_look()


func repair_by(amount: float) -> void:
	tell_changed()
	hp = minf(max_hp(), hp + amount)
	_update_look()


## 피해를 받는다. 0이 되면 BuildingSystem이 부순다(destroyed 신호).
func apply_damage(amount: float, from: Variant = null) -> void:
	if hp <= 0.0 or amount <= 0.0 or Net.is_guest():
		return
	tell_changed()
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
	tell_changed()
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
		var st: String = fs.panel.short_status(piece_id) if fs != null else ""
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
		GameCommands.rest.request_sleep(player, self)
		return
	if quick_switch():
		GameCommands.machines.request_machine_toggle(player, self)
		return
	if is_machine():
		GameCommands.machines.request_open_machine(player, self)
		return
	if OuterShapes.is_sign(type):
		if player is Player:
			(player as Player).build.open_sign_menu(self)
		return
	GameCommands.build.request_toggle_door(player, gate() if type == "garage_frame" else self)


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
	tell_changed()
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
	if _tick_left > 0.0 or Net.is_guest():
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


## 손님: 방장이 보낸 상태(save_state)를 따른다. 종류는 같다.
func follow(d: Dictionary) -> void:
	var xf := xform_from_state(d)
	if not xf.is_equal_approx(global_transform):
		var before := nav_rect()
		global_transform = xf
		EventBus.structure_nav_changed.emit(before.merge(nav_rect()))
	if str(d["tier"]) != tier:
		set_tier(str(d["tier"]))
	hp = clampf(float(d.get("hp", hp)), 0.1, max_hp())
	if str(d.get("finish", "")) != finish or str(d.get("color", "")) != color:
		set_decor(str(d.get("finish", "")), str(d.get("color", "")))
	else:
		_update_look()
	if int(d.get("mark", 0)) != mark:
		set_mark(int(d.get("mark", 0)))
	swing = -1 if int(d.get("swing", 1)) < 0 else 1
	if bool(d.get("open", false)) != is_open:
		set_open(not is_open)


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

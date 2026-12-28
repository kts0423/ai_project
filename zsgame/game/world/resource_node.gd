## 채집 가능한 자원(나무·바위·광맥·고철 더미·덤불). 다 캐면 사라졌다가 시간이 지나면 다시 생긴다.
## 수치는 data/harvest.json(HarvestDB). 휘둘러 캐는 대상은 치는 동안 약점 표시가 생기고, 맞힐수록 더 얻는다.
class_name ResourceNode
extends StaticBody3D

signal remaining_changed(node: ResourceNode)
## 다 베어 쓰러진다(dir = 쓰러질 방향, 수평 단위 벡터). 불러오기로 비게 될 때는 나오지 않는다.
signal felled(node: ResourceNode, dir: Vector3)
## 약점 표시가 생기거나 옮겨졌다.
signal weak_moved(node: ResourceNode)

@export var node_id := ""
@export_enum("tree", "rock", "iron", "sulfur", "iron_rich", "copper", "scrap", "bush", "barrel", "potato_plant", "tree_snow", "palm", "dead_tree", "cactus", "dry_bush") var kind := "tree"
## true면 모양을 스스로 만들지 않는다(청크가 MultiMesh로 한꺼번에 그림).
@export var external_visual := false
## 크기 배율(청크가 모양과 같은 배율을 줘서 충돌 크기가 보이는 크기와 맞게 한다).
@export var size_scale := 1.0

## 다 캘수록 줄어드는 바위·광맥의 가장 작은 크기
const MIN_STAGE_SCALE := 0.55
## 약점 표시 높이(나무)
const WEAK_HEIGHT := [0.95, 1.7]

var item_id := ""
var capacity := 1
var respawn_seconds := 300.0
var remaining := 0
var respawn_left := 0.0
## 약점: 표시 위치(이 노드 기준)와 바깥 방향, 연속으로 맞힌 횟수
var weak_active := false
var weak_pos := Vector3.ZERO
var weak_normal := Vector3.FORWARD
var weak_combo := 0
var _weak_left := 0.0
var _weak_mark: MeshInstance3D
var _shape_col: CollisionShape3D
var _pending_state: Dictionary = {}
static var weak_rng := RandomNumberGenerator.new()


func _ready() -> void:
	add_to_group("resource_nodes")
	collision_layer = 1 | 2
	collision_mask = 0
	var k := HarvestDB.def(kind)
	item_id = str(k["item"])
	capacity = int(k["capacity"])
	respawn_seconds = float(k["respawn"])
	_build_shape()
	if remaining == 0 and _pending_state.is_empty():
		set_remaining(capacity)
	elif not _pending_state.is_empty():
		load_state(_pending_state)


func is_strike() -> bool:
	return HarvestDB.is_strike(kind)


func display_name() -> String:
	return L.t(str(HarvestDB.def(kind)["name"]))


func can_interact() -> bool:
	return remaining > 0


func get_interaction_prompt() -> String:
	var p := Players.viewer()
	var held := p.equipped_id if p != null else ""
	if not HarvestDB.can_harvest(kind, held):
		return L.t("%s (남은 양 %d) · 곡괭이가 필요함") % [display_name(), remaining]
	if is_strike():
		if p != null and not p.arms.can_strike():
			return L.t("%s (남은 양 %d) · 맨손이나 도구로 때려야 함") % [display_name(), remaining]
		if p != null and not p.arms.reaches(self):
			return L.t("%s (남은 양 %d) · 조금 더 가까이") % [display_name(), remaining]
		return L.t("[좌클릭] %s %s (남은 양 %d)") % [display_name(), L.t(str(HarvestDB.def(kind)["verb"])), remaining]
	return L.t("[E] %s %s (남은 양 %d)") % [display_name(), L.t(str(HarvestDB.def(kind)["verb"])), remaining]


## E로는 줍듯이 모으는 것(덤불·고철 더미)만 얻는다. 나무·바위·광맥은 직접 때려야 캐진다(request_melee).
func interact(player: Node) -> void:
	if not is_strike():
		GameCommands.gather.request_harvest(player, self)


## n만큼 캔다. dir = 다 베었을 때 쓰러질 방향.
func take_yield(n: int, dir := Vector3.ZERO) -> void:
	set_remaining(remaining - n)
	if remaining == 0:
		respawn_left = respawn_seconds
		if dir != Vector3.ZERO and bool(HarvestDB.def(kind).get("fells", false)):
			felled.emit(self, dir)


func set_remaining(n: int) -> void:
	remaining = clampi(n, 0, capacity)
	var active := remaining > 0
	visible = active
	collision_layer = (1 | 2) if active else 0
	if not active:
		clear_weak()
	set_physics_process(not active or weak_active)
	_apply_stage_shape()
	remaining_changed.emit(self)


## 캘수록 줄어드는 크기 배율(바위·광맥). 나무 등은 1.
func stage_scale() -> float:
	var stages := int(HarvestDB.def(kind).get("stages", 0))
	if stages <= 1 or remaining <= 0:
		return 1.0
	var step := ceilf(float(remaining) / capacity * stages) / stages  # 1/단계 ~ 1
	return lerpf(MIN_STAGE_SCALE, 1.0, (step - 1.0 / stages) / (1.0 - 1.0 / stages))


## 트리에 들어가기 전에 저장 상태를 넘겨 두면 _ready에서 적용한다(청크 로딩용).
func preset_state(d: Dictionary) -> void:
	_pending_state = d


func _physics_process(delta: float) -> void:
	if weak_active:
		_weak_left -= delta
		if _weak_left <= 0.0:
			clear_weak()
	if remaining > 0:
		if not weak_active:
			set_physics_process(false)
		return
	skip_time(delta)


## 다시 생기는 시간을 seconds만큼 보낸다(잠·청크가 내려가 있던 시간 포함).
func skip_time(seconds: float) -> void:
	if remaining > 0 or Net.is_guest():  # 손님의 월드에서는 방장이 알려 줄 때 다시 생긴다
		return
	respawn_left -= seconds
	if respawn_left > 0.0:
		return
	if can_respawn():
		respawn_left = 0.0
		set_remaining(capacity)
	else:
		respawn_left = float(HarvestDB.cfg()["respawn_retry"])


## 눈앞에서 불쑥 생기거나 지어 둔 집 안에 돋지 않게 한다.
func can_respawn() -> bool:
	if not is_inside_tree():
		return true
	var clear := float(HarvestDB.cfg()["respawn_clear"])
	for p in get_tree().get_nodes_in_group("player"):
		if (p as Node3D).global_position.distance_to(global_position) < clear:
			return false
	return not is_built_over()


## 이 자리에 플레이어가 지은 것이 있는가.
func is_built_over() -> bool:
	var here := Vector2(global_position.x, global_position.z)
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	if cm != null and cm.gen != null and not cm.gen.atlas.basement_at(global_position + Vector3.UP).is_empty():
		return false  # 동굴 속 광맥은 위에 집을 지어도 그대로
	for s in get_tree().get_nodes_in_group("structures"):
		var piece := s as StructurePiece
		if piece != null and not piece.is_queued_for_deletion() and piece.nav_rect().grow(0.5).has_point(here):
			return true
	return false


## 새 판에서 생긴 종류가 예전 저장의 건물과 겹치면 숨긴다.
func hide_if_built_over() -> void:
	if remaining > 0 and bool(HarvestDB.def(kind).get("new_in", false)) and not Net.is_guest() and is_built_over():
		set_remaining(0)
		respawn_left = respawn_seconds


func save_state() -> Dictionary:
	return {"remaining": remaining, "respawn_left": respawn_left}


func load_state(d: Dictionary) -> void:
	set_remaining(int(d.get("remaining", capacity)))
	respawn_left = float(d.get("respawn_left", 0.0)) if remaining == 0 else 0.0


func is_changed() -> bool:
	return remaining != capacity


# --- 약점 ---

## 조준선(from, dir 단위 벡터)이 약점 표시를 맞혔는가.
func aims_at_weak(from: Vector3, dir: Vector3) -> bool:
	if not weak_active:
		return false
	var c := to_global(weak_pos)
	var along := (c - from).dot(dir)
	return along > 0.0 and (from + dir * along).distance_to(c) <= HarvestDB.weak("radius")


## 이번 타격의 덤 비율(0 = 없음). 약점을 맞혔으면 연속 횟수를 올린다.
func weak_bonus(hit_weak: bool) -> float:
	if not is_strike():
		return 0.0
	if hit_weak:
		weak_combo += 1
	else:
		weak_combo = maxi(0, weak_combo - 1)
		return 0.0
	return minf(HarvestDB.weak("max"), weak_combo * HarvestDB.weak("step"))


## 플레이어 쪽 겉면에 약점을 새로 잡는다(친 뒤에 부름). moved = 다른 자리로 옮긴다.
func refresh_weak(eye: Vector3, moved: bool) -> void:
	if not is_strike() or remaining <= 0:
		return
	_weak_left = HarvestDB.weak("forget_sec")
	if weak_active and not moved:
		return
	var to_eye := to_local(eye)
	var yaw := atan2(to_eye.x, to_eye.z)
	var best := {}
	for i in 6:  # 지금 자리와 조금이라도 떨어진 곳을 고른다
		var a := yaw + weak_rng.randf_range(-0.75, 0.75)
		var s := surface_toward(a, weak_rng.randf_range(WEAK_HEIGHT[0], WEAK_HEIGHT[1]), weak_rng.randf_range(0.3, 0.95))
		if best.is_empty() or not weak_active:
			best = s
		if not weak_active or (s["pos"] as Vector3).distance_to(weak_pos) > 0.3:
			best = s
			break
	show_weak(best["pos"], best["normal"])
	weak_moved.emit(self)


## 이 자리를 약점으로 표시한다.
func show_weak(pos: Vector3, normal: Vector3) -> void:
	weak_pos = pos
	weak_normal = normal
	weak_active = true
	_weak_left = HarvestDB.weak("forget_sec")
	set_physics_process(true)
	_show_weak_mark()


func clear_weak() -> void:
	weak_active = false
	weak_combo = 0
	if _weak_mark != null:
		_weak_mark.queue_free()
		_weak_mark = null


## 방위각 a(이 노드 기준, +Z = 0)에서 본 겉면의 점 {pos, normal}: 보이는 메시에 광선을 쏴서 구한다.
## 나무는 높이 h에서 줄기 쪽으로, 바위·광맥은 올려본 각 elev에서 가운데 쪽으로 쏜다.
func surface_toward(a: float, h: float, elev: float) -> Dictionary:
	var out := Vector3(sin(a), 0, cos(a))
	var target := Vector3(0, h, 0)
	var from := target + out * 2.5
	if not HarvestDB.is_tree(kind):
		target = Vector3(0, 0.3, 0) * size_scale * stage_scale()
		from = target + (out * cos(elev) + Vector3.UP * sin(elev)) * 3.0
	var variants := visual_variants(kind)
	var scl := size_scale * stage_scale()
	var best := {}
	for part: Dictionary in variants[ModelLibrary.variant_index(node_id, variants.size())]:
		if part.get("leaf", false) and HarvestDB.is_tree(kind):  # 도끼는 줄기에 맞는다
			continue
		var xf := Transform3D(Basis().scaled(Vector3.ONE * scl), Vector3.ZERO) * (part["xform"] as Transform3D)
		var inv := xf.affine_inverse()
		var hit := _tri_mesh(part["mesh"]).intersect_segment(inv * from, inv * (target - (from - target) * 0.3))
		if hit.is_empty():
			continue
		var pos: Vector3 = xf * (hit["position"] as Vector3)
		if best.is_empty() or pos.distance_to(from) < (best["pos"] as Vector3).distance_to(from):
			best = {"pos": pos, "normal": (inv.basis.transposed() * (hit["normal"] as Vector3)).normalized()}
	if best.is_empty():
		var r := (0.25 if HarvestDB.is_tree(kind) else 0.7) * scl
		best = {"pos": target + (from - target).normalized() * r, "normal": (from - target).normalized()}
	if (best["normal"] as Vector3).dot(from - target) < 0.0:
		best["normal"] = -(best["normal"] as Vector3)
	return best


static var _tri_cache: Dictionary = {}


static func _tri_mesh(mesh: Mesh) -> TriangleMesh:
	if not _tri_cache.has(mesh):
		_tri_cache[mesh] = mesh.generate_triangle_mesh()
	return _tri_cache[mesh]


func _show_weak_mark() -> void:
	if _weak_mark == null:
		_weak_mark = MeshInstance3D.new()
		_weak_mark.mesh = _mark_mesh(HarvestDB.is_tree(kind))
		_weak_mark.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(_weak_mark)
	var n := weak_normal
	var up := Vector3.UP if absf(n.y) < 0.95 else Vector3.FORWARD
	_weak_mark.transform = Transform3D(Basis.looking_at(-n, up), weak_pos + n * (0.012 if HarvestDB.is_tree(kind) else 0.045))  # 광맥은 울퉁불퉁해서 조금 띄운다


static var _marks: Dictionary = {}


## 약점 표시(직접 만든 모양, +Z가 바깥): 나무 = 도끼 자국처럼 벌어진 쐐기, 바위 = 빛나는 네 갈래 금.
static func _mark_mesh(for_tree: bool) -> ArrayMesh:
	if _marks.has(for_tree):
		return _marks[for_tree]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	st.set_normal(Vector3.BACK)
	if for_tree:
		for side: float in [-1.0, 1.0]:
			_mark_quad(st, Vector2(0.0, 0.0), Vector2(side * 0.115, 0.075), 0.02, 0.008)
			_mark_quad(st, Vector2(0.0, 0.0), Vector2(side * 0.115, -0.075), 0.02, 0.008)
	else:
		for i in 4:
			var a := TAU * i / 4.0 + 0.35
			_mark_quad(st, Vector2.ZERO, Vector2(cos(a), sin(a)) * (0.17 if i % 2 == 0 else 0.11), 0.032, 0.003)
	var mesh := st.commit()
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_color = Color("ffd9a0") if for_tree else Color("9fe8ff")
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.disable_fog = true
	m.use_z_clip_scale = true  # 울퉁불퉁한 겉면에 조금 묻혀도 보이게(손에 든 도구보다는 뒤)
	m.z_clip_scale = 0.88
	mesh.surface_set_material(0, m)
	_marks[for_tree] = mesh
	return mesh


static func _mark_quad(st: SurfaceTool, a: Vector2, b: Vector2, wa: float, wb: float) -> void:
	var side := (b - a).orthogonal().normalized()
	var p := [a + side * wa, a - side * wa, b - side * wb, b + side * wb]
	for i: int in [0, 2, 1, 0, 3, 2]:
		st.add_vertex(Vector3(p[i].x, p[i].y, 0.0))


# --- 모양 ---

func _build_shape() -> void:
	var col := CollisionShape3D.new()
	add_child(col)
	_shape_col = col
	match kind:
		"tree", "tree_snow", "palm", "dead_tree", "cactus":
			var shape := CylinderShape3D.new()
			shape.radius = (0.4 if kind in ["tree", "tree_snow"] else 0.28) * size_scale
			shape.height = 4.0
			col.shape = shape
			col.position.y = 2.0
		"rock", "iron", "sulfur", "iron_rich", "copper":
			col.shape = SphereShape3D.new()
			_apply_stage_shape()
		"scrap":
			var shape := BoxShape3D.new()
			shape.size = Vector3(1.4, 0.7, 1.0)
			col.shape = shape
			col.position.y = 0.35
		"bush", "dry_bush":
			var shape := SphereShape3D.new()
			shape.radius = 0.6
			col.shape = shape
			col.position.y = 0.5
		"barrel":
			var shape := CylinderShape3D.new()
			shape.radius = 0.31 * size_scale
			shape.height = 0.9 * size_scale
			col.shape = shape
			col.position.y = 0.45 * size_scale
		"potato_plant":
			var shape := CylinderShape3D.new()
			shape.radius = 0.45
			shape.height = 0.7
			col.shape = shape
			col.position.y = 0.35
	if not external_visual:
		var variants := visual_variants(kind)
		for part: Dictionary in variants[ModelLibrary.variant_index(node_id, variants.size())]:
			var mi := MeshInstance3D.new()
			mi.mesh = part["mesh"]
			mi.material_override = part.get("material")
			mi.transform = part["xform"]
			add_child(mi)


## 바위·광맥의 충돌 공을 남은 양에 맞는 크기로.
func _apply_stage_shape() -> void:
	if _shape_col == null or not _shape_col.shape is SphereShape3D or kind in ["bush", "dry_bush"]:
		return
	var s := size_scale * stage_scale()
	(_shape_col.shape as SphereShape3D).radius = 0.8 * s
	_shape_col.position.y = 0.4 * s


## 종류별 모양 후보들. 후보 하나 = 조각 배열 [{mesh, xform}]. 재질은 메시에 들어 있다.
## data/models.json에 모델이 있으면 그것을, 광맥은 OreMesh, 없으면 도형 모양 하나를 쓴다. 청크의 MultiMesh도 같은 조각을 쓴다.
static var _variants_cache: Dictionary = {}


static func visual_variants(k: String) -> Array:
	if _variants_cache.has(k):
		return _variants_cache[k]
	var out := OreMesh.variants(k) if OreMesh.has_kind(k) else ModelLibrary.resource_variants(k)
	if out.is_empty():
		var prim: Array = []
		for part: Dictionary in primitive_parts(k):
			prim.append({"mesh": part["mesh"], "xform": Transform3D(Basis(), part["offset"])})
		out = [prim]
	_variants_cache[k] = out
	return out


## 밑동에서 자르는 높이(크기 배율 1 기준)
const STUMP_HEIGHT := 0.42
static var _cut_cache: Dictionary = {}


## 나무 모양 후보 vi를 그루터기·윗부분으로 자른 메시 {"top", "bottom"} (한 번만 계산).
static func cut_meshes(k: String, vi: int) -> Dictionary:
	var key := "%s/%d" % [k, vi]
	if not _cut_cache.has(key):
		_cut_cache[key] = MeshCut.split(visual_variants(k)[vi], STUMP_HEIGHT)
	return _cut_cache[key]


## 모델이 없을 때 쓰는 도형 모양 조각(메시, 위치).
static var _parts_cache: Dictionary = {}


static func primitive_parts(k: String) -> Array:
	if _parts_cache.has(k):
		return _parts_cache[k]
	var parts: Array = []
	match k:
		"tree":
			var trunk := CylinderMesh.new()
			trunk.top_radius = 0.22
			trunk.bottom_radius = 0.32
			trunk.height = 4.0
			trunk.radial_segments = 6
			trunk.rings = 1
			trunk.material = _flat_mat(Color("4a3524"))
			parts.append({"mesh": trunk, "offset": Vector3(0, 2.0, 0)})
			var crown := CylinderMesh.new()
			crown.top_radius = 0.0
			crown.bottom_radius = 1.6
			crown.height = 3.5
			crown.radial_segments = 7
			crown.rings = 1
			crown.material = _flat_mat(Color("2f4a2a"))
			parts.append({"mesh": crown, "offset": Vector3(0, 4.6, 0)})
		"rock":
			var sph := SphereMesh.new()
			sph.radius = 0.8
			sph.height = 1.2
			sph.radial_segments = 7
			sph.rings = 4
			sph.material = _flat_mat(Color("6d6d68"))
			parts.append({"mesh": sph, "offset": Vector3(0, 0.4, 0)})
		"scrap":
			var box := BoxMesh.new()
			box.size = Vector3(1.4, 0.7, 1.0)
			box.material = _flat_mat(Color("5a5f63"))
			parts.append({"mesh": box, "offset": Vector3(0, 0.35, 0)})
		"bush":
			var sph := SphereMesh.new()
			sph.radius = 0.6
			sph.height = 1.0
			sph.radial_segments = 7
			sph.rings = 4
			sph.material = _flat_mat(Color("3d5a32"))
			parts.append({"mesh": sph, "offset": Vector3(0, 0.5, 0)})
	_parts_cache[k] = parts
	return parts


static func _flat_mat(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.roughness = 1.0
	return m


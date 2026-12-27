## 파밍 상자(찬장·옷장·공구함 등). 처음 뒤질 때 상자 시드로 내용물을 정하고,
## 가져가지 못한 물건(인벤토리 가득)은 상자에 남는다. 다 비운 상자는 어둡게 보인다.
class_name LootContainer
extends StaticBody3D

signal contents_changed(c: LootContainer)

@export var node_id := ""
@export var kind := "crate"
@export var loot_seed := 0

var searched := false
var items: Array = []  # [{"item": id, "qty": n}]
var size := Vector3.ONE
## 몇 번째로 찬 물건을 뒤졌는가(Restock). 장소의 수가 더 크면 다시 찬 것
var round_no := 0
var gone := false  # 고쳐서 타고 간 차의 빈자리(숨김)
var _mesh: MeshInstance3D  # 모델이 없을 때의 상자 도형
var _model_meshes: Array[MeshInstance3D] = []  # 모델 조각(data/models.json containers)
var _pending_state: Dictionary = {}

static var _materials: Dictionary = {}  # "색|비었음" -> 재질 (메인 스레드에서만 사용)
const MODEL_VISIBLE_DISTANCE := 45.0


func _ready() -> void:
	add_to_group("loot_containers")
	collision_layer = 1 | 2
	collision_mask = 0
	var def := LootDB.container_def(kind)
	if not def.is_empty():
		size = def["size"]
	var shape := BoxShape3D.new()
	shape.size = size
	var cs := CollisionShape3D.new()
	cs.shape = shape
	cs.position.y = size.y * 0.5
	add_child(cs)
	var parts := ModelLibrary.container_parts(kind, size)
	if parts.is_empty():
		var box := BoxMesh.new()
		box.size = size
		_mesh = MeshInstance3D.new()
		_mesh.mesh = box
		_mesh.position.y = size.y * 0.5
		add_child(_mesh)
	else:
		for p: Dictionary in parts:
			var mi := MeshInstance3D.new()
			mi.mesh = p["mesh"]
			mi.transform = p["xform"]
			# 집 안 물건은 멀리선 안 보여도 됨(그리기 호출 절약). 차량처럼 밖에 있는 것은 loot.json view_distance
			mi.visibility_range_end = float(def.get("view_distance", MODEL_VISIBLE_DISTANCE))
			add_child(mi)
			_model_meshes.append(mi)
	if not _pending_state.is_empty():
		load_state(_pending_state)
		_pending_state = {}
	_update_look()
	if gone:
		set_gone(true)


## 고쳐서 타고 갔거나(true), 그 전의 저장을 불러와 다시 버려져 있음(false).
func set_gone(on: bool) -> void:
	gone = on
	visible = not on
	collision_layer = 0 if on else 1 | 2


## 다 뒤진 뒤에는 부품을 달아 고칠 수 있는 차인가.
func is_fixable() -> bool:
	return is_empty_looted() and VehicleDB.has(kind)


## 상자(충돌 상자) 위에서 p에 가장 가까운 점. 큰 상자(차량)는 가운데가 멀어도 옆에 서면 손이 닿는다.
func closest_point(p: Vector3) -> Vector3:
	var local := global_transform.affine_inverse() * p
	var h := size * 0.5
	local = Vector3(clampf(local.x, -h.x, h.x), clampf(local.y, 0.0, size.y), clampf(local.z, -h.z, h.z))
	return global_transform * local


func display_name() -> String:
	return L.t(str(LootDB.container_def(kind).get("name", kind)))


func is_empty_looted() -> bool:
	return searched and items.is_empty()


func can_interact() -> bool:
	return not gone and (not is_empty_looted() or is_fixable())


## 잠겨서 아직 꺼낼 수 없는가(LockedCrate).
func is_locked() -> bool:
	return false


func get_interaction_prompt() -> String:
	if not searched:
		return L.t("[E] %s 뒤지기") % display_name()
	if is_fixable():
		return L.t("[E] %s 고치기: %s") % [display_name(), VehicleDB.missing_text(kind, VehicleDB.found_parts(kind, loot_seed))]
	return L.t("[E] %s: 남은 물건 %d종 챙기기") % [display_name(), items.size()]


func interact(player: Node) -> void:
	if is_fixable():
		GameCommands.rides.request_fix_wreck(player, self)
	else:
		GameCommands.gather.request_loot(player, self)


## 처음 뒤질 때 한 번만 내용물을 정한다.
func ensure_rolled() -> void:
	if searched:
		return
	var rs := _restock()
	var site := Restock.site_of(node_id) if rs != null else ""
	round_no = rs.round_of(site) if not site.is_empty() else 0
	items = LootDB.roll_for_container(kind, loot_seed if round_no == 0 else hash([loot_seed, round_no]))
	searched = true
	if not site.is_empty():
		rs.note_touched(site)


func _restock() -> Restock:
	return Restock.find(get_tree()) if is_inside_tree() else null


## 뒤진 뒤에 장소가 다시 찼으면 안 뒤진 상자로 되돌린다.
func apply_restock() -> void:
	var rs := _restock()
	if not searched or rs == null or Net.is_guest():
		return
	if rs.is_refilled(node_id, kind, round_no):
		searched = false
		items = []
		_update_look()
		contents_changed.emit(self)
	elif round_no >= rs.round_of(Restock.site_of(node_id)):
		rs.note_touched(Restock.site_of(node_id))  # 이 규칙이 생기기 전에 뒤진 상자


func set_items(list: Array) -> void:
	items = []
	for e: Dictionary in list:
		if int(e.get("qty", 0)) > 0 and ItemDB.has_item(str(e.get("item", ""))):
			items.append({"item": str(e["item"]), "qty": int(e["qty"])})
	_update_look()
	contents_changed.emit(self)


func _update_look() -> void:
	if not _model_meshes.is_empty():
		var parts := ModelLibrary.container_parts(kind, size, is_empty_looted())
		for i in mini(parts.size(), _model_meshes.size()):
			_model_meshes[i].material_override = parts[i].get("material")
		return
	if _mesh == null:
		return
	var def := LootDB.container_def(kind)
	var col: Color = def.get("color", Color.GRAY)
	var empty := is_empty_looted()
	var key := "%s|%s" % [col.to_html(), empty]
	if not _materials.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = col.darkened(0.55) if empty else col
		m.roughness = 0.9
		_materials[key] = m
	_mesh.material_override = _materials[key]


## 트리에 들어가기 전에 저장 상태를 넘겨 두면 _ready에서 적용한다(청크 로딩용).
func preset_state(d: Dictionary) -> void:
	_pending_state = d


func is_changed() -> bool:
	return searched


func save_state() -> Dictionary:
	var out := {"searched": searched, "items": items.duplicate(true)}
	if round_no > 0:
		out["round"] = round_no
	return out


## 방장이 알려 준 상태로(그대로면 아무 일도 하지 않는다).
func follow(d: Dictionary) -> void:
	if is_inside_tree() and (d if bool(d.get("searched", false)) else {}) != (save_state() if searched else {}):
		load_state(d)


func load_state(d: Dictionary) -> void:
	searched = bool(d.get("searched", false))
	round_no = int(d.get("round", 0))
	var list: Variant = d.get("items", [])
	if not searched:
		items = []
		_update_look()
		contents_changed.emit(self)
	else:
		set_items(list if typeof(list) == TYPE_ARRAY else [])
		apply_restock()

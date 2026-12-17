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
var _mesh: MeshInstance3D
var _pending_state: Dictionary = {}

static var _materials: Dictionary = {}  # "색|비었음" -> 재질 (메인 스레드에서만 사용)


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
	var box := BoxMesh.new()
	box.size = size
	_mesh = MeshInstance3D.new()
	_mesh.mesh = box
	_mesh.position.y = size.y * 0.5
	add_child(_mesh)
	if not _pending_state.is_empty():
		load_state(_pending_state)
		_pending_state = {}
	_update_look()


func display_name() -> String:
	return str(LootDB.container_def(kind).get("name", kind))


func is_empty_looted() -> bool:
	return searched and items.is_empty()


func can_interact() -> bool:
	return not is_empty_looted()


func get_interaction_prompt() -> String:
	if not searched:
		return "[E] %s 뒤지기" % display_name()
	return "[E] %s: 남은 물건 %d종 챙기기" % [display_name(), items.size()]


func interact(player: Node) -> void:
	GameCommands.request_loot(player, self)


## 처음 뒤질 때 한 번만 내용물을 정한다.
func ensure_rolled() -> void:
	if searched:
		return
	items = LootDB.roll_for_container(kind, loot_seed)
	searched = true


func set_items(list: Array) -> void:
	items = []
	for e: Dictionary in list:
		if int(e.get("qty", 0)) > 0 and ItemDB.has_item(str(e.get("item", ""))):
			items.append({"item": str(e["item"]), "qty": int(e["qty"])})
	_update_look()
	contents_changed.emit(self)


func _update_look() -> void:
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
	return {"searched": searched, "items": items.duplicate(true)}


func load_state(d: Dictionary) -> void:
	searched = bool(d.get("searched", false))
	var list: Variant = d.get("items", [])
	if not searched:
		items = []
		_update_look()
		contents_changed.emit(self)
	else:
		set_items(list if typeof(list) == TYPE_ARRAY else [])

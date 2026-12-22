## 지도 창(M): 섬 전체 지도에 내 위치·잠자리·내 건물을 표시한다. 열려 있는 동안에도 시간은 흐른다.
class_name MapScreen
extends PanelContainer

const VIEW_PX := 520.0
const REFRESH_SEC := 0.25

var view := MapView.new()
var _title := Label.new()
var _info := Label.new()
var _left := 0.0


func _init() -> void:
	name = "MapPanel"
	visible = false
	var back := StyleBoxFlat.new()  # 뒤의 풍경이 비치지 않게
	back.bg_color = Color(0.07, 0.08, 0.085, 0.97)
	back.set_content_margin_all(12)
	back.set_corner_radius_all(4)
	add_theme_stylebox_override("panel", back)
	var box := VBoxContainer.new()
	add_child(box)
	_title.name = "MapTitle"
	_title.add_theme_font_size_override("font_size", 18)
	box.add_child(_title)
	view.custom_minimum_size = Vector2(VIEW_PX, VIEW_PX)
	box.add_child(view)
	_info.add_theme_font_size_override("font_size", 14)
	_info.modulate = Color(0.85, 0.85, 0.85)
	box.add_child(_info)


func _gen() -> TerrainGen:
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null else null


## 이 월드에 지도가 있는가(섬 월드만).
func available() -> bool:
	var g := _gen()
	return g != null and g.island != null


func open() -> void:
	view.set_gen(_gen())
	visible = true
	refresh()


func refresh() -> void:
	_title.text = L.t("섬 지도  (%s·Esc 닫기)") % InputSetup.first_key("toggle_map")
	var pl := get_tree().get_first_node_in_group("player") as Player
	var list: Array = []
	var seen: Dictionary = {}
	for n in get_tree().get_nodes_in_group("structures"):
		var at := Vector2((n as Node3D).global_position.x, (n as Node3D).global_position.z)
		var k := Vector2i((at / 24.0).floor())
		if not seen.has(k):  # 가까이 모인 부품은 점 하나로
			seen[k] = true
			list.append({"pos": at, "color": Color(0.45, 0.85, 1.0), "size": 3.0})
	if pl != null:
		var home := Vector2(pl.spawn_position.x, pl.spawn_position.z)
		list.append({"pos": home, "color": Color(0.6, 1.0, 0.6), "size": 4.0, "label": L.t("되살아나는 곳")})
		var p := Vector2(pl.global_position.x, pl.global_position.z)
		list.append({"pos": p, "color": Color(1.0, 0.35, 0.25), "size": 8.0, "yaw": pl.rotation.y})
		_info.text = L.t("현재 칸 %s · 지역 %s · 높이 %dm · 섬 시드 %d") % [view.cell_name(p), view.gen.area_name(p.x, p.y), roundi(pl.global_position.y - view.gen.island.sea), view.gen.seed_value]
	view.markers = list
	view.queue_redraw()


func _process(delta: float) -> void:
	if not visible:
		return
	_left -= delta
	if _left <= 0.0:
		_left = REFRESH_SEC
		refresh()

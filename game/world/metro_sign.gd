## 지하철역의 글자(역 이름, 승강장 안내). 멀면 그리지 않는다.
class_name MetroSign
extends Label3D

var facility := ""
var what := "name"


func setup(spec: Dictionary) -> void:
	facility = str(spec.get("facility", ""))
	what = str(spec.get("text", "name"))
	pixel_size = float(spec.get("size", 0.3)) / 64.0


func _ready() -> void:
	name = "MetroSign"
	font_size = 64
	outline_size = 0
	modulate = Color(0.93, 0.9, 0.8)
	shaded = true
	double_sided = false
	visibility_range_end = 45.0
	refresh()


func refresh() -> void:
	if what == "platform":
		text = L.t("승강장")
		return
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	var s: Dictionary = cm.gen.built_site(facility) if cm != null else {}
	text = MetroMap.station_name(s) if not s.is_empty() else ""

## 소리 자막: 중요한 소리를 글로 보이고, 화살표로 들려온 쪽을 가리킨다(위쪽 = 바라보는 앞). 설정 "captions"를 켰을 때만.
## 어떤 소리에 어떤 글을 쓰는지는 data/sfx.json의 captions.
class_name SoundCaptions
extends VBoxContainer

const MAX_ROWS := 5
const SHOW_SEC := 3.0
const FADE_SEC := 0.6
const SAME_WAY := 0.8  # 같은 소리가 이 각도(라디안) 안에서 또 나면 새 줄 대신 그 줄을 이어 쓴다
const OWN_RANGE := 1.6  # 이보다 가까이서 난 소리는 내가 낸 것(내 총소리)

var rows: Array[Dictionary] = []  # {id, pos(없으면 null), left, box, arrow}


func _init() -> void:
	name = "SoundCaptions"
	alignment = BoxContainer.ALIGNMENT_END
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_theme_constant_override("separation", 3)
	Sfx.heard.connect(_on_heard)


func _on_heard(id: String, pos: Variant) -> void:
	if not bool(Settings.get_value("captions")):
		return
	var way := _way_to(pos)
	if pos != null and way.is_empty():
		return
	for r in rows:
		if r["id"] == id and (pos == null or absf(angle_difference(_way_to(r["pos"]).get("angle", 0.0), way["angle"])) < SAME_WAY):
			r["pos"] = pos
			r["left"] = SHOW_SEC
			return
	rows.append(_make_row(id, pos))
	if rows.size() > MAX_ROWS:
		_drop(rows[0])
	_point(rows.back())


## 듣는 사람이 바라보는 쪽에서 그 소리까지의 각도(오른쪽 +). 내가 낸 소리면 빈 것.
func _way_to(pos: Variant) -> Dictionary:
	var cam := get_viewport().get_camera_3d() if is_inside_tree() else null
	if pos == null or cam == null:
		return {}
	var d: Vector3 = (pos as Vector3) - cam.global_position
	if d.length() < OWN_RANGE:
		return {}
	var f := -cam.global_basis.z
	if Vector2(f.x, f.z).length() < 0.05:  # 똑바로 위아래를 볼 때는 머리 쪽이 앞
		f = cam.global_basis.y * signf(-f.y)
	return {"angle": Vector2(f.x, f.z).angle_to(Vector2(d.x, d.z))}


func _make_row(id: String, pos: Variant) -> Dictionary:
	var box := PanelContainer.new()
	box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	box.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	box.add_theme_stylebox_override("panel", UiTheme.box(Color(0.04, 0.045, 0.05, 0.78), 3, Vector2(9, 4)))
	var hb := HBoxContainer.new()
	hb.mouse_filter = Control.MOUSE_FILTER_IGNORE
	hb.add_theme_constant_override("separation", 8)
	box.add_child(hb)
	var arrow := WayMark.new()
	hb.add_child(arrow)
	var l := Label.new()
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	l.text = Sfx.caption(id)
	hb.add_child(l)
	add_child(box)
	return {"id": id, "pos": pos, "left": SHOW_SEC, "box": box, "arrow": arrow}


func _drop(r: Dictionary) -> void:
	rows.erase(r)
	remove_child(r["box"])
	(r["box"] as Node).queue_free()


func _point(r: Dictionary) -> void:
	var arrow: WayMark = r["arrow"]
	arrow.visible = r["pos"] != null
	var way := _way_to(r["pos"])
	if not way.is_empty() and absf(angle_difference(arrow.angle, way["angle"])) > 0.03:
		arrow.angle = way["angle"]
		arrow.queue_redraw()


func _process(delta: float) -> void:
	for r: Dictionary in rows.duplicate():
		r["left"] -= delta
		if r["left"] <= 0.0:
			_drop(r)
			continue
		(r["box"] as Control).modulate.a = minf(1.0, float(r["left"]) / FADE_SEC)
		_point(r)


func lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for r in rows:
		out.append(Sfx.caption(r["id"]))
	return out


class WayMark:
	extends Control

	var angle := 0.0

	func _init() -> void:
		custom_minimum_size = Vector2(16, 16)
		size_flags_vertical = Control.SIZE_SHRINK_CENTER
		mouse_filter = Control.MOUSE_FILTER_IGNORE

	func _draw() -> void:
		draw_set_transform(size * 0.5, angle)
		draw_colored_polygon(PackedVector2Array([Vector2(0, -8), Vector2(6, 6), Vector2(0, 2.5), Vector2(-6, 6)]), UiTheme.ACCENT)

## 따라다니는 동료: 왼쪽의 이름·체력·탄약 줄과, [V] 짧게(휘파람: 따라와/기다려)·길게(명령 고르기).
class_name HudCrew
extends VBoxContainer

const HOLD_SEC := 0.22
const WIDTH := 236.0
const ACTION := "crew"
const COLOR := Color("8fd0a0")
const BAD := Color("ff7a5c")
const GLYPH := "◆"
const REFRESH_SEC := 0.25
const PACK_REACH := 4.0
## 명령 → [그림, 이름, 설명]
const ORDERS := {
	"follow": ["order_follow", "따라와", "곁을 따라다니며 함께 싸움"],
	"free": ["order_free", "자유 사격", "가까이 보이는 적을 먼저 쏨"],
	"quiet": ["order_quiet", "조용히", "들키거나 내가 공격한 뒤에만 싸움"],
	"home": ["order_home", "기지로 돌아가", "기지에 가서 쉼"],
	"bag": ["order_bag", "짐 열기", "총, 탄약, 붕대, 음식을 넣고 빼기"],
	"stay": ["order_stay", "기다려", "지금 자리를 지키며 기다림"],
}

var hud: Hud
var menu := RadialMenu.new()
var rows: Array[Dictionary] = []
var _held := -1.0  # 누르고 있은 시간. 안 누르면 -1
var _left := 0.0


func _init(h: Hud) -> void:
	hud = h
	name = "Crew"
	alignment = BoxContainer.ALIGNMENT_END
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_theme_constant_override("separation", 6)
	menu.name = "CrewMenu"
	menu.picked.connect(_on_picked)
	for i in int(SettlerDB.num("escort", "per_leader")):
		_add_row()


func _add_row() -> void:
	var box := VBoxContainer.new()
	box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	box.add_theme_constant_override("separation", 1)
	box.visible = false
	add_child(box)
	var top := _line(box, 16)
	var bar := ProgressBar.new()
	bar.custom_minimum_size = Vector2(WIDTH * 0.7, 6)
	bar.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	bar.show_percentage = false
	bar.mouse_filter = Control.MOUSE_FILTER_IGNORE
	box.add_child(bar)
	rows.append({"box": box, "name": top, "bar": bar, "note": _line(box, 14)})


static func _line(parent: Node, px: int) -> Label:
	var l := Label.new()
	l.add_theme_font_size_override("font_size", px)
	l.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.8))
	l.add_theme_constant_override("outline_size", 4)
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	parent.add_child(l)
	return l


func sys() -> SettlerSystem:
	return SettlerSystem.find(hud.get_tree())


func mates() -> Array[Settler]:
	var s := sys()
	var p := hud.player() as Player
	return SettlerCrew.mates(s, p) if s != null and p != null else ([] as Array[Settler])


# ---------------------------------------------------------------- 보이기

func refresh(p: Player, shown: bool, delta: float) -> void:
	visible = shown
	if menu.is_open() and p != null:  # 패드는 오른쪽 스틱으로 가리킨다(그동안 시점은 멈춤)
		menu.point_direction(Input.get_vector("look_left", "look_right", "look_up", "look_down"))
	if p != null:
		p.menu_look = menu.is_open()
	if _held >= 0.0 and not menu.is_open():
		_held += delta
		if hud.is_covered() or not InputMap.has_action(ACTION):
			_held = -1.0
		elif _held >= HOLD_SEC:
			open_menu()
	_left -= delta
	if p == null or _left > 0.0:
		return
	_left = REFRESH_SEC
	var list := mates()
	for i in rows.size():
		var box: Control = rows[i]["box"]
		box.visible = i < list.size()
		if box.visible:
			_show(rows[i], list[i], p)


func _show(row: Dictionary, s: Settler, p: Player) -> void:
	var share := s.health / SettlerDB.num("health", "max") if not s.is_fallen() else s.fallen_left / SettlerDB.num("escort", "held_sec")
	var bad := s.is_fallen() or share < 0.3
	var far := place_of(s).distance_to(p.global_position)
	(row["name"] as Label).text = s.display_name() + ("  %dm" % roundi(far) if far > 12.0 else "")
	(row["name"] as Label).add_theme_color_override("font_color", BAD if bad else COLOR)
	var bar: ProgressBar = row["bar"]
	bar.max_value = 1.0
	bar.value = share
	bar.modulate = BAD if bad else COLOR
	(row["note"] as Label).text = sys().status_text(s) + " · " + arms_text(s)


## 지금 서 있는 자리(손님의 화면에서는 보이는 몸에서).
func place_of(s: Settler) -> Vector3:
	if s.body != null:
		return s.pos
	for n in hud.get_tree().get_nodes_in_group(SettlerView.GROUP):
		if (n as SettlerView).key == s.key:
			return (n as SettlerView).global_position
	return s.pos


## 가장 많이 쏠 수 있는 총의 남은 탄.
static func arms_text(s: Settler) -> String:
	var best := ""
	for id: String in s.bag.inputs:
		if SettlerArms.is_firearm(id) and (best == "" or SettlerArms.rounds_left(s, id) > SettlerArms.rounds_left(s, best)):
			best = id
	if best != "" and SettlerArms.rounds_left(s, best) > 0:
		return "%s %d" % [ItemDB.get_display_name(best), SettlerArms.rounds_left(s, best)]
	if best != "":
		return L.t("탄약 없음")
	var blade := SettlerArms.best_blade(s)
	return ItemDB.get_display_name(blade) if blade != "" else L.t("맨손")


func compass_marks(at: Vector2) -> Array:
	var out: Array = []
	for s in mates():
		var to := place_of(s)
		if Vector2(to.x, to.z).distance_to(at) > 6.0:
			out.append(PlaceSystem._mark(at, Vector2(to.x, to.z), GLYPH, BAD if s.is_fallen() else COLOR))
	return out


# ---------------------------------------------------------------- 명령

## 처리했으면 true(HUD의 입력에서 부른다).
func take(event: InputEvent) -> bool:
	if menu.is_open():
		return _take_in_menu(event)
	if event.is_action_pressed(ACTION) and not event.is_echo():
		var p := hud.player() as Player
		if p == null or p.stats.dead or p.build.menu_open():
			return false
		_held = 0.0
		return true
	if event.is_action_released(ACTION) and _held >= 0.0:
		_held = -1.0
		whistle()
		return true
	return false


func _take_in_menu(event: InputEvent) -> bool:
	if event is InputEventMouseMotion:
		menu.move_pointer((event as InputEventMouseMotion).screen_relative)
		return true
	if event.is_action_released(ACTION) and _held >= 0.0:
		_held = -1.0
		if menu.hovered < 0 or not menu.choose():
			menu.close()
		return true
	if event is InputEventMouseButton:
		if event.is_pressed() and (event as InputEventMouseButton).button_index == MOUSE_BUTTON_LEFT:
			menu.choose()
		return true
	if event.is_action_pressed("ui_cancel") or event.is_action_pressed("release_mouse"):
		menu.close()
		return true
	return false


## 짧게: 따라오던 동료는 기다리고, 기다리거나 가까운 기지에서 쉬던 동료는 따라온다.
func whistle() -> void:
	var out := mates().any(func(s: Settler) -> bool: return s.order == "follow" and not s.is_fallen())
	GameCommands.people.request_order(hud.player(), "", "stay" if out else "follow")


func open_menu() -> void:
	var list := mates()
	var near := near_pack()
	var items: Array[Dictionary] = []
	for id: String in ORDERS:
		var o: Array = ORDERS[id]
		var why := ""
		if id == "bag":
			why = "" if near != null else L.t("동료 가까이에서 열 수 있음")
		elif list.is_empty() and id != "follow":
			why = L.t("데리고 다니는 동료가 없음")
		items.append({"id": id, "icon": SettlerDB.icon(o[0]), "tint": Color(0.93, 0.93, 0.9), "name": L.t(o[1]), "desc": L.t(o[2]), "enabled": why == "", "note": why})
	var now := ""
	if not list.is_empty():
		now = "quiet" if list[0].quiet else "free"
	menu.open(L.t("동료에게"), items, now, L.t("버튼을 떼거나 좌클릭으로 선택 · 가운데에서 떼면 닫기"))


## 짐을 열 수 있을 만큼 가까운 동료의 몸.
func near_pack() -> Node3D:
	var p := hud.player() as Player
	var best: Node3D = null
	var least := PACK_REACH
	for s in mates():
		var it: Node3D = s.body
		if it == null:
			for n in hud.get_tree().get_nodes_in_group(SettlerView.GROUP):
				if (n as SettlerView).key == s.key:
					it = n
		if it != null and not s.is_down() and it.global_position.distance_to(p.global_position) < least:
			least = it.global_position.distance_to(p.global_position)
			best = it
	return best


func _on_picked(id: String) -> void:
	_held = -1.0
	if id != "bag":
		GameCommands.people.request_order(hud.player(), "", id)
	elif near_pack() != null:
		GameCommands.people.request_open_pack(hud.player(), near_pack())

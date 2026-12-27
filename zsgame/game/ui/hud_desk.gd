## 무언가를 열었을 때의 창: 기계·보관함·차 짐칸·거래·기지 식구.
class_name HudDesk
extends RefCounted

var hud: Hud

var mach_panel: PanelContainer
var _mach_title: Label
var _mach_info: Label
var _mach_list: ItemList
var _mach_piece: StructurePiece
## 거래 창과 지금 거래하는 상대(Survivor 또는 VendingMachine)
var shop_panel := ShopPanel.new()
var storage_panel := StoragePanel.new()
var settler_panel := SettlerPanel.new()
var _trunk: Vehicle  ## 짐칸을 연 차
var _pack: Node3D  ## 짐을 연 동료(SettlerBody, 손님의 화면에서는 SettlerView)
var _settler: Node3D  ## 창을 연 기지 식구(SettlerBody, 손님의 화면에서는 SettlerView)
var _shop: Node3D
var _mach_actions: Array = []
var _mach_refresh := 0.0
var _sub := ""  # 기계 창에서 연 목록(제작법, 맡길 기계 …). 첫 화면이면 ""
var mach_opened_frame := -1


func _init(h: Hud) -> void:
	hud = h


## 기계·거래·기지 식구·보관함 창.
func build_desk(root: Control) -> void:
	mach_panel = PanelContainer.new()
	mach_panel.add_theme_stylebox_override("panel", Hud.panel_box())
	mach_panel.name = "MachinePanel"
	Hud.place(mach_panel, Vector2(0.5, 0.5), Hud.MACHINE_RECT)
	mach_panel.visible = false
	root.add_child(mach_panel)
	var mvb := VBoxContainer.new()
	mach_panel.add_child(mvb)
	_mach_title = Label.new()
	_mach_title.add_theme_font_size_override("font_size", 20)
	mvb.add_child(_mach_title)
	_mach_info = Label.new()
	_mach_info.add_theme_font_size_override("font_size", 16)
	_mach_info.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	mvb.add_child(_mach_info)
	_mach_list = ItemList.new()
	_mach_list.name = "MachineActions"
	_mach_list.allow_search = false
	_mach_list.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_mach_list.add_theme_font_size_override("font_size", 17)
	_mach_list.fixed_icon_size = Vector2i(28, 28)
	_mach_list.item_activated.connect(_on_machine_action)
	mvb.add_child(_mach_list)
	var mhint := Label.new()
	mhint.name = "MachineHint"
	mhint.text = L.t("더블클릭/Enter: 실행")
	mvb.add_child(mhint)

	shop_panel.add_theme_stylebox_override("panel", Hud.panel_box())
	Hud.place(shop_panel, Vector2(0.5, 0.5), Hud.SHOP_RECT)
	root.add_child(shop_panel)
	shop_panel.trade_requested.connect(_on_trade)
	shop_panel.invite_requested.connect(_on_invite)
	settler_panel.add_theme_stylebox_override("panel", Hud.panel_box())
	Hud.place(settler_panel, Vector2(0.5, 0.5), Hud.SETTLER_RECT)
	root.add_child(settler_panel)
	settler_panel.job_chosen.connect(_on_settler_job)
	settler_panel.trade_pressed.connect(func() -> void:
		if is_instance_valid(_settler):
			open_shop(_settler))
	settler_panel.leave_pressed.connect(_on_settler_leave)
	settler_panel.order_given.connect(_on_order)
	settler_panel.pack_pressed.connect(func() -> void:
		if is_instance_valid(_settler):
			GameCommands.people.request_open_pack(hud.player(), _settler))
	storage_panel.add_theme_stylebox_override("panel", Hud.panel_box())
	Hud.place(storage_panel, Vector2(0.5, 0.5), Hud.CRAFT_RECT)
	root.add_child(storage_panel)
	storage_panel.requested.connect(_on_storage)
	storage_panel.amount_asked.connect(_ask_storage_amount)


# --- 기계 창 ---

func open_machine(piece: Node) -> void:
	if not piece is StructurePiece:
		return
	if bool(MachineDB.get_def(piece.type).get("workbench", false)):
		hud.set_crafting_open(true, true)  # 작업대는 제작·연구 창(연구 쪽부터)
		return
	if hud.inventory_open:
		hud.set_inventory_open(false)
	if hud.crafting_open:
		hud.set_crafting_open(false)
	_trunk = null
	_pack = null
	_close_shop()
	_close_settler()
	_mach_piece = piece
	_sub = ""
	hud.machine_open = true
	Hud.place(mach_panel, Vector2(0.5, 0.5), Hud.MACHINE_RECT)
	Sfx.play_ui("ui_click")
	mach_opened_frame = Engine.get_process_frames()
	var is_store := _store_open()
	mach_panel.visible = not is_store
	storage_panel.visible = false
	if is_store:
		storage_panel.open(hud.bag.slot_texture)
	refresh_machine()
	(storage_panel.store_list if is_store else _mach_list).grab_focus()
	hud.update_ui_blocking()


## 차 짐칸(보관함과 같은 창).
func open_trunk(car: Node) -> void:
	if not car is Vehicle:
		return
	close_machine()
	if hud.inventory_open:
		hud.set_inventory_open(false)
	if hud.crafting_open:
		hud.set_crafting_open(false)
	_trunk = car
	hud.machine_open = true
	Sfx.play_ui("ui_click")
	mach_opened_frame = Engine.get_process_frames()
	storage_panel.open(hud.bag.slot_texture, true)
	refresh_machine()
	storage_panel.store_list.grab_focus()
	hud.update_ui_blocking()


## 동료의 짐(보관함과 같은 창).
func open_pack(body: Node) -> void:
	if not (body is SettlerBody or body is SettlerView) or body.who == null:
		return
	close_machine()
	if hud.inventory_open:
		hud.set_inventory_open(false)
	if hud.crafting_open:
		hud.set_crafting_open(false)
	_pack = body
	hud.machine_open = true
	Sfx.play_ui("ui_click")
	mach_opened_frame = Engine.get_process_frames()
	storage_panel.open(hud.bag.slot_texture, true, true)
	refresh_machine()
	storage_panel.bag_list.grab_focus()
	hud.update_ui_blocking()


func _refresh_pack(p: Player) -> void:
	if not is_instance_valid(_pack) or p == null or _pack.who == null or _pack.who.is_down() or p.get_eye_position().distance_to(_pack.global_position) > 6.0:
		close_machine()
		return
	var s: Settler = _pack.who
	storage_panel.show_store(L.t("%s의 짐") % s.display_name(), s.pack(), [s.pack()] as Array[FactorySim.Machine], p.inventory)


func _on_pack(p: Player, kind: String, item: String, half: bool, amount := -1) -> void:
	Sfx.play_ui("ui_click")
	match kind:
		"take":
			GameCommands.people.request_pack_take(p, _pack, item, ceili(storage_panel.held_count(item) * 0.5) if half else amount)
		"put":
			GameCommands.people.request_pack_put(p, _pack, item, ceili(p.inventory.count_item(item) * 0.5) if half else amount)
		"put_all":
			GameCommands.people.request_pack_put_all(p, _pack)
		"sort_bag":
			GameCommands.items.request_sort_bag(p)
	refresh_machine()


func _on_order(what: String) -> void:
	if is_instance_valid(_settler) and _settler.who != null:
		Sfx.play_ui("ui_click")
		GameCommands.people.request_order(hud.player(), _settler.who.key, what)
	if what == "follow":
		close_machine()
	else:
		refresh_machine()


func _refresh_trunk(p: Player) -> void:
	if not is_instance_valid(_trunk) or p == null or _trunk.is_driven() or p.get_eye_position().distance_to(_trunk.closest_point(p.get_eye_position())) > 4.5:
		close_machine()
		return
	var fs := hud.get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var stores: Array[FactorySim.Machine] = [_trunk.trunk()]
	if fs != null:
		stores.append_array(StorageNet.near(fs.sim, _trunk.global_position))
	storage_panel.show_store(L.t("%s 짐칸") % _trunk.display_name(), _trunk.trunk(), stores, p.inventory)


func _on_trunk(p: Player, kind: String, item: String, half: bool, amount := -1) -> void:
	Sfx.play_ui("ui_click")
	match kind:
		"take":
			GameCommands.rides.request_trunk_take(p, _trunk, item, ceili(storage_panel.held_count(item) * 0.5) if half else amount)
		"put":
			GameCommands.rides.request_trunk_put(p, _trunk, item, ceili(p.inventory.count_item(item) * 0.5) if half else amount)
		"put_all":
			GameCommands.rides.request_trunk_put_all(p, _trunk)
		"unload":
			GameCommands.rides.request_unload(p, _trunk)
		"sort_bag":
			GameCommands.items.request_sort_bag(p)
	refresh_machine()


## 거래 창(상인·마을 생존자·자판기).
func open_shop(shop: Node) -> void:
	if not (shop is Survivor or shop is SettlerBody or shop is SettlerView or shop is VendingMachine or shop is Recycler):
		return
	_trunk = null
	_pack = null
	_close_settler()
	if hud.inventory_open:
		hud.set_inventory_open(false)
	if hud.crafting_open:
		hud.set_crafting_open(false)
	_mach_piece = null
	mach_panel.visible = false
	storage_panel.visible = false
	_shop = shop
	hud.machine_open = true
	Sfx.play_ui("ui_click")
	mach_opened_frame = Engine.get_process_frames()
	var p := hud.player()
	shop_panel.open(_shop.panel_info(p.inventory), p.inventory)
	hud.update_ui_blocking()


## 기지에 사는 생존자의 창.
func open_settler(body: Node) -> void:
	if not (body is SettlerBody or body is SettlerView) or body.who == null:
		return
	if hud.inventory_open:
		hud.set_inventory_open(false)
	if hud.crafting_open:
		hud.set_crafting_open(false)
	_trunk = null
	_pack = null
	_close_shop()
	_mach_piece = null
	mach_panel.visible = false
	storage_panel.visible = false
	_settler = body
	hud.machine_open = true
	Sfx.play_ui("ui_click")
	mach_opened_frame = Engine.get_process_frames()
	settler_panel.open(_settler.sys, _settler.who)
	hud.update_ui_blocking()


func _close_settler() -> void:
	_settler = null
	settler_panel.visible = false


func _on_settler_job(job: String) -> void:
	if is_instance_valid(_settler):
		Sfx.play_ui("ui_click")
		GameCommands.people.request_settler_job(hud.player(), _settler, job)
	refresh_machine()


func _on_settler_leave() -> void:
	if is_instance_valid(_settler) and (GameCommands.people.request_settler_leave(hud.player(), _settler) or hud.player().mirror):
		close_machine()


func _on_invite(job: String) -> void:
	if is_instance_valid(_shop) and (GameCommands.people.request_invite(hud.player(), _shop, job) or hud.player().mirror):
		close_machine()


func _close_shop() -> void:
	_shop = null
	shop_panel.visible = false


func close_machine() -> void:
	hud.machine_open = false
	_mach_piece = null
	_trunk = null
	_pack = null
	mach_panel.visible = false
	storage_panel.visible = false
	_close_shop()
	_close_settler()
	hud.update_ui_blocking()


func refresh_machine() -> void:
	var p := hud.player()
	if settler_panel.visible:
		if is_instance_valid(_settler) and _settler.is_active() and p != null and p.get_eye_position().distance_to(_settler.global_position) < 6.0:
			settler_panel.refresh(_settler.sys, _settler.who)
		else:
			close_machine()
		return
	if _shop != null:
		_refresh_shop(p)
		return
	if _trunk != null:
		_refresh_trunk(p)
		return
	if _pack != null:
		_refresh_pack(p)
		return
	var fs := hud.get_tree().get_first_node_in_group("factory_system") as FactorySystem
	if fs == null or _mach_piece == null or not is_instance_valid(_mach_piece) or fs.machine_piece(_mach_piece.piece_id) != _mach_piece:
		close_machine()
		return
	if _store_open():
		var m := fs.sim.get_machine(_mach_piece.piece_id)
		storage_panel.show_store(L.t("%s  (내구도 %d/%d)") % [_mach_piece.display_name(), roundi(_mach_piece.hp), roundi(_mach_piece.max_hp())], m, StorageNet.near(fs.sim, m.pos), p.inventory)
		return
	var info := fs.panel.panel_info(_mach_piece.piece_id, p.inventory if p != null else null, p.tech if p != null else null)
	_mach_title.text = L.t("%s  (내구도 %d/%d)") % [info.get("title", ""), roundi(_mach_piece.hp), roundi(_mach_piece.max_hp())]
	_mach_info.text = L.wrap_words(_mach_info, "\n".join(info.get("lines", PackedStringArray())), Hud.MACHINE_WIDTH - 24.0)
	_mach_info.visible = _sub in ["", "recipes", "ranks", "ranks/each"]  # 고르는 목록은 넓게 보여 준다
	var sel := _mach_list.get_selected_items()
	var keep := sel[0] if not sel.is_empty() else -1
	_mach_actions = info.get("actions", [])
	if not _sub.is_empty():
		_mach_actions = fs.panel.sub_actions(_mach_piece.piece_id, _sub, p.inventory if p != null else null, p.tech if p != null else null)
	_mach_list.clear()
	for a: Dictionary in _mach_actions:
		_mach_list.add_item(str(a["label"]), ItemDB.get_icon(str(a.get("item", ""))) if a.has("item") else null)
	if keep >= 0 and keep < _mach_list.item_count:
		_mach_list.select(keep)


## 연 기계가 보관함인가(보관함 창을 쓴다).
func _store_open() -> bool:
	var fs := hud.get_tree().get_first_node_in_group("factory_system") as FactorySystem
	return fs != null and _mach_piece != null and StorageNet.is_store(fs.sim.get_machine(_mach_piece.piece_id))


## 보관함·짐칸에서 옮길 개수를 고른다. 하나뿐이면 묻지 않는다.
func _ask_storage_amount(kind: String, item: String) -> void:
	var p := hud.player()
	if p == null or item.is_empty():
		return
	var most: int = mini(storage_panel.held_count(item), p.inventory.room_for(item)) if kind == "take" else p.inventory.count_item(item)
	if most <= 1:
		_on_storage(kind, item, false)
		return
	AmountBox.ask(hud.canvas, ItemDB.get_display_name(item), ItemDB.get_icon(item), most, ceili(most * 0.5),
		[["꺼내기" if kind == "take" else "넣기", func(n: int) -> void: _on_storage(kind, item, false, n), "PrimaryButton"]])


## amount = 옮길 개수(-1 = 모두). half면 절반.
func _on_storage(kind: String, item: String, half: bool, amount := -1) -> void:
	var p := hud.player()
	if p != null and is_instance_valid(_trunk):
		_on_trunk(p, kind, item, half, amount)
		return
	if p != null and is_instance_valid(_pack):
		_on_pack(p, kind, item, half, amount)
		return
	if p == null or _mach_piece == null or not is_instance_valid(_mach_piece):
		return
	Sfx.play_ui("ui_click")
	var qty := amount
	match kind:
		"take":
			if half:
				qty = ceili(storage_panel.held_count(item) * 0.5)
			if storage_panel.around:
				GameCommands.machines.request_take_around(p, _mach_piece, item, qty)
			else:
				GameCommands.machines.request_machine_take(p, _mach_piece, item, qty)
		"put":
			if half:
				qty = ceili(p.inventory.count_item(item) * 0.5)
			GameCommands.machines.request_machine_insert(p, _mach_piece, item, qty)
		"put_all":
			GameCommands.machines.request_machine_insert_all(p, _mach_piece)
		"put_away":
			GameCommands.machines.request_put_away(p, _mach_piece)
		"tidy":
			GameCommands.machines.request_tidy(p, _mach_piece)
		"group":
			GameCommands.machines.request_store_group(p, _mach_piece, item)
		"sort_bag":
			GameCommands.items.request_sort_bag(p)
	refresh_machine()


func _refresh_shop(p: Node) -> void:
	if not is_instance_valid(_shop) or not _shop.is_inside_tree() or p == null or _shop is SettlerView and _shop.who == null:
		close_machine()
		return
	shop_panel.refresh(_shop.panel_info(p.inventory), p.inventory)


func _on_trade(index: int, times: int) -> void:
	var p := hud.player()
	if p == null or _shop == null or not is_instance_valid(_shop):
		return
	Sfx.play_ui("ui_click")
	if _shop is Recycler:
		GameCommands.people.request_recycle(p, _shop, (_shop as Recycler).item_at(index), times)
	else:
		GameCommands.people.request_trade(p, _shop, index, times)
	refresh_machine()


## 기계 창 동작 문구들(테스트·도구용).
func get_machine_lines() -> PackedStringArray:
	var out: PackedStringArray = []
	for i in _mach_list.item_count:
		out.append(_mach_list.get_item_text(i))
	return out


func _on_machine_action(index: int) -> void:
	var p := hud.player()
	if p == null or index < 0 or index >= _mach_actions.size() or _mach_piece == null:
		return
	var a: Dictionary = _mach_actions[index]
	Sfx.play_ui("ui_click")
	match str(a.get("kind", "")):
		"insert":
			GameCommands.machines.request_machine_insert(p, _mach_piece, str(a["item"]))
		"insert_all":
			GameCommands.machines.request_machine_insert_all(p, _mach_piece)
		"take":
			GameCommands.machines.request_machine_take(p, _mach_piece, str(a["item"]))
		"recipe":
			GameCommands.machines.request_machine_recipe(p, _mach_piece, str(a["recipe"]))
			_show_sub("")
		"sub":
			_show_sub(str(a["sub"]))
		"pick":
			GameCommands.machines.request_sorter_pick(p, _mach_piece, int(a["link"]), str(a["pick"]), bool(a["on"]))
		"limit":
			if GameCommands.machines.request_sorter_limit(p, _mach_piece, int(a["link"]), str(a["pick"]), int(a["least"]), int(a["most"])) or p.mirror:
				_show_sub(_sub.get_slice("/", 0))
		"target":
			GameCommands.machines.request_control_targets(p, _mach_piece, a["ids"], bool(a["on"]))
		"mark":
			if GameCommands.machines.request_control_mark(p, _mach_piece, bool(a["turns_on"]), int(a["value"])) or p.mirror:
				_show_sub("")
		"rank":
			GameCommands.machines.request_power_rank(p, _mach_piece, a["ids"], int(a["rank"]))
		"row":
			GameCommands.machines.request_power_row(p, _mach_piece, int(a["row"]))
		"toggle":
			GameCommands.machines.request_machine_toggle(p, _mach_piece)
		"service":
			GameCommands.rides.request_bay_service(p, _mach_piece, a["car"])
		"unload_car":
			GameCommands.rides.request_bay_unload(p, _mach_piece, a["car"])
		"call_rescue":
			GameCommands.machines.request_call_rescue(p, _mach_piece)
	refresh_machine()


func _show_sub(key: String) -> void:
	_sub = key
	_mach_list.deselect_all()
	_mach_list.get_v_scroll_bar().value = 0.0


## 창을 열어 둔 동안: 멀어지면 닫고, 0.3초마다 내용을 새로 쓴다.
func watch_machine(delta: float, pl: Node) -> void:
	_mach_refresh -= delta
	if _mach_refresh <= 0.0:
		_mach_refresh = 0.3
		if pl != null and _mach_piece != null and is_instance_valid(_mach_piece) and pl.get_eye_position().distance_to(_mach_piece.global_position) > 6.0:
			close_machine()
		elif pl != null and _shop != null and is_instance_valid(_shop) and (pl.get_eye_position().distance_to(_shop.global_position) > 6.0 or (_shop.outpost and SafeZone.is_hostile(pl))):
			close_machine()
		else:
			refresh_machine()

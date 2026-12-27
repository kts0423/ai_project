## 사람과 하는 일: 말 걸기·거래·기지로 부르기·맡은 일.
class_name PeopleCommands
extends CommandGroup

const MOST_AT_ONCE := 100


## 상인·생존자·자판기와 거래 시작(손이 닿는 거리에서만): 거래 창을 연다.
func request_talk(player: Node, shop: Node) -> bool:
	if Net.body.asks(player, &"request_talk", [shop]):
		return false
	if not _shop_ok(player, shop):
		return false
	if shop is Recycler and player.is_local:
		shop.open_for(player.inventory)
	elif not shop is Recycler:
		shop.on_talk(player)
	player.on_screen(EventBus.survivor_opened, shop)
	return true


## 교환 index를 times번까지. 한 번이라도 바꿨으면 true.
func request_trade(player: Node, shop: Node, index: int, times := 1) -> bool:
	if Net.body.asks(player, &"request_trade", [shop, index, times]):
		return false
	if shop is Recycler:
		return request_recycle(player, shop, shop.item_at(index), times)
	if not _shop_ok(player, shop):
		return false
	var done := 0
	var why := ""
	while done < mini(times, MOST_AT_ONCE):
		why = shop.trade(player.inventory, index)
		if why != "":
			break
		done += 1
	if done == 0:
		player.tell(L.t("교환할 수 없습니다: %s") % why)
		return false
	var o: Dictionary = shop.offers()[index]
	player.tell(L.t("교환: %s → %s") % [TradeCounter.items_text(o["give"], done), TradeCounter.items_text(o["get"], done)])
	player.hear("pickup")
	return true


## 재활용기로 가방의 item을 times개까지 뜯는다. 하나라도 뜯었으면 true.
func request_recycle(player: Node, shop: Node, item: String, times := 1) -> bool:
	if Net.body.asks(player, &"request_recycle", [shop, item, times]):
		return false
	if not shop is Recycler or not _shop_ok(player, shop):
		return false
	var done := 0
	var why := ""
	while done < mini(times, MOST_AT_ONCE):
		why = shop.recycle(player.inventory, item)
		if why != "":
			break
		done += 1
	if done == 0:
		player.tell(L.t("교환할 수 없습니다: %s") % why)
		return false
	player.tell(L.t("재활용: %s → %s") % [TradeCounter.items_text({item: 1}, done), TradeCounter.items_text(RecycleDB.yields(item, shop.place), done)])
	player.hear("pickup")
	return true


## 마을 생존자를 기지로 부른다. job = 맡길 일("" = 그 사람이 잘하는 일).
func request_invite(player: Node, who: Node, job := "") -> bool:
	if Net.body.asks(player, &"request_invite", [who, job]):
		return false
	var home := SettlerSystem.find(get_tree())
	if home == null or not who is Survivor or who.outpost or not who.visible or not _shop_ok(player, who):
		return false
	var why := home.invite_block(who)
	if why != "":
		player.tell(why)
		return false
	home.invite(who, job)
	player.hear("craft_done")
	EventBus.settlers_changed.emit()
	return true


## 기지에 사는 생존자에게 말을 건다: 일 맡기는 창을 연다.
func request_settler(player: Node, body: Node) -> bool:
	if Net.body.asks(player, &"request_settler", [body]):
		return false
	if not body is SettlerBody or not _shop_ok(player, body):
		return false
	body.on_talk(player)
	player.on_screen(EventBus.settler_opened, body)
	return true


func request_settler_job(player: Node, body: Node, job: String) -> bool:
	if Net.body.asks(player, &"request_settler_job", [body, job]):
		return false
	if not body is SettlerBody or not _shop_ok(player, body) or not _may_change(player, body.who) or not body.sys.set_job(body.who, job):
		return false
	player.tell(L.t("%s: 알았어. %s 맡을게") % [body.who.display_name(), SettlerDB.job_name(job)])
	return true


func request_settler_leave(player: Node, body: Node) -> bool:
	if Net.body.asks(player, &"request_settler_leave", [body]):
		return false
	if not body is SettlerBody or not _shop_ok(player, body) or not _may_change(player, body.who):
		return false
	body.sys.dismiss(body.who)
	EventBus.settlers_changed.emit()
	return true


## 다른 사람이 데리고 다니는 동료의 일은 바꾸지 못한다.
func _may_change(player: Node, s: Settler) -> bool:
	if not s.is_escorting() or SettlerCrew.is_mine(s, player):
		return true
	player.tell(L.t("%s: 지금은 다른 사람과 함께 다니고 있어") % s.display_name())
	return false


# ---------------------------------------------------------------- 전투 동료

## 동료에게 명령한다(follow, stay, free, quiet, home). key = 그 사람의 이름표, "" = 내 동료 모두(휘파람).
## 데리고 다니는 동료가 없을 때의 "" + follow는 가까운 기지에서 쉬는 동료를 부른다. 따른 사람 수.
func request_order(player: Node, key: String, what: String) -> int:
	if Net.body.asks(player, &"request_order", [key, what]):
		return 0
	var sys := SettlerSystem.find(get_tree())
	if sys == null or not _alive(player) or not SettlerCrew.ASKS.has(what):
		return 0
	var list: Array[Settler] = []
	if key != "":
		var one := sys.by_key(key)
		if one != null and (SettlerCrew.is_mine(one, player) or one.pos.distance_to(player.global_position) < float(SurvivorDB.value("talk_range", 3.5)) + 2.5):
			list.append(one)
	else:
		list = SettlerCrew.mates(sys, player)
		if list.is_empty() and what == "follow":
			list = sys.people.filter(func(s: Settler) -> bool: return s.job == "escort" and s.is_here() and not s.is_escorting() and not s.is_down() and s.pos.distance_to(player.global_position) < SettlerCrew.CALL_RANGE)
			list = list.slice(0, int(SettlerDB.num("escort", "per_leader")))
		Net.world.sound("whistle_stay" if what in ["stay", "home"] else "whistle_follow", player.get_eye_position())
		if list.is_empty():
			player.tell(L.t("부를 동료가 가까이에 없습니다"))
	var done := 0
	for s in list:
		var why := SettlerCrew.order_block(sys, s, player, what)
		if why == "" and SettlerCrew.give_order(sys, s, player, what):
			done += 1
			player.tell(SettlerCrew.answer(s, what))
		else:
			player.tell(why)
	return done


## 쓰러진 동료를 붕대(없으면 구급상자) 하나로 일으킨다.
func request_revive(player: Node, body: Node) -> bool:
	if Net.body.asks(player, &"request_revive", [body]):
		return false
	if not _alive(player) or not body is SettlerBody or not _shop_ok(player, body) or not body.who.is_fallen():
		return false
	for id: String in SettlerCrew.MEDICINE:
		if player.inventory.count_item(id) > 0:
			player.inventory.remove_item(id, 1)
			SettlerCrew.revive(body.who)
			Net.world.sound("wrap_bandage", body.global_position + Vector3.UP * 0.5)
			player.tell(L.josa(L.t("%s이(가) 다시 일어났습니다") % body.who.display_name()))
			return true
	player.tell(L.t("일으키려면 붕대나 구급상자가 필요합니다"))
	return false


func _pack_ok(player: Node, body: Node) -> bool:
	return _alive(player) and body is SettlerBody and body.who.job == "escort" and not body.who.is_down() and _shop_ok(player, body)


func request_open_pack(player: Node, body: Node) -> bool:
	if Net.body.asks(player, &"request_open_pack", [body]):
		return false
	if not _pack_ok(player, body):
		return false
	player.on_screen(EventBus.pack_opened, body)
	return true


## 가방 → 동료의 짐. 넣은 개수.
func request_pack_put(player: Node, body: Node, item: String, qty := -1) -> int:
	if Net.body.asks(player, &"request_pack_put", [body, item, qty]):
		return 0
	if not _pack_ok(player, body):
		return 0
	var have: int = player.inventory.count_item(item)
	var want := have if qty < 0 else mini(qty, have)
	var n := Vehicle.sim().insert(body.who.pack(), item, want, player.inventory.peek_wear(item, want))
	if n > 0:
		player.inventory.remove_item(item, n)
	elif want > 0:
		player.tell(L.t("동료의 짐이 가득 찼습니다"))
	return n


## 동료가 쓸 만한 것(무기, 탄약, 치료, 음식)을 가방에서 모두 넣는다. 빠른 칸은 남긴다. 넣은 종류 수.
func request_pack_put_all(player: Node, body: Node) -> int:
	if Net.body.asks(player, &"request_pack_put_all", [body]):
		return 0
	if not _pack_ok(player, body):
		return 0
	var kinds := 0
	var s: Settler = body.who
	for item in Vehicle.sim().bag_items_for(s.pack(), player.inventory):
		if not SettlerCrew.is_useful(s, item):
			continue
		var have: int = player.inventory.count_item(item)
		var n := Vehicle.sim().insert(s.pack(), item, have, player.inventory.peek_wear(item, have))
		if n > 0:
			player.inventory.remove_item(item, n)
			kinds += 1
	player.tell(L.t("%d종 넣음") % kinds if kinds > 0 else L.t("동료가 쓸 만한 것이 가방에 없습니다"))
	return kinds


## 동료의 짐 → 가방. 꺼낸 개수.
func request_pack_take(player: Node, body: Node, item: String, qty := -1) -> int:
	if Net.body.asks(player, &"request_pack_take", [body, item, qty]):
		return 0
	if not _pack_ok(player, body):
		return 0
	var want: int = player.inventory.room_for(item)
	if qty >= 0:
		want = mini(want, qty)
	var s: Settler = body.who
	var n := Vehicle.sim().take(s.pack(), item, want) if want > 0 else 0
	if n > 0:
		player.inventory.add_item(item, n, Vehicle.sim().last_taken_wear)
		if not s.bag.inputs.has(item):
			s.unload_mags(item)  # 탄창에 든 탄은 짐에 남긴다
	else:
		player.tell(L.t("인벤토리가 가득 찼습니다"))
	return n


func _shop_ok(player: Node, shop: Node) -> bool:
	if player == null or not is_instance_valid(shop) or not (shop is Survivor or shop is SettlerBody or shop is VendingMachine or shop is Recycler) or not shop.is_inside_tree():
		return false
	var center: Vector3 = (shop as Node3D).global_position + Vector3.UP * 1.0
	if player.get_eye_position().distance_to(center) > float(SurvivorDB.value("talk_range", 3.5)) + 0.8:
		return false
	if shop.outpost and SafeZone.is_hostile(player):
		player.tell(L.t("적대 상태라 거래해 주지 않습니다"))
		return false
	return true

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


## 마을 생존자를 기지로 부른다.
func request_invite(player: Node, who: Node) -> bool:
	if Net.body.asks(player, &"request_invite", [who]):
		return false
	var home := SettlerSystem.find(get_tree())
	if home == null or not who is Survivor or who.outpost or not who.visible or not _shop_ok(player, who):
		return false
	var why := home.invite_block(who)
	if why != "":
		player.tell(why)
		return false
	home.invite(who)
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
	if not body is SettlerBody or not _shop_ok(player, body) or not body.sys.set_job(body.who, job):
		return false
	player.tell(L.t("%s: 알았어. %s 맡을게") % [body.who.display_name(), SettlerDB.job_name(job)])
	return true


func request_settler_leave(player: Node, body: Node) -> bool:
	if Net.body.asks(player, &"request_settler_leave", [body]):
		return false
	if not body is SettlerBody or not _shop_ok(player, body):
		return false
	body.sys.dismiss(body.who)
	EventBus.settlers_changed.emit()
	return true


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

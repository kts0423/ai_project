## 손님의 몸과 가방: 방장이 계산한 것을 손님 화면으로 보내고, 손님이 하려는 일(NetAsks)을 방장에게 부탁한다.
class_name NetBody
extends NetPart

const BODY_EVERY := 0.5
const CLOCK_EVERY := 5.0
## 손님의 화면으로 보내는 소식(EventBus의 신호)
const SCREENED := [&"player_damaged", &"player_died", &"player_respawned", &"player_shot_from", &"item_picked_up", &"harvested", &"came_home", &"item_crafted", &"player_slept"]
const THINGS := [&"inventory_changed", &"equipped_changed", &"gear_changed", &"ammo_changed"]
## 손님이 해도 방의 목표가 나아가는 일(EventBus의 신호 -> 목표의 종류)
const SHARED := {&"container_looted": "looted", &"item_crafted": "crafted", &"tech_unlocked": "researched"}
const EARLY := 0.12  # 손님이 휘두른 간격이 통신 때문에 이만큼까지 짧게 보여도 받아 준다(초)

var clock_left := 0.0
var progress_changed := false
var _body_left := 0.0
var _not_yet_at := -10.0
var _have := -1  # 손님에게 마지막으로 알린, 목표 물건을 모은 수


func _ready() -> void:
	WorldTime.weather_changed.connect(func(_w: String) -> void: clock_left = 0.0)
	EventBus.player_slept.connect(func(_h: float, _r: String) -> void: clock_left = 0.0)
	for s: Signal in [EventBus.tech_unlocked, EventBus.blueprint_learned]:
		s.connect(func(_id: String) -> void: progress_changed = true)
	EventBus.objective_changed.connect(func() -> void: progress_changed = true)


## 방장: 손님마다 바뀐 것을 보낸다.
func tick(delta: float) -> void:
	if net.role != NetSession.Role.HOST:
		return
	_body_left -= delta
	clock_left -= delta
	for p in net.guests():
		if _body_left <= 0.0:
			_send_body(p)
		if p.things_changed:
			p.things_changed = false
			_to(p, _things, [p.body.things_state()])
	if _body_left <= 0.0:
		_body_left = BODY_EVERY
		if Players.me() != null:
			Players.me().objectives.recheck()  # 손님의 가방도 함께 센다
			progress_changed = progress_changed or Players.me().objectives.gathered() != _have
	if clock_left <= 0.0:
		clock_left = CLOCK_EVERY
		_to_all(_clock, [WorldTime.save_state()])
	if progress_changed:
		progress_changed = false
		var host := Players.me()
		if host != null:
			_have = host.objectives.gathered()
			_to_all(_progress, [host.tech.to_dict(), host.objectives.to_dict(), _have])


func on_screened(what: StringName, args: Array, p: NetPerson) -> void:
	if SHARED.has(what) and Players.me() != null:
		Players.me().objectives.count_in(SHARED[what], str(args[0]) if not args.is_empty() else "")
	if what in [&"tech_unlocked", &"blueprint_learned"]:
		progress_changed = true
		_learned()
	if THINGS.has(what):
		p.things_changed = true
	elif SCREENED.has(what) and NetWords.is_plain(args):
		_send_body(p)  # 쓰러짐·일어남을 알리기 전에 몸 상태가 먼저
		_to(p, _screened, [String(what), args])


func _send_body(p: NetPerson) -> void:
	if p.here:
		_to(p, _body, [p.body.stats.to_dict(), p.body.stats.comfort, p.body.waking.death_hit])


@rpc("authority", "call_remote", "reliable", 0)
func _body(stats: Dictionary, comfort: float, hit: String) -> void:
	var player := _mirror()
	if player == null:
		return
	var mine := player.stats.stamina
	player.stats.from_dict(stats)
	if absf(player.stats.stamina - mine) < 30.0:  # 달리기·점프는 내 화면이 먼저 안다
		player.stats.stamina = mine
	player.stats.comfort = comfort
	player.waking.death_hit = hit


@rpc("authority", "call_remote", "reliable", 0)
func _things(d: Dictionary) -> void:
	if _mirror() != null:
		_mirror().show_things(d)


@rpc("authority", "call_remote", "reliable", 0)
func _progress(tech: Dictionary, objectives: Dictionary, have: int) -> void:
	if _mirror() == null:
		return
	var before := _mirror().tech.to_dict()
	_mirror().tech.from_dict(tech)
	_mirror().objectives.shown_count = have
	_mirror().objectives.from_dict(objectives)
	if _mirror().tech.to_dict() != before:
		_learned()


## 다른 사람이 연구하거나 설계도를 배웠다: 열려 있는 제작·건축 화면이 새로 쓰게 한다.
func _learned() -> void:
	if Players.me() != null:
		EventBus.inventory_changed.emit(Players.me().inventory)


@rpc("authority", "call_remote", "reliable", 0)
func _clock(d: Dictionary) -> void:
	if net.role == NetSession.Role.GUEST and net.in_world:
		WorldTime.follow(d)


@rpc("authority", "call_remote", "reliable", 0)
func show_text(text: String) -> void:
	if Players.me() != null:
		Players.me().tell(InputSetup.fill_keys(text))


@rpc("authority", "call_remote", "reliable", 0)
func play_sound(sound: String, db: float) -> void:
	if Players.me() != null and Sfx.has_sound(sound):
		Players.me().hear(sound, clampf(db, -40.0, 6.0))


@rpc("authority", "call_remote", "reliable", 0)
func _screened(what: String, args: Array) -> void:
	if Players.me() != null and SCREENED.has(StringName(what)):
		EventBus.emit_signal.callv([what] + args)


# ---------------------------------------------------------------- 손님의 요청

## 남의 방에 와 있는 사람의 요청이면 방장에게 보내고 true(부른 쪽은 여기서 아무것도 바꾸지 않는다). 혼자이거나 방장이면 false.
func asks(player: Node, what: StringName, args: Array) -> bool:
	if net.role != NetSession.Role.GUEST or not (player is Player) or not (player as Player).mirror:
		return false
	if what == &"request_cast":  # 찌와 줄은 던진 사람의 화면에서 돌고, 끌어온 것만 방장이 정한다
		return false
	if what == &"request_land_fish":
		_land.rpc_id(1, str(args[0].get("item", "")), int(args[0].get("n", 0)), str(args[1]), (player as Player).fishing.cast_at)
		return true
	var words: Variant = NetAsks.pack(what, args) if NetAsks.TABLE.has(what) else null
	if words != null:
		_ask.rpc_id(1, String(what), words, player.rotation.y, player.head.rotation.x)
		if what == &"request_open_machine":  # 창은 이 화면의 것이다
			EventBus.machine_opened.emit(args[0])
	elif _now() - _not_yet_at > 3.0:
		_not_yet_at = _now()
		(player as Player).tell(L.t("손님은 아직 할 수 없는 일입니다. 싸우기는 다음 판에서, 탈것과 시설은 그다음 판에서 열립니다"))
	return true


## yaw·pitch = 부탁한 순간에 바라보던 쪽. 움직임 소식은 따로 오므로 조준이 어긋나지 않게 함께 받는다.
@rpc("any_peer", "call_remote", "reliable", 0)
func _ask(what: String, words: Array, yaw: float, pitch: float) -> void:
	var p := _sender()
	if p == null or not p.here or not p.asks.spend(_now()) or not NetAsks.TABLE.has(StringName(what)) or not is_finite(yaw) or not is_finite(pitch):
		return
	var args: Variant = NetAsks.unpack(StringName(what), words, p.body)
	if args == null:
		return
	if what == "request_use_slot" and _reaches_out(p.body, args[0]):
		p.body.tell_with(func(_b: Player) -> String: return L.t("손님은 아직 이 물건을 쓸 수 없습니다"))
		return
	if NetAsks.TEARS_DOWN.has(StringName(what)) and not net.guests_tear_down():
		p.body.tell_with(func(_b: Player) -> String: return L.t("방장이 손님의 철거를 막아 두었습니다"))
		return
	if not p.body.stats.dead:
		p.body.rotation.y = wrapf(yaw, -PI, PI)
		p.body.head.rotation.x = clampf(pitch, -Player.PITCH_LIMIT, Player.PITCH_LIMIT)
	if what == "request_harvest" and not _may_swing(p.body, args[0]):
		return
	var group: StringName = NetAsks.TABLE[StringName(what)][0]
	p.body.in_words(func() -> Variant: return GameCommands.get(group).callv(what, [p.body] + args))
	p.things_changed = true
	if group == &"machines":
		net.world.look_around(p.body.global_position)
	elif what == "request_use_slot":
		progress_changed = true  # 설계도와 페인트 통은 방 모두의 것을 늘린다


## 손에 든 것의 간격보다 빨리 캘 수는 없다. 간격은 방장이 센다.
func _may_swing(body: Player, node: Node) -> bool:
	if not node is ResourceNode or not (node as ResourceNode).is_strike():
		return true
	if body.attack_cooldown_left > EARLY:
		return false
	body.attack_cooldown_left += float(body.arms.get_weapon_stats()["cooldown"])
	return true


## 이 물건을 쓰면 몸 밖의 세상(배, 지도의 표시)이 바뀌는가.
func _reaches_out(body: Player, slot: int) -> bool:
	var s: Variant = body.inventory.get_slot(slot)
	return s != null and (not VehicleDB.boat_of_item(s["id"]).is_empty() or s["id"] in [ItemCommands.STASH_NOTE, ItemCommands.BOTTLE_LETTER])


## 손님이 낚았다는 것: 낚싯대를 들고, 던진 곳이 가까운 물이고, 그 물에서 그 미끼로 낚이는 것이어야 받아 준다.
@rpc("any_peer", "call_remote", "reliable", 0)
func _land(item: String, n: int, bait: String, spot: Vector3) -> void:
	var p := _sender()
	if p == null or not p.here or not p.catches.spend(_now()) or not spot.is_finite() or not FishingDB.is_rod(p.body.equipped_id):
		return
	if spot.distance_to(p.body.global_position) > float(FishingDB.cfg()["cast"]["leash"]) + 6.0 or not (bait.is_empty() or p.body.inventory.count_item(bait) > 0):
		return
	for e: Dictionary in FishingDB.cfg()["catch"].get(FishingDB.water_at(p.body.water.gen_of(p.body), spot), []):
		if e["item"] == item and int(e["n"]) == n and FishingDB.weight_of(e, bait) > 0.0:
			p.body.in_words(func() -> Variant: return GameCommands.gather.request_land_fish(p.body, e, bait))
			p.things_changed = true
			return


## 쓰러진 뒤 일어나기(bed = 고른 침대의 번호, 0 = 마지막으로 잔 곳).
func ask_wake(bed: int) -> void:
	if net.role == NetSession.Role.GUEST and net.in_world:
		_wake.rpc_id(1, bed)


@rpc("any_peer", "call_remote", "reliable", 0)
func _wake(bed: int) -> void:
	var p := _sender()
	if p != null and p.here and p.body.stats.dead:
		p.body.waking.respawn_after_death(bed)

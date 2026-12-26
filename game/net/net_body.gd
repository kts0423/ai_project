## 손님의 몸과 가방: 방장이 계산한 것을 손님 화면으로 보내고, 손님이 한 일(먹기·입기·들기·일어나기)을 방장에게 부탁한다.
class_name NetBody
extends NetPart

const BODY_EVERY := 0.5
const CLOCK_EVERY := 5.0
## 손님이 지금 할 수 있는 요청(자기 몸과 가방)과 인자의 종류. 나머지는 다음 단계에서 연다
const OWN_REQUESTS := {
	&"request_use_slot": [TYPE_INT], &"request_wear": [TYPE_INT], &"request_take_off": [TYPE_STRING], &"request_move_slot": [TYPE_INT, TYPE_INT],
	&"request_split_slot": [TYPE_INT, TYPE_INT, TYPE_INT], &"request_change_filter": [TYPE_BOOL], &"request_equip": [TYPE_STRING], &"request_sort_bag": []}
## 손님의 화면으로 보내는 소식(EventBus의 신호)
const SCREENED := [&"player_damaged", &"player_died", &"player_respawned", &"player_shot_from", &"item_picked_up", &"harvested", &"came_home", &"item_crafted", &"player_slept"]
const THINGS := [&"inventory_changed", &"equipped_changed", &"gear_changed", &"ammo_changed"]

var clock_left := 0.0
var progress_changed := false
var _body_left := 0.0
var _not_yet_at := -10.0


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
	if clock_left <= 0.0:
		clock_left = CLOCK_EVERY
		_to_all(_clock, [WorldTime.save_state()])
	if progress_changed:
		progress_changed = false
		var host := Players.me()
		if host != null:
			_to_all(_progress, [host.tech.to_dict(), host.objectives.to_dict()])


func on_screened(what: StringName, args: Array, p: NetPerson) -> void:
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
func _progress(tech: Dictionary, objectives: Dictionary) -> void:
	if _mirror() != null:
		_mirror().tech.from_dict(tech)
		_mirror().objectives.from_dict(objectives)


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
	if OWN_REQUESTS.has(what):
		_ask.rpc_id(1, String(what), args)
	elif _now() - _not_yet_at > 3.0:
		_not_yet_at = _now()
		(player as Player).tell(L.t("손님은 아직 둘러보기만 할 수 있습니다. 캐기·짓기·싸우기는 다음 판에서 열립니다"))
	return true


@rpc("any_peer", "call_remote", "reliable", 0)
func _ask(what: String, args: Array) -> void:
	var p := _sender()
	if p == null or not p.here or not p.asks.spend(_now()) or not OWN_REQUESTS.has(StringName(what)):
		return
	var shape: Array = OWN_REQUESTS[StringName(what)]
	if args.size() != shape.size():
		return
	for i in args.size():
		if typeof(args[i]) != shape[i]:
			return
	if what == "request_use_slot" and _reaches_out(p.body, args[0]):
		p.body.tell_with(func(_b: Player) -> String: return L.t("손님은 아직 이 물건을 쓸 수 없습니다"))
		return
	p.body.in_words(func() -> Variant: return GameCommands.items.callv(what, [p.body] + args))
	p.things_changed = true


## 이 물건을 쓰면 몸 밖의 세상(배, 지도의 표시)이 바뀌는가.
func _reaches_out(body: Player, slot: int) -> bool:
	var s: Variant = body.inventory.get_slot(slot)
	return s != null and (not VehicleDB.boat_of_item(s["id"]).is_empty() or s["id"] in [ItemCommands.STASH_NOTE, ItemCommands.BOTTLE_LETTER, DecorDB.PAINT_CAN])


## 쓰러진 뒤 일어나기(bed = 고른 침대의 번호, 0 = 마지막으로 잔 곳).
func ask_wake(bed: int) -> void:
	if net.role == NetSession.Role.GUEST and net.in_world:
		_wake.rpc_id(1, bed)


@rpc("any_peer", "call_remote", "reliable", 0)
func _wake(bed: int) -> void:
	var p := _sender()
	if p != null and p.here and p.body.stats.dead:
		p.body.waking.respawn_after_death(bed)

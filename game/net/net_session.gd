## 함께 하기(자동 로드 Net): 방 열기·들어가기·나가기와 그 사이에 오가는 모든 소식.
## 방장의 게임이 서버를 겸한다. 결과가 남는 일은 방장이 정하고, 손님은 자기 이동과 시점만 스스로 한다.
## 혼자 하는 게임은 role이 SOLO인 것뿐이고 규칙은 같은 코드로 돈다.
class_name NetSession
extends Node

enum Role {SOLO, HOST, GUEST}

signal people_changed
signal progressed(step: String, ratio: float)  ## 들어가는 중: 지금 하는 일
signal refused(why: String)  ## 들어가지 못함(RoomDoor.reason_text)
signal room_changed  ## 공유기 결과처럼 방의 정보가 바뀜

const MOST_PEOPLE := 4
const LAG_EVERY := 3.0
const SILENT_SEC := 3.0
const PART_SEC := 2.5  # 상대가 마지막 말을 읽고 스스로 끊기를 기다리는 한도
const JOIN_WAIT := 9.0
const LOAD_WAIT := 150.0  # 섬을 만드는 데 이보다 오래 걸리면 내보낸다
const PART_BYTES := 24000
const MOST_BYTES := 48_000_000  # 풀었을 때 섬 상태의 가장 큰 크기
const LANGS := ["ko", "en"]
## 손님에게 보내지 않는 저장 칸: 움직이는 것들은 NetFoes가 따로 알리고, 손님 자신의 칸은 따로 넣는다
const NOT_SENT := ["player", "zombies", "animals", "scientists", "settlers", "vehicles"]
## 손님의 월드에서는 쉬는 것들: 무엇이 언제 어디에 나타날지는 방장이 정한다
const HOST_ONLY := ["RaidDirector", "Restock", "Settlers"]

var role := Role.SOLO
var people: Dictionary = {}  ## 자리 -> NetPerson(나 포함, 0 = 방장)
var my_seat := 0
var book := GuestBook.new()
var beacon := RoomBeacon.new()
var motion := NetMotion.new(self, "Motion")
var body := NetBody.new(self, "Body")
var talk := NetTalk.new(self, "Talk")
var world := NetWorld.new(self, "World")
var foes := NetFoes.new(self, "Foes")
var fight := NetFight.new(self, "Fight")
var sites := NetSites.new(self, "Sites")
var rides := NetRides.new(self, "Rides")
var back := NetReturn.new(self, "Back")
var seats := KeptSeats.new()  ## 방장: 끊긴 사람에게 맡아 둔 자리
var asking: NetPerson = null  ## 방장: 지금 이 손님의 부탁을 하는 중(제 화면에서 먼저 본 소리와 피를 다시 보내지 않게)
var room: Dictionary = {}  ## 연 방·들어간 방 {name, max, port, lock}
var rules: Dictionary = {}  ## 이 방의 규칙(RoomRules). 혼자면 {}
var router: Dictionary = {}  ## 공유기 포트를 연 결과(NetLink.open_router). 하지 않았으면 {}, 하는 중이면 {state: "asking"}
var pending_room: Dictionary = {}  ## 월드가 열리면 바로 열 방
var last_visit: Dictionary = {}  ## 마지막으로 들어간 방 {address, password}
var host_version := ""  ## 마지막으로 두드린 방의 게임 판
var ended := ""  ## 방이 끝나 시작 메뉴로 나온 까닭(메뉴가 보여 주고 지운다)
var busy := false  ## 들어가는 중
## 시험용: false면 월드를 열지 않고 받은 섬 상태를 welcome에만 넣는다.
var enters_world := true
var welcome: Dictionary = {}

var _link: NetLink = null
var _door := RoomDoor.new()
var _password := ""
var _parting: Array = []  # [NetLink, 닫을 때]: 작별 인사가 도착할 틈을 두는 연결
var _nonces: Dictionary = {}  # 접속 번호 -> 낸 문제
var _waiting: Dictionary = {}  # 접속 번호 -> 확인을 마친 손님의 답
var _parts: Array[PackedByteArray] = []
var _meta: Dictionary = {}
var _print := ""  # 이 방 섬의 지문
var _print_of: Array = []  # 지문을 낸 섬 [월드 판, 시드]
var _jobs: Array = []  # [Thread, 끝나면 부를 것]
var in_world := false  ## 월드에 들어와 움직이는 중
var _ending := false
var _joining := 0.0
var _lag_left := 0.0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	beacon.name = "Beacon"
	for part: Node in [beacon, motion, body, talk, world, foes, fight, sites, rides, back]:
		add_child(part)
	var api := multiplayer as SceneMultiplayer
	api.server_relay = false
	api.allow_object_decoding = false
	api.auth_timeout = 10.0
	api.auth_callback = _on_auth
	api.peer_authenticating.connect(_on_knock)
	api.peer_authentication_failed.connect(func(id: int) -> void: _forget_peer(id))
	api.peer_connected.connect(_on_peer_in)
	api.peer_disconnected.connect(_on_peer_out)
	api.connection_failed.connect(func() -> void: _lost("unreachable"))
	api.server_disconnected.connect(func() -> void: _lost("lost"))


func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST:
		leave()
		part_now(0.15)


func _exit_tree() -> void:
	leave()
	part_now()
	for j: Array in _jobs:
		(j[0] as Thread).wait_to_finish()


static func _now() -> float:
	return Time.get_ticks_msec() / 1000.0


func is_guest() -> bool:
	return role == Role.GUEST


func is_host() -> bool:
	return role == Role.HOST


## 다른 사람이 함께 있어 게임을 멈출 수 없는가.
func is_shared() -> bool:
	return role == Role.GUEST or (role == Role.HOST and people.size() > 1)


## 화면을 덮는 메뉴가 열리고 닫힐 때 게임을 멈추거나 푼다. 함께 하는 중이면 멈추지 않는다.
func hold(on: bool) -> void:
	get_tree().paused = on and not is_shared()


## 방장에게서 한참 소식이 없는가(끊겼다고 치기 전에 화면에 알린다).
func is_host_silent() -> bool:
	return role == Role.GUEST and in_world and people.has(0) and not (people[0] as NetPerson).track.is_empty() and (people[0] as NetPerson).track.age(_now()) > SILENT_SEC


func others() -> Array[NetPerson]:
	var out: Array[NetPerson] = []
	for s: int in people:
		if s != my_seat:
			out.append(people[s])
	return out


func me() -> NetPerson:
	return people.get(my_seat)


## 내 이름과 모습(설정에 적어 둔 것).
static func my_name() -> String:
	var n := NetWords.plain(str(Settings.get_value("person_name")), NetWords.PERSON_NAME)
	return n if not n.is_empty() else L.t("생존자")


static func my_look() -> String:
	var look := str(Settings.get_value("person_look"))
	return look if SurvivorDB.characters().has(look) else str(SurvivorDB.characters()[0])


# ---------------------------------------------------------------- 방 열기 (방장)

## 지금 하는 게임을 방으로 연다. want = {name, max, password, router, port(선택)}. 열었으면 "", 아니면 까닭 글.
func open_room(want: Dictionary) -> String:
	if role != Role.SOLO or Players.me() == null:
		return L.t("지금은 방을 열 수 없습니다")
	part_now()
	_link = NetLink.new()
	var port := int(want.get("port", NetLink.PORT))
	var most := clampi(int(want.get("max", MOST_PEOPLE)), 2, MOST_PEOPLE)
	var err := FAILED
	for i in 4:  # 다른 프로그램이 쓰는 번호면 다음 번호
		err = _link.open(port + i, most - 1)
		if err == OK:
			port += i
			break
	if err != OK:
		_link = null
		return L.t("방을 열지 못했습니다 (UDP 포트 %d번이 이미 쓰이고 있음)") % port
	role = Role.HOST
	my_seat = 0
	var host := NetPerson.new()
	host.name = my_name()
	host.look = my_look()
	host.here = true
	host.lag = 0
	people = {0: host}
	var title := NetWords.plain(str(want.get("name", "")), NetWords.ROOM_NAME)
	room = {"name": title if not title.is_empty() else L.t("%s의 섬") % host.name, "max": most, "port": port, "lock": not str(want.get("password", "")).is_empty()}
	rules = RoomRules.from_settings()
	_door = RoomDoor.new()
	_door.password = str(want.get("password", ""))
	_door.room_name = room["name"]
	in_world = true
	multiplayer.multiplayer_peer = _link.peer
	_print_of = []
	_take_print()
	router = {}
	if bool(want.get("router", false)):
		router = {"state": "asking", "address": ""}
		_work(NetLink.open_router.bind(port), _on_router)
	_tell_beacon()
	people_changed.emit()
	return ""


## 지금 섬의 지문을 낸다. 방을 연 채 다른 섬의 저장을 불러왔으면 새로 낸다.
func _take_print() -> void:
	var gen := chunks().gen
	var island := [gen.world_version, gen.seed_value]
	if _print_of == island:
		return
	_print_of = island
	_print = ""
	_work(IslandPrint.of.bindv(island), func(p: String) -> void:
		if _print_of == island:
			_print = p)


func _on_router(r: Dictionary) -> void:
	if role != Role.HOST:
		_work(NetLink.close_router.bind(r["router"], int(room.get("port", NetLink.PORT))), func(_x: Variant) -> void: pass)
		return
	router = r
	room_changed.emit()


func _tell_beacon() -> void:
	beacon.answer_with({"id": GuestBook.my_key().sha256_text().left(12), "name": room["name"], "now": people.size() + seats.count(), "max": room["max"], "lock": room["lock"], "version": RoomDoor.version(), "port": room["port"]})


func chunks() -> ChunkManager:
	return get_tree().get_first_node_in_group("chunk_manager") as ChunkManager


## 오래 걸리는 일을 작업 스레드에서 하고 결과를 then에 넘긴다.
func _work(job: Callable, then: Callable) -> void:
	var t := Thread.new()
	t.start(job)
	_jobs.append([t, then])


# ---------------------------------------------------------------- 문 앞

func _on_knock(id: int) -> void:
	if role != Role.HOST:
		return
	_nonces[id] = RoomDoor.fresh_nonce()
	(multiplayer as SceneMultiplayer).send_auth(id, var_to_bytes(_door.hello(_nonces[id])))


func _on_auth(id: int, words: PackedByteArray) -> void:
	if words.size() > RoomDoor.MAX_BYTES:
		return
	var v: Variant = NetWords.read(words)
	if role == Role.HOST:
		_judge(id, v)
	elif role == Role.GUEST and id == 1 and v is Dictionary:
		_at_the_door(v)


func _judge(id: int, answer: Variant) -> void:
	if not _nonces.has(id):
		return
	var why := _door.judge(answer, _nonces[id], _link.address_of(id), _now())
	_nonces.erase(id)
	var old := _person_with(answer["key"]) if why.is_empty() else null
	if why.is_empty() and people.size() + _waiting.size() + seats.count(answer["key"]) - (1 if old != null else 0) >= int(room["max"]):
		why = "full"
	var api := multiplayer as SceneMultiplayer
	api.send_auth(id, var_to_bytes({"ok": why.is_empty(), "why": why}))
	if not why.is_empty():
		_drop_later(id)
		return
	if old != null:  # 끊긴 줄 모르고 남아 있던 자리
		_send_off(old, "again")
	_waiting[id] = answer
	api.complete_auth(id)


func _person_with(key: String) -> NetPerson:
	for p: NetPerson in people.values():
		if p.key == key and p.seat != 0:
			return p
	return null


## 마지막 말이 도착할 틈을 두고 끊는다.
func _drop_later(id: int) -> void:
	var link := _link
	link.flush()
	await get_tree().create_timer(PART_SEC, true, false, true).timeout
	if link == _link and (id in multiplayer.get_peers() or id in (multiplayer as SceneMultiplayer).get_authenticating_peers()):
		link.peer.disconnect_peer(id)


func _forget_peer(id: int) -> void:
	_nonces.erase(id)
	_waiting.erase(id)


# ---------------------------------------------------------------- 손님이 들어옴 (방장)

## 문을 지난 것을 양쪽이 모두 안 뒤에 섬을 보낸다. 방장만 알 때 보내면, 문을 지났다는 소식을 잃어버려 다시 받는 동안
## 다른 줄로 먼저 도착한 섬 조각을 손님이 버린다.
func _on_peer_in(id: int) -> void:
	if role == Role.GUEST and id == 1:
		_inside.rpc_id(1)


@rpc("any_peer", "call_remote", "reliable", 0)
func _inside() -> void:
	var id := multiplayer.get_remote_sender_id()
	if role != Role.HOST or not _waiting.has(id):
		return
	var a: Dictionary = _waiting.get(id, {})
	_waiting.erase(id)
	if a.is_empty() or Players.me() == null:
		_drop_later(id)
		return
	var p := NetPerson.new()
	p.peer = id
	p.key = a["key"]
	p.seat = _free_seat(p.key)
	p.returned = seats.has(p.key)
	seats.give_up(p.key)
	p.name = _free_name(NetWords.plain(a["name"], NetWords.PERSON_NAME))
	p.look = a["look"] if SurvivorDB.characters().has(a["look"]) else my_look()
	p.lang = a["lang"] if LANGS.has(a["lang"]) else "en"
	p.since = _now()
	people[p.seat] = p
	_link.set_pace(id, true)
	_give_body(p)
	_send_island(p)
	_roster_changed()


## 앉던 자리가 비어 있으면 그 자리, 아니면 아무에게도 맡아 두지 않은 첫 자리.
func _free_seat(key: String) -> int:
	var mine := seats.seat_of(key)
	if mine != 0 and not people.has(mine):
		return mine
	var free := range(1, MOST_PEOPLE).filter(func(s: int) -> bool: return not people.has(s))
	var open := free.filter(func(s: int) -> bool: return not seats.is_kept(s, key))
	return (open if not open.is_empty() else free)[0]


## 월드에 들어와 있는 손님들.
func guests() -> Array[NetPerson]:
	var out: Array[NetPerson] = []
	for p: NetPerson in people.values():
		if p.seat != 0 and p.here:
			out.append(p)
	return out


func _free_name(want: String) -> String:
	var base := want if not want.is_empty() else L.t("생존자")
	var out := base
	var n := 2
	while people.values().any(func(p: NetPerson) -> bool: return p.name == out):
		out = "%s %d" % [base, n]
		n += 1
	return out


## 손님의 몸을 월드에 세운다: 왔던 사람이면 지난번 그대로, 처음이면 방장 곁에 빈손으로.
func _give_body(p: NetPerson) -> void:
	var host := Players.me()
	var it := Players.add_body(host.get_parent(), "Guest%d" % p.seat, GuestPlace.beside(host), p.lang)
	p.body = it
	it.unnoticed = true  # 섬을 만드는 동안은 적이 건드리지 않는다(_arrived)
	it.waking.spawn_position = host.waking.spawn_position
	var state := book.state_of(p.key)
	p.fresh = state.is_empty()
	if not state.is_empty():
		it.load_state(state.merged({"tech": host.tech.to_dict()}))
		p.place = book.place_of(p.key)
		GuestPlace.bring(it, p.place)
		if it.stats.dead:
			it.waking.respawn_after_death()
	if not own_tech():
		it.tech = host.tech  # 연구와 설계도는 방 전체가 함께 쓴다
	elif p.fresh and host.tech.enabled:
		it.tech.start_new()
	it.objectives.active = false
	it.post = GuestBody.new(it)
	it.told.connect(func(text: String) -> void: to(p, body.show_text, [text]))
	it.heard.connect(func(sound: String, db: float) -> void:
		if asking != p or not body.guessed:
			to(p, body.play_sound, [sound, db]))
	it.screened.connect(body.on_screened.bind(p))
	it.post.placed.connect(func(got_off: bool) -> void: motion.put(p, got_off))
	it.post.pushed.connect(func(by: Vector3) -> void: to(p, motion.shove, [by]))


## 지금 섬의 상태를 저장 묶음 그대로 줄여서 나눠 보낸다.
func _send_island(p: NetPerson) -> void:
	_take_print()
	var data := SaveSystem.build_save_data()
	p.owed.clear()  # 여기까지는 이 묶음에 들어 있다
	data.erase("guests")  # 다른 손님의 가방과 열쇠는 방장만 가진다
	for k: String in NOT_SENT:
		(data["nodes"] as Dictionary).erase(k)
	var host := Players.me()
	data["nodes"][Player.PERSIST_KEY] = p.body.save_state().merged({"objectives": host.objectives.to_dict()}, true)
	var raw := JSON.stringify(data).to_utf8_buffer()  # 저장 파일과 같은 모양이라 불러오기가 그대로 읽는다
	var small := raw.compress(FileAccess.COMPRESSION_ZSTD)
	var count := ceili(small.size() / float(PART_BYTES))
	var gen := chunks().gen
	to(p, _island_begins, [{"raw": raw.size(), "parts": count, "bytes": small.size(), "seed": gen.seed_value, "world": gen.world_version, "seat": p.seat,
		"room": {"name": room["name"], "max": room["max"], "port": room["port"], "lock": room["lock"], "rules": rules}}])
	for i in count:
		to(p, _island_part, [small.slice(i * PART_BYTES, mini((i + 1) * PART_BYTES, small.size()))])


@rpc("any_peer", "call_remote", "reliable", 0)
func _arrived() -> void:
	var p := sender()
	if p == null or p.here:
		return
	p.here = true
	if GuestPlace.settle(p.body, Players.me(), p.place, p.fresh) and not p.fresh:
		p.body.tell_with(func(_p: Player) -> String: return L.t("떠났던 자리에 설 수 없어 방장 곁에서 이어 합니다"))
	p.body.unnoticed = false
	_link.set_pace(p.peer, false)
	motion.put(p)
	p.things_changed = true
	to(p, _rules_now, [rules])  # 섬을 만드는 동안 바뀌었을 수 있다
	fight.welcome(p)
	sites.welcome(p)
	rides.welcome(p)
	body.clock_left = 0.0
	_roster_changed()
	_announce(func() -> String: return L.josa(L.t("%s님이(가) 돌아왔습니다" if p.returned else "%s님이(가) 들어왔습니다") % p.name), p)


func sender() -> NetPerson:
	var id := multiplayer.get_remote_sender_id()
	for p: NetPerson in people.values():
		if p.peer == id and p.seat != 0:
			return p
	return null


func to(p: NetPerson, what: Callable, args: Array) -> void:
	if role == Role.HOST and p.peer != 0 and p.peer in multiplayer.get_peers():
		what.rpc_id.callv([p.peer] + args)


## 월드에 들어와 있는 손님 모두에게.
func to_all(what: Callable, args: Array, besides: NetPerson = null) -> void:
	for p: NetPerson in people.values():
		if p.seat != 0 and p.here and p != besides:
			to(p, what, args)


## 방의 소식을 모두에게(사람마다 자기 말로).
func _announce(say: Callable, besides: NetPerson = null) -> void:
	if Players.me() != null:
		Players.me().tell(say.call())
	for p: NetPerson in people.values():
		if p.seat != 0 and p.here and p != besides:
			to(p, body.show_text, [L.read_as(p.lang, say)])


func _roster_changed() -> void:
	if is_shared():
		get_tree().paused = false  # 방장이 일시정지 메뉴를 열어 둔 채여도 손님의 게임은 흐른다
	to_all(_roster, [people.values().map(func(p: NetPerson) -> Dictionary: return p.about())])
	_tell_beacon()
	people_changed.emit()


func _on_peer_out(id: int) -> void:
	if role != Role.HOST:
		return
	_forget_peer(id)
	for p: NetPerson in people.values():
		if p.peer == id and p.seat != 0:
			_remove(p)
			return


## 스스로 나간다는 인사. 이것 없이 끊기면 자리를 맡아 둔다.
@rpc("any_peer", "call_remote", "reliable", 0)
func _leaving() -> void:
	var p := sender()
	if p != null:
		p.sent_off = true


## 자리를 비운다. 몸과 가방은 적어 두었다가 다시 오면 돌려준다.
func _remove(p: NetPerson) -> void:
	if is_instance_valid(p.body):
		p.body.seat.get_off(true)
	book.note(p)
	people.erase(p.seat)
	if not p.sent_off:
		seats.keep(p, _now())
	if is_instance_valid(p.body):
		p.body.queue_free()
		p.body.remove_from_group(Players.GROUP)
	if is_instance_valid(p.view):
		p.view.queue_free()
	_roster_changed()
	if p.here:
		_announce(func() -> String: return L.josa(L.t("%s님이(가) 나갔습니다" if p.sent_off else "%s님의 연결이 끊겼습니다. 돌아올 수 있게 자리를 비워 둡니다") % p.name))


## 끊긴 사람을 더 기다리지 않고 자리를 내준다.
func let_seat_go(key: String) -> void:
	seats.give_up(key)
	_tell_beacon()
	people_changed.emit()


## 손님을 내보낸다.
func kick(seat: int) -> void:
	if role == Role.HOST and seat != 0 and people.has(seat):
		_send_off(people[seat], "kicked")


## 손님도 지은 것을 허물 수 있는가(방장이 정한다).
static func guests_tear_down() -> bool:
	return bool(Settings.get_value("guests_tear_down"))


## 서로의 공격에 다치는 방인가.
func friendly_fire() -> bool:
	return role != Role.SOLO and bool(rules.get("friendly_fire", false))


## 연구와 설계도를 저마다 따로 익히는 방인가.
func own_tech() -> bool:
	return bool(rules.get("own_tech", false))


## 방장이 규칙을 바꾼다(RoomRules.SHAPE의 이름). 방이 열려 있으면 모두에게 알린다.
func set_rule(what: String, v: Variant) -> void:
	Settings.set_value(what, v, true)
	if role != Role.HOST or what == "own_tech" or rules[what] == v:
		return
	rules[what] = v
	to_all(_rules_now, [rules])
	if what == "friendly_fire":
		_announce(func() -> String: return L.t("이제 서로의 공격에 다칩니다") if v else L.t("이제 서로의 공격에 다치지 않습니다"))
	room_changed.emit()


@rpc("authority", "call_remote", "reliable", 0)
func _rules_now(d: Dictionary) -> void:
	rules = RoomRules.read(d)
	room_changed.emit()


func _send_off(p: NetPerson, why: String) -> void:
	p.sent_off = true
	to(p, _bye, [why])
	_drop_later(p.peer)
	_remove(p)


## 저장에 넣을 손님들. 지금 와 있는 사람도 함께.
func guests_state() -> Dictionary:
	for p: NetPerson in people.values():
		if p.seat != 0:
			book.note(p)
	return book.pages


# ---------------------------------------------------------------- 들어가기 (손님)

func join(address: String, password := "") -> void:
	back.stop()
	_join(address, password)


## 끊긴 방에 다시(NetReturn).
func go_back() -> void:
	_join(last_visit["address"], last_visit["password"])


func _join(address: String, password: String) -> void:
	if role != Role.SOLO or busy:
		return
	var where := NetLink.parse_address(address)
	host_version = ""
	if where.is_empty():
		refused.emit.call_deferred("address")
		return
	_link = NetLink.new()
	if _link.join(where[0], where[1]) != OK:
		_link = null
		refused.emit.call_deferred("unreachable")
		return
	role = Role.GUEST
	busy = true
	ended = ""
	last_visit = {"address": address.strip_edges(), "password": password}
	_password = password
	_joining = JOIN_WAIT
	_parts.clear()
	_meta = {}
	_print = ""
	in_world = false
	multiplayer.multiplayer_peer = _link.peer
	progressed.emit("connect", 0.0)


func _at_the_door(v: Dictionary) -> void:
	if v.has("ok"):
		if v["ok"] is bool and v["ok"]:
			(multiplayer as SceneMultiplayer).complete_auth(1)
			_joining = LOAD_WAIT
			_link.set_pace(1, true)
		else:
			_lost(str(v.get("why", "broken")))
		return
	var why := RoomDoor.check_hello(v)
	host_version = NetWords.plain(str(v.get("version", "")), 16)
	if why.is_empty() and v["lock"] and _password.is_empty():
		why = "locked"
	if not why.is_empty():
		_lost(why)
		return
	var card := {"key": GuestBook.my_key(), "name": my_name(), "look": my_look(), "lang": TranslationServer.get_locale().left(2)}
	(multiplayer as SceneMultiplayer).send_auth(1, var_to_bytes(RoomDoor.reply(card, _password, v["nonce"])))


@rpc("authority", "call_remote", "reliable", 2)
func _island_begins(meta: Dictionary) -> void:
	if not NetWords.fits(meta, {"raw": TYPE_INT, "parts": TYPE_INT, "bytes": TYPE_INT, "seed": TYPE_INT, "world": TYPE_INT, "seat": TYPE_INT, "room": TYPE_DICTIONARY}) or meta["raw"] > MOST_BYTES:
		_lost("broken")
		return
	_meta = meta
	_parts.clear()
	my_seat = meta["seat"]
	room = meta["room"]
	rules = RoomRules.read(room.get("rules"))
	progressed.emit("island", 0.0)
	_work(IslandPrint.of.bind(meta["world"], meta["seed"]), func(p: String) -> void:
		if role == Role.GUEST and _meta == meta:
			_meta["mine"] = p
			_try_enter())


@rpc("authority", "call_remote", "reliable", 2)
func _island_part(bytes: PackedByteArray) -> void:
	if _meta.is_empty() or _parts.size() >= int(_meta["parts"]):
		return
	_parts.append(bytes)
	progressed.emit("island", _parts.size() / float(_meta["parts"]))
	_try_enter()


@rpc("authority", "call_remote", "reliable", 2)
func _island_print(p: String) -> void:
	if not _meta.is_empty():
		_meta["theirs"] = p
		_try_enter()


## 섬 상태와 두 지문이 모두 모이면 견주어 보고 들어간다.
func _try_enter() -> void:
	if _parts.size() < int(_meta["parts"]) or not _meta.has("mine") or not _meta.has("theirs") or not welcome.is_empty():
		return
	if _meta["mine"] != _meta["theirs"]:
		_lost("island")
		return
	var small := PackedByteArray()
	for b in _parts:
		small.append_array(b)
	_parts.clear()
	var v: Variant = JSON.parse_string(small.decompress(int(_meta["raw"]), FileAccess.COMPRESSION_ZSTD).get_string_from_utf8())
	if not NetWords.fits(v, {"game": TYPE_STRING, "version": TYPE_FLOAT, "nodes": TYPE_DICTIONARY}):
		_lost("broken")
		return
	welcome = v
	progressed.emit("enter", 1.0)
	if enters_world:
		SaveSystem.pending_load_slot = ""
		SaveSystem.pending_new_game = false
		SaveSystem.pending_island = welcome
		LoadingScreen.enter_world(get_tree())


## 월드 장면이 막 만들어졌을 때(OpenWorld._ready): 받은 섬 상태를 펼친다.
func unpack_island(world: Node) -> void:
	var player := world.get_node("Player") as Player
	player.mirror = true
	WorldTime.following = true
	for n: String in HOST_ONLY:
		var node := world.get_node_or_null(n)
		if node != null:
			node.process_mode = Node.PROCESS_MODE_DISABLED
	for n: String in ["ZombieSpawner", "Animals", "Scientists"]:
		world.get_node(n).set("enabled", false)
	var ok := SaveSystem.apply_save_data(SaveSystem.pending_island) == OK
	SaveSystem.pending_island = {}
	EventBus.game_loaded.emit("", ok)
	if not ok:
		_lost("broken")


## 불러오는 화면이 걷힐 때(LoadingScreen).
func world_ready() -> void:
	if not pending_room.is_empty():
		var want := pending_room
		pending_room = {}
		var why := open_room(want)
		Players.me().tell(why if not why.is_empty() else L.t("방 '%s'을(를) 열었습니다. Esc 메뉴의 '함께 하기'에서 주소를 볼 수 있습니다") % room["name"])
	if role == Role.GUEST:
		arrive()
	elif not ended.is_empty() and _went_as_guest():
		_to_menu()


## 들어오는 사이에 방이 끝났으면 손님의 월드만 남아 있다.
func _went_as_guest() -> bool:
	return Players.me() != null and Players.me().mirror


func arrive() -> void:
	in_world = true
	busy = false
	_joining = 0.0
	_link.set_pace(1, false)
	_arrived.rpc_id(1)


@rpc("authority", "call_remote", "reliable", 0)
func _roster(list: Array) -> void:
	var seats := {}
	for d: Variant in list:
		if not NetWords.fits(d, {"seat": TYPE_INT, "name": TYPE_STRING, "look": TYPE_STRING, "here": TYPE_BOOL, "lag": TYPE_INT}) or d["seat"] < 0 or d["seat"] >= MOST_PEOPLE:
			continue
		var p: NetPerson = people.get(d["seat"])
		if p == null or p.name != d["name"]:
			if p != null and is_instance_valid(p.view):
				p.view.queue_free()
			p = NetPerson.new()
			p.seat = d["seat"]
			people[p.seat] = p
		p.name = NetWords.plain(d["name"], NetWords.PERSON_NAME + 4)
		p.look = d["look"] if SurvivorDB.characters().has(d["look"]) else my_look()
		p.here = d["here"]
		p.lag = d["lag"]
		seats[p.seat] = true
	for s: int in people.keys():
		if not seats.has(s):
			if is_instance_valid(people[s].view):
				people[s].view.queue_free()
			people.erase(s)
	people_changed.emit()


# ---------------------------------------------------------------- 나가기·끊김

@rpc("authority", "call_remote", "reliable", 0)
func _bye(why: String) -> void:
	_lost(why)


## 방을 닫거나 방에서 나간다. 월드는 그대로 둔다(손님이면 부른 쪽이 메뉴로 보낸다).
func leave() -> void:
	if role == Role.SOLO:
		return
	if role == Role.GUEST and 1 in multiplayer.get_peers():
		_leaving.rpc_id(1)
	if role == Role.HOST:
		guests_state()
		for p: NetPerson in people.values():
			to(p, _bye, ["closed"])
		if router.get("router") != null:
			_work(NetLink.close_router.bind(router["router"], int(room["port"])), func(_x: Variant) -> void: pass)
		for p: NetPerson in people.values():
			if is_instance_valid(p.body):
				p.body.remove_from_group(Players.GROUP)
				p.body.queue_free()
	_clean()


## 떠난 방의 연결을 마저 닫는다. 프로그램이 꺼지는 때에는 wait초 동안 인사말이 나가기를 기다린다.
func part_now(wait := 0.0) -> void:
	var until := _now() + wait
	while not _parting.is_empty() and _now() < until:
		_poll_parting()
		OS.delay_msec(5)
	for p: Array in _parting:
		(p[0] as NetLink).close()
	_parting.clear()


func _poll_parting() -> void:
	for p: Array in _parting.duplicate():
		var link: NetLink = p[0]
		if _now() > float(p[1]) or link.is_quiet():
			link.close()
			_parting.erase(p)
		else:
			link.peer.poll()


func _clean() -> void:
	beacon.stop()
	for p: NetPerson in people.values():
		if is_instance_valid(p.view):
			p.view.queue_free()
	people = {}
	seats.clear()
	my_seat = 0
	rules = {}
	busy = false
	_ending = false
	in_world = false
	_nonces.clear()
	_waiting.clear()
	_parts.clear()
	_meta = {}
	body.clear()
	foes.clear()
	fight.clear()
	sites.clear()
	rides.clear()
	motion.clear()
	welcome = {}
	router = {}
	if _link != null:
		if role == Role.GUEST:
			_link.say_bye()
		_link.flush()
		_parting.append([_link, _now() + PART_SEC])
		_link = null
	role = Role.SOLO
	multiplayer.multiplayer_peer = OfflineMultiplayerPeer.new()
	people_changed.emit()


## 손님: 들어가지 못했거나 방이 끝났다. 통신을 읽는 중에 불리므로 연결은 이 프레임이 끝날 때 정리한다.
func _lost(why: String) -> void:
	if role == Role.GUEST and not _ending:
		_ending = true
		_end_visit.call_deferred(why)


func _end_visit(why: String) -> void:
	var inside := enters_world and not welcome.is_empty()
	_clean()
	if not inside:
		refused.emit(why)
		return
	ended = why
	if why == "lost":
		back.begin()
	else:
		back.stop()
	if not LoadingScreen.is_up(get_tree()):  # 불러오는 중이면 다 걷힌 뒤에(world_ready)
		_to_menu()


## 월드 장면이 사라짐(메뉴로 나가거나 다른 저장을 엶).
func world_gone() -> void:
	WorldTime.following = false
	leave()


func _to_menu() -> void:
	SaveSystem.pending_island = {}
	get_tree().paused = false
	get_tree().change_scene_to_file(PauseMenu.MAIN_MENU)


# ---------------------------------------------------------------- 매 프레임

func _process(delta: float) -> void:
	for j: Array in _jobs.duplicate():
		if not (j[0] as Thread).is_alive():
			_jobs.erase(j)
			(j[1] as Callable).call((j[0] as Thread).wait_to_finish())
	_poll_parting()
	if role == Role.SOLO:
		return
	if role == Role.GUEST and _joining > 0.0:
		_joining -= delta
		if _joining <= 0.0:
			_lost("unreachable" if _meta.is_empty() else "lost")
			return
	if role == Role.HOST:
		_tend(delta)
	for part: NetPart in [body, motion, talk, world, foes, fight, sites, rides]:
		part.tick(delta)


## 방장: 섬을 만드는 중인 손님을 돌보고, 오가는 시간을 잰다.
func _tend(delta: float) -> void:
	for p: NetPerson in people.values():
		if p.seat != 0 and not p.here:
			if not _print.is_empty() and not p.printed:
				p.printed = true
				to(p, _island_print, [_print])
			if _now() - p.since > LOAD_WAIT:
				_send_off(p, "lost")
	_lag_left -= delta
	if _lag_left <= 0.0:
		_lag_left = LAG_EVERY
		if seats.expire(_now()):
			_tell_beacon()
			people_changed.emit()
		for p: NetPerson in people.values():
			if p.seat != 0 and p.peer in multiplayer.get_peers():
				p.lag = _link.lag_of(p.peer)
		if people.size() > 1:
			to_all(_roster, [people.values().map(func(p: NetPerson) -> Dictionary: return p.about())])
			people_changed.emit()

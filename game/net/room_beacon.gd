## 같은 공유기 안에서 방 찾기. 손님이 "방 있나요"를 둘레에 뿌리면(UDP) 방장이 방 이름과 자리를 답한다.
## 방장은 먼저 떠들지 않으므로 방을 찾는 사람이 없을 때 통신은 없다.
class_name RoomBeacon
extends Node

signal rooms_changed

const PORTS := [28770, 28771, 28772]  # 한 컴퓨터에 게임이 둘이어도 서로 다른 곳에서 듣는다
const ASK := "ZSROOM?"
const ANSWER := "ZSROOM!"
## 물음은 이 길이까지 채워 보낸다: 답이 물음보다 길면 남을 괴롭히는 데 쓰일 수 있다
const ASK_BYTES := 400
const ASK_EVERY := 1.5
const FORGET_SEC := 5.0
const MAX_ROOMS := 32

## 지금 답할 방 {name, now, max, lock, version, port}. 비어 있으면 답하지 않는다.
var room: Dictionary = {}
var looking := false
var rooms: Array = []  ## 찾은 방 {name, now, max, lock, version, address, seen}
var _ear := PacketPeerUDP.new()
var _mouth := PacketPeerUDP.new()
var _ask_left := 0.0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS


func _exit_tree() -> void:
	stop()


## 방이 있다고 답하기 시작한다.
func answer_with(about: Dictionary) -> bool:
	room = about
	if _ear.is_bound():
		return true
	for p: int in PORTS:
		if _ear.bind(p) == OK:
			return true
	return false


func look() -> void:
	looking = true
	rooms.clear()
	_ask_left = 0.0
	if not _mouth.is_bound():
		_mouth.bind(0)
		_mouth.set_broadcast_enabled(true)


func stop_looking() -> void:
	looking = false
	_mouth.close()


func stop() -> void:
	room = {}
	_ear.close()
	stop_looking()


func _process(delta: float) -> void:
	if _ear.is_bound():
		_answer()
	if looking:
		_ask_left -= delta
		if _ask_left <= 0.0:
			_ask_left = ASK_EVERY
			_ask()
		_hear()


func _ask() -> void:
	var words := ASK.to_utf8_buffer()
	words.resize(ASK_BYTES)
	var spots := {"255.255.255.255": true, "127.0.0.1": true}
	for a in NetLink.home_addresses():  # 랜 카드가 여럿이면 255.255.255.255는 한쪽으로만 나간다
		spots[a.get_slice(".", 0) + "." + a.get_slice(".", 1) + "." + a.get_slice(".", 2) + ".255"] = true
	for s: String in spots:
		for p: int in PORTS:
			_mouth.set_dest_address(s, p)
			_mouth.put_packet(words)


func _answer() -> void:
	for i in 16:
		if _ear.get_available_packet_count() == 0:
			return
		var words := _ear.get_packet()
		if room.is_empty() or words.size() != ASK_BYTES or words.slice(0, ASK.length()).get_string_from_ascii() != ASK:
			continue
		var out := ANSWER.to_utf8_buffer()
		out.append_array(var_to_bytes(room))
		if out.size() <= ASK_BYTES:
			_ear.set_dest_address(_ear.get_packet_ip(), _ear.get_packet_port())
			_ear.put_packet(out)


func _hear() -> void:
	var now := Time.get_ticks_msec() / 1000.0
	var changed := false
	for i in 32:
		if _mouth.get_available_packet_count() == 0:
			break
		var words := _mouth.get_packet()
		var r := read_answer(words)
		if r.is_empty():
			continue
		r["seen"] = now
		r["address"] = "%s:%d" % [_mouth.get_packet_ip(), int(r["port"])]
		changed = _keep(r) or changed
	var before := rooms.size()
	rooms = rooms.filter(func(r: Dictionary) -> bool: return now - float(r["seen"]) < FORGET_SEC)
	if changed or rooms.size() != before:
		rooms_changed.emit()


## 방 하나를 적어 둔다. 이 컴퓨터의 방은 여러 주소로 들리므로 id로 묶고 127.0.0.1은 뒤로 미룬다. 새로 알게 된 것이 있으면 true.
func _keep(r: Dictionary) -> bool:
	for i in rooms.size():
		var old: Dictionary = rooms[i]
		if old["id"] == r["id"]:
			if str(r["address"]).begins_with("127.") and not str(old["address"]).begins_with("127."):
				r["address"] = old["address"]
			rooms[i] = r
			return ["name", "now", "max", "lock", "version", "address"].any(func(k: String) -> bool: return old[k] != r[k])
	if rooms.size() >= MAX_ROOMS:
		return false
	rooms.append(r)
	return true


## 받은 답을 읽는다. 모양이 다르면 {}.
static func read_answer(words: PackedByteArray) -> Dictionary:
	if words.size() <= ANSWER.length() or words.size() > ASK_BYTES or words.slice(0, ANSWER.length()).get_string_from_ascii() != ANSWER:
		return {}
	var v: Variant = NetWords.read(words.slice(ANSWER.length()))
	if not NetWords.fits(v, {"id": TYPE_STRING, "name": TYPE_STRING, "now": TYPE_INT, "max": TYPE_INT, "lock": TYPE_BOOL, "version": TYPE_STRING, "port": TYPE_INT}):
		return {}
	var r: Dictionary = v
	r["name"] = NetWords.plain(r["name"], NetWords.ROOM_NAME)
	return r if r["port"] > 0 and r["port"] < 65536 and not str(r["name"]).is_empty() else {}

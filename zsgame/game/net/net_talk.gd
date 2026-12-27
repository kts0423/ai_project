## 채팅과 위치 표시.
class_name NetTalk
extends NetPart

signal said(person: String, text: String, color: Color)
signal marked(at: Vector3, person: String, color: Color)

const MARK_FAR := 320.0


func say(text: String) -> void:
	var t := NetWords.plain(text, NetWords.CHAT)
	if t.is_empty() or net.me() == null:
		return
	if net.role == NetSession.Role.HOST:
		_spread_words(net.people[0], t)
	elif net.role == NetSession.Role.GUEST:
		_say.rpc_id(1, t)


@rpc("any_peer", "call_remote", "reliable", 0)
func _say(text: String) -> void:
	var p := _sender()
	var t := NetWords.plain(text.left(NetWords.CHAT * 2), NetWords.CHAT)
	if p != null and p.here and not t.is_empty() and p.words.spend(_now()):
		_spread_words(p, t)


func _spread_words(p: NetPerson, text: String) -> void:
	said.emit(p.name, text, p.color())
	_to_all(_said, [p.seat, text])


@rpc("authority", "call_remote", "reliable", 0)
func _said(seat: int, text: String) -> void:
	if net.people.has(seat):
		said.emit(net.people[seat].name, NetWords.plain(text, NetWords.CHAT), net.people[seat].color())


## 내가 바라보는 곳을 모두에게 표시한다. 표시했으면 true.
func mark(at: Vector3) -> bool:
	if net.me() == null or not net.in_world:
		return false
	if net.role == NetSession.Role.HOST:
		_spread_mark(net.people[0], at)
	else:
		_mark.rpc_id(1, at)
	return true


@rpc("any_peer", "call_remote", "reliable", 0)
func _mark(at: Vector3) -> void:
	var p := _sender()
	if p != null and p.here and at.is_finite() and at.distance_to(p.body.global_position) < MARK_FAR and p.marks.spend(_now()):
		_spread_mark(p, at)


func _spread_mark(p: NetPerson, at: Vector3) -> void:
	marked.emit(at, p.name, p.color())
	_to_all(_marked, [p.seat, at])


@rpc("authority", "call_remote", "reliable", 0)
func _marked(seat: int, at: Vector3) -> void:
	if net.people.has(seat) and at.is_finite():
		marked.emit(at, net.people[seat].name, net.people[seat].color())

## 함께 하기(NetSession)의 한 부분. RPC는 노드 경로로 찾으므로 Net의 자식으로 있어야 한다.
class_name NetPart
extends Node

var net: NetSession


func _init(session: NetSession, part_name: String) -> void:
	net = session
	name = part_name


func tick(_delta: float) -> void:
	pass


func _sender() -> NetPerson:
	return net.sender()


func _to(p: NetPerson, what: Callable, args: Array) -> void:
	net.to(p, what, args)


func _to_all(what: Callable, args: Array) -> void:
	net.to_all(what, args)


static func _now() -> float:
	return Time.get_ticks_msec() / 1000.0


## 남의 방에 와 있을 때의 내 몸. 아니면 null.
func _mirror() -> Player:
	var player := Players.me()
	return player if net.role == NetSession.Role.GUEST and player != null and player.mirror else null

## mp_probe.gd가 쓰는 노드: 클라이언트 → 서버 요청, 서버 → 모두 결과(서버가 판정하는 구조).
extends Node

var requests := []
var results := []


@rpc("any_peer", "call_remote", "reliable")
func request_place(type: String, pos: Vector3) -> void:
	if not multiplayer.is_server():
		return
	var from := multiplayer.get_remote_sender_id()
	requests.append({"from": from, "type": type, "pos": pos})
	# 서버가 판정한 결과만 모두에게 알린다(클라이언트는 직접 상태를 바꾸지 않음)
	place_result.rpc(type, pos, true)


@rpc("authority", "call_local", "reliable")
func place_result(type: String, pos: Vector3, ok: bool) -> void:
	results.append({"type": type, "pos": pos, "ok": ok})

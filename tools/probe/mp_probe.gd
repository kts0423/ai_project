## 멀티플레이 가능성 확인용(개발용, 게임에 포함 안 됨): 한 프로세스에서 ENet 서버·클라이언트를 띄워
## 접속 → 클라이언트가 서버에 "요청" RPC → 서버가 판정해 모두에게 결과 RPC를 보내는지 본다.
## 실행: godot --headless --path . res://tools/probe/mp_probe.tscn
extends Node

const PORT := 24565
var server_node: Node
var client_node: Node
var got_on_server := []
var got_on_client := []


func _ready() -> void:
	print("classes ENet=%s Spawner=%s Synchronizer=%s SceneMultiplayer=%s" % [ClassDB.class_exists("ENetMultiplayerPeer"), ClassDB.class_exists("MultiplayerSpawner"), ClassDB.class_exists("MultiplayerSynchronizer"), ClassDB.class_exists("SceneMultiplayer")])
	server_node = preload("res://tools/probe/mp_probe_peer.gd").new()
	server_node.name = "Game"
	client_node = preload("res://tools/probe/mp_probe_peer.gd").new()
	client_node.name = "Game"
	var s_root := Node.new()
	s_root.name = "S"
	var c_root := Node.new()
	c_root.name = "C"
	add_child(s_root)
	add_child(c_root)
	s_root.add_child(server_node)
	c_root.add_child(client_node)
	var s_api := SceneMultiplayer.new()
	var c_api := SceneMultiplayer.new()
	get_tree().set_multiplayer(s_api, s_root.get_path())
	get_tree().set_multiplayer(c_api, c_root.get_path())
	var sp := ENetMultiplayerPeer.new()
	print("server create: ", error_string(sp.create_server(PORT, 4)))
	s_api.multiplayer_peer = sp
	var cp := ENetMultiplayerPeer.new()
	print("client create: ", error_string(cp.create_client("127.0.0.1", PORT)))
	c_api.multiplayer_peer = cp
	var t0 := Time.get_ticks_msec()
	while c_api.get_unique_id() == 0 or cp.get_connection_status() != MultiplayerPeer.CONNECTION_CONNECTED:
		await get_tree().process_frame
		if Time.get_ticks_msec() - t0 > 5000:
			print("RESULT=FAIL(connect timeout)")
			get_tree().quit(1)
			return
	print("connected in %d ms, client id=%d, server peers=%s" % [Time.get_ticks_msec() - t0, c_api.get_unique_id(), s_api.get_peers()])
	client_node.rpc_id(1, "request_place", "foundation", Vector3(1, 2, 3))
	t0 = Time.get_ticks_msec()
	while client_node.results.is_empty() and Time.get_ticks_msec() - t0 < 5000:
		await get_tree().process_frame
	print("server received: ", server_node.requests)
	print("client received: ", client_node.results)
	var ok: bool = server_node.requests.size() == 1 and client_node.results.size() == 1 and client_node.results[0]["ok"] == true
	print("RESULT=%s" % ("PASS" if ok else "FAIL"))
	get_tree().quit(0 if ok else 1)

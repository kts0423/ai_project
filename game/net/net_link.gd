## 컴퓨터 사이를 잇는 길. 지금은 Godot에 들어 있는 ENet(UDP)이고, 다른 방식으로 바꿀 때는 이 파일만 고친다.
## 주소 읽기·내 주소 찾기·공유기 포트 열기(UPnP)도 여기서 한다.
class_name NetLink
extends RefCounted

const PORT := 28760
const CHANNELS := 5  # 0 = 소식과 몸 상태, 1 = 사람의 움직임, 2 = 섬 상태, 3 = 적의 움직임, 4 = 적의 소식
## 응답이 없을 때 끊긴 것으로 보는 시간(ms): 섬을 만드는 동안은 화면이 몇 초 멈추므로 넉넉히, 함께 걷는 동안은 짧게
const PATIENCE_LOADING := Vector2i(30000, 60000)
const PATIENCE_PLAYING := Vector2i(8000, 14000)
## 안부를 묻는 간격(ms). 잃어버린 소식을 다시 보내기까지의 시간은 답이 오는 데 걸린 시간으로 정해지는데, 섬을 만드느라 멈춘
## 상대에게 안부를 물으면 그 값이 몇 초로 부풀어, 들어온 직후에 잃어버린 소식이 한참 뒤에 간다. 그래서 그동안은 묻지 않는다.
const PING_LOADING := 120000
const PING_PLAYING := 250
const THROTTLE_EVERY := 5000  # ms. ENet의 기본값
const UPNP_WAIT_MS := 2500
const VPN_NAMES := ["tailscale", "zerotier", "radmin", "hamachi", "wireguard", "openvpn"]

var peer := ENetMultiplayerPeer.new()


## 방을 연다. seats = 들어올 수 있는 손님 수(자리가 찼다고 알려 줄 여유를 더 둔다).
func open(port: int, seats: int) -> Error:
	return peer.create_server(port, seats + 4, CHANNELS)


func join(address: String, port: int) -> Error:
	return peer.create_client(address, port, CHANNELS)


## 상대가 섬을 만드는 중(loading)인지 함께 걷는 중인지에 맞춘다.
func set_pace(id: int, loading: bool) -> void:
	var p := _packet_peer(id)
	if p != null:
		var wait := PATIENCE_LOADING if loading else PATIENCE_PLAYING
		p.set_timeout(0, wait.x, wait.y)
		p.ping_interval(PING_LOADING if loading else PING_PLAYING)
		# ENet은 답이 늦어지면 움직임 소식을 스스로 버린다. 왕복 시간이 들쭉날쭉한 길에서는 거의 다 버려 상대가 몇 초씩 멈춰 보였다.
		# 한 사람의 움직임은 초당 1KB 안팎이라 막을 까닭이 없다.
		p.throttle_configure(THROTTLE_EVERY, ENetPacketPeer.PACKET_THROTTLE_SCALE, 0)


## 오가는 데 걸리는 시간(ms). 모르면 -1.
func lag_of(id: int) -> int:
	var p := _packet_peer(id)
	return roundi(p.get_statistic(ENetPacketPeer.PEER_ROUND_TRIP_TIME)) if p != null else -1


## 상대의 IP. 모르면 "".
func address_of(id: int) -> String:
	var p := _packet_peer(id)
	return p.get_remote_address() if p != null else ""


func _packet_peer(id: int) -> ENetPacketPeer:
	return peer.get_peer(id) if peer.get_connection_status() != MultiplayerPeer.CONNECTION_DISCONNECTED else null


## 손님: 방장에게 간다고 알린다(잃어버리면 다시 보낸다). 다 끊길 때까지 poll을 계속 불러야 한다.
func say_bye() -> void:
	if peer.get_connection_status() == MultiplayerPeer.CONNECTION_CONNECTED:
		_packet_peer(1).peer_disconnect_later()  # 바로 끊으면 앞에 보낸 인사가 버려진다
	else:
		peer.close()


## 쌓인 것을 바로 내보낸다(끊기 직전의 인사말).
func flush() -> void:
	if peer.get_connection_status() != MultiplayerPeer.CONNECTION_DISCONNECTED:
		peer.host.flush()


## 이어져 있는 상대가 없는가.
func is_quiet() -> bool:
	return peer.get_connection_status() == MultiplayerPeer.CONNECTION_DISCONNECTED \
		or not peer.host.get_peers().any(func(p: ENetPacketPeer) -> bool: return p.get_state() != ENetPacketPeer.STATE_DISCONNECTED)


func close() -> void:
	if peer.get_connection_status() != MultiplayerPeer.CONNECTION_DISCONNECTED:
		peer.close()


# ---------------------------------------------------------------- 주소

## "192.168.0.5", "192.168.0.5:28761", "[::1]:28760", "my.home.net" → [주소, 포트]. 읽을 수 없으면 [].
static func parse_address(text: String) -> Array:
	var t := text.strip_edges()
	var port := PORT
	if t.begins_with("["):
		var end := t.find("]")
		if end < 0:
			return []
		var tail := t.substr(end + 1)
		t = t.substr(1, end - 1)
		if not tail.is_empty():
			if not tail.begins_with(":") or not tail.substr(1).is_valid_int():
				return []
			port = tail.substr(1).to_int()
	elif t.count(":") == 1:
		if not t.get_slice(":", 1).is_valid_int():
			return []
		port = t.get_slice(":", 1).to_int()
		t = t.get_slice(":", 0)
	if t.is_empty() or t.length() > 253 or port < 1 or port > 65535:
		return []
	for c in t:
		if not (c.is_valid_identifier() or c.is_valid_int() or c in ".-:%"):
			return []
	return [t, port]


## 사람에게 알려 줄 모양. 기본 포트면 주소만 적는다.
static func show_address(address: String, port: int) -> String:
	var a := "[%s]" % address if address.contains(":") else address
	return a if port == PORT else "%s:%d" % [a, port]


## 같은 공유기의 사람에게 알려 줄 이 컴퓨터의 주소들(IPv4). 가장 흔한 집 주소가 먼저.
static func home_addresses() -> PackedStringArray:
	var out: Array = []
	var vpn := vpn_addresses()
	for a in IP.get_local_addresses():
		if is_home(a) and not vpn.has(a):
			out.append(a)
	out.sort_custom(func(a: String, b: String) -> bool: return a.begins_with("192.168.") and not b.begins_with("192.168."))
	if out.is_empty():  # 학교나 회사처럼 집 주소가 아닌 곳
		out = Array(IP.get_local_addresses()).filter(func(a: String) -> bool: return a.is_valid_ip_address() and not vpn.has(a) and not a.contains(":") and not a.begins_with("127.") and not a.begins_with("169.254."))
	return PackedStringArray(out)


## 떨어진 컴퓨터들을 한 네트워크로 묶는 프로그램(VPN)이 이 컴퓨터에 준 주소들(IPv4). 랜 카드의 이름으로 알아본다.
static func vpn_addresses(cards: Array = IP.get_local_interfaces()) -> PackedStringArray:
	var out: PackedStringArray = []
	for card: Dictionary in cards:
		var title := ("%s %s" % [card.get("friendly", ""), card.get("name", "")]).to_lower()
		if VPN_NAMES.any(func(n: String) -> bool: return title.contains(n)):
			for a: String in card.get("addresses", []):
				if a.is_valid_ip_address() and not a.contains(":") and not a.begins_with("169.254."):
					out.append(a)
	return out


## 통신사가 여러 집을 묶거나 VPN이 나눠 주는 주소(100.64~100.127)인가.
static func is_carrier(address: String) -> bool:
	var p := address.split(".")
	return p.size() == 4 and p[0] == "100" and p[1].to_int() >= 64 and p[1].to_int() <= 127


## 집 안에서만 통하는 IPv4 주소인가.
static func is_home(address: String) -> bool:
	var p := address.split(".")
	if p.size() != 4:
		return false
	var a := p[0].to_int()
	var b := p[1].to_int()
	return a == 10 or (a == 192 and b == 168) or (a == 172 and b >= 16 and b <= 31)


## 인터넷에서 바로 찾아올 수 있는 IPv4 주소인가. 통신사가 여러 집을 묶은 주소(100.64~127)도 안 된다.
static func is_public(address: String) -> bool:
	var p := address.split(".")
	if p.size() != 4 or is_home(address):
		return false
	var a := p[0].to_int()
	var b := p[1].to_int()
	return a > 0 and a < 224 and a != 127 and not (a == 169 and b == 254) and not is_carrier(address)


# ---------------------------------------------------------------- 공유기 포트 열기

## 공유기에 UDP port를 이 컴퓨터로 보내 달라고 한다. 몇 초 걸리므로 작업 스레드에서 부른다.
## 결과 {state, address, router}(router = 나중에 도로 닫을 때 쓸 것): "open" = 인터넷에서 address로 들어올 수 있음, "none" = 공유기가 대답하지 않음,
## "refused" = 공유기가 거절함, "nested" = 열렸지만 공유기 위에 또 공유기(통신사)가 있어 밖에서 못 옴.
static func open_router(port: int) -> Dictionary:
	var up := UPNP.new()
	if up.discover(UPNP_WAIT_MS, 2, "InternetGatewayDevice") != UPNP.UPNP_RESULT_SUCCESS or up.get_gateway() == null or not up.get_gateway().is_valid_gateway():
		return {"state": "none", "address": "", "router": null}
	if up.add_port_mapping(port, port, "ZSGame", "UDP") != UPNP.UPNP_RESULT_SUCCESS:
		return {"state": "refused", "address": "", "router": null}
	var out := up.query_external_address()
	return {"state": "open" if is_public(out) else "nested", "address": out, "router": up}


static func close_router(router: UPNP, port: int) -> void:
	if router != null:
		router.delete_port_mapping(port, "UDP")

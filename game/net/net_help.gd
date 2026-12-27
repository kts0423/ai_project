## 방에 들어가지 못할 때의 도움말: 까닭과 적은 주소를 보고 할 일을 알려 주는 글과, 처음부터 읽는 안내.
class_name NetHelp
extends RefCounted


## 들어가지 못한 까닭에, 적은 주소와 상대의 판으로 알 수 있는 것을 더한 글.
static func why(reason: String, address: String, host_version := "") -> String:
	match reason:
		"unreachable":
			var hint := _hint(kind_of(address, IP.get_local_addresses(), NetLink.vpn_addresses()))
			return RoomDoor.reason_text(reason) + ("" if hint.is_empty() else "\n" + hint)
		"version":
			if not host_version.is_empty() and host_version != RoomDoor.version():
				return L.t("게임 판이 다릅니다. 방장 v%s, 나 v%s. %s") % [host_version, RoomDoor.version(),
					L.t("내 게임을 새 판으로 바꾸세요") if is_older(RoomDoor.version(), host_version) else L.t("방장이 게임을 새 판으로 바꿔야 합니다")]
	return RoomDoor.reason_text(reason)


## "0.9.1"이 "0.10.0"보다 앞선 판인가.
static func is_older(a: String, b: String) -> bool:
	var x := a.split(".")
	var y := b.split(".")
	for i in maxi(x.size(), y.size()):
		var p := x[i].to_int() if i < x.size() else 0
		var q := y[i].to_int() if i < y.size() else 0
		if p != q:
			return p < q
	return false


## 적은 주소의 종류: self(이 컴퓨터), near(같은 공유기로 보임), far_home(다른 집의 안쪽 주소), vpn, carrier(통신사나 VPN의 주소인데 나는 그 안에 없음),
## internet, name(이름), "" = 읽을 수 없음. mine = 이 컴퓨터의 주소들.
static func kind_of(address: String, mine: PackedStringArray, vpn: PackedStringArray) -> String:
	var where := NetLink.parse_address(address)
	if where.is_empty():
		return ""
	var a: String = where[0]
	if not a.is_valid_ip_address():
		return "name"
	if a.begins_with("127.") or a == "::1" or mine.has(a):
		return "self"
	if Array(vpn).any(func(v: String) -> bool: return v.get_slice(".", 0) == a.get_slice(".", 0)):
		return "vpn"
	if NetLink.is_carrier(a):
		return "carrier"
	if NetLink.is_home(a):
		return "near" if Array(mine).any(func(m: String) -> bool: return m.count(".") == 3 and m.get_slice(".", 0) == a.get_slice(".", 0) and m.get_slice(".", 1) == a.get_slice(".", 1) and m.get_slice(".", 2) == a.get_slice(".", 2)) else "far_home"
	return "internet"


static func _hint(kind: String) -> String:
	match kind:
		"self":
			return L.t("이 컴퓨터의 주소입니다. 다른 사람의 방이면 방장 화면의 '함께 하기' 창에 나오는 주소를 적으세요")
		"near":
			return L.t("같은 공유기의 주소로 보입니다. 방장 컴퓨터의 방화벽이 이 게임을 막고 있을 수 있습니다 (연결 도움말 1번)")
		"far_home":
			return L.t("다른 집의 안쪽 주소로 보입니다. 같은 공유기가 아니면 방장의 인터넷 주소가 필요합니다 (연결 도움말 2번)")
		"vpn":
			return L.t("VPN 주소로 보입니다. 두 컴퓨터 모두 그 프로그램에서 같은 네트워크에 들어와 켜져 있는지 확인하세요")
		"carrier":
			return L.t("인터넷에서 바로 찾아갈 수 없는 주소입니다. 방장과 같은 VPN에 들어가 있어야 합니다 (연결 도움말 3번)")
		"internet":
			return L.t("방장의 공유기가 UDP %d번을 방장 컴퓨터로 보내는지 확인하세요 (연결 도움말 2번). 같은 집이면 안쪽 주소로 들어가세요") % NetLink.PORT
		"name":
			return L.t("이름으로 된 주소를 찾지 못했을 수 있습니다. 숫자로 된 주소로 해 보세요")
	return ""


## 처음부터 읽는 안내 [[제목, [줄, …]], …].
static func guide() -> Array:
	return [
		[L.t("1. 같은 공유기에 있을 때"), [
			L.t("한 사람이 방을 열면 다른 사람의 '함께 하기' 창에 방이 저절로 나옵니다. 누르면 들어갑니다."),
			L.t("방이 나오지 않으면 방장 화면에 적힌 '같은 공유기' 주소를 적고 들어가세요."),
			L.t("방을 처음 열 때 Windows가 방화벽에 대해 물으면 '허용'을 누르세요. 거절했다면 Windows 보안의 '방화벽 및 네트워크 보호'에서 '방화벽에서 앱 허용'을 열어 이 게임을 켜세요."),
			L.t("손님용 와이파이나 공용 와이파이는 컴퓨터끼리 잇는 것을 막아 둔 곳이 많습니다."),
		]],
		[L.t("2. 멀리 있을 때: 인터넷"), [
			L.t("방장이 '인터넷에서도 들어올 수 있게 공유기 열기'를 켜고 방을 엽니다. 공유기가 받아 주면 '인터넷' 주소가 나옵니다. 그 주소를 알려 주세요."),
			L.t("공유기가 받지 않으면 방장이 공유기 설정 화면의 '포트 포워딩'에서 UDP %d번을 방장 컴퓨터의 '같은 공유기' 주소로 보내게 합니다.") % NetLink.PORT,
			L.t("통신사의 공유기가 하나 더 있다고 나오면 이 방법으로는 들어올 수 없습니다. 3번으로 하세요."),
			L.t("인터넷 주소를 아는 사람은 누구나 들어올 수 있으니 비밀번호를 정하고, 함께 할 사람에게만 알려 주세요."),
		]],
		[L.t("3. 그래도 안 될 때: VPN"), [
			L.t("떨어진 컴퓨터를 한 네트워크로 묶어 주는 프로그램(Tailscale, ZeroTier 등)을 모두가 깔고 같은 네트워크에 들어갑니다. 이 게임과는 상관없는 다른 회사의 프로그램입니다."),
			L.t("방장이 방을 열고 'VPN'이라고 적힌 주소를 알려 주면, 그 주소로 들어갑니다."),
		]],
		[L.t("4. 알아 둘 것"), [
			L.t("모두 같은 판이어야 합니다. 내 게임은 v%s입니다.") % RoomDoor.version(),
			L.t("연결이 끊기면 저절로 다시 이어 봅니다. 방장은 %d분 동안 자리를 맡아 두고, 몸과 가방은 방장의 저장에 남습니다.") % roundi(KeptSeats.HOLD_SEC / 60.0),
			L.t("방장이 게임을 끄면 방도 닫힙니다. 다음에 방장이 같은 섬을 다시 열면 이어서 할 수 있습니다."),
		]],
	]

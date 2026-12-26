## 방 문: 들어오려는 컴퓨터가 같은 게임인지, 비밀번호를 아는지 방에 들이기 전에 확인한다.
## 방장이 먼저 자기 게임의 판·월드 판·데이터 지문과 한 번 쓰는 문제(nonce)를 보내고, 손님은 비밀번호로 푼 답을 보낸다.
## 비밀번호 자체는 오가지 않는다.
class_name RoomDoor
extends RefCounted

const GAME := "zsgame"
const HELLO := {"game": TYPE_STRING, "version": TYPE_STRING, "world": TYPE_INT, "data": TYPE_STRING, "nonce": TYPE_PACKED_BYTE_ARRAY, "lock": TYPE_BOOL, "room": TYPE_STRING}
const ANSWER := {"key": TYPE_STRING, "name": TYPE_STRING, "look": TYPE_STRING, "lang": TYPE_STRING, "version": TYPE_STRING, "data": TYPE_STRING, "proof": TYPE_PACKED_BYTE_ARRAY}
const KEY_CHARS := 32
const PASSWORD := 32  # 비밀번호의 가장 긴 글자 수
const NONCE_BYTES := 32
const MAX_BYTES := 1024
## 같은 주소에서 비밀번호를 이만큼 틀리면 한동안 받지 않는다
const MAX_WRONG := 5
const WRONG_REST_SEC := 60.0

static var _data_print := ""

var password := ""
var room_name := ""
var _wrong: Dictionary = {}  # 주소 -> [틀린 횟수, 마지막 시각(초)]


static func version() -> String:
	return str(ProjectSettings.get_setting("application/config/version", "?"))


## 규칙이 적힌 데이터 파일(data/*.json) 전체의 지문. 한 글자라도 다르면 두 컴퓨터의 계산이 어긋난다.
static func data_print() -> String:
	if _data_print.is_empty():
		var h := HashingContext.new()
		h.start(HashingContext.HASH_SHA256)
		var names := Array(DirAccess.get_files_at("res://data")).filter(func(f: String) -> bool: return f.ends_with(".json"))
		names.sort()
		for f: String in names:
			h.update(f.to_utf8_buffer())
			h.update(FileAccess.get_file_as_string("res://data/" + f).replace("\r\n", "\n").to_utf8_buffer())  # 윈도우에서 받은 소스는 줄 끝이 다를 수 있다
		_data_print = h.finish().hex_encode().left(16)
	return _data_print


static func fresh_nonce() -> PackedByteArray:
	return Crypto.new().generate_random_bytes(NONCE_BYTES)


## 비밀번호로 푼 답. 문제가 매번 달라 엿들은 답은 다시 쓸 수 없다.
static func prove(secret: String, nonce: PackedByteArray) -> PackedByteArray:
	return Crypto.new().hmac_digest(HashingContext.HASH_SHA256, (GAME + secret).to_utf8_buffer(), nonce)


# ---------------------------------------------------------------- 방장

func hello(nonce: PackedByteArray) -> Dictionary:
	return {"game": GAME, "version": version(), "world": TerrainGen.LATEST_WORLD, "data": data_print(), "nonce": nonce, "lock": not password.is_empty(), "room": room_name}


## 손님의 답을 보고 들일지 정한다. 들일 수 있으면 "", 아니면 까닭(REASONS의 이름).
func judge(answer: Variant, nonce: PackedByteArray, address: String, now: float) -> String:
	if not NetWords.fits(answer, ANSWER) or (answer["key"] as String).length() != KEY_CHARS or not (answer["key"] as String).is_valid_hex_number():
		return "broken"
	if answer["version"] != version():
		return "version"
	if answer["data"] != data_print():
		return "data"
	if password.is_empty():
		return ""
	var w: Array = _wrong.get(address, [0, 0.0])
	if now - float(w[1]) > WRONG_REST_SEC:
		w = [0, now]
	if int(w[0]) >= MAX_WRONG:
		return "rest"
	if Crypto.new().constant_time_compare(answer["proof"], prove(password, nonce)):
		_wrong.erase(address)
		return ""
	_wrong[address] = [int(w[0]) + 1, now]
	return "password"


# ---------------------------------------------------------------- 손님

## 방장의 인사를 보고 들어가도 되는지. 되면 "".
static func check_hello(h: Variant) -> String:
	if not NetWords.fits(h, HELLO) or h["game"] != GAME or (h["nonce"] as PackedByteArray).size() != NONCE_BYTES:
		return "broken"
	if h["version"] != version() or h["world"] != TerrainGen.LATEST_WORLD:
		return "version"
	return "data" if h["data"] != data_print() else ""


static func reply(me: Dictionary, secret: String, nonce: PackedByteArray) -> Dictionary:
	return {"key": me["key"], "name": me["name"], "look": me["look"], "lang": me["lang"], "version": version(), "data": data_print(), "proof": prove(secret, nonce)}


## 들어가지 못했거나 끊긴 까닭을 사람에게 보일 글로.
static func reason_text(why: String) -> String:
	match why:
		"address":
			return L.t("주소를 읽을 수 없습니다. 예: 192.168.0.5 또는 192.168.0.5:28760")
		"unreachable":
			return L.t("방을 찾지 못했습니다. 주소가 맞는지, 방장이 방을 열었는지 확인하세요")
		"broken":
			return L.t("상대가 이 게임이 아니거나 알아들을 수 없는 답을 했습니다")
		"version":
			return L.t("방장과 게임 판이 다릅니다. 두 사람 모두 같은 판으로 맞추세요 (내 판 v%s)") % version()
		"data":
			return L.t("방장과 게임 데이터가 다릅니다. 두 사람 모두 같은 파일을 받아 다시 설치하세요")
		"password":
			return L.t("비밀번호가 맞지 않습니다")
		"locked":
			return L.t("비밀번호가 있는 방입니다. 비밀번호를 적고 다시 들어가세요")
		"rest":
			return L.t("비밀번호를 여러 번 틀렸습니다. 1분 뒤에 다시 해 보세요")
		"full":
			return L.t("방에 자리가 없습니다")
		"island":
			return L.t("두 컴퓨터가 만든 섬의 모양이 다릅니다. 이대로는 함께 할 수 없습니다")
		"kicked":
			return L.t("방장이 내보냈습니다")
		"closed":
			return L.t("방장이 방을 닫았습니다")
		"again":
			return L.t("같은 사람이 다른 곳에서 들어와 이 연결을 끊었습니다")
	return L.t("방장과 연결이 끊겼습니다")

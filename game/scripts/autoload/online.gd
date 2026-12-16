extends Node
## 온라인 랭킹 (무한 모드): 게스트 로그인 + 점수 저장소.
## 서버는 Firebase 익명 인증과 Cloud Firestore 를 REST 로 사용합니다 (별도 SDK 없음).
## - 게스트 계정에는 이메일·이름 같은 개인정보가 없습니다. 기기에 저장된 토큰만으로 식별합니다.
## - 서버 설정(res://online_config.cfg)이 없으면 모든 기능이 꺼지고 게임은 그대로 동작합니다.
## - 오프라인일 때 세운 기록은 보관했다가 다음 접속 때 다시 올립니다.
## 서버 쪽 규칙/설정: backend/firebase/

signal state_changed

const CONFIG_PATH := "res://online_config.cfg"
var local_path := "user://online.cfg"  # 테스트에서 바꿀 수 있게 var
const COLLECTION := "endless_scores"
const TOP_LIMIT := 50
const NICK_MIN := 2
const NICK_MAX := 12
const TIMEOUT := 10.0

var api_key := ""
var project_id := ""
var auth_emulator := ""  # 예: "127.0.0.1:9099" (로컬 테스트 서버)
var firestore_emulator := ""  # 예: "127.0.0.1:8080"

# 기기에 저장되는 게스트 정보
var uid := ""
var refresh_token := ""
var nickname := ""
var submitted: Dictionary = {}  # 서버에 올라간 내 최고 기록
var pending: Dictionary = {}  # 아직 못 올린 최고 기록

var _id_token := ""
var _id_token_exp := 0.0
var _flushing := false


func _ready() -> void:
	load_config()
	load_local()
	if is_joined() and not pending.is_empty():
		flush_pending.call_deferred()


# ---------------------------------------------------------------- 설정 / 로컬 저장

func load_config(path: String = CONFIG_PATH) -> void:
	var cf := ConfigFile.new()
	if cf.load(path) != OK:
		return
	configure({
		"api_key": cf.get_value("firebase", "api_key", ""),
		"project_id": cf.get_value("firebase", "project_id", ""),
		"auth_emulator": cf.get_value("firebase", "auth_emulator", ""),
		"firestore_emulator": cf.get_value("firebase", "firestore_emulator", ""),
	})


func configure(c: Dictionary) -> void:
	api_key = str(c.get("api_key", ""))
	project_id = str(c.get("project_id", ""))
	auth_emulator = str(c.get("auth_emulator", ""))
	firestore_emulator = str(c.get("firestore_emulator", ""))


func is_configured() -> bool:
	return api_key != "" and project_id != ""


func is_joined() -> bool:
	return is_configured() and refresh_token != "" and nickname != ""


func load_local() -> void:
	var cf := ConfigFile.new()
	if cf.load(local_path) != OK:
		return
	uid = cf.get_value("guest", "uid", "")
	refresh_token = cf.get_value("guest", "refresh_token", "")
	nickname = cf.get_value("guest", "nickname", "")
	submitted = cf.get_value("guest", "submitted", {})
	pending = cf.get_value("guest", "pending", {})


func save_local() -> void:
	var cf := ConfigFile.new()
	cf.set_value("guest", "uid", uid)
	cf.set_value("guest", "refresh_token", refresh_token)
	cf.set_value("guest", "nickname", nickname)
	cf.set_value("guest", "submitted", submitted)
	cf.set_value("guest", "pending", pending)
	cf.save(local_path)


## 기기에 저장된 게스트 정보를 지웁니다 (서버 기록은 그대로). 테스트용.
func reset_local() -> void:
	uid = ""
	refresh_token = ""
	nickname = ""
	submitted = {}
	pending = {}
	_id_token = ""
	_id_token_exp = 0.0
	if FileAccess.file_exists(local_path):
		DirAccess.remove_absolute(ProjectSettings.globalize_path(local_path))
	state_changed.emit()


# ---------------------------------------------------------------- 닉네임

## 앞뒤 공백을 지우고, 연속 공백을 하나로 줄입니다.
static func clean_nickname(n: String) -> String:
	var parts: Array[String] = []
	for p in n.strip_edges().split(" ", false):
		parts.append(p)
	return " ".join(parts)


## 문제가 없으면 "" , 있으면 안내 문구를 돌려줍니다.
static func nickname_error(n: String) -> String:
	var c := clean_nickname(n)
	if c.length() < NICK_MIN or c.length() > NICK_MAX:
		return "닉네임은 %d~%d자로 정해 주세요" % [NICK_MIN, NICK_MAX]
	for ch in c:
		var code := ch.unicode_at(0)
		var ok := (code >= 0xAC00 and code <= 0xD7A3) \
			or (code >= 0x30 and code <= 0x39) \
			or (code >= 0x41 and code <= 0x5A) \
			or (code >= 0x61 and code <= 0x7A) \
			or ch == " " or ch == "_" or ch == "-"
		if not ok:
			return "한글·영문·숫자·공백·_·- 만 쓸 수 있어요"
	return ""


# ---------------------------------------------------------------- 공개 기능

## 게스트로 참여: 익명 계정을 만들고 닉네임을 정합니다.
## 이미 세운 무한 모드 최고 기록이 있으면 바로 랭킹에 올립니다.
func join(nick: String, local_best: Dictionary = {}) -> Dictionary:
	if not is_configured():
		return _fail("not_configured")
	var err := nickname_error(nick)
	if err != "":
		return _fail("bad_nickname", err)
	var s := await _ensure_session()
	if not s["ok"]:
		return s
	nickname = clean_nickname(nick)
	if not local_best.is_empty():
		_queue(local_best)
	save_local()
	state_changed.emit()
	if not pending.is_empty():
		await flush_pending()
	return {"ok": true}


## 닉네임 변경. 이미 올린 기록이 있으면 서버 문서도 바꿉니다.
func change_nickname(nick: String) -> Dictionary:
	var err := nickname_error(nick)
	if err != "":
		return _fail("bad_nickname", err)
	if not is_joined():
		return _fail("not_joined")
	var c := clean_nickname(nick)
	if not submitted.is_empty():
		var rec := submitted.duplicate()
		var r := await _write_score(rec, c)
		if not r["ok"]:
			return r
	nickname = c
	save_local()
	state_changed.emit()
	return {"ok": true}


## 무한 모드 한 판이 끝났을 때 부릅니다. 서버 기록보다 좋으면 올립니다.
## 돌려주는 값: {"ok", "status": "not_configured"|"not_joined"|"not_best"|"submitted"|"queued", "rank"}
func report_endless(stats: Dictionary) -> Dictionary:
	if not is_configured():
		return {"ok": false, "status": "not_configured"}
	var rec := make_record(float(stats.get("time", 0.0)), int(stats.get("bosses", 0)),
		int(stats.get("level", 1)), int(stats.get("kills", 0)), str(stats.get("char", GameData.selected_char)))
	if not _better(rec, _best_known()):
		return {"ok": true, "status": "not_best"}
	_queue(rec)
	save_local()
	if not is_joined():
		return {"ok": true, "status": "not_joined"}
	var r := await flush_pending()
	if not r["ok"]:
		return {"ok": false, "status": "queued", "error": r.get("error", "")}
	var rk := await fetch_my_rank()
	return {"ok": true, "status": "submitted", "rank": rk.get("rank", 0)}


static func make_record(time: float, bosses: int, level: int, kills: int, char_id: String) -> Dictionary:
	return {"time_ds": int(floor(time * 10.0)), "bosses": maxi(0, bosses), "level": maxi(1, level),
		"kills": maxi(0, kills), "char": char_id.left(20)}


## 보관 중인 기록을 서버에 올립니다.
func flush_pending() -> Dictionary:
	if pending.is_empty():
		return {"ok": true}
	if not is_joined():
		return _fail("not_joined")
	if _flushing:
		return _fail("busy")
	_flushing = true
	var rec := pending.duplicate()
	var r := await _write_score(rec, nickname)
	_flushing = false
	if r["ok"]:
		submitted = rec
		if pending == rec or not _better(pending, submitted):
			pending = {}
		save_local()
		state_changed.emit()
	elif r.get("code", 0) == 403:
		# 서버 규칙이 거절: 서버에 이미 더 좋은 기록이 있거나 값이 비정상. 다시 시도하지 않습니다.
		pending = {}
		save_local()
	return r


## 상위 랭킹. rows: [{rank, uid, nickname, time_ds, bosses, level, char, me}]
func fetch_top(limit: int = TOP_LIMIT) -> Dictionary:
	if not is_configured():
		return _fail("not_configured")
	var q := {"structuredQuery": {
		"from": [{"collectionId": COLLECTION}],
		"orderBy": [{"field": {"fieldPath": "time_ds"}, "direction": "DESCENDING"}],
		"limit": limit,
	}}
	var r := await _request(HTTPClient.METHOD_POST, _docs_url() + ":runQuery", _auth_headers_optional(), JSON.stringify(q))
	if not r["ok"]:
		return r
	var rows: Array = []
	if r["data"] is Array:
		for item in r["data"]:
			if not (item is Dictionary) or not item.has("document"):
				continue
			var doc: Dictionary = item["document"]
			var f := _from_fields(doc.get("fields", {}))
			var id := str(doc.get("name", "")).get_file()
			f["uid"] = id
			f["me"] = id == uid and uid != ""
			rows.append(f)
	# 같은 기록이면 먼저 세운 사람이 위로
	rows.sort_custom(func(a, b):
		if int(a.get("time_ds", 0)) != int(b.get("time_ds", 0)):
			return int(a.get("time_ds", 0)) > int(b.get("time_ds", 0))
		return str(a.get("updated", "")) < str(b.get("updated", "")))
	var prev := -1
	var rank := 0
	for i in rows.size():
		var t := int(rows[i].get("time_ds", 0))
		if t != prev:
			rank = i + 1
			prev = t
		rows[i]["rank"] = rank
	return {"ok": true, "rows": rows}


## 내 순위 = (나보다 오래 버틴 사람 수) + 1, 그리고 전체 참여자 수.
func fetch_my_rank() -> Dictionary:
	if not is_configured():
		return _fail("not_configured")
	if submitted.is_empty():
		return {"ok": true, "rank": 0, "total": 0}
	var above := await _count({"fieldFilter": {"field": {"fieldPath": "time_ds"}, "op": "GREATER_THAN",
		"value": {"integerValue": str(int(submitted["time_ds"]))}}})
	if not above["ok"]:
		return above
	var total := await _count({})
	return {"ok": true, "rank": int(above["count"]) + 1, "total": int(total.get("count", 0))}


## 내 기록과 게스트 계정을 서버에서 지우고, 기기의 정보도 지웁니다.
func delete_account() -> Dictionary:
	if not is_configured():
		return _fail("not_configured")
	if refresh_token == "":
		reset_local()
		return {"ok": true}
	var s := await _ensure_session()
	if not s["ok"]:
		return s
	var r := await _request(HTTPClient.METHOD_DELETE, _docs_url() + "/%s/%s" % [COLLECTION, uid], _auth_headers(), "")
	if not r["ok"] and r.get("code", 0) != 404:
		return r
	var a := await _request(HTTPClient.METHOD_POST, _auth_url("identitytoolkit.googleapis.com/v1/accounts:delete"),
		["Content-Type: application/json"], JSON.stringify({"idToken": _id_token}))
	if not a["ok"]:
		return a
	reset_local()
	return {"ok": true}


static func error_text(r: Dictionary) -> String:
	match str(r.get("error", "")):
		"not_configured":
			return "온라인 랭킹 서버가 아직 설정되지 않았어요"
		"bad_nickname":
			return str(r.get("message", "닉네임을 확인해 주세요"))
		"network":
			return "인터넷 연결을 확인해 주세요"
		"timeout":
			return "서버 응답이 늦어요. 잠시 후 다시 시도해 주세요"
		"not_joined":
			return "먼저 게스트로 참여해 주세요"
	var code := int(r.get("code", 0))
	if code == 403:
		return "서버가 요청을 거절했어요"
	if code >= 500:
		return "서버에 문제가 있어요. 잠시 후 다시 시도해 주세요"
	return "요청을 처리하지 못했어요 (%s)" % str(code if code > 0 else r.get("error", "?"))


# ---------------------------------------------------------------- 내부: 기록 비교

func _best_known() -> Dictionary:
	if pending.is_empty():
		return submitted
	if submitted.is_empty():
		return pending
	return pending if _better(pending, submitted) else submitted


static func _better(a: Dictionary, b: Dictionary) -> bool:
	if a.is_empty():
		return false
	if b.is_empty():
		return int(a.get("time_ds", 0)) > 0
	return int(a.get("time_ds", 0)) > int(b.get("time_ds", 0))


func _queue(rec: Dictionary) -> void:
	if _better(rec, _best_known()):
		pending = rec.duplicate()


# ---------------------------------------------------------------- 내부: 인증

func _auth_url(path: String) -> String:
	var host := ("http://%s/" % auth_emulator) if auth_emulator != "" else "https://"
	return host + path + "?key=" + api_key


func _docs_url() -> String:
	var host := ("http://%s" % firestore_emulator) if firestore_emulator != "" else "https://firestore.googleapis.com"
	return "%s/v1/projects/%s/databases/(default)/documents" % [host, project_id]


func _doc_name() -> String:
	return "projects/%s/databases/(default)/documents/%s/%s" % [project_id, COLLECTION, uid]


func _auth_headers() -> PackedStringArray:
	return PackedStringArray(["Content-Type: application/json", "Authorization: Bearer " + _id_token])


func _auth_headers_optional() -> PackedStringArray:
	if _id_token != "" and Time.get_unix_time_from_system() < _id_token_exp:
		return _auth_headers()
	return PackedStringArray(["Content-Type: application/json"])


## 유효한 ID 토큰을 준비합니다. 계정이 없으면 익명 계정을 새로 만듭니다.
func _ensure_session() -> Dictionary:
	if _id_token != "" and Time.get_unix_time_from_system() < _id_token_exp - 60.0:
		return {"ok": true}
	if refresh_token != "":
		var r := await _request(HTTPClient.METHOD_POST, _auth_url("securetoken.googleapis.com/v1/token"),
			["Content-Type: application/x-www-form-urlencoded"],
			"grant_type=refresh_token&refresh_token=" + refresh_token.uri_encode())
		if r["ok"]:
			var d: Dictionary = r["data"]
			_id_token = str(d.get("id_token", ""))
			refresh_token = str(d.get("refresh_token", refresh_token))
			uid = str(d.get("user_id", uid))
			_id_token_exp = Time.get_unix_time_from_system() + float(d.get("expires_in", "3600"))
			save_local()
			return {"ok": true}
		if r.get("error", "") in ["network", "timeout"]:
			return r
		# 토큰이 더 이상 유효하지 않음(계정이 지워졌거나 만료): 새 게스트 계정으로 시작
		refresh_token = ""
		submitted = {}
	var s := await _request(HTTPClient.METHOD_POST, _auth_url("identitytoolkit.googleapis.com/v1/accounts:signUp"),
		["Content-Type: application/json"], JSON.stringify({"returnSecureToken": true}))
	if not s["ok"]:
		return s
	var sd: Dictionary = s["data"]
	_id_token = str(sd.get("idToken", ""))
	refresh_token = str(sd.get("refreshToken", ""))
	uid = str(sd.get("localId", ""))
	_id_token_exp = Time.get_unix_time_from_system() + float(sd.get("expiresIn", "3600"))
	save_local()
	return {"ok": true}


# ---------------------------------------------------------------- 내부: Firestore

func _write_score(rec: Dictionary, nick: String) -> Dictionary:
	var s := await _ensure_session()
	if not s["ok"]:
		return s
	var fields := {
		"nickname": {"stringValue": nick},
		"time_ds": {"integerValue": str(int(rec.get("time_ds", 0)))},
		"bosses": {"integerValue": str(int(rec.get("bosses", 0)))},
		"level": {"integerValue": str(int(rec.get("level", 1)))},
		"kills": {"integerValue": str(int(rec.get("kills", 0)))},
		"char": {"stringValue": str(rec.get("char", ""))},
		"ver": {"stringValue": str(ProjectSettings.get_setting("application/config/version", "")).left(20)},
	}
	var body := {"writes": [{
		"update": {"name": _doc_name(), "fields": fields},
		"updateTransforms": [{"fieldPath": "updated", "setToServerValue": "REQUEST_TIME"}],
	}]}
	return await _request(HTTPClient.METHOD_POST, _docs_url() + ":commit", _auth_headers(), JSON.stringify(body))


func _count(filter: Dictionary) -> Dictionary:
	var sq := {"from": [{"collectionId": COLLECTION}]}
	if not filter.is_empty():
		sq["where"] = filter
	var q := {"structuredAggregationQuery": {"structuredQuery": sq, "aggregations": [{"alias": "n", "count": {}}]}}
	var r := await _request(HTTPClient.METHOD_POST, _docs_url() + ":runAggregationQuery", _auth_headers_optional(), JSON.stringify(q))
	if not r["ok"]:
		return r
	var n := 0
	if r["data"] is Array:
		for item in r["data"]:
			if item is Dictionary and item.has("result"):
				var af: Dictionary = item["result"].get("aggregateFields", {})
				n = int(str(af.get("n", {}).get("integerValue", "0")))
	return {"ok": true, "count": n}


static func _from_fields(f: Dictionary) -> Dictionary:
	var out := {}
	for k in f:
		var v: Dictionary = f[k]
		if v.has("integerValue"):
			out[k] = int(str(v["integerValue"]))
		elif v.has("doubleValue"):
			out[k] = float(v["doubleValue"])
		elif v.has("stringValue"):
			out[k] = str(v["stringValue"])
		elif v.has("timestampValue"):
			out[k] = str(v["timestampValue"])
	return out


# ---------------------------------------------------------------- 내부: HTTP

func _request(method: int, url: String, headers: PackedStringArray, body: String) -> Dictionary:
	var http := HTTPRequest.new()
	http.timeout = TIMEOUT
	http.accept_gzip = true
	add_child(http)
	var err := http.request(url, headers, method, body)
	if err != OK:
		http.queue_free()
		return _fail("network")
	var res: Array = await http.request_completed
	http.queue_free()
	var result: int = res[0]
	var code: int = res[1]
	var raw: PackedByteArray = res[3]
	if result == HTTPRequest.RESULT_TIMEOUT:
		return _fail("timeout")
	if result != HTTPRequest.RESULT_SUCCESS:
		return _fail("network")
	var text := raw.get_string_from_utf8()
	var data: Variant = JSON.parse_string(text) if text != "" else {}
	if code < 200 or code >= 300:
		return {"ok": false, "error": "http", "code": code, "data": data}
	return {"ok": true, "code": code, "data": data if data != null else {}}


static func _fail(e: String, msg: String = "") -> Dictionary:
	return {"ok": false, "error": e, "message": msg}

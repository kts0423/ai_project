extends Node
## 온라인 랭킹을 로컬 Firebase Emulator 에 붙여 처음부터 끝까지 확인합니다.
## 실행: tests/run_online.sh  (Java + firebase-tools 필요. 일반 run_all.sh 에는 포함하지 않음)
## 직접: godot --headless --path . res://tests/online_test.tscn  (에뮬레이터가 127.0.0.1:9099/8080 에 떠 있어야 함)

const O := preload("res://scripts/autoload/online.gd")

var fails := 0


func check(cond: bool, what: String) -> void:
	if cond:
		print("ok   ", what)
	else:
		fails += 1
		print("FAIL ", what)


func _ready() -> void:
	_run.call_deferred()


func _cfg() -> Dictionary:
	return {"api_key": "fake-api-key", "project_id": "demo-mallang",
		"auth_emulator": "127.0.0.1:9099", "firestore_emulator": "127.0.0.1:8080"}


var _n := 0


func _new_client() -> Node:
	var c: Node = O.new()
	_n += 1
	c.local_path = "user://online_test_%d.cfg" % _n
	add_child(c)
	c.reset_local()
	c.configure(_cfg())
	return c


func _run() -> void:
	# 0. 닉네임 검사 (서버 없이)
	check(O.nickname_error("말랑") == "", "nickname ok: 말랑")
	check(O.nickname_error("a") != "", "nickname too short")
	check(O.nickname_error("가나다라마바사아자차카타파") != "", "nickname too long")
	check(O.nickname_error("<b>hi</b>") != "", "nickname bad chars")
	check(O.clean_nickname("  말랑   이 ") == "말랑 이", "nickname cleaned")

	# 설정 없으면 꺼짐
	var off: Node = O.new()
	add_child(off)
	off.configure({})
	var r0: Dictionary = await off.report_endless({"time": 100.0})
	check(r0["status"] == "not_configured", "no config -> not_configured")

	# 깨끗한 상태로
	await _wipe()

	# 1. 첫 게스트: 참여 전 플레이 -> 보관, 참여 시 업로드
	Online.reset_local()
	Online.configure(_cfg())
	var a: Node = Online
	var ra: Dictionary = await a.report_endless({"time": 123.45, "bosses": 0, "level": 9, "kills": 300, "char": "mallang"})
	check(ra["status"] == "not_joined" and a.pending.get("time_ds", 0) == 1234, "before join: record kept locally")
	var j: Dictionary = await a.join("말랑")
	check(j["ok"], "guest A joined " + str(j))
	check(a.uid != "" and a.refresh_token != "", "guest A has anonymous uid")
	check(a.pending.is_empty() and a.submitted.get("time_ds", 0) == 1234, "pending flushed on join")

	# 2. 두 번째 게스트
	var b: Node = _new_client()
	var jb: Dictionary = await b.join("콩떡이", O.make_record(400.0, 2, 20, 900, "kong"))
	check(jb["ok"] and b.submitted.get("time_ds", 0) == 4000, "guest B joined with local best")
	check(a.uid != b.uid, "different uids")

	# 3. 랭킹
	var top: Dictionary = await a.fetch_top()
	check(top["ok"] and top["rows"].size() == 2, "top has 2 rows")
	if top["ok"] and top["rows"].size() == 2:
		check(top["rows"][0]["nickname"] == "콩떡이" and top["rows"][0]["rank"] == 1, "B is #1")
		check(top["rows"][1]["me"] == true and top["rows"][1]["rank"] == 2, "A is #2 and marked me")
	var rk: Dictionary = await a.fetch_my_rank()
	check(rk["ok"] and rk["rank"] == 2 and rk["total"] == 2, "A rank 2 of 2: " + str(rk))

	# 4. 더 낮은 기록은 올리지 않음, 더 높은 기록은 올림
	var low: Dictionary = await a.report_endless({"time": 50.0, "bosses": 0, "level": 3, "kills": 10})
	check(low["status"] == "not_best", "lower score skipped")
	var hi: Dictionary = await a.report_endless({"time": 610.0, "bosses": 4, "level": 30, "kills": 2500})
	check(hi["status"] == "submitted" and hi["rank"] == 1, "higher score submitted, rank 1: " + str(hi))

	# 5. 서버 규칙: 기록 내리기 / 남의 문서 / 이상한 값 거절
	var r1: Dictionary = await a._write_score(O.make_record(10.0, 0, 1, 0, "x"), "말랑")
	check(not r1["ok"] and r1.get("code", 0) == 403, "rules: cannot lower own score")
	var saved_uid: String = b.uid
	b.uid = a.uid
	var r2: Dictionary = await b._write_score(O.make_record(9999.0, 0, 1, 0, "x"), "해커")
	b.uid = saved_uid
	check(not r2["ok"] and r2.get("code", 0) == 403, "rules: cannot write someone else's doc")
	var r3: Dictionary = await b._write_score(O.make_record(500.0, 99, 1, 0, "x"), "콩떡이")
	check(not r3["ok"] and r3.get("code", 0) == 403, "rules: impossible boss count rejected")
	var r4: Dictionary = await b._write_score(O.make_record(500.0, 1, 1, 0, "x"), "a")
	check(not r4["ok"] and r4.get("code", 0) == 403, "rules: short nickname rejected")
	var anon: Dictionary = await b._request(HTTPClient.METHOD_POST, b._docs_url() + ":commit",
		PackedStringArray(["Content-Type: application/json"]),
		JSON.stringify({"writes": [{"update": {"name": b._doc_name(), "fields": {"nickname": {"stringValue": "noauth"}}}}]}))
	check(not anon["ok"], "rules: write without login rejected")

	# 6. 닉네임 변경
	var cn: Dictionary = await a.change_nickname("말랑대장")
	check(cn["ok"], "nickname changed")
	var top2: Dictionary = await b.fetch_top()
	check(top2["ok"] and top2["rows"][0]["nickname"] == "말랑대장" and int(top2["rows"][0]["time_ds"]) == 6100, "board shows new nickname, same score")

	# 7. 토큰 재발급 (앱 재시작 흉내)
	var c: Node = _new_client()
	c.uid = a.uid
	c.refresh_token = a.refresh_token
	c.nickname = a.nickname
	c.submitted = a.submitted.duplicate()
	var cr: Dictionary = await c.report_endless({"time": 700.0, "bosses": 4, "level": 31, "kills": 2600})
	check(cr["status"] == "submitted" and c.uid == a.uid, "restart: refresh token reused same account")

	# 8. 오프라인이면 보관 후 재시도
	var d: Node = _new_client()
	await d.join("두부")
	d.firestore_emulator = "127.0.0.1:1"
	var dr: Dictionary = await d.report_endless({"time": 200.0, "bosses": 1, "level": 10, "kills": 400})
	check(dr["status"] == "queued" and not d.pending.is_empty(), "offline: record queued")
	d.firestore_emulator = "127.0.0.1:8080"
	var df: Dictionary = await d.flush_pending()
	check(df["ok"] and d.pending.is_empty() and d.submitted.get("time_ds", 0) == 2000, "back online: queued record uploaded")

	# 9. 탈퇴: 서버 기록과 계정 삭제
	var del: Dictionary = await b.delete_account()
	check(del["ok"] and b.uid == "" and b.refresh_token == "", "B deleted account")
	var top3: Dictionary = await a.fetch_top()
	var still := false
	for row in top3.get("rows", []):
		if row["nickname"] == "콩떡이":
			still = true
	check(top3["ok"] and not still, "B's record removed from board")

	Online.reset_local()
	print("RESULT OK" if fails == 0 else "RESULT FAIL (%d)" % fails)
	get_tree().quit(0 if fails == 0 else 1)


## 에뮬레이터 데이터 초기화 (에뮬레이터 전용 관리 API)
func _wipe() -> void:
	var c: Node = _new_client()
	await c._request(HTTPClient.METHOD_DELETE, "http://127.0.0.1:8080/emulator/v1/projects/demo-mallang/databases/(default)/documents", PackedStringArray(), "")
	await c._request(HTTPClient.METHOD_DELETE, "http://127.0.0.1:9099/emulator/v1/projects/demo-mallang/accounts", PackedStringArray(), "")

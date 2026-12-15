extends Node
## 헤드리스 점검: 스테이지·별, 일일 미션, 7일 출석, 순찰 보상, 저장/불러오기
## 실행: godot --headless --path . res://tests/meta_test.tscn

var errors: Array[String] = []


func _check(cond: bool, msg: String) -> void:
	print(("PASS " if cond else "FAIL ") + msg)
	if not cond:
		errors.append(msg)


func _ready() -> void:
	var G = GameData
	G.reset_save()
	G.date_override = "2026-01-01"
	G.now_override = 1000000.0
	G.idle_last = G.now()
	# 스테이지 / 별
	_check(G.max_stage == 1, "처음엔 스테이지 1만 열림")
	var c0: int = G.coins
	var gained: int = G.record_stage(1, 2)
	_check(gained == 2 and G.coins == c0 + 2 * G.STAR_REWARD, "새 별 2개 → 별 보상 코인")
	_check(G.max_stage == 2 and G.selected_stage == 2, "클리어하면 다음 스테이지 열림")
	_check(G.record_stage(1, 1) == 0 and G.get_stars(1) == 2, "더 적은 별은 기록을 덮어쓰지 않음")
	_check(G.record_stage(2, 0) == 0 and G.max_stage == 2, "실패하면 다음 스테이지 안 열림")
	_check(G.biome_for_stage(1) == 0 and G.biome_for_stage(4) == 1 and G.biome_for_stage(12) == 3, "스테이지별 지형 테마")
	# 출석
	_check(G.can_attend(), "오늘 출석 가능")
	_check(G.claim_attend() == G.ATTEND_REWARDS[0], "1일째 보상")
	_check(not G.can_attend() and G.claim_attend() == 0, "같은 날 두 번 못 받음")
	G.date_override = "2026-01-02"
	_check(G.claim_attend() == G.ATTEND_REWARDS[1], "다음 날 2일째 보상")
	# 순찰
	G.now_override += 600.0
	_check(G.idle_pending() == int(floor(10.0 * G.idle_rate())), "10분 순찰 보상 = %d" % G.idle_pending())
	G.now_override += 3600.0 * 24
	_check(G.idle_pending() == int(floor(G.IDLE_CAP_MIN * G.idle_rate())), "순찰 보상 8시간 상한")
	var before: int = G.coins
	var got: int = G.claim_idle()
	_check(got > 0 and G.coins == before + got and G.idle_pending() == 0, "순찰 보상 받기")
	# 미션
	G.ensure_daily()
	_check(G.daily_missions.size() == 3, "일일 미션 3개")
	var ids := {}
	for m in G.daily_missions:
		ids[m["id"]] = true
	_check(ids.size() == 3, "미션 종류 중복 없음")
	for i in 3:  # "모험 N판 하기"는 판 수만큼 올라감
		G.add_mission_progress({"kills": 9999, "evolutions": 9, "bosses": 9, "coins_raw": 9999, "level": 99, "dodges": 99})
	for i in G.WEEKLY.size():  # 주간 미션은 아래에서 따로 점검
		G.weekly_claimed[G.WEEKLY[i][0]] = true
	_check(G.claimable_missions() == 3, "미션 3개 완료 → 받을 보상 3개")
	for i in 3:
		G.claim_mission(i)
	_check(G.claimable_missions() == 1, "모두 받으면 보너스 1개 남음")
	_check(G.claim_mission_bonus() == G.MISSION_ALL_BONUS and G.claimable_missions() == 0, "완료 보너스")
	G.date_override = "2026-01-03"
	G.ensure_daily()
	_check(not G.daily_missions[0]["claimed"] and int(G.daily_missions[0]["progress"]) == 0, "날짜가 바뀌면 미션 새로 고침")
	# 도감 / 업적
	G.record_collection({"jelly": 400, "bat": 150, "boss": 1}, {"star": true}, 1)
	_check(G.total_kills == 551 and G.kills_by_kind.size() == 3 and G.evolved_seen.has("star"), "도감 기록")
	var ca: int = G.claimable_achievements()
	_check(ca >= 3, "업적 달성: 처치 500·보스 1·첫 조합 (%d개)" % ca)
	var cb: int = G.coins
	var got_a: int = G.claim_achievement("kill1")
	_check(got_a == 50 and G.coins == cb + 50 and G.claim_achievement("kill1") == 0, "업적 보상 한 번만")
	_check(G.claim_achievement("kill3") == 0, "미달성 업적은 못 받음")
	# 캐릭터
	G.coins = 1000
	_check(not G.char_owned("kong") and G.buy_char("kong") and G.coins == 700 and G.selected_char == "kong", "캐릭터 코인으로 열기")
	_check(not G.buy_char("cloud"), "별 캐릭터는 코인으로 못 삼")
	G.stage_stars = {"1": 3, "2": 3, "3": 3, "4": 3}
	_check(G.char_owned("cloud"), "별 12개 모으면 구름솜이 자동 해금")
	# 주간 미션: 진행 → 받기 → 다음 주에 초기화
	G.weekly_key = -1
	G.ensure_weekly()
	var wk: int = G.week_index()
	for i in 12:
		G.add_mission_progress({"kills": 300, "bosses": 1, "level": 1})
	_check(G.weekly_done(0) and G.weekly_done(1) and G.weekly_done(2), "주간 미션 진행")
	var cw: int = G.coins
	_check(G.claim_weekly(0) == 200 and G.claim_weekly(0) == 0 and G.coins == cw + 200, "주간 미션 보상 1번만")
	var prev_date: String = G.date_override
	G.date_override = "2026-01-08"
	G.ensure_weekly()
	var next_ok: bool = G.week_index() == wk + 1 and G.weekly_progress.is_empty()
	G.date_override = prev_date
	G.ensure_weekly()
	_check(next_ok, "다음 주 월요일에 주간 미션 초기화")
	# 하루 첫 클리어
	G.first_win_date = ""
	_check(G.take_first_win() and not G.take_first_win(), "하루 첫 클리어 보너스는 하루 1번")
	# 새 업적 진행 종류
	G.best_combo = 120
	_check(G.ach_progress("combo") == 120 and G.ach_progress("account") == G.account_level, "콤보·계정 업적 진행")
	# 펫
	G.coins = 500
	_check(not G.buy_pet("puff") and G.buy_pet("starling") and G.coins == 100 and G.selected_pet == "starling", "펫 코인으로 열기")
	G.select_pet("puff")
	_check(G.selected_pet == "starling", "안 가진 펫은 못 고름")
	# 계정 레벨
	var cbefore: int = G.coins
	var res: Dictionary = G.add_account_xp(G.account_need(1) + G.account_need(2) + 5)
	_check(res["levels"] == 2 and G.account_level == 3 and G.account_xp == 5, "계정 경험치로 2레벨 상승")
	_check(G.coins == cbefore + G.account_reward(2) + G.account_reward(3), "계정 레벨 보상 코인")
	# 어려움 모드
	G.stage_stars["5"] = 2
	G.hard_mode = true
	_check(not G.hard_active(5) and G.hard_active(1), "별 3개 스테이지만 어려움 모드")
	_check(G.record_hard(1) and not G.record_hard(1) and G.ach_progress("hard") == 1, "어려움 첫 클리어 기록")
	G.stage_stars.erase("5")
	# 저장/불러오기
	G.save_game()
	var ms: int = G.max_stage
	var st: int = G.get_stars(1)
	var ac: int = G.attend_count
	G.max_stage = 1
	G.stage_stars = {}
	G.attend_count = 0
	G.total_kills = 0
	G.ach_claimed = {}
	G.hard_clears = {}
	G.account_level = 1
	G.account_xp = 0
	G.owned_pets = {}
	G.selected_pet = ""
	G.load_game()
	_check(G.max_stage == ms and G.get_stars(1) == st and G.attend_count == ac, "저장 후 불러오기")
	_check(G.total_kills == 551 and G.ach_claimed.has("kill1"), "도감·업적 저장")
	_check(G.hard_clears.has("1") and G.hard_mode, "어려움 기록 저장")
	_check(G.account_level == 3 and G.account_xp == 5, "계정 레벨 저장")
	_check(G.owned_pets.has("starling") and G.selected_pet == "starling", "펫 저장")
	# 저장 파일 손상 → 백업 복구
	G.save_game()
	# 오늘의 도전: 같은 날은 같은 규칙·스테이지, 성공 보상은 하루 한 번, 저장됨, 열린 스테이지 안에서만
	G.date_override = "2026-03-03"
	var m1 := G.daily_mod()
	var st1 := G.daily_stage()
	_check(G.daily_mod() == m1 and G.DAILY_MODS.has(m1) and st1 >= 1 and st1 <= G.max_stage, "오늘의 도전 규칙·스테이지 고정")
	_check(G.take_daily_clear() and not G.take_daily_clear() and G.daily_cleared(), "오늘의 도전 보상은 하루 한 번")
	G.save_game()
	G.daily_clear_date = ""
	G.load_game()
	_check(G.daily_cleared() and G.daily_wins == 1 and G.ach_progress("daily") == 1, "오늘의 도전 성공 기록·횟수 저장")
	var mods := {}
	for d in 40:
		G.date_override = "2026-04-%02d" % (d % 28 + 1) if d < 28 else "2026-05-%02d" % (d - 27)
		mods[G.daily_mod()] = true
	_check(mods.size() >= 4 and not G.daily_cleared(), "날짜마다 규칙이 바뀜 (%d종)" % mods.size())
	# 최근 기록: 최신이 앞, 10개까지, 저장됨
	G.run_history = []
	for i in 12:
		G.record_run(0, float(i), 1, i, false, "normal", 0, 1)
	G.save_game()
	G.run_history = []
	G.load_game()
	_check(G.run_history.size() == G.HISTORY_MAX and int(G.run_history[0]["kills"]) == 11, "최근 기록 10개·최신 먼저·저장")
	var good_coins: int = G.coins
	G.coins = good_coins + 999
	G.save_game()
	var f := FileAccess.open(G.SAVE_PATH, FileAccess.WRITE)
	f.store_string("{broken")
	f.close()
	G.coins = 0
	G.load_game()
	_check(G.coins == good_coins and G.recovered_from_backup, "손상된 저장은 백업에서 복구")
	G.recovered_from_backup = false
	G.date_override = ""
	G.now_override = -1.0
	G.reset_save()
	print("RESULT OK" if errors.is_empty() else "RESULT FAIL %s" % str(errors))
	get_tree().quit()

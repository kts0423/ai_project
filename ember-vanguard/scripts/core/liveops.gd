class_name LiveOps
extends RefCounted
## 라이브 운영 요소: 일일 미션, 출석, 성장 패스(무료), 업적, 도감, 기간 이벤트, 신규 유저 가이드, 기능 해금. (광고·결제는 제외)
## 모든 함수는 상태(GameState)와 날짜 문자열만 받으므로 헤드리스 테스트가 가능하다.

const ST := GameState.Stat

# ── 4회차: 일일 미션 ──
const MISSIONS := [
	{"name": "몬스터 1500마리 처치", "stat": ST.KILLS, "goal": 1500, "gems": 10, "xp": 30},
	{"name": "보스 3회 처치", "stat": ST.BOSS_KILLS, "goal": 3, "gems": 10, "xp": 30},
	{"name": "영웅 10회 소환", "stat": ST.SUMMONS, "goal": 10, "gems": 10, "xp": 30},
	{"name": "영웅 레벨업 15회", "stat": ST.LEVEL_UPS, "goal": 15, "gems": 10, "xp": 30},
	{"name": "장비 강화 5회", "stat": ST.ENHANCES, "goal": 5, "gems": 10, "xp": 30},
	{"name": "레이드 1회 도전", "stat": ST.RAIDS, "goal": 1, "gems": 15, "xp": 40},
]
const DAILY_BONUS_GEMS := 50

# ── 4회차: 7일 출석 ── [종류, 수량]
const ATTEND := [["gems", 30], ["stones", 20], ["gems", 50], ["ticket", 1], ["stones", 50], ["gems", 80], ["legend", 1]]

# ── 5회차: 성장 패스 ──
const PASS_TIERS := 30
const PASS_XP_PER_TIER := 100
const PASS_XP_BOSS := 5

# ── 5회차: 업적 (통계, 이름, 단계별 목표) ──
const ACHIEVEMENTS := [
	{"name": "사냥꾼", "stat": ST.KILLS, "goals": [500, 5000, 25000, 100000, 500000]},
	{"name": "보스 사냥", "stat": ST.BOSS_KILLS, "goals": [5, 20, 50, 100, 200]},
	{"name": "소환사", "stat": ST.SUMMONS, "goals": [10, 50, 200, 500, 1000]},
	{"name": "훈련 교관", "stat": ST.LEVEL_UPS, "goals": [20, 100, 500, 1000, 3000]},
	{"name": "대장장이", "stat": ST.ENHANCES, "goals": [10, 50, 150, 300, 600]},
	{"name": "레이드 원정", "stat": ST.RAIDS, "goals": [1, 10, 30, 60, 100]},
	{"name": "조합의 달인", "stat": ST.MERGES, "goals": [1, 10, 30, 80, 150]},
	{"name": "개척자", "stat": -1, "goals": [1, 2, 3, 4, 5]},   # -1 = 처음 처치한 지역 보스 수
]
const ACH_GEMS := [20, 40, 80, 120, 200]

# ── 7회차: 소환 ──
const PREMIUM_PITY := 50
const PREMIUM_10_GEMS := 270

# ── 8회차: 도감 ──
const CODEX_BONUS_PER := 0.01

# ── 9회차: 기간 이벤트 ──
const EVENT_NAME := "잿불 축제"
const EVENT_TOKEN_CHANCE := 0.012
const EVENT_TOKENS_BOSS := 10
const EVENT_TOKENS_RAID := 20
const EVENT_SHOP := [
	{"name": "보석 50개", "kind": "gems", "n": 50, "cost": 80, "limit": 5},
	{"name": "강화석 40개", "kind": "stones", "n": 40, "cost": 50, "limit": 10},
	{"name": "영웅 확정 소환권", "kind": "ticket", "n": 1, "cost": 150, "limit": 3},
	{"name": "전설 확정 소환권", "kind": "legend", "n": 1, "cost": 500, "limit": 1},
]

# ── 10회차: 신규 유저 가이드 ──
const GUIDE := [
	{"text": "영웅 소환 1회", "stat": ST.SUMMONS, "goal": 1, "gems": 20, "tab": 2},
	{"text": "영웅 레벨업 3회", "stat": ST.LEVEL_UPS, "goal": 3, "gems": 20, "tab": 1},
	{"text": "몬스터 150마리 처치", "stat": ST.KILLS, "goal": 150, "gems": 30, "tab": 0},
	{"text": "장비 강화 1회", "stat": ST.ENHANCES, "goal": 1, "gems": 30, "tab": 3},
	{"text": "같은 영웅 3명 조합 1회", "stat": ST.MERGES, "goal": 1, "gems": 40, "tab": 1},
	{"text": "보스맵: 이끼 거인 처치 (레이드 해금)", "stat": -1, "goal": 1, "gems": 40, "tab": 0},
	{"text": "레이드 1회 도전", "stat": ST.RAIDS, "goal": 1, "gems": 50, "tab": 5},
	{"text": "일일 미션 보상 1회 받기", "stat": ST.DAILY_CLAIMS, "goal": 1, "gems": 50, "tab": 4},
	{"text": "보스맵: 모래 전갈 여왕 처치", "stat": -1, "goal": 2, "gems": 100, "tab": 0},
]

# ── 기능 해금: 레이드 = 첫 지역 보스 처치, 이벤트 = 몬스터 처치 수 ──
const UNLOCK := {"raid_bosses": 1, "event_kills": 1500}


# ═════════ 공용 ═════════
static func grant(s: GameState, kind: String, n: int) -> String:
	match kind:
		"gems":
			s.gems += n
			return "보석 +%d" % n
		"stones":
			s.stones += n
			return "강화석 +%d" % n
		"ticket":
			s.summon_tickets += n
			return "영웅 확정 소환권 +%d" % n
		"legend":
			s.legend_tickets += n
			return "전설 확정 소환권 +%d" % n
		"gold":
			s.gold += n
			return "골드 +%s" % Fmt.num(n)
	return ""


static func _progress(s: GameState, stat_id: int) -> int:
	return s.bosses_cleared if stat_id < 0 else s.stat(stat_id)


## 날짜가 바뀌면 일일 미션·광고 횟수 초기화, 이벤트 시즌 갱신.
static func refresh_day(s: GameState, date_key: String) -> void:
	if s.daily_date != date_key:
		s.daily_date = date_key
		s.daily_base = s.counters.duplicate()
		s.daily_claimed = []
		for i in MISSIONS.size():
			s.daily_claimed.append(false)
		s.daily_bonus = false
	var season := event_season(date_key)
	if s.event_season != season:
		s.event_season = season
		s.event_tokens = 0
		s.event_bought = []
		for i in EVENT_SHOP.size():
			s.event_bought.append(0)


# ═════════ 4회차: 일일 미션 ═════════
static func mission_progress(s: GameState, i: int) -> int:
	var m: Dictionary = MISSIONS[i]
	var base: int = s.daily_base[m.stat] if m.stat < s.daily_base.size() else 0
	return mini(s.stat(m.stat) - base, m.goal)


static func mission_done(s: GameState, i: int) -> bool:
	return mission_progress(s, i) >= MISSIONS[i].goal


static func claim_mission(s: GameState, i: int) -> String:
	if i >= s.daily_claimed.size() or s.daily_claimed[i]:
		return "이미 받았습니다."
	if not mission_done(s, i):
		return "아직 완료하지 않았습니다."
	s.daily_claimed[i] = true
	s.gems += MISSIONS[i].gems
	s.pass_xp += MISSIONS[i].xp
	s.add_stat(ST.DAILY_CLAIMS)
	return "보석 +%d, 패스 경험치 +%d" % [MISSIONS[i].gems, MISSIONS[i].xp]


static func all_missions_claimed(s: GameState) -> bool:
	for c in s.daily_claimed:
		if not c:
			return false
	return s.daily_claimed.size() == MISSIONS.size()


static func claim_daily_bonus(s: GameState) -> String:
	if s.daily_bonus:
		return "이미 받았습니다."
	if not all_missions_claimed(s):
		return "모든 일일 미션 보상을 먼저 받으세요."
	s.daily_bonus = true
	s.gems += DAILY_BONUS_GEMS
	s.summon_tickets += 1
	return "보석 +%d, 영웅 확정 소환권 +1" % DAILY_BONUS_GEMS


static func claimable_missions(s: GameState) -> int:
	var n := 0
	for i in MISSIONS.size():
		if i < s.daily_claimed.size() and not s.daily_claimed[i] and mission_done(s, i):
			n += 1
	if all_missions_claimed(s) and not s.daily_bonus:
		n += 1
	return n


# ═════════ 4회차: 출석 ═════════
static func can_attend(s: GameState, date_key: String) -> bool:
	return s.attend_last != date_key


static func attend(s: GameState, date_key: String) -> String:
	if not can_attend(s, date_key):
		return "오늘은 이미 출석했습니다."
	var day := s.attend_count % ATTEND.size()
	s.attend_count += 1
	s.attend_last = date_key
	return "출석 %d일차: %s" % [day + 1, grant(s, ATTEND[day][0], ATTEND[day][1])]


# ═════════ 5회차: 성장 패스 ═════════
static func pass_tier(s: GameState) -> int:
	return mini(s.pass_xp / PASS_XP_PER_TIER, PASS_TIERS)


static func pass_reward(tier: int) -> Array:
	# tier: 1~30 (무료 트랙만. 결제 트랙은 제외)
	if tier % 15 == 0:
		return ["legend", 1]
	if tier % 5 == 0:
		return ["ticket", 1]
	return ["gems", 30] if tier % 2 == 1 else ["stones", 20]


static func claim_pass(s: GameState, tier: int) -> String:
	if tier < 1 or tier > pass_tier(s):
		return "아직 도달하지 않은 단계입니다."
	if s.pass_free.has(tier):
		return "이미 받았습니다."
	s.pass_free.append(tier)
	var r := pass_reward(tier)
	return grant(s, r[0], r[1])


static func claim_pass_all(s: GameState) -> int:
	var n := 0
	for t in range(1, pass_tier(s) + 1):
		if not s.pass_free.has(t):
			claim_pass(s, t)
			n += 1
	return n


static func claimable_pass(s: GameState) -> int:
	var n := 0
	for t in range(1, pass_tier(s) + 1):
		if not s.pass_free.has(t):
			n += 1
	return n


# ═════════ 5회차: 업적 ═════════
static func ach_level(s: GameState, i: int) -> int:
	while s.ach_claimed.size() < ACHIEVEMENTS.size():
		s.ach_claimed.append(0)
	return s.ach_claimed[i]


static func ach_ready(s: GameState, i: int) -> bool:
	var lv := ach_level(s, i)
	var a: Dictionary = ACHIEVEMENTS[i]
	return lv < a.goals.size() and _progress(s, a.stat) >= a.goals[lv]


static func claim_ach(s: GameState, i: int) -> String:
	if not ach_ready(s, i):
		return "아직 달성하지 않았습니다."
	var lv := ach_level(s, i)
	s.ach_claimed[i] = lv + 1
	s.gems += ACH_GEMS[lv]
	return "%s %d단계 달성! 보석 +%d" % [ACHIEVEMENTS[i].name, lv + 1, ACH_GEMS[lv]]


static func claimable_ach(s: GameState) -> int:
	var n := 0
	for i in ACHIEVEMENTS.size():
		if ach_ready(s, i):
			n += 1
	return n


# ═════════ 8회차: 도감 ═════════
static func codex_count(s: GameState) -> int:
	var n := 0
	for m in s.codex:
		var v := int(m)
		while v > 0:
			n += v & 1
			v >>= 1
	return n


static func codex_bonus(s: GameState) -> float:
	return codex_count(s) * CODEX_BONUS_PER


static func codex_has(s: GameState, cls_id: int, rar: int) -> bool:
	return cls_id < s.codex.size() and (int(s.codex[cls_id]) & (1 << rar)) != 0


# ═════════ 9회차: 기간 이벤트 (월요일 시작 7일 시즌) ═════════
static func _unix(date_key: String) -> int:
	return int(Time.get_unix_time_from_datetime_string(date_key + "T00:00:00"))


static func event_season(date_key: String) -> String:
	if date_key == "":
		return ""
	var u := _unix(date_key)
	var wd: int = Time.get_datetime_dict_from_unix_time(u).weekday   # 0=일요일
	var back := (wd + 6) % 7
	return Time.get_date_string_from_unix_time(u - back * 86400)


static func event_days_left(date_key: String) -> int:
	var start := _unix(event_season(date_key))
	return 7 - int((_unix(date_key) - start) / 86400)


static func event_unlocked(s: GameState) -> bool:
	return s.stat(ST.KILLS) >= UNLOCK.event_kills


static func on_kill(s: GameState, rng: RandomNumberGenerator, boss: bool) -> int:
	if not event_unlocked(s):
		return 0
	var n := EVENT_TOKENS_BOSS if boss else (1 if rng.randf() < EVENT_TOKEN_CHANCE else 0)
	s.event_tokens += n
	return n


static func buy_event(s: GameState, i: int) -> String:
	var it: Dictionary = EVENT_SHOP[i]
	while s.event_bought.size() < EVENT_SHOP.size():
		s.event_bought.append(0)
	if s.event_bought[i] >= it.limit:
		return "이번 시즌 구매 한도에 도달했습니다."
	if s.event_tokens < it.cost:
		return "축제 불씨가 부족합니다."
	s.event_tokens -= it.cost
	s.event_bought[i] += 1
	return grant(s, it.kind, it.n)


# ═════════ 10회차: 가이드·해금 ═════════
static func guide_current(s: GameState):
	return GUIDE[s.guide_step] if s.guide_step < GUIDE.size() else null


static func guide_progress(s: GameState) -> int:
	var q = guide_current(s)
	return 0 if q == null else mini(_progress(s, q.stat), q.goal)


static func guide_ready(s: GameState) -> bool:
	var q = guide_current(s)
	return q != null and _progress(s, q.stat) >= q.goal


static func claim_guide(s: GameState) -> String:
	if not guide_ready(s):
		return "아직 완료하지 않았습니다."
	var q: Dictionary = guide_current(s)
	s.guide_step += 1
	s.gems += q.gems
	return "가이드 완료! 보석 +%d" % q.gems


static func raid_unlocked(s: GameState) -> bool:
	return s.bosses_cleared >= UNLOCK.raid_bosses

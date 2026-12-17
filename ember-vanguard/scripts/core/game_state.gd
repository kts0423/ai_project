class_name GameState
extends RefCounted
## 저장되는 모든 진행 데이터. to_dict/from_dict로 JSON 직렬화한다.
## 필드를 추가하면 기본값이 그대로 구버전 저장 데이터의 기본값이 된다.

var version: int = 6
const V5_FIELD_MOBS_BASE := 20   # v5까지의 일반맵 기본 몹 수 (저장 변환용)
var gold: float = 300.0
var gems: int = 30
var stones: int = 0

# ── 맵 사냥 (v3: 스테이지 → 맵) ──
var map: int = 0                  # 현재 맵 (GC.MAPS 번호)
var last_field: int = 0           # 마지막으로 머문 일반맵 (방치 보상·보스 실패 시 복귀 기준)
var bosses_cleared: int = 0       # 처음 처치한 지역 보스 수 = 열린 지역 수 - 1
var auto_hunt: bool = true        # 자동 사냥 (끄면 직접 이동할 때만 움직임)
var skill_stones: int = 0         # 스킬 각인석 (보스맵 드랍)
var engrave: Array = []           # 클래스별 스킬 각인 단계 (0~ENGRAVE_MAX)

# ── 대량 사냥 (v4): 경험치·원정대 레벨·분당 획득량 ──
var acc_level: int = 1            # 원정대 레벨 (레벨마다 모든 영웅 공격력·HP +ACC_LEVEL_BONUS)
var exp: float = 0.0              # 다음 레벨까지 모은 경험치
var exp_total: float = 0.0        # 누적 경험치
var best_gpm: Array = []          # 맵별 최고 분당 골드 (1분을 꽉 채워 잰 값)
var best_xpm: Array = []          # 맵별 최고 분당 경험치
var rate_map: int = -1            # 마지막으로 1분 측정을 마친 일반맵 (방치 보상 기준)
var rate_kpm: float = 0.0         # 그 맵의 최근 분당 처치 수
var rate_gpm: float = 0.0         # 그 맵의 최근 분당 골드
var rate_xpm: float = 0.0         # 그 맵의 최근 분당 경험치

# ── 좁은 사냥터 (v5): 골드로 늘린 일반맵 몹 수 ──
var mob_up: int = 0               # 일반맵 몹 수 = GC.FIELD_MOBS_BASE + mob_up

var next_uid: int = 1
var summon_count: int = 0
var heroes: Array = []        # {uid, cls, rar, lv}
var party: Array = []         # uid 목록
var equips: Array = []        # {uid, slot, rar, enh}
var equipped: Array = [0, 0, 0]

var raid_level: int = 1
var raid_tickets: int = GC.RAID_TICKETS
var raid_ticket_date: String = ""

var last_save_unix: int = 0

# ── 4~10회차: 라이브 운영 요소 ──
var counters: Array = []          # 누적 통계 (Stat 순서)
var daily_date: String = ""
var daily_base: Array = []        # 날짜 시작 시점 counters 스냅샷
var daily_claimed: Array = []     # 미션별 수령 여부
var daily_bonus: bool = false
var attend_count: int = 0         # 출석 누적 일수
var attend_last: String = ""
var pass_xp: int = 0
var pass_free: Array = []         # 수령한 패스 보상 단계
var ach_claimed: Array = []       # 업적별 수령 단계 수
var premium_pity: int = 0
var codex: Array = []             # 클래스별 획득 등급 비트마스크
var event_season: String = ""
var event_tokens: int = 0
var event_bought: Array = []
var guide_step: int = 0
var summon_tickets: int = 0       # 영웅 이상 확정
var legend_tickets: int = 0       # 전설 확정

enum Stat { KILLS, BOSS_KILLS, SUMMONS, LEVEL_UPS, ENHANCES, RAIDS, MERGES, RESERVED, DAILY_CLAIMS, COUNT }   # RESERVED: 저장 호환용 빈 칸


func stat(k: int) -> int:
	return counters[k] if k < counters.size() else 0


func add_stat(k: int, n := 1) -> void:
	while counters.size() < Stat.COUNT:
		counters.append(0)
	counters[k] += n


func to_dict() -> Dictionary:
	var d := {}
	for p in get_property_list():
		if p.usage & PROPERTY_USAGE_SCRIPT_VARIABLE:
			d[p.name] = get(p.name)
	return d


static func from_dict(d: Dictionary) -> GameState:
	var s := GameState.new()
	for p in s.get_property_list():
		if not (p.usage & PROPERTY_USAGE_SCRIPT_VARIABLE) or not d.has(p.name):
			continue
		var cur = s.get(p.name)
		var v = d[p.name]
		match typeof(cur):
			TYPE_INT: s.set(p.name, int(v))
			TYPE_FLOAT: s.set(p.name, float(v))
			TYPE_BOOL: s.set(p.name, bool(v))
			TYPE_STRING: s.set(p.name, str(v))
			TYPE_ARRAY:
				if typeof(v) == TYPE_ARRAY:
					s.set(p.name, _fix_ints(v))
			TYPE_DICTIONARY:
				if typeof(v) == TYPE_DICTIONARY:
					s.set(p.name, _fix_ints(v))
	# v2 저장(스테이지 방식) 이전: 10스테이지 = 지역 1개로 보고 처치한 지역 보스 수를 정한다
	if d.has("highest_stage") and not d.has("bosses_cleared"):
		s.bosses_cleared = clampi((int(d.highest_stage) - 1) / 10, 0, GC.BIOMES.size())
		var reg := mini(s.bosses_cleared, GC.BIOMES.size() - 1)
		s.map = reg * 3
		s.last_field = s.map
	# v4 이전 저장: 사냥터 크기·몹 수가 바뀌었으므로 방치 보상 기준(최근 분당 기록)은 다시 잰다
	if int(d.get("version", 0)) < 5:
		s.rate_map = -1
	# v5 이전 저장: 기본 몹 수가 20 → 5마리로 줄었으므로 몹 수 강화 단계를 옮겨 그때 몹 수를 유지한다 (새 최대 30마리까지)
	if int(d.get("version", 0)) < 6:
		s.mob_up = mini(s.mob_up + (V5_FIELD_MOBS_BASE - GC.FIELD_MOBS_BASE), GC.MOB_UP_MAX)
		s.rate_map = -1
	s.version = 6
	s.normalize()
	return s


## JSON은 모든 숫자를 float로 돌려주므로 정수 값은 int로 되돌린다.
static func _fix_ints(v):
	if typeof(v) == TYPE_FLOAT and v == floor(v) and absf(v) < 9.0e15:
		return int(v)
	if typeof(v) == TYPE_ARRAY:
		var out := []
		for x in v:
			out.append(_fix_ints(x))
		return out
	if typeof(v) == TYPE_DICTIONARY:
		var o := {}
		for k in v:
			o[k] = _fix_ints(v[k])
		return o
	return v


## 손상/구버전 데이터 보정.
func normalize() -> void:
	while counters.size() < Stat.COUNT:
		counters.append(0)
	while codex.size() < GC.CLASSES.size():
		codex.append(0)
	for h in heroes:
		codex[h.cls] = int(codex[h.cls]) | (1 << int(h.rar))
	while equipped.size() < 3:
		equipped.append(0)
	var ids := {}
	for h in heroes:
		ids[h.uid] = true
	party = party.filter(func(u): return ids.has(u))
	var eids := {}
	for e in equips:
		eids[e.uid] = true
	for i in 3:
		if equipped[i] != 0 and not eids.has(equipped[i]):
			equipped[i] = 0
	while party.size() > GC.MAX_PARTY:
		party.pop_back()
	while engrave.size() < GC.CLASSES.size():
		engrave.append(0)
	for i in engrave.size():
		engrave[i] = clampi(int(engrave[i]), 0, GC.ENGRAVE_MAX)
	bosses_cleared = clampi(bosses_cleared, 0, GC.BIOMES.size())
	map = clampi(map, 0, GC.MAPS.size() - 1)
	if GC.map_def(map).region > bosses_cleared:
		map = 0
	last_field = clampi(last_field, 0, GC.MAPS.size() - 1)
	if GC.is_boss_map(last_field) or GC.map_def(last_field).region > bosses_cleared:
		last_field = 0
	raid_level = maxi(raid_level, 1)
	acc_level = clampi(acc_level, 1, GC.ACC_MAX_LEVEL)
	exp = maxf(exp, 0.0)
	while best_gpm.size() < GC.MAPS.size():
		best_gpm.append(0.0)
	while best_xpm.size() < GC.MAPS.size():
		best_xpm.append(0.0)
	if rate_map >= GC.MAPS.size():
		rate_map = -1
	mob_up = clampi(mob_up, 0, GC.MOB_UP_MAX)
	var max_uid := 0
	for h in heroes:
		max_uid = maxi(max_uid, h.uid)
	for e in equips:
		max_uid = maxi(max_uid, e.uid)
	if next_uid <= max_uid:
		next_uid = max_uid + 1

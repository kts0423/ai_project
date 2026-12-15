extends Node
## 판과 판 사이에 유지되는 데이터(코인, 영구 강화, 기록)를 저장/불러오기 합니다.

const SAVE_PATH := "user://save.json"
const BACKUP_PATH := "user://save.bak.json"
const SAVE_VERSION := 2

var recovered_from_backup := false
const FONT_PATH := "res://assets/fonts/Jua-Regular.ttf"
const ArtBaker := preload("res://scripts/autoload/art_baker.gd")

var font: Font

const META_UPGRADES := {
	"hp": {"name": "튼튼한 몸", "desc": "시작 최대 체력 +15", "max": 10, "base_cost": 20},
	"power": {"name": "말랑 펀치", "desc": "공격력 +8%", "max": 10, "base_cost": 25},
	"speed": {"name": "총총 걸음", "desc": "이동 속도 +4%", "max": 5, "base_cost": 30},
	"greed": {"name": "반짝 주머니", "desc": "코인 획득량 +15%", "max": 10, "base_cost": 30},
	"magnet": {"name": "끌림 자석", "desc": "아이템 획득 범위 +12%", "max": 5, "base_cost": 20},
	"reroll": {"name": "다시 뽑기", "desc": "판마다 강화 다시 뽑기 +1회", "max": 3, "base_cost": 80},
	"revive": {"name": "부활 깃털", "desc": "판마다 한 번, 쓰러지면 체력 40%로 부활", "max": 1, "base_cost": 300},
}
const META_ORDER := ["hp", "power", "speed", "greed", "magnet", "reroll", "revive"]

var coins: int = 0
var meta_levels: Dictionary = {}
var best_time: float = 0.0
var best_level: int = 0
var best_kills: int = 0
var total_runs: int = 0
var clears: int = 0
var best_endless_time: float = 0.0
var best_endless_bosses: int = 0

# ---------------------------------------------------------------- 성장·복귀 루프 (시장 분석 반영)
# 스테이지(챕터) + 별 3개, 일일 미션 3개, 7일 출석, 방치 순찰 보상
const STAGE_COUNT := 12
const STAGE_NAMES := ["첫 나들이", "풀잎 오솔길", "꿀벌 들판", "분홍 꽃길", "꽃비 내리는 언덕", "벚꽃 축제",
	"모래바람 길", "선인장 마을", "노을 사막", "반딧불 숲길", "별똥별 호수", "꿈나라 숲"]
const STAR_DESC := ["보스 처치", "남은 체력 50% 이상", "조합 진화 1회 이상"]
const STAR_DESC_SHORT := ["보스 처치", "체력 50% 이상", "조합 진화"]
const STAR_REWARD := 30
const ATTEND_REWARDS := [50, 80, 100, 150, 200, 250, 500]
const IDLE_CAP_MIN := 480.0  # 순찰 보상은 최대 8시간치 쌓임
const MISSION_REWARD := 60
const MISSION_ALL_BONUS := 150
const MISSION_POOL := {
	"kills": {"text": "적 %d마리 처치", "goals": [300, 600]},
	"runs": {"text": "모험 %d판 하기", "goals": [2, 3]},
	"evolve": {"text": "조합 진화 %d회", "goals": [1, 2]},
	"boss": {"text": "보스 %d마리 처치", "goals": [1, 2]},
	"coins": {"text": "코인 %d개 줍기", "goals": [80, 150]},
	"level": {"text": "한 판에서 Lv.%d 달성", "goals": [12, 16]},
	"dodge": {"text": "대시로 탄·폭발 %d번 회피", "goals": [3, 6]},
}

var max_stage: int = 1          # 도전 가능한 가장 높은 스테이지
var selected_stage: int = 1
var stage_stars: Dictionary = {}  # "번호" -> 별 개수(0~3)
var daily_date := ""
var daily_missions: Array = []  # [{"id", "goal", "progress", "claimed"}]
var daily_bonus_claimed := false
var attend_count: int = 0       # 지금까지 받은 출석 보상 횟수
var attend_last := ""           # 마지막으로 받은 날짜
var idle_last: float = 0.0      # 순찰 보상을 마지막으로 받은 시각 (유닉스 초)
var now_override: float = -1.0
# 설정
var sfx_volume: float = 0.8
var music_volume: float = 0.6
var vibration := true
var tutorial_done := false
# 캐릭터
const CHARACTERS := {
	"mallang": {"name": "말랑이", "desc": "균형형 · 시작 스킬 별사탕 톡톡", "weapon": "star", "hp": 0.0, "power": 0.0, "speed": 0.0, "magnet": 0.0,
		"cost": 0, "stars": 0, "skin": {}},
	"kong": {"name": "콩떡이", "desc": "튼튼형 · 체력 +30, 이동 -8% · 시작 스킬 콩콩 파동", "weapon": "pulse", "hp": 30.0, "power": 0.0, "speed": -0.08, "magnet": 0.0,
		"cost": 300, "stars": 0, "skin": {"body": Color("e9d9b8"), "top": "bean", "pattern": "beans"}},
	"berry": {"name": "딸기찹쌀", "desc": "공격형 · 공격 +15%, 체력 -15 · 시작 스킬 팡팡 풍선", "weapon": "balloon", "hp": -15.0, "power": 0.15, "speed": 0.0, "magnet": 0.0,
		"cost": 600, "stars": 0, "skin": {"body": Color("ffc8d6"), "top": "strawberry", "pattern": "seeds"}},
	"cloud": {"name": "구름솜이", "desc": "날쌘형 · 이동 +12%, 획득 범위 +30% · 시작 스킬 번개 도토리", "weapon": "bolt", "hp": -10.0, "power": 0.0, "speed": 0.12, "magnet": 0.3,
		"cost": 0, "stars": 12, "skin": {"body": Color("dcecff"), "top": "cloud"}},
	"honey": {"name": "꿀떡이", "desc": "지원형 · 체력 +10, 회복량 +30%, 코인 +10% · 시작 스킬 꿀단지", "weapon": "honey", "hp": 10.0, "power": 0.0, "speed": 0.0, "magnet": 0.0,
		"heal": 0.3, "coin": 0.1, "cost": 900, "stars": 0, "skin": {"body": Color("ffe7a8"), "top": "honey", "pattern": "drip"}},
	"mint": {"name": "민트설기", "desc": "치명형 · 치명타 +10%, 체력 -10 · 시작 스킬 눈송이 오라", "weapon": "frost", "hp": -10.0, "power": 0.0, "speed": 0.0, "magnet": 0.0,
		"crit": 0.1, "cost": 0, "stars": 24, "skin": {"body": Color("d4f5e6"), "top": "mint"}},
}
const CHAR_ORDER := ["mallang", "kong", "berry", "cloud", "honey", "mint"]
var selected_char := "mallang"
var owned_chars: Dictionary = {"mallang": true}
# 도감·업적
var kills_by_kind: Dictionary = {}   # 몬스터 종류 -> 누적 처치 수
var evolved_seen: Dictionary = {}    # 진화해 본 스킬 id -> true
var total_kills: int = 0
var total_bosses: int = 0
var ach_claimed: Dictionary = {}     # 업적 id -> true

## 업적: [id, 이름, 종류, 목표, 보상 코인]
const ACHIEVEMENTS := [
	["kill1", "첫 사냥꾼", "kills", 500, 50],
	["kill2", "말랑 용사", "kills", 3000, 150],
	["kill3", "전설의 말랑이", "kills", 15000, 500],
	["boss1", "보스 퇴치", "bosses", 1, 50],
	["boss2", "보스 사냥꾼", "bosses", 10, 200],
	["boss3", "보스 도감 완성", "bossdex", 6, 300],
	["daily1", "도전의 달인", "daily", 5, 250],
	["char1", "말랑 친구들", "chars", 6, 300],
	["evo1", "첫 조합", "evos", 1, 50],
	["evo2", "조합 연구가", "evos", 6, 200],
	["evo3", "조합 박사", "evos", 13, 500],
	["mob1", "몬스터 관찰", "mobs", 10, 80],
	["mob2", "몬스터 박사", "mobs", 25, 300],
	["star1", "별 모으기", "stars", 9, 100],
	["star2", "별 부자", "stars", 24, 250],
	["star3", "모든 별", "stars", 36, 800],
	["endless1", "끈기", "endless", 300, 100],
	["endless2", "불굴의 말랑이", "endless", 600, 300],
	["attend", "개근상", "attend", 7, 150],
	["combo1", "콤보 장인", "combo", 100, 150],
	["thief1", "보물 사냥꾼", "thief", 5, 150],
	["pet1", "첫 친구", "pets", 1, 100],
	["acc1", "꾸준한 말랑이", "account", 10, 300],
	["hard1", "도전자", "hard", 1, 150],
	["hard2", "어려움 정복", "hard", 12, 1000],
]
var gfx_quality: int = 2  # 0 낮음(분위기 효과 끔), 1 보통(입자 절반), 2 높음
var screen_shake := true
var left_hand := false  # 왼손 모드: 대시 버튼을 왼쪽 아래로
var battery_saver := false  # 켜면 30fps로 제한 (휴대폰 배터리·발열 절약)
var damage_numbers := true
var date_override := ""         # 테스트용 오늘 날짜

var ui_theme: Theme

## 성능: 잡몹 그림을 시작할 때 한 번 텍스처로 구워 두고, 전투 중에는 그 텍스처만 찍습니다.
## key: "종류:상태:프레임" (상태 n=보통, f=맞았을 때 흰색, r=공격 예고 빨강)
var enemy_art := {}
var enemy_tex := {}  # kind -> {"n": [Texture2D...], "f": [...], "r": [...]}
var pickup_art := {}
var ground_texs := {}  # 바이옴 번호 -> 반복되는 바닥 타일
var proj_art := {}  # "star:색" / "boom:색" -> Texture2D (기준 반지름 Projectile.BAKE_R)
const PROJ_BAKE := [["star", "ffe27a"], ["star", "ffe9a8"], ["star", "fff6c8"], ["star", "fff0a0"], ["boomerang", "ff9edb"], ["boomerang", "ff7bc9"]]
const BAKE_FRAMES := {"bat": 4, "bomber": 2, "bee": 2}


func _ready() -> void:
	# preload 대신 load: 첫 임포트 전에 스크립트가 컴파일돼도 오류가 나지 않게 합니다.
	font = load(FONT_PATH) as Font
	ui_theme = _build_theme()
	load_game()
	apply_fps()
	if idle_last <= 0.0:
		idle_last = now()
	ensure_daily()
	_bake_enemy_art.call_deferred()


func _bake_enemy_art() -> void:
	await ArtBaker.bake(self)


# ---------------------------------------------------------------- 스테이지

const BOSS_IDS := ["boss", "queen", "golem", "owl", "hive", "frost"]
const BOSS_HINTS := {
	"boss": "붉게 깜빡이면 돌진! 옆으로 피해요",
	"queen": "원형 탄막은 틈 사이로 빠져나가요",
	"golem": "빨간 원이 보이면 밖으로 나가요",
	"owl": "회전 탄막과 순간이동을 조심해요",
	"hive": "부채꼴 꿀탄은 옆으로, 꿀 웅덩이는 밟지 마요",
	"frost": "나선 탄막 땐 같이 돌고, 얼음 가시 줄 밖으로!",
}


## 스테이지마다 정해진 보스 (1 먹구름 대왕, 2 젤리 여왕, 3 바위 거인, 4 부엉 박사, 5 벌집 장군, 6 눈꽃 요정, 7부터 반복)
static func stage_boss(stage: int) -> String:
	return BOSS_IDS[(stage - 1) % BOSS_IDS.size()]


static func biome_for_stage(stage: int) -> int:
	return clampi(floori((stage - 1) / 3.0), 0, 3)


static func stage_hp_scale(stage: int) -> float:
	return 1.0 + 0.25 * (stage - 1)


static func stage_dmg_scale(stage: int) -> float:
	return 1.0 + 0.08 * (stage - 1)


static func stage_clear_bonus(stage: int) -> int:
	return 50 + 10 * (stage - 1)


func get_stars(stage: int) -> int:
	return int(stage_stars.get(str(stage), 0))


func total_stars() -> int:
	var n := 0
	for k in stage_stars:
		n += int(stage_stars[k])
	return n


## 스테이지 결과 기록. 새로 얻은 별 수를 돌려줍니다(별 1개당 STAR_REWARD 코인).
# ---------------------------------------------------------------- 어려움 모드
# 스테이지에서 별 3개를 모으면 그 스테이지의 어려움 모드가 열립니다.
const HARD_HP := 1.8
const HARD_DMG := 1.4
const HARD_BONUS := 2.0
var hard_mode := false      # 메뉴에서 켠 상태 (열린 스테이지에서만 적용)
var hard_clears: Dictionary = {}  # "스테이지 번호" -> true


# ---------------------------------------------------------------- 펫
var owned_pets: Dictionary = {}
var selected_pet := ""


func buy_pet(id: String) -> bool:
	var Pet := load("res://scripts/run/pet.gd")
	if owned_pets.has(id) or not Pet.PETS.has(id):
		return false
	var cost: int = Pet.PETS[id]["cost"]
	if coins < cost:
		return false
	coins -= cost
	owned_pets[id] = true
	selected_pet = id
	save_game()
	return true


func select_pet(id: String) -> void:
	if id == "" or owned_pets.has(id):
		selected_pet = id
		save_game()


# 하루 첫 클리어: 클리어 보너스 +100% (매일 한 판은 꼭 해볼 이유)
var first_win_date := ""
var best_combo := 0  # 지금까지 최고 연속 처치


## 일시정지 화면에 하나씩 보여 주는 도움말
const TIPS := [
	"대시 중에 탄이나 폭발을 스치면 '회피!'와 함께 대시가 0.6초 빨리 돌아와요.",
	"스킬을 Lv.5까지 올리고 짝 패시브를 얻으면 레벨업 때 조합 진화 카드가 나와요.",
	"보물상자에서는 진화할 수 있는 스킬이 있으면 진화 카드가 꼭 나와요.",
	"필요 없는 카드는 '카드 제외'(B)로 그 판에서 빼 버릴 수 있어요.",
	"정예 왕관 젤리를 잡으면 보물상자가 나와요.",
	"보물 다람쥐는 14초 뒤 도망가요. 잡으면 코인 10개!",
	"체력이 30% 아래면 하트를 2.5배 먼 곳에서도 끌어와요.",
	"행운의 제단에 다가가면 20초 동안 무작위 강화가 붙어요.",
	"보스는 체력 50% 아래에서 화가 나서 더 빨라져요.",
	"지형마다 자주 나오는 몬스터가 달라요.",
]


# ---------------------------------------------------------------- 오늘의 도전
## 날짜마다 정해지는 규칙 1개 + 열린 스테이지 중 1곳. 하루 첫 클리어에 DAILY_REWARD 코인.
const DAILY_REWARD := 200
const DAILY_MODS := {
	"glass": {"name": "유리 대포", "desc": "공격력 ×1.5, 최대 체력 ×0.6"},
	"swarm": {"name": "몬스터 대행진", "desc": "적이 1.5배 자주 나옴, 경험치 +30%"},
	"giant": {"name": "거인의 날", "desc": "적 크기·체력 ×1.3, 코인 ×1.5"},
	"speedy": {"name": "빨리빨리", "desc": "나와 적 모두 이동 속도 +25%"},
	"lucky": {"name": "도박사", "desc": "치명타 확률 +25%, 받는 피해 +25%"},
}
const DAILY_ORDER := ["glass", "swarm", "giant", "speedy", "lucky"]
var daily_clear_date := ""
var daily_wins := 0  # 오늘의 도전 성공 날 수 (업적)


func _day_hash() -> int:
	return absi(("mallang-" + today()).hash())


func daily_mod() -> String:
	return DAILY_ORDER[_day_hash() % DAILY_ORDER.size()]


func daily_stage() -> int:
	return 1 + (_day_hash() / 7) % maxi(1, mini(max_stage, STAGE_COUNT))


func daily_cleared() -> bool:
	return daily_clear_date == today()


func take_daily_clear() -> bool:
	if daily_cleared():
		return false
	daily_clear_date = today()
	daily_wins += 1
	save_game()
	return true


func take_first_win() -> bool:
	if first_win_date == today():
		return false
	first_win_date = today()
	save_game()
	return true


func apply_fps() -> void:
	Engine.max_fps = 30 if battery_saver else 0


func hard_unlocked(stage: int) -> bool:
	return get_stars(stage) >= 3


func hard_active(stage: int) -> bool:
	return hard_mode and hard_unlocked(stage)


func record_hard(stage: int) -> bool:
	var first := not hard_clears.has(str(stage))
	hard_clears[str(stage)] = true
	save_game()
	return first


func record_stage(stage: int, stars: int) -> int:
	var old := get_stars(stage)
	var gained := maxi(0, stars - old)
	if stars > old:
		stage_stars[str(stage)] = stars
	if stars >= 1 and stage == max_stage and max_stage < STAGE_COUNT:
		max_stage += 1
		selected_stage = max_stage
	coins += gained * STAR_REWARD
	save_game()
	return gained


# ---------------------------------------------------------------- 시간 / 날짜

func now() -> float:
	return now_override if now_override >= 0.0 else Time.get_unix_time_from_system()


func today() -> String:
	return date_override if date_override != "" else Time.get_date_string_from_system()


# ---------------------------------------------------------------- 일일 미션

func ensure_daily() -> void:
	if daily_date == today() and daily_missions.size() == 3:
		return
	daily_date = today()
	daily_bonus_claimed = false
	daily_missions = []
	var ids := MISSION_POOL.keys()
	# 날짜로 섞어서 같은 날에는 같은 미션이 나오게 합니다.
	var rng := RandomNumberGenerator.new()
	rng.seed = hash(daily_date)
	for i in range(ids.size() - 1, 0, -1):
		var j := rng.randi_range(0, i)
		var tmp = ids[i]
		ids[i] = ids[j]
		ids[j] = tmp
	for i in 3:
		var goals: Array = MISSION_POOL[ids[i]]["goals"]
		daily_missions.append({"id": ids[i], "goal": goals[rng.randi_range(0, goals.size() - 1)], "progress": 0, "claimed": false})
	save_game()


func mission_text(m: Dictionary) -> String:
	return MISSION_POOL[m["id"]]["text"] % m["goal"]


func mission_done(m: Dictionary) -> bool:
	return int(m["progress"]) >= int(m["goal"])


## 한 판이 끝나면 미션 진행도를 올립니다.
func add_mission_progress(stats: Dictionary) -> void:
	ensure_daily()
	ensure_weekly()
	for wm in WEEKLY:
		var wv := 0
		match String(wm[0]):
			"kills": wv = int(stats.get("kills", 0))
			"boss": wv = int(stats.get("bosses", 0))
			"runs": wv = 1
		weekly_progress[wm[0]] = mini(int(wm[2]), int(weekly_progress.get(wm[0], 0)) + wv)
	for m in daily_missions:
		var id: String = m["id"]
		if id == "level":
			m["progress"] = mini(int(m["goal"]), maxi(int(m["progress"]), int(stats.get("level", 0))))
			continue
		var v := 0
		match id:
			"kills": v = int(stats.get("kills", 0))
			"runs": v = 1
			"evolve": v = int(stats.get("evolutions", 0))
			"boss": v = int(stats.get("bosses", 0))
			"coins": v = int(stats.get("coins_raw", 0))
			"dodge": v = int(stats.get("dodges", 0))
		m["progress"] = mini(int(m["goal"]), int(m["progress"]) + v)
	save_game()


func claimable_missions() -> int:
	ensure_daily()
	ensure_weekly()
	var n := 0
	for i in WEEKLY.size():
		if weekly_done(i) and not weekly_claimed.has(WEEKLY[i][0]):
			n += 1
	for m in daily_missions:
		if mission_done(m) and not m["claimed"]:
			n += 1
	if all_missions_claimed() and not daily_bonus_claimed:
		n += 1
	return n


func claim_mission(i: int) -> int:
	var m: Dictionary = daily_missions[i]
	if m["claimed"] or not mission_done(m):
		return 0
	m["claimed"] = true
	coins += MISSION_REWARD
	save_game()
	return MISSION_REWARD


func all_missions_claimed() -> bool:
	for m in daily_missions:
		if not m["claimed"]:
			return false
	return daily_missions.size() > 0


# ---------------------------------------------------------------- 주간 미션 (월요일마다 새로 시작)
const WEEKLY := [["kills", "이번 주 적 %d마리 처치", 2500, 200], ["boss", "이번 주 보스 %d마리 처치", 6, 200],
	["runs", "이번 주 %d판 하기", 12, 200]]
var weekly_key := -1
var weekly_progress: Dictionary = {}
var weekly_claimed: Dictionary = {}


## 1970-01-05(월요일)부터 센 주 번호
func week_index() -> int:
	var unix := Time.get_unix_time_from_datetime_string(today() + "T00:00:00")
	return int(floor((unix - 345600) / 604800.0))


func ensure_weekly() -> void:
	var w := week_index()
	if w == weekly_key:
		return
	weekly_key = w
	weekly_progress = {}
	weekly_claimed = {}
	save_game()


func weekly_done(i: int) -> bool:
	return int(weekly_progress.get(WEEKLY[i][0], 0)) >= int(WEEKLY[i][2])


func claim_weekly(i: int) -> int:
	ensure_weekly()
	var id: String = WEEKLY[i][0]
	if weekly_claimed.has(id) or not weekly_done(i):
		return 0
	weekly_claimed[id] = true
	coins += int(WEEKLY[i][3])
	save_game()
	return int(WEEKLY[i][3])


func claim_mission_bonus() -> int:
	if daily_bonus_claimed or not all_missions_claimed():
		return 0
	daily_bonus_claimed = true
	coins += MISSION_ALL_BONUS
	save_game()
	return MISSION_ALL_BONUS


# ---------------------------------------------------------------- 7일 출석

func can_attend() -> bool:
	return attend_last != today()


## 오늘 받을 출석 보상 칸 (0~6)
func attend_slot() -> int:
	return attend_count % ATTEND_REWARDS.size()


func claim_attend() -> int:
	if not can_attend():
		return 0
	var r: int = ATTEND_REWARDS[attend_slot()]
	attend_count += 1
	attend_last = today()
	coins += r
	save_game()
	return r


# ---------------------------------------------------------------- 방치 순찰 보상

## 1분당 코인: 진행한 스테이지가 높을수록 많이 쌓입니다.
func idle_rate() -> float:
	return 0.5 + 0.25 * max_stage


func idle_minutes() -> float:
	if idle_last <= 0.0:
		return 0.0
	return clampf((now() - idle_last) / 60.0, 0.0, IDLE_CAP_MIN)


func idle_pending() -> int:
	return int(floor(idle_minutes() * idle_rate()))


func claim_idle() -> int:
	var r := idle_pending()
	idle_last = now()
	coins += r
	save_game()
	return r


# ---------------------------------------------------------------- 도감 / 업적

## 한 판 끝: 몬스터 처치 기록, 진화한 스킬을 도감에 반영
func record_collection(kinds: Dictionary, evolved: Dictionary, bosses: int) -> void:
	for k in kinds:
		kills_by_kind[k] = int(kills_by_kind.get(k, 0)) + int(kinds[k])
		total_kills += int(kinds[k])
	for id in evolved:
		evolved_seen[id] = true
	total_bosses += bosses
	save_game()


## 업적 목표 설명 (%d = 목표 수)
const ACH_GOAL_TEXT := {
	"kills": "몬스터 누적 %d마리 처치", "bosses": "보스 누적 %d번 처치", "bossdex": "보스 %d종 모두 처치",
	"evos": "서로 다른 조합 진화 %d종", "mobs": "몬스터 %d종 도감 채우기", "stars": "별 %d개 모으기",
	"endless": "무한 모드 %d초 버티기", "attend": "출석 %d일", "hard": "어려움 모드 스테이지 %d곳 클리어",
	"combo": "한 판에서 %d 연속 처치", "thief": "보물 다람쥐 %d마리 잡기", "pets": "펫 %d마리 데려오기",
	"account": "계정 Lv.%d 달성", "daily": "오늘의 도전 %d번 성공", "chars": "캐릭터 %d종 모두 열기",
}


func ach_goal_text(a: Array) -> String:
	return ACH_GOAL_TEXT.get(a[2], "%d") % int(a[3])


func ach_progress(kind: String) -> int:
	match kind:
		"kills": return total_kills
		"bosses": return total_bosses
		"evos": return evolved_seen.size()
		"mobs": return kills_by_kind.size()
		"stars": return total_stars()
		"endless": return int(best_endless_time)
		"attend": return attend_count
		"hard": return hard_clears.size()
		"combo": return best_combo
		"thief": return int(kills_by_kind.get("thief", 0))
		"pets": return owned_pets.size()
		"account": return account_level
		"daily": return daily_wins
		"chars": return owned_chars.size()
		"bossdex":
			var n := 0
			for b in BOSS_IDS:
				if kills_by_kind.has(b):
					n += 1
			return n
	return 0


func ach_done(a: Array) -> bool:
	return ach_progress(a[2]) >= int(a[3])


func claimable_achievements() -> int:
	var n := 0
	for a in ACHIEVEMENTS:
		if ach_done(a) and not ach_claimed.has(a[0]):
			n += 1
	return n


func claim_achievement(id: String) -> int:
	for a in ACHIEVEMENTS:
		if a[0] == id and ach_done(a) and not ach_claimed.has(id):
			ach_claimed[id] = true
			coins += int(a[4])
			save_game()
			return int(a[4])
	return 0


# ---------------------------------------------------------------- 캐릭터

func char_owned(id: String) -> bool:
	if owned_chars.has(id):
		return true
	# 별로 여는 캐릭터는 조건을 채우면 자동으로 열림
	var c: Dictionary = CHARACTERS[id]
	if int(c["stars"]) > 0 and int(c["cost"]) == 0 and total_stars() >= int(c["stars"]):
		owned_chars[id] = true
		save_game()
		return true
	return false


func buy_char(id: String) -> bool:
	var c: Dictionary = CHARACTERS[id]
	if char_owned(id) or int(c["cost"]) <= 0 or coins < int(c["cost"]):
		return false
	coins -= int(c["cost"])
	owned_chars[id] = true
	selected_char = id
	save_game()
	return true


func char_skin() -> Dictionary:
	return CHARACTERS[selected_char]["skin"]


func ground_texture(biome: int) -> Texture2D:
	return ground_texs.get(biome, null)


## 처음엔 단순하게: 첫 모험을 마쳐야 출석·미션·순찰·강화가, 스테이지 1을 깨야 무한 모드가 열립니다.
func meta_unlocked() -> bool:
	return total_runs >= 1


func endless_unlocked() -> bool:
	return max_stage >= 2 or best_endless_time > 0.0


func get_level(id: String) -> int:
	return int(meta_levels.get(id, 0))


## 영구 강화의 레벨별 실제 효과 (상점에서 "지금 → 다음" 표시)
static func meta_effect(id: String, lv: int) -> String:
	match id:
		"hp":
			return "체력 +%d" % (15 * lv)
		"power":
			return "공격력 +%d%%" % (8 * lv)
		"speed":
			return "속도 +%d%%" % (4 * lv)
		"greed":
			return "코인 +%d%%" % (15 * lv)
		"magnet":
			return "범위 +%d%%" % (12 * lv)
		"reroll":
			return "%d회" % lv
		"revive":
			return "부활 %d회" % lv
	return str(lv)


func get_cost(id: String) -> int:
	var lv := get_level(id)
	return int(round(META_UPGRADES[id]["base_cost"] * pow(1.6, lv)))


func is_maxed(id: String) -> bool:
	return get_level(id) >= int(META_UPGRADES[id]["max"])


func can_buy(id: String) -> bool:
	return not is_maxed(id) and coins >= get_cost(id)


func buy(id: String) -> bool:
	if not can_buy(id):
		return false
	coins -= get_cost(id)
	meta_levels[id] = get_level(id) + 1
	save_game()
	return true


## 한 판 결과를 기록하고, 신기록 여부를 돌려줍니다.
# ---------------------------------------------------------------- 계정 레벨
# 판을 할 때마다 경험치가 쌓이고, 레벨이 오를 때마다 코인 보상 (꾸준히 하는 맛)
var account_level := 1
var account_xp := 0


static func account_need(lv: int) -> int:
	return 100 + 60 * (lv - 1)


static func account_reward(lv: int) -> int:
	return 40 + 10 * lv


static func run_account_xp(kills: int, time: float, victory: bool, bosses: int) -> int:
	return int(kills / 8.0 + time / 6.0) + (60 if victory else 0) + 30 * bosses


## 경험치를 더하고 오른 레벨 수와 받은 코인을 돌려줍니다.
func add_account_xp(x: int) -> Dictionary:
	account_xp += maxi(0, x)
	var ups := 0
	var got := 0
	while account_xp >= account_need(account_level):
		account_xp -= account_need(account_level)
		account_level += 1
		ups += 1
		got += account_reward(account_level)
	coins += got
	save_game()
	return {"xp": x, "levels": ups, "coins": got, "level": account_level}


## 최근 판 기록 (최신이 앞, 최대 HISTORY_MAX개)
const HISTORY_MAX := 10
var run_history: Array = []


func add_history(entry: Dictionary) -> void:
	run_history.push_front(entry)
	while run_history.size() > HISTORY_MAX:
		run_history.pop_back()


func record_run(earned_coins: int, time: float, level: int, kills: int, cleared: bool,
		mode: String = "normal", bosses: int = 0, stage: int = 0) -> Dictionary:
	add_history({"date": today(), "mode": mode, "stage": stage, "win": cleared, "time": int(time),
		"kills": kills, "level": level, "coins": earned_coins, "char": selected_char, "bosses": bosses})
	coins += earned_coins
	total_runs += 1
	if cleared:
		clears += 1
	var rec := {"time": time > best_time, "level": level > best_level, "kills": kills > best_kills}
	if mode == "endless":
		rec["endless_time"] = time > best_endless_time
		rec["endless_bosses"] = bosses > best_endless_bosses
		best_endless_time = max(best_endless_time, time)
		best_endless_bosses = max(best_endless_bosses, bosses)
	best_time = max(best_time, time)
	best_level = max(best_level, level)
	best_kills = max(best_kills, kills)
	save_game()
	return rec


func save_game() -> void:
	var data := {
		"version": SAVE_VERSION,
		"coins": coins,
		"meta_levels": meta_levels,
		"best_time": best_time,
		"best_level": best_level,
		"best_kills": best_kills,
		"total_runs": total_runs,
		"clears": clears,
		"best_endless_time": best_endless_time,
		"best_endless_bosses": best_endless_bosses,
		"max_stage": max_stage,
		"selected_stage": selected_stage,
		"stage_stars": stage_stars,
		"daily_date": daily_date,
		"daily_missions": daily_missions,
		"daily_bonus_claimed": daily_bonus_claimed,
		"attend_count": attend_count,
		"attend_last": attend_last,
		"idle_last": idle_last,
		"sfx_volume": sfx_volume,
		"music_volume": music_volume,
		"vibration": vibration,
		"gfx_quality": gfx_quality,
		"screen_shake": screen_shake,
		"battery_saver": battery_saver,
		"left_hand": left_hand,
		"account_level": account_level,
		"first_win_date": first_win_date,
		"daily_clear_date": daily_clear_date,
		"daily_wins": daily_wins,
		"run_history": run_history,
		"best_combo": best_combo,
		"owned_pets": owned_pets,
		"selected_pet": selected_pet,
		"weekly_key": weekly_key,
		"weekly_progress": weekly_progress,
		"weekly_claimed": weekly_claimed,
		"account_xp": account_xp,
		"hard_mode": hard_mode,
		"hard_clears": hard_clears,
		"damage_numbers": damage_numbers,
		"tutorial_done": tutorial_done,
		"selected_char": selected_char,
		"owned_chars": owned_chars,
		"kills_by_kind": kills_by_kind,
		"evolved_seen": evolved_seen,
		"total_kills": total_kills,
		"total_bosses": total_bosses,
		"ach_claimed": ach_claimed,
	}
	# Write to a temp file first, keep the previous save as a backup, then swap.
	# A crash mid-write can no longer wipe progress.
	var tmp := SAVE_PATH + ".tmp"
	var f := FileAccess.open(tmp, FileAccess.WRITE)
	if f == null:
		push_warning("저장 실패: %s" % FileAccess.get_open_error())
		return
	f.store_string(JSON.stringify(data))
	f.close()
	if FileAccess.file_exists(SAVE_PATH) and _read_save(SAVE_PATH) != null:
		DirAccess.copy_absolute(SAVE_PATH, BACKUP_PATH)
	DirAccess.rename_absolute(tmp, SAVE_PATH)


static func _read_save(path: String) -> Variant:
	if not FileAccess.file_exists(path):
		return null
	var f := FileAccess.open(path, FileAccess.READ)
	if f == null:
		return null
	var json := JSON.new()
	if json.parse(f.get_as_text()) != OK or typeof(json.data) != TYPE_DICTIONARY:
		return null
	return json.data


func load_game() -> void:
	var parsed = _read_save(SAVE_PATH)
	if parsed == null:
		# Main save missing or corrupted: fall back to the last good backup.
		parsed = _read_save(BACKUP_PATH)
		if parsed == null:
			return
		recovered_from_backup = FileAccess.file_exists(SAVE_PATH)
	coins = int(parsed.get("coins", 0))
	best_time = float(parsed.get("best_time", 0.0))
	best_level = int(parsed.get("best_level", 0))
	best_kills = int(parsed.get("best_kills", 0))
	total_runs = int(parsed.get("total_runs", 0))
	clears = int(parsed.get("clears", 0))
	best_endless_time = float(parsed.get("best_endless_time", 0.0))
	best_endless_bosses = int(parsed.get("best_endless_bosses", 0))
	max_stage = clampi(int(parsed.get("max_stage", 1)), 1, STAGE_COUNT)
	selected_stage = clampi(int(parsed.get("selected_stage", max_stage)), 1, max_stage)
	stage_stars = {}
	var ss = parsed.get("stage_stars", {})
	if typeof(ss) == TYPE_DICTIONARY:
		for k in ss:
			stage_stars[str(k)] = clampi(int(ss[k]), 0, 3)
	daily_date = str(parsed.get("daily_date", ""))
	daily_missions = []
	var dm = parsed.get("daily_missions", [])
	if typeof(dm) == TYPE_ARRAY:
		for m in dm:
			if typeof(m) == TYPE_DICTIONARY and MISSION_POOL.has(m.get("id", "")):
				daily_missions.append({"id": m["id"], "goal": int(m.get("goal", 1)),
					"progress": int(m.get("progress", 0)), "claimed": bool(m.get("claimed", false))})
	daily_bonus_claimed = bool(parsed.get("daily_bonus_claimed", false))
	attend_count = int(parsed.get("attend_count", 0))
	attend_last = str(parsed.get("attend_last", ""))
	idle_last = float(parsed.get("idle_last", 0.0))
	sfx_volume = clampf(float(parsed.get("sfx_volume", 0.8)), 0.0, 1.0)
	music_volume = clampf(float(parsed.get("music_volume", 0.6)), 0.0, 1.0)
	vibration = bool(parsed.get("vibration", true))
	gfx_quality = clampi(int(parsed.get("gfx_quality", 2)), 0, 2)
	screen_shake = bool(parsed.get("screen_shake", true))
	battery_saver = bool(parsed.get("battery_saver", false))
	left_hand = bool(parsed.get("left_hand", false))
	account_level = maxi(1, int(parsed.get("account_level", 1)))
	first_win_date = str(parsed.get("first_win_date", ""))
	daily_clear_date = str(parsed.get("daily_clear_date", ""))
	daily_wins = int(parsed.get("daily_wins", 0))
	run_history = []
	var rh = parsed.get("run_history", [])
	if typeof(rh) == TYPE_ARRAY:
		for e in rh:
			if typeof(e) == TYPE_DICTIONARY:
				run_history.append(e)
				if run_history.size() >= HISTORY_MAX:
					break
	best_combo = int(parsed.get("best_combo", 0))
	var op = parsed.get("owned_pets", {})
	owned_pets = op if typeof(op) == TYPE_DICTIONARY else {}
	selected_pet = str(parsed.get("selected_pet", ""))
	if not owned_pets.has(selected_pet):
		selected_pet = ""
	weekly_key = int(parsed.get("weekly_key", -1))
	var wp = parsed.get("weekly_progress", {})
	weekly_progress = wp if typeof(wp) == TYPE_DICTIONARY else {}
	var wc = parsed.get("weekly_claimed", {})
	weekly_claimed = wc if typeof(wc) == TYPE_DICTIONARY else {}
	account_xp = maxi(0, int(parsed.get("account_xp", 0)))
	hard_mode = bool(parsed.get("hard_mode", false))
	var hc = parsed.get("hard_clears", {})
	hard_clears = hc if typeof(hc) == TYPE_DICTIONARY else {}
	damage_numbers = bool(parsed.get("damage_numbers", true))
	tutorial_done = bool(parsed.get("tutorial_done", total_runs > 0))
	owned_chars = {"mallang": true}
	var oc = parsed.get("owned_chars", {})
	if typeof(oc) == TYPE_DICTIONARY:
		for k in oc:
			if CHARACTERS.has(k):
				owned_chars[k] = true
	selected_char = str(parsed.get("selected_char", "mallang"))
	if not owned_chars.has(selected_char):
		selected_char = "mallang"
	kills_by_kind = {}
	var kk = parsed.get("kills_by_kind", {})
	if typeof(kk) == TYPE_DICTIONARY:
		for k in kk:
			kills_by_kind[str(k)] = int(kk[k])
	evolved_seen = {}
	var es = parsed.get("evolved_seen", {})
	if typeof(es) == TYPE_DICTIONARY:
		for k in es:
			evolved_seen[str(k)] = true
	total_kills = int(parsed.get("total_kills", 0))
	total_bosses = int(parsed.get("total_bosses", 0))
	ach_claimed = {}
	var ac = parsed.get("ach_claimed", {})
	if typeof(ac) == TYPE_DICTIONARY:
		for k in ac:
			ach_claimed[str(k)] = true
	meta_levels = {}
	var ml = parsed.get("meta_levels", {})
	if typeof(ml) == TYPE_DICTIONARY:
		for k in ml:
			if META_UPGRADES.has(k):
				meta_levels[k] = clampi(int(ml[k]), 0, int(META_UPGRADES[k]["max"]))


func reset_save() -> void:
	coins = 0
	meta_levels = {}
	best_time = 0.0
	best_level = 0
	best_kills = 0
	total_runs = 0
	clears = 0
	best_endless_time = 0.0
	best_endless_bosses = 0
	max_stage = 1
	selected_stage = 1
	stage_stars = {}
	daily_date = ""
	daily_missions = []
	daily_bonus_claimed = false
	attend_count = 0
	attend_last = ""
	idle_last = now()
	tutorial_done = false
	selected_char = "mallang"
	owned_chars = {"mallang": true}
	kills_by_kind = {}
	evolved_seen = {}
	total_kills = 0
	total_bosses = 0
	ach_claimed = {}
	hard_mode = false
	hard_clears = {}
	account_level = 1
	account_xp = 0
	weekly_key = -1
	weekly_progress = {}
	weekly_claimed = {}
	owned_pets = {}
	selected_pet = ""
	first_win_date = ""
	daily_clear_date = ""
	daily_wins = 0
	run_history = []
	best_combo = 0
	save_game()


## 노치·홈바 등 화면 가장자리의 가려지는 영역을 게임 해상도(720 기준) 단위로 돌려줍니다.
## 데스크톱에서는 0입니다.
func safe_margins(vp: Viewport) -> Dictionary:
	var out := {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
	if not OS.has_feature("mobile"):
		return out
	var win := Vector2(DisplayServer.window_get_size())
	var safe := Rect2(DisplayServer.get_display_safe_area())
	if win.x <= 0.0 or safe.size.x <= 0.0:
		return out
	var k := vp.get_visible_rect().size.x / win.x
	out["top"] = maxf(0.0, safe.position.y) * k
	out["left"] = maxf(0.0, safe.position.x) * k
	out["bottom"] = maxf(0.0, win.y - safe.end.y) * k
	out["right"] = maxf(0.0, win.x - safe.end.x) * k
	return out


## 휴대폰 진동 (설정에서 끌 수 있음). 데스크톱에서는 아무 일도 안 합니다.
func vibrate(ms: int) -> void:
	if vibration and OS.has_feature("mobile"):
		Input.vibrate_handheld(ms)


## 한국어 조사: 마지막 글자에 받침이 있으면 a(을/이/은), 없으면 b(를/가/는)
static func josa(word: String, a: String, b: String) -> String:
	if word.is_empty():
		return word + a
	var c := word.unicode_at(word.length() - 1)
	if c < 0xAC00 or c > 0xD7A3:
		return word + a
	return word + (a if (c - 0xAC00) % 28 != 0 else b)


func format_time(t: float) -> String:
	var s := int(t)
	return "%d:%02d" % [floori(s / 60.0), s % 60]


func _build_theme() -> Theme:
	var th := Theme.new()
	if font:
		th.default_font = font
	th.default_font_size = 30
	var brown := Color("6b4f3f")
	th.set_color("font_color", "Label", brown)
	th.set_color("font_color", "Button", brown)
	th.set_color("font_hover_color", "Button", brown)
	th.set_color("font_pressed_color", "Button", brown)
	th.set_color("font_focus_color", "Button", brown)
	th.set_color("font_disabled_color", "Button", Color(brown, 0.45))
	var UK := load("res://scripts/ui/ui_kit.gd")
	th.set_stylebox("normal", "Button", UK.chunky(Color("fff3d6"), brown, 24))
	th.set_stylebox("hover", "Button", UK.chunky(Color("fff8e6"), brown, 24))
	var pressed: StyleBoxFlat = UK.chunky(Color("ffe3a0"), brown, 24, 4)
	pressed.content_margin_top = 16
	pressed.shadow_size = 4
	th.set_stylebox("pressed", "Button", pressed)
	th.set_stylebox("hover_pressed", "Button", pressed)
	th.set_stylebox("focus", "Button", StyleBoxEmpty.new())
	th.set_stylebox("disabled", "Button", UK.chunky(Color("eee6da"), Color(brown, 0.4), 24, 6, false))
	var panel: StyleBoxFlat = UK.chunky(Color("fffaf2"), brown, 28, 8)
	th.set_stylebox("panel", "PanelContainer", panel)
	return th

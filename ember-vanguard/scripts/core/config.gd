class_name GC
extends RefCounted
## 모든 밸런스 수치와 정적 데이터. 수치 조정은 이 파일만 고친다.

enum Role { TANK, MELEE, RANGED, MAGIC, SUPPORT }
enum Skill { DAMAGE, HEAL, SHIELD }
enum Rar { COMMON, RARE, EPIC, LEGEND, MYTHIC }

# 이름, 역할, 공격, HP, 공격 간격(초), 스킬 이름, 스킬 종류, 쿨다운, 스킬 위력, 아트 키,
# windup(공격 준비 시간: 이 시간이 지나야 피해), proj(투사체 속도, 0=근접), cast(스킬 시전 시간)
# aoe: 기본 공격 범위 — arc(앞쪽 부채꼴, 반지름 aoe_r·각도 aoe_arc), circle(맞은 지점 둘레 aoe_r), line(꿰뚫는 화살, 폭 aoe_r×2). 범위 안 적 전원에게 같은 피해
const CLASSES := [
	{"name": "수호기사", "role": Role.TANK, "atk": 6.0, "hp": 120.0, "interval": 1.2, "skill": "철벽", "stype": Skill.SHIELD, "cd": 12.0, "power": 0.25, "key": "guardian", "windup": 0.2, "proj": 0.0, "cast": 0.8, "aoe": "arc", "aoe_r": 1.9, "aoe_arc": 150.0},
	{"name": "광전사", "role": Role.MELEE, "atk": 14.0, "hp": 70.0, "interval": 0.9, "skill": "분노의 일격", "stype": Skill.DAMAGE, "cd": 8.0, "power": 4.0, "key": "berserker", "windup": 0.26, "proj": 0.0, "cast": 1.0, "aoe": "circle", "aoe_r": 2.0},
	{"name": "검객", "role": Role.MELEE, "atk": 11.0, "hp": 60.0, "interval": 0.7, "skill": "연속 베기", "stype": Skill.DAMAGE, "cd": 6.0, "power": 3.0, "key": "swordsman", "windup": 0.2, "proj": 0.0, "cast": 1.1, "aoe": "arc", "aoe_r": 2.3, "aoe_arc": 170.0},
	{"name": "궁수", "role": Role.RANGED, "atk": 12.0, "hp": 45.0, "interval": 0.8, "skill": "관통 화살", "stype": Skill.DAMAGE, "cd": 7.0, "power": 3.5, "key": "archer", "windup": 0.2, "proj": 18.0, "cast": 0.95, "aoe": "line", "aoe_r": 0.55},
	{"name": "도적", "role": Role.MELEE, "atk": 16.0, "hp": 45.0, "interval": 0.8, "skill": "쌍검 난무", "stype": Skill.DAMAGE, "cd": 8.0, "power": 5.0, "key": "rogue", "windup": 0.34, "proj": 0.0, "cast": 1.1, "aoe": "arc", "aoe_r": 2.0, "aoe_arc": 140.0},
	{"name": "원소술사", "role": Role.MAGIC, "atk": 16.0, "hp": 40.0, "interval": 1.1, "skill": "화염 폭풍", "stype": Skill.DAMAGE, "cd": 9.0, "power": 5.0, "key": "elementalist", "windup": 0.22, "proj": 11.0, "cast": 1.2, "aoe": "circle", "aoe_r": 1.9},
	{"name": "주술사", "role": Role.MAGIC, "atk": 13.0, "hp": 45.0, "interval": 1.0, "skill": "저주", "stype": Skill.DAMAGE, "cd": 8.0, "power": 4.0, "key": "shaman", "windup": 0.22, "proj": 11.0, "cast": 1.1, "aoe": "circle", "aoe_r": 1.7},
	{"name": "치유사", "role": Role.SUPPORT, "atk": 6.0, "hp": 55.0, "interval": 1.2, "skill": "치유의 빛", "stype": Skill.HEAL, "cd": 7.0, "power": 0.20, "key": "healer", "windup": 0.22, "proj": 11.0, "cast": 1.0, "aoe": "circle", "aoe_r": 1.3},
]

const RARITY_NAMES := ["일반", "희귀", "영웅", "전설", "신화"]
const RARITY_COLORS := [Color("c9ced8"), Color("4aa3ff"), Color("b366ff"), Color("ffbf2e"), Color("ff4d5e")]
const ROLE_NAMES := ["탱커", "근접", "원거리", "마법", "지원"]
const SLOT_NAMES := ["무기", "갑옷", "장신구"]
const RARITY_STAT_MULT := [1.0, 1.8, 3.2, 5.8, 10.5]

# ── 소환 ──
const SUMMON_BASE_GOLD := 250.0    # 분당 골드 기준으로 맞춘 값 (몹 5→30마리 구간에서 진행 속도 기준)
const SUMMON_COST_GROWTH := 1.06
const SUMMON_COST_CAP := 250000.0
const NORMAL_SUMMON_RATES := [70.0, 22.0, 7.0, 1.0, 0.0]
const PREMIUM_SUMMON_GEMS := 30
const PREMIUM_SUMMON_RATES := [0.0, 60.0, 30.0, 10.0, 0.0]
const MERGE_COUNT := 3
const MAX_HEROES := 60
const MAX_PARTY := 3              # 보스맵·레이드 출전 인원. 일반맵은 맨 앞(대표) 1명만 출전

# ── 레벨업 ──
const LEVEL_STAT_GROWTH := 1.06
const LEVEL_COST_BASE := 100.0
const LEVEL_COST_GROWTH := 1.09
const MAX_LEVEL := 200
const MAX_LEVEL_BY_RAR := [30, 50, 80, 130, 200]   # 등급별 레벨 상한 (조합 동기 부여, 골드 소모처 유지)

# ── 시너지 (보스 파티 3명 기준) ──
const SYN_TANK_HP := 0.25
const SYN_MELEE_ATK := 0.20
const SYN_RANGED_CRIT := 0.10
const SYN_MAGIC_SKILL := 0.30
const SYN_SUPPORT_HEAL := 0.30
const DIVERSITY_ROLES := 3
const DIVERSITY_ATK := 0.10

# ── 지역·맵 ──
const BIOMES := [
	{"name": "푸른 초원", "key": "meadow"},
	{"name": "황금 사막", "key": "desert"},
	{"name": "서리 봉우리", "key": "snow"},
	{"name": "잿불 화산", "key": "volcano"},
	{"name": "공허의 성채", "key": "void"},
]
## 지역마다 일반맵 2개 + 보스맵 1개. 지역 r의 보스를 처음 쓰러뜨리면 지역 r+1이 열린다.
## lv: 몹 능력치 기준 레벨. drop: 일반맵 장비 등급 확률(%) — 뒤 맵일수록 상위 등급. stone: 보스 스킬 각인석 확률(%).
const MAPS := [
	{"region": 0, "kind": "field", "name": "초원 오솔길", "lv": 1, "mobs": ["mon_slime", "mon_mushroom"], "drop": [80.0, 20.0, 0.0, 0.0, 0.0]},
	{"region": 0, "kind": "field", "name": "버섯 숲", "lv": 5, "mobs": ["mon_mushroom", "mon_goblin", "mon_slime"], "drop": [55.0, 38.0, 7.0, 0.0, 0.0]},
	{"region": 0, "kind": "boss", "name": "이끼 거인의 둥지", "lv": 9, "boss": "boss_moss", "boss_name": "이끼 거인", "stone": 1.5},
	{"region": 1, "kind": "field", "name": "모래 언덕", "lv": 13, "mobs": ["mon_scorpion", "mon_goblin"], "drop": [30.0, 50.0, 18.0, 2.0, 0.0]},
	{"region": 1, "kind": "field", "name": "전갈 협곡", "lv": 17, "mobs": ["mon_scorpion", "mon_bat", "mon_goblin"], "drop": [15.0, 50.0, 30.0, 5.0, 0.0]},
	{"region": 1, "kind": "boss", "name": "모래 여왕의 둥지", "lv": 21, "boss": "mon_scorpion", "boss_name": "모래 전갈 여왕", "stone": 2.0},
	{"region": 2, "kind": "field", "name": "눈꽃 고원", "lv": 25, "mobs": ["mon_yeti", "mon_slime", "mon_bat"], "drop": [0.0, 45.0, 42.0, 12.0, 1.0]},
	{"region": 2, "kind": "field", "name": "얼음 골짜기", "lv": 29, "mobs": ["mon_yeti", "mon_bat"], "drop": [0.0, 30.0, 50.0, 18.0, 2.0]},
	{"region": 2, "kind": "boss", "name": "설인왕의 동굴", "lv": 33, "boss": "mon_yeti", "boss_name": "서리 설인왕", "stone": 2.5},
	{"region": 3, "kind": "field", "name": "용암 평원", "lv": 37, "mobs": ["mon_imp", "mon_goblin", "mon_bat"], "drop": [0.0, 20.0, 52.0, 25.0, 3.0]},
	{"region": 3, "kind": "field", "name": "불꽃 분화구", "lv": 41, "mobs": ["mon_imp", "mon_bat"], "drop": [0.0, 8.0, 50.0, 37.0, 5.0]},
	{"region": 3, "kind": "boss", "name": "잿불 마왕의 옥좌", "lv": 45, "boss": "boss_stage", "boss_name": "잿불 마왕", "stone": 3.0},
	{"region": 4, "kind": "field", "name": "부서진 회랑", "lv": 49, "mobs": ["mon_wisp", "mon_bat", "mon_slime"], "drop": [0.0, 0.0, 45.0, 47.0, 8.0]},
	{"region": 4, "kind": "field", "name": "공허의 심장", "lv": 53, "mobs": ["mon_wisp", "mon_imp"], "drop": [0.0, 0.0, 30.0, 58.0, 12.0]},
	{"region": 4, "kind": "boss", "name": "공허 군주의 성소", "lv": 57, "boss": "boss_raid", "boss_name": "공허의 군주", "stone": 3.5},
]
const FIELD_HALF := Vector2(10.0, 7.0)    # 일반맵 반폭 (x, z): 넓게 돌아다니는 맵이 아니라 화면에 거의 다 보이는 좁은 사냥터
const ARENA_HALF := Vector2(8.5, 6.0)     # 보스맵·레이드 반폭

# ── 일반맵 몹 ──
## 대량 사냥: 몹은 약하고 많이. 모든 몹이 영웅 둘레 가까운 고리에서 끊임없이 다시 생겨나 영웅에게 몰려오고,
## 광역 공격·스킬 한 번에 여러 마리가 쓰러진다.
const SPAWN_MIN := 4.5            # 몹 생성 고리 안쪽 반지름 (영웅 바로 옆에서 생기지 않게)
const SPAWN_MAX := 7.0            # 몹 생성 고리 바깥 반지름 (멀리 흩어지지 않게, 화면 안)
const FIELD_MOBS_BASE := 5        # 일반맵 기본 몹 수 (몹 수 강화로 1마리씩 늘림)
const MOB_UP_MAX := 25            # 골드로 몹 수를 늘리는 최대 단계 (5 + 25 = 최대 30마리)
const MOB_UP_COST_BASE := 400.0   # 몹 +1마리 비용 (골드), 단계마다 MOB_UP_COST_GROWTH배
const MOB_UP_COST_GROWTH := 1.38
const MOB_RESPAWN := 1.0          # 처치 후 다시 생기기까지 (초, 횟수 제한 없음)
const MOB_SPEED := 2.6
const MOB_REACH := 0.9            # 몹 공격 사거리 (몸 가장자리 기준)
const MOB_WINDUP := 0.4
const MOB_RADIUS := 0.45
const ENEMY_BASE_HP := 10.0       # 권장 전투력이면 기본 공격 한 번에 쓰러지는 수준
const ENEMY_HP_GROWTH := 1.18
const ENEMY_BASE_ATK := 1.5
const ENEMY_ATK_GROWTH := 1.14
const ENEMY_INTERVAL := 1.5

# ── 영웅 이동·전투 ──
const HERO_SPEED := 4.4
const HERO_RADIUS := 0.4
const RANGE_BY_ROLE := [1.0, 1.0, 6.0, 5.2, 4.6]   # 공격 사거리 (몸 가장자리 기준): 탱커·근접·원거리·마법·지원
const BASE_CRIT := 0.05
const CRIT_DAMAGE := 1.5
const TANK_REDUCTION := 0.30
const HERO_REVIVE := 3.0          # 일반맵에서 쓰러지면 입구에서 부활
const FIELD_DOWNS_TO_LEAVE := 3   # 일반맵에서 FIELD_DOWNS_WINDOW초 안에 이만큼 쓰러지면 한 단계 낮은 일반맵으로 (몹이 끝없이 몰려오는 맵에서 계속 쓰러지지 않게)
const FIELD_DOWNS_WINDOW := 60.0
const BOSS_REVIVE := 8.0          # 보스맵에서 쓰러진 영웅 부활 대기 (전원이 쓰러지면 실패)
const REGEN_DELAY := 3.0          # 공격받지 않은 지 이만큼 지나면 체력 회복
const REGEN_RATE := 0.06          # 초당 최대 HP 비율
const MANUAL_HOLD := 1.2          # 직접 이동을 멈춘 뒤 자동 사냥이 다시 움직이기까지
const BLINK_DIST := 5.0           # 블링크(모든 영웅 공통): 짧은 순간이동 거리
const BLINK_CD := 4.0             # 블링크 재사용 대기 (초)
const BLINK_AUTO_GAP := 3.0       # 자동 조작: 공격 사거리보다 이만큼 더 멀리 있는 적에게는 블링크로 붙는다
const HEAL_PER_KILL := 0.04       # 일반맵: 처치할 때마다 최대 HP의 4% 회복 (많이 잡을수록 오래 버틴다. 동시 공격 제한 없이 몰려와도 버티게 2% → 4%)
const FIELD_SKILL_PACK := 3       # 일반맵 공격 스킬은 이만큼 모인 무리에 쓴다
const FIELD_SKILL_WAIT := 2.5     # 준비된 뒤 이 시간이 지나도 무리가 없으면 아무 적에게나 쓴다

# ── 보스맵 ──
const BOSS_HP_MULT := 180.0      # 일반 몹 HP의 배수 (몹 기본 HP를 1/3로 줄인 만큼 올려 보스 체력은 이전과 같음)
const BOSS_ATK_MULT := 6.0        # 일반 몹 공격력의 배수 (몹 기본 공격력을 절반으로 줄인 만큼 올림)
const BOSS_RADIUS := 1.1
const BOSS_REACH := 1.0
const BOSS_SPEED := 2.0
const BOSS_INTERVAL := 1.8
const BOSS_WINDUP := 0.5
const BOSS_TIME := 90.0           # 한 번 도전 제한 시간
const BOSS_RESPAWN := 6.0         # 처치 후 다음 보스 등장까지
const BOSS_FAILS_TO_LEAVE := 2    # 연속 실패하면 일반맵으로 돌아감
const TELE_EVERY := 6.0           # 장판 공격 주기 (체력 30% 이하 분노 시 70%)
const TELE_RADIUS := 2.3
const TELE_WINDUP := 1.4          # 예고 후 폭발까지 — 이 사이에 범위 밖으로 피하면 피해 없음
const TELE_DMG := 2.5             # 보스 공격력 배수
const ENRAGE_HP := 0.3
const AI_REACT := Vector2(0.35, 1.1)   # 자동 조작 영웅이 장판에 반응하는 시간 범위 (직접 조작하면 더 빨리 피할 수 있음)

# ── 보상 ──
const GOLD_PER_KILL := 5.0
const GOLD_GROWTH := 1.13
const BOSS_GOLD_MULT := 25.0
const BOSS_GEMS := 3
const BOSS_FIRST_GEMS := 50
const EQUIP_DROP_CHANCE := 0.012  # 일반맵 몹 처치당 장비 획득 확률 (등급은 맵별 drop). 처치 수가 크게 늘어 낮춤

# ── 경험치·원정대 레벨 (몹 처치로 오르고, 레벨마다 모든 영웅 공격력·HP 증가) ──
const EXP_PER_KILL := 4.0
const EXP_GROWTH := 1.13          # 몹 레벨당 (골드와 같은 비율)
const BOSS_EXP_MULT := 25.0
const ACC_EXP_BASE := 40.0        # 원정대 레벨 1→2 필요 경험치
const ACC_EXP_GROWTH := 1.15
const ACC_LEVEL_BONUS := 0.02     # 레벨당 공격력·HP +2%
const ACC_MAX_LEVEL := 500
const RATE_WINDOW := 60.0         # 분당 획득량 측정 구간 (초)

# ── 스킬 각인 (보스맵 전용 드랍) ──
const ENGRAVE_MAX := 5
const ENGRAVE_POWER := 0.6        # 단계당 스킬 위력 +60%
const ENGRAVE_CD := 0.06          # 단계당 재사용 대기 -6%
const ENGRAVE_AREA := 0.1         # 단계당 스킬 범위 +10%

# ── 장비 ──
const EQUIP_BASE := [0.10, 0.12, 0.02]   # 무기=공격력%, 갑옷=HP%, 장신구=치명타(절대값)
const ENHANCE_PER_LEVEL := 0.12
const MAX_ENHANCE := 50
const MAX_ENHANCE_BY_RAR := [10, 20, 30, 40, 50]
const ENHANCE_GOLD_BASE := 500.0
const ENHANCE_GOLD_GROWTH := 1.18
const MAX_EQUIPS := 60
const SALVAGE_STONES := [1, 3, 8, 20, 50]

# ── 방치 보상 ──
const OFFLINE_MAX_HOURS := 8.0
const OFFLINE_EFFICIENCY := 0.5
const OFFLINE_MIN_SECONDS := 60.0
const OFFLINE_CYCLE := 1.17       # 기록이 없을 때 추정용: 몹이 다시 생긴 뒤 다가와 쓰러지기까지 (재생성 대기·처치 시간 제외, 초. 측정으로 맞춤: 5마리 분당 120)
const OFFLINE_MOB_EXP := 0.95       # 방치 추정: 몹 수가 늘어난 만큼 처치가 거의 그대로 는다 (측정 5→30마리 = 처치 약 5.5배)

# ── 레이드 ──
const RAID_TICKETS := 3
const RAID_DURATION := 30.0
const RAID_BASE_HP := 1500.0
const RAID_HP_GROWTH := 1.6
const RAID_TIERS := [0.1, 0.25, 0.5, 0.75, 1.0]
const RAID_TIER_GEMS := [5, 10, 20, 35, 60]
const RAID_TIER_STONES := [3, 6, 12, 20, 35]
const RAID_TELE_EVERY := 4.5
const RAID_BASE_ATK := 2.0        # 레이드 Lv.1 보스 기준 공격력 (보스 배수 적용 전). 레벨마다 RAID_HP_GROWTH 배 = 레이드 HP와 같은 비율


static func cls(id: int) -> Dictionary:
	return CLASSES[id]


static func map_def(id: int) -> Dictionary:
	return MAPS[clampi(id, 0, MAPS.size() - 1)]


static func biome_of(id: int) -> Dictionary:
	return BIOMES[map_def(id).region]


static func is_boss_map(id: int) -> bool:
	return map_def(id).kind == "boss"


## 지역 r의 보스맵 id
static func boss_map_of(region: int) -> int:
	for i in MAPS.size():
		if MAPS[i].region == region and MAPS[i].kind == "boss":
			return i
	return -1


static func mob_hp(lv: int) -> float:
	return ENEMY_BASE_HP * pow(ENEMY_HP_GROWTH, lv - 1)


static func mob_atk(lv: int) -> float:
	return ENEMY_BASE_ATK * pow(ENEMY_ATK_GROWTH, lv - 1)


static func gold_per_kill(lv: int) -> float:
	return floorf(GOLD_PER_KILL * pow(GOLD_GROWTH, lv - 1))


static func exp_per_kill(lv: int) -> float:
	return floorf(EXP_PER_KILL * pow(EXP_GROWTH, lv - 1))


## 원정대 레벨 L → L+1 필요 경험치
static func exp_to_next(level: int) -> float:
	return floorf(ACC_EXP_BASE * pow(ACC_EXP_GROWTH, level - 1))


## 일반맵 몹 수 = 기본 + 골드로 늘린 수
static func field_mobs(mob_up: int) -> int:
	return FIELD_MOBS_BASE + clampi(mob_up, 0, MOB_UP_MAX)


## 몹 수 강화 비용: 지금 단계(mob_up)에서 한 마리 더 늘릴 때
static func mob_up_cost(mob_up: int) -> float:
	return floorf(MOB_UP_COST_BASE * pow(MOB_UP_COST_GROWTH, mob_up))

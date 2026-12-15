extends Node
## 데이터 정합성 점검: 스킬·패시브·영구 강화·업적·몬스터·아이템 표가 서로 맞는지.
## 실행: godot --headless --path . res://tests/data_test.tscn  → "RESULT OK"

const U := preload("res://scripts/run/upgrades.gd")
const Enemy := preload("res://scripts/run/enemy.gd")
const SI := preload("res://scripts/ui/skill_icons.gd")

var errors: Array[String] = []


func _check(cond: bool, msg: String) -> void:
	if not cond:
		print("FAIL " + msg)
		errors.append(msg)


func _ready() -> void:
	# 스킬: 순서표와 정의가 일치, 짝 패시브 존재, 레벨이 오르면 피해가 줄지 않고 쿨타임이 늘지 않음
	_check(U.WEAPON_ORDER.size() == U.WEAPONS.size(), "WEAPON_ORDER 와 WEAPONS 개수")
	var partners := {}
	for id in U.WEAPON_ORDER:
		_check(U.WEAPONS.has(id), "정의 없는 스킬 " + id)
		var w: Dictionary = U.WEAPONS[id]
		_check(U.PASSIVES.has(w["partner"]), "%s 의 짝 패시브 없음" % id)
		_check(not partners.has(w["partner"]), "짝 패시브 중복 " + w["partner"])
		partners[w["partner"]] = true
		_check(SI.ATLAS_IDS.has(id), "아이콘 아틀라스에 없는 스킬 " + id)
		for key in ["name", "desc", "evo", "evo_desc", "color", "max"]:
			_check(w.has(key), "%s 에 %s 없음" % [id, key])
		var prev := {}
		for lv in range(1, int(w["max"]) + 1):
			var st := U.weapon_stats(id, lv)
			_check(not st.is_empty(), "%s Lv.%d 능력치 없음" % [id, lv])
			if not prev.is_empty():
				if st.has("dmg"):
					_check(float(st["dmg"]) >= float(prev["dmg"]), "%s Lv.%d 피해 감소" % [id, lv])
				if st.has("cd"):
					_check(float(st["cd"]) <= float(prev["cd"]) + 0.0001, "%s Lv.%d 쿨타임 증가" % [id, lv])
			prev = st
			if lv >= 2:
				_check(U.weapon_desc(id, lv) != "", "%s Lv.%d 설명 없음" % [id, lv])
		var mx := U.weapon_stats(id, int(w["max"]))
		var ev := U.weapon_stats(id, int(w["max"]), true)
		if mx.has("dmg"):
			_check(float(ev["dmg"]) >= float(mx["dmg"]), "%s 진화 후 피해 감소" % id)
	# 패시브: 미리보기 문구가 모두 나옴
	var Player := load("res://scripts/run/player.gd")
	var p = Player.new()
	for id in U.PASSIVES:
		_check(U.passive_preview(p, id, 1.0).contains("→"), "패시브 미리보기 없음 " + id)
	p.free()
	# 영구 강화
	_check(GameData.META_ORDER.size() == GameData.META_UPGRADES.size(), "META_ORDER 와 META_UPGRADES 개수")
	for id in GameData.META_ORDER:
		_check(GameData.META_UPGRADES.has(id), "정의 없는 영구 강화 " + id)
		_check(GameData.meta_effect(id, 1) != GameData.meta_effect(id, 0), "영구 강화 효과 문구 " + id)
	# 업적: id 중복 없음, 진행 종류가 모두 계산됨
	var ids := {}
	for a in GameData.ACHIEVEMENTS:
		_check(not ids.has(a[0]), "업적 id 중복 " + a[0])
		ids[a[0]] = true
		_check(int(a[3]) > 0 and int(a[4]) > 0, "업적 목표/보상 " + a[0])
		_check(GameData.ACH_GOAL_TEXT.has(a[2]), "업적 설명 없음 " + a[2])
	for a in GameData.ACHIEVEMENTS:
		if a[0] == "mob2":
			_check(int(a[3]) == Enemy.TYPES.size(), "몬스터 박사 목표 = 몬스터 종류 수 (%d)" % Enemy.TYPES.size())
		if a[0] == "boss3":
			_check(int(a[3]) == Enemy.BOSSES.size() and GameData.BOSS_IDS.size() == Enemy.BOSSES.size(), "보스 도감 목표 = 보스 수")
		if a[0] == "char1":
			_check(int(a[3]) == GameData.CHAR_ORDER.size(), "캐릭터 업적 목표 = 캐릭터 수")
		if a[0] == "evo3":
			_check(int(a[3]) == U.WEAPONS.size(), "조합 박사 목표 = 스킬 수")
		if a[0] == "star3":
			_check(int(a[3]) == GameData.STAGE_COUNT * 3, "모든 별 목표 = 스테이지 × 3")
	# 스테이지 표
	_check(GameData.STAGE_NAMES.size() == GameData.STAGE_COUNT, "스테이지 이름 개수")
	for s in range(1, GameData.STAGE_COUNT + 1):
		_check(Enemy.TYPES.has(GameData.stage_boss(s)), "스테이지 %d 보스" % s)
	for b in Enemy.BOSSES:
		_check(GameData.BOSS_HINTS.has(b), "보스 공략 문구 없음 " + b)
	# 몬스터 표: 필수 값
	for k in Enemy.TYPES:
		var d: Dictionary = Enemy.TYPES[k]
		for key in ["name", "hp", "speed", "dmg", "r", "xp", "coin", "color"]:
			_check(d.has(key), "%s 에 %s 없음" % [k, key])
	# 지형별 단골 잡몹은 등장표에 있어야 함
	var RunS = load("res://scripts/run/run.gd")
	_check(RunS.BIOME_FAVORS.size() == 4, "지형 4종 단골 잡몹")
	for fav in RunS.BIOME_FAVORS:
		for k in fav:
			_check(RunS.SPAWN_TABLE.has(k), "단골 잡몹이 등장표에 없음 " + k)
	# 도움말: 비어 있지 않고 한 줄 길이 제한 (일시정지 창 폭)
	_check(GameData.TIPS.size() >= 8, "도움말 개수")
	for tp in GameData.TIPS:
		_check(tp.length() > 5 and tp.length() <= 60, "도움말 길이: " + tp)
	# 한글 줄 나누기
	var UKs = load("res://scripts/ui/ui_kit.gd")
	_check(UKs.wrap_ko("가나 다라 마바", 5) == "가나 다라\n마바" and UKs.wrap_ko("가\n나", 5) == "가\n나", "wrap_ko 줄 나누기")
	# 버전: 프로젝트 설정과 안드로이드 내보내기 설정이 같아야 함
	var ep := ConfigFile.new()
	var ep_ok := ep.load("res://export_presets.cfg") == OK
	_check(ep_ok, "export_presets.cfg 읽기")
	if ep_ok:
		_check(str(ep.get_value("preset.0.options", "version/name", "")) == str(ProjectSettings.get_setting("application/config/version")), "버전 이름 일치")
	# 조사
	_check(GameData.josa("부엉 박사", "을", "를") == "부엉 박사를" and GameData.josa("젤리 여왕", "을", "를") == "젤리 여왕을", "조사 을/를")
	# 캐릭터
	for c in GameData.CHAR_ORDER:
		_check(GameData.CHARACTERS.has(c), "캐릭터 정의 없음 " + c)
	print("RESULT OK" if errors.is_empty() else "RESULT FAIL %s" % str(errors))
	get_tree().quit()

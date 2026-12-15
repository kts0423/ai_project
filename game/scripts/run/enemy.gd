extends RefCounted
## 적 하나의 데이터와 행동. 성능을 위해 노드가 아니며, 그리기는 run 의 EnemyLayer(잡몹)와 EnemyArt(보스)가 합니다.

const Shapes := preload("res://scripts/util/shapes.gd")

## 모든 적은 오리지널 디자인입니다.
## unlock: 이 시간(초)부터 등장. weight: 등장 비중
const TYPES := {
	"jelly": {"name": "심술 젤리", "hp": 12.0, "speed": 78.0, "dmg": 8.0, "r": 20.0, "xp": 1, "coin": 0.08, "color": Color("b79cf2")},
	"bat": {"name": "깜박 박쥐", "hp": 7.0, "speed": 140.0, "dmg": 6.0, "r": 16.0, "xp": 1, "coin": 0.06, "color": Color("7c6f9c")},
	"mush": {"name": "투덜 버섯", "hp": 32.0, "speed": 62.0, "dmg": 12.0, "r": 24.0, "xp": 3, "coin": 0.15, "color": Color("ff8f8f")},
	"rock": {"name": "바위콩", "hp": 95.0, "speed": 46.0, "dmg": 18.0, "r": 33.0, "xp": 6, "coin": 0.3, "color": Color("a9a39b")},
	"dasher": {"name": "씽씽 꿀꿀이", "hp": 20.0, "speed": 80.0, "dmg": 10.0, "r": 21.0, "xp": 2, "coin": 0.1, "color": Color("ffb0b8")},
	"spitter": {"name": "퉤퉤 꽃봉오리", "hp": 18.0, "speed": 72.0, "dmg": 6.0, "r": 20.0, "xp": 2, "coin": 0.12, "color": Color("ff9ecf")},
	"splitter": {"name": "쪼개 젤리", "hp": 40.0, "speed": 60.0, "dmg": 10.0, "r": 26.0, "xp": 2, "coin": 0.12, "color": Color("ffb36e")},
	"minijelly": {"name": "꼬마 젤리", "hp": 8.0, "speed": 115.0, "dmg": 5.0, "r": 13.0, "xp": 1, "coin": 0.03, "color": Color("ffd09e")},
	"ghost": {"name": "소심 유령", "hp": 22.0, "speed": 118.0, "dmg": 9.0, "r": 19.0, "xp": 2, "coin": 0.1, "color": Color("f4f1ff")},
	"bomber": {"name": "폭탄 밤송이", "hp": 30.0, "speed": 96.0, "dmg": 6.0, "r": 20.0, "xp": 3, "coin": 0.15, "color": Color("a0663f")},
	"tank": {"name": "철통 거북", "hp": 260.0, "speed": 40.0, "dmg": 22.0, "r": 36.0, "xp": 10, "coin": 0.4, "color": Color("8fcf8a")},
	"bee": {"name": "붕붕 꿀벌", "hp": 6.0, "speed": 165.0, "dmg": 5.0, "r": 14.0, "xp": 1, "coin": 0.05, "color": Color("ffd84d")},
	"frog": {"name": "폴짝 개구리", "hp": 26.0, "speed": 70.0, "dmg": 11.0, "r": 21.0, "xp": 2, "coin": 0.1, "color": Color("8fdc7a")},
	"snail": {"name": "끈적 달팽이", "hp": 70.0, "speed": 38.0, "dmg": 12.0, "r": 26.0, "xp": 4, "coin": 0.2, "color": Color("c8a2e8")},
	"cloudlet": {"name": "꼬마 먹구름", "hp": 24.0, "speed": 82.0, "dmg": 14.0, "r": 22.0, "xp": 3, "coin": 0.14, "color": Color("b8c4d6")},
	"healer": {"name": "간호 토끼", "hp": 34.0, "speed": 76.0, "dmg": 6.0, "r": 21.0, "xp": 3, "coin": 0.2, "color": Color("fff0f5")},
	"knight": {"name": "방패 도토리", "hp": 60.0, "speed": 60.0, "dmg": 14.0, "r": 25.0, "xp": 4, "coin": 0.2, "color": Color("c98b52")},
	"thief": {"name": "보물 다람쥐", "hp": 70.0, "speed": 150.0, "dmg": 0.0, "r": 22.0, "xp": 4, "coin": 0.0, "color": Color("e8a25c")},
	"elite": {"name": "왕관 젤리", "hp": 420.0, "speed": 72.0, "dmg": 20.0, "r": 40.0, "xp": 15, "coin": 1.0, "color": Color("ffd36e")},
	"boss": {"name": "먹구름 대왕", "hp": 3200.0, "speed": 66.0, "dmg": 30.0, "r": 78.0, "xp": 0, "coin": 1.0, "color": Color("8e9aaf")},
	"queen": {"name": "젤리 여왕", "hp": 3000.0, "speed": 58.0, "dmg": 28.0, "r": 74.0, "xp": 0, "coin": 1.0, "color": Color("ff9ecf")},
	"golem": {"name": "바위 거인", "hp": 4200.0, "speed": 42.0, "dmg": 36.0, "r": 84.0, "xp": 0, "coin": 1.0, "color": Color("b3a99c")},
	"owl": {"name": "부엉 박사", "hp": 2800.0, "speed": 74.0, "dmg": 26.0, "r": 70.0, "xp": 0, "coin": 1.0, "color": Color("c9a77c")},
	"hive": {"name": "벌집 장군", "hp": 3400.0, "speed": 54.0, "dmg": 28.0, "r": 76.0, "xp": 0, "coin": 1.0, "color": Color("ffc94d")},
	"frost": {"name": "눈꽃 요정", "hp": 3000.0, "speed": 64.0, "dmg": 26.0, "r": 68.0, "xp": 0, "coin": 1.0, "color": Color("bfe6ff")},
}
const BOSSES := ["boss", "queen", "golem", "owl", "hive", "frost"]
const AI_KINDS := {"dasher": 1, "spitter": 1, "ghost": 1, "bomber": 1, "bee": 1, "frog": 1, "snail": 1, "cloudlet": 1,
	"healer": 1, "thief": 1}

var run  # run.gd: 공격 패턴(탄환, 장판, 소환)을 요청할 때 사용
var kind := "jelly"
var max_hp := 10.0
var hp := 10.0
var speed := 70.0
var dmg := 8.0
var radius := 20.0
var xp := 1
var coin_chance := 0.1
var color := Color.WHITE
var target: Node2D
var knock := Vector2.ZERO
var sep := Vector2.ZERO
var flash := 0.0
var anim_t := 0.0
var orbit_cd := 0.0
var dead := false
var is_boss := false
var slow_t := 0.0
var slow_amt := 0.0
var freeze_t := 0.0
var squash := 0.0
var knock_resist := 1.0
var affix := ""       # 정예 특성: swift(날쌘) / giant(거대) / regen(재생)
var size_mult := 1.0
var enraged := false  # 보스 2페이즈 (체력 50% 미만): 더 빠르고 패턴 주기가 짧아짐

# 행동 패턴 공용 상태
var ai_t := 0.0
var ai_t2 := 0.0
var dash_t := 0.0
var dash_dir := Vector2.ZERO
var telegraph := 0.0
var fade := 1.0
var position := Vector2.ZERO
var visible := true
var scale := Vector2.ONE
var alpha := 1.0
var art_node  # 보스 전용 그림 노드
var cell := -1  # run 의 격자 칸 번호
var has_ai := false  # 특수 행동이 있는 종류만 패턴 함수 호출
var tex_set  # GameData.enemy_tex[kind]: {"n": [프레임...], "f": [...], "r": [...]}


const AFFIXES := {"swift": {"name": "날쌘", "col": Color("6ee7ff")}, "giant": {"name": "거대", "col": Color("ff9f43")},
	"regen": {"name": "재생", "col": Color("7ee081")}}


func apply_affix(a: String) -> void:
	affix = a
	match a:
		"swift":
			speed *= 1.7
		"giant":
			max_hp *= 2.2
			hp = max_hp
			size_mult = 1.35
			radius *= 1.35
			knock_resist = 0.4
		"regen":
			pass


func setup(k: String, hp_scale: float, tgt: Node2D, dmg_scale: float = 1.0) -> void:
	kind = k
	var d: Dictionary = TYPES[k]
	max_hp = d["hp"] * hp_scale
	hp = max_hp
	speed = d["speed"] * randf_range(0.9, 1.1)
	dmg = d["dmg"] * dmg_scale
	radius = d["r"]
	xp = d["xp"]
	coin_chance = d["coin"]
	color = d["color"]
	target = tgt
	is_boss = BOSSES.has(k)
	has_ai = is_boss or AI_KINDS.has(k)
	tex_set = GameData.enemy_tex.get(k)
	anim_t = randf() * 10.0
	ai_t = randf_range(0.5, 2.0)
	if k == "tank" or is_boss:
		knock_resist = 0.15 if k == "tank" else 0.05


## 매 프레임 호출 (run._update_enemies). pp: 플레이어 위치.
## 적이 수백~수천 마리여도 버티도록 꼭 필요한 계산만 합니다. 모양(출렁임 등)은 화면에 보이는 적만 EnemyLayer 가 계산합니다.
func update(delta: float, pp: Vector2) -> void:
	if flash > 0.0:
		flash -= delta
	orbit_cd -= delta
	if squash > 0.0:
		squash -= delta * 5.0
	var mult := 1.0
	if freeze_t > 0.0:
		freeze_t -= delta
		mult = 0.5 if is_boss else 0.0
	elif slow_t > 0.0:
		slow_t -= delta
		mult = 1.0 - slow_amt * (0.5 if is_boss else 1.0)
	anim_t += delta * maxf(mult, 0.1)
	var to := pp - position
	var dist := to.length()
	var dir := to / dist if dist > 1.0 else Vector2.ZERO
	var v := dir * speed
	if is_boss and not enraged and hp < max_hp * 0.5 and hp > 0.0:
		enraged = true
		speed *= 1.25
		if run and run.has_method("on_boss_enraged"):
			run.on_boss_enraged(self)
	if has_ai:
		var d2 := delta * maxf(mult, 0.3 if is_boss else 0.0) * (1.3 if enraged else 1.0)
		match kind:
			"dasher":
				v = _dasher(d2, dir, v)
			"spitter":
				v = _spitter(d2, dir, dist, v)
			"ghost":
				v = v.rotated(sin(anim_t * 3.0) * 0.6)
			"bee":
				v = v.rotated(sin(anim_t * 7.0 + ai_t) * 0.9)
			"frog":
				v = _frog(d2, dir, v)
			"snail":
				v = _snail(d2, v)
			"cloudlet":
				v = _cloudlet(d2, dir, dist, v)
			"healer":
				v = _healer(d2, dir, dist, v)
			"thief":
				v = _thief(d2, dir, dist)
			"bomber":
				v = _bomber(d2, dist, v)
			"boss":
				v = _cloud(d2, dir, v)
			"queen":
				v = _queen(d2, dir, v)
			"golem":
				v = _golem(d2, v)
			"owl":
				v = _owl(d2, dir, v)
			"hive":
				v = _hive(d2, dir, v)
			"frost":
				v = _frost(d2, dir, v)
	if affix == "regen" and hp < max_hp:
		hp = minf(max_hp, hp + max_hp * 0.03 * delta)
	position += (v * mult + knock + sep) * delta
	if knock.x != 0.0 or knock.y != 0.0:
		knock = knock.move_toward(Vector2.ZERO, 1100.0 * delta)


## EnemyLayer 가 화면 안의 적에 대해서만 호출합니다.
func visual_scale() -> Vector2:
	return _shape_scale() * size_mult


func _shape_scale() -> Vector2:
	if kind == "frog":
		if telegraph > 0.0:
			return Vector2(1.18, 0.78)  # 웅크리기
		if dash_t > 0.0:
			return Vector2(0.85, 1.2)   # 쭉 뻗어 점프
	if kind == "bomber" and telegraph > 0.0:
		var g := 0.3 * (1.0 - telegraph / 0.9)
		return Vector2(1.0 + g, 1.0 + g)
	var wob := sin(anim_t * 6.0) * 0.05
	var sq := maxf(squash, 0.0) * 0.3
	return Vector2(1.0 + wob + sq, 1.0 - wob - sq)


func visual_alpha() -> float:
	return 0.6 + 0.25 * sin(anim_t * 4.0) if kind == "ghost" else 1.0


## 지금 모습에 맞는 구운 텍스처 (없으면 null)
func texture():
	if tex_set == null:
		tex_set = GameData.enemy_tex.get(kind)
		if tex_set == null:
			return null
	var frames: Array
	if flash > 0.0:
		frames = tex_set["f"]
	elif telegraph > 0.0 and int(telegraph * 12.0) % 2 == 0:
		frames = tex_set["r"]
	else:
		frames = tex_set["n"]
	if frames.is_empty():
		frames = tex_set["n"]
		if frames.is_empty():
			return null
	if frames.size() == 1:
		return frames[0]
	if kind == "bat":
		return frames[int(fmod(anim_t, TAU / 18.0) / (TAU / 18.0) * 4.0) % 4]
	return frames[int(anim_t * 10.0) % frames.size()]


func queue_redraw() -> void:
	pass  # 호환용


# ---------------------------------------------------------------- 잡몹 패턴

## 씽씽 꿀꿀이: 잠깐 몸을 떨며 준비하다가 일직선으로 돌진
## 보물 다람쥐: 플레이어에게서 도망치며 지그재그. 일정 시간이 지나면 사라집니다 (run 에서 처리).
func _thief(delta: float, dir: Vector2, dist: float) -> Vector2:
	ai_t2 += delta
	var away := -dir if dist < 520.0 else dir.rotated(PI / 2.0)
	return away.rotated(sin(anim_t * 4.0) * 0.7) * speed * (1.0 if dist < 520.0 else 0.6)


func _dasher(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	if telegraph > 0.0:
		telegraph -= delta
		if telegraph <= 0.0:
			dash_t = 0.45
			dash_dir = dir
		return Vector2.ZERO
	if dash_t > 0.0:
		dash_t -= delta
		return dash_dir * speed * 4.5
	ai_t -= delta
	if ai_t <= 0.0:
		ai_t = randf_range(2.5, 3.5)
		telegraph = 0.55
	return v


## 퉤퉤 꽃봉오리: 거리를 두고 씨앗을 뱉음
func _spitter(delta: float, dir: Vector2, dist: float, v: Vector2) -> Vector2:
	ai_t -= delta
	if ai_t <= 0.0 and dist < 520.0:
		ai_t = randf_range(2.0, 2.6)
		squash = 1.0
		if run:
			run.enemy_shoot(position + dir * radius, dir * 230.0, 9.0, dmg, Color("9be07a"))
	if dist < 240.0:
		return -dir * speed * 0.6
	if dist < 300.0:
		return dir.orthogonal() * speed * 0.5
	return v


## 폭탄 밤송이: 가까이 오면 멈춰서 부풀다가 펑!
func _bomber(delta: float, dist: float, v: Vector2) -> Vector2:
	if telegraph > 0.0:
		telegraph -= delta
		if telegraph <= 0.0 and run:
			run.add_hazard(position, 110.0, 0.0, 22.0, "boom")
			run.kill_silent(self)
		return Vector2.ZERO
	if dist < 95.0:
		telegraph = 0.9
		if run:
			run.add_hazard(position, 110.0, 0.9, 0.0, "warn")
		return Vector2.ZERO
	return v


## 폴짝 개구리: 웅크렸다가 플레이어 쪽으로 크게 점프
func _frog(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	if telegraph > 0.0:
		telegraph -= delta
		if telegraph <= 0.0:
			dash_t = 0.32
			dash_dir = dir
		return Vector2.ZERO
	if dash_t > 0.0:
		dash_t -= delta
		if dash_t <= 0.0:
			squash = 1.0
		return dash_dir * speed * 4.2
	ai_t -= delta
	if ai_t <= 0.0:
		ai_t = randf_range(0.9, 1.4)
		telegraph = 0.35
	return v * 0.25


## 끈적 달팽이: 지나간 자리에 밟으면 느려지는 점액을 남김
func _snail(delta: float, v: Vector2) -> Vector2:
	ai_t -= delta
	if ai_t <= 0.0 and run:
		ai_t = 1.1
		run.add_hazard(position, 36.0, 4.0, 0.0, "slime")
	return v


## 꼬마 먹구름: 거리를 두고 떠다니다가 플레이어 발밑에 번개 예고 → 콰광
func _cloudlet(delta: float, dir: Vector2, dist: float, v: Vector2) -> Vector2:
	ai_t -= delta
	if ai_t <= 0.0 and dist < 560.0 and run:
		ai_t = randf_range(3.4, 4.4)
		squash = 1.0
		run.add_hazard(target.position, 62.0, 1.1, dmg, "zap")
	if dist < 260.0:
		return -dir * speed * 0.7
	if dist < 340.0:
		return dir.orthogonal() * speed * 0.6
	return v


## 간호 토끼: 뒤에 머물며 주변 적의 체력을 회복
func _healer(delta: float, dir: Vector2, dist: float, v: Vector2) -> Vector2:
	ai_t -= delta
	if ai_t <= 0.0 and run:
		ai_t = 4.0
		squash = 1.0
		run.heal_enemies(self, 170.0, 0.25)
	if dist < 300.0:
		return -dir * speed * 0.8
	return v


# ---------------------------------------------------------------- 보스 패턴

## 먹구름 대왕: 돌진 + 박쥐 소환
func _cloud(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	ai_t2 += delta
	if telegraph > 0.0:
		telegraph -= delta
		if telegraph <= 0.0:
			dash_t = 0.7
			dash_dir = dir
		return v * 0.15
	if dash_t > 0.0:
		dash_t -= delta
		return dash_dir * speed * 5.5
	ai_t -= delta
	if ai_t <= 0.0:
		ai_t = 4.5
		telegraph = 0.8
	if ai_t2 > 7.0:
		ai_t2 = 0.0
		if run:
			run.boss_summon(position, "bat", 6)
	return v


## 젤리 여왕: 원형 탄막 + 젤리 호위대 소환
func _queen(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	ai_t -= delta
	ai_t2 += delta
	if ai_t <= 0.0 and run:
		ai_t = 3.0
		var n := 14
		var off := randf() * TAU
		for i in n:
			var a := off + TAU * i / n
			run.enemy_shoot(position, Vector2.from_angle(a) * 190.0, 11.0, dmg * 0.5, Color("ff8fc8"))
		squash = 1.0
	if ai_t2 > 8.0 and run:
		ai_t2 = 0.0
		run.boss_summon(position, "minijelly", 8)
	return v


## 바위 거인: 플레이어 발밑에 예고 원 → 쿵! 충격파
func _golem(delta: float, v: Vector2) -> Vector2:
	ai_t -= delta
	if telegraph > 0.0:
		telegraph -= delta
		return Vector2.ZERO
	if ai_t <= 0.0 and run:
		ai_t = 3.6
		telegraph = 1.0
		run.add_hazard(target.position, 150.0, 1.0, dmg * 0.9, "slam")
		# 한 번 더: 주변에도 작은 낙석
		for i in 3:
			run.add_hazard(target.position + Vector2.from_angle(randf() * TAU) * randf_range(160, 280), 80.0, 1.3, dmg * 0.6, "slam")
	return v


## 부엉 박사: 회전 탄막 + 순간이동
func _owl(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	ai_t -= delta
	ai_t2 += delta
	if fade < 1.0:
		fade = minf(1.0, fade + delta * 2.5)
	if ai_t <= 0.0 and run:
		ai_t = 2.6
		var n := 8
		for w in 3:
			var off := anim_t * 0.7 + w * 0.25
			for i in n:
				var a := off + TAU * i / n
				run.enemy_shoot(position, Vector2.from_angle(a) * (170.0 + w * 45.0), 10.0, dmg * 0.45, Color("c7a2ff"))
	if ai_t2 > 6.5 and run:
		ai_t2 = 0.0
		run.fx.ring(position, radius * 1.5, Color("c7a2ff"), 0.4, 5.0)
		position = target.position + Vector2.from_angle(randf() * TAU) * 330.0
		run.fx.ring(position, radius * 1.5, Color("c7a2ff"), 0.4, 5.0)
		fade = 0.0
	return v * 0.7


## 벌집 장군: 플레이어 쪽 부채꼴 꿀탄 + 꿀벌 소환 + 발밑 끈적 꿀 웅덩이
func _hive(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	ai_t -= delta
	ai_t2 += delta
	if ai_t <= 0.0 and run:
		ai_t = 3.0
		squash = 1.0
		for i in 5:
			var a := dir.angle() + (i - 2) * 0.22
			run.enemy_shoot(position + dir * radius * 0.8, Vector2.from_angle(a) * 240.0, 11.0, dmg * 0.45, Color("ffb627"))
	if ai_t2 > 7.0 and run:
		ai_t2 = 0.0
		run.boss_summon(position, "bee", 6)
		Sound.play("buzz")
		for i in 3:
			run.add_hazard(target.position + Vector2.from_angle(randf() * TAU) * randf_range(0.0, 140.0), 60.0, 6.0, 0.0, "slime")
	return v * 0.85


## 눈꽃 요정: 빙글빙글 나선 탄막(2.4초) → 쉬기, 주기적으로 플레이어 쪽 일직선 얼음 가시
func _frost(delta: float, dir: Vector2, v: Vector2) -> Vector2:
	ai_t -= delta
	ai_t2 += delta
	dash_t += delta  # 나선 패턴 주기 (보스는 돌진하지 않으므로 재사용)
	var spiral := fmod(dash_t, 4.4) < 2.4
	if spiral and ai_t <= 0.0 and run:
		ai_t = 0.24
		var a := dash_t * 2.2
		for k in 3:
			run.enemy_shoot(position, Vector2.from_angle(a + TAU * k / 3.0) * 160.0, 9.0, dmg * 0.3, Color("8fd3ff"))
	if ai_t2 > 6.0 and run:
		ai_t2 = 0.0
		squash = 1.0
		Sound.play("ice")
		for i in 6:
			run.add_hazard(position + dir * (radius + 70.0 + i * 85.0), 50.0, 1.1 + i * 0.12, dmg * 0.6, "slam")
	return v * (0.4 if spiral else 1.0)


func apply_slow(amount: float, dur: float) -> void:
	slow_amt = maxf(slow_amt if slow_t > 0.0 else 0.0, amount)
	slow_t = maxf(slow_t, dur)

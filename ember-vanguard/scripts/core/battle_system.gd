class_name BattleSystem
extends RefCounted
## 실시간 맵 사냥 로직 (노드 비의존, 헤드리스 테스트 가능). 좌표는 지면 기준 2D (x, y=z).
## 일반맵: 대표 영웅 1명이 맵을 돌아다니며 무리 지은 몹을 사냥한다 (자동 사냥 또는 직접 이동).
## 보스맵: 보스 파티 최대 3명 vs 보스. 보스는 바닥 장판을 예고한 뒤 터뜨린다 — 범위 밖으로 피하면 피해 없음.
## 레이드: 보스 파티로 제한시간 동안 레이드 보스에게 최대 피해.
## 조작은 이동만: 영웅은 멈춰 있을 때 사거리 안의 적을 자동으로 공격하고 스킬을 쓴다.
## 대량 사냥: 몹은 약하고 많으며 무리째 몰려온다. 기본 공격도 범위 공격이라 한 번에 여러 마리를 쓰러뜨리고,
## 처치할 때마다 체력을 조금 회복한다. 처치 골드·경험치는 최근 1분 합계(분당 획득량)로 집계한다.

enum Mode { FIELD, BOSS, RAID }
enum Act { NONE, ATTACK, SKILL }
enum MobState { IDLE, CHASE, RETURN }
enum Ev { ATK, ATK_CANCEL, HIT, KILL, MOB_ATK, HERO_HIT, HEAL, SHIELD, SKILL, HERO_DOWN, HERO_UP, MOB_SPAWN, TELE, BLAST,
	BOSS_SPAWN, BOSS_FAIL, MAP_ENTER, RAID_START, RAID_END, DROP, TOKEN, STONE, UNLOCK, MOVE, SPLASH, LEVEL_UP, RATE_RECORD,
	BLINK, MOB_UP, RETREAT }

const STEP := 0.05
const MAX_EVENTS := 256
## 스킬 사용 거리 (몸 가장자리 기준). 근접 스킬은 도약·돌진·순간이동으로 거리를 좁힌다.
const SKILL_REACH := {"berserker": 6.0, "swordsman": 5.5, "rogue": 6.0, "archer": 7.5, "elementalist": 6.5, "shaman": 6.5}

var mode: int = Mode.FIELD
var map_id := 0
var half := GC.FIELD_HALF
var heroes: Array = []          # 출전 영웅 유닛
var mobs: Array = []            # 몹·보스 유닛
var teles: Array = []           # 보스 장판 예고 {id, pos, r, t, dur, dmg}
var pending: Array = []         # 예약된 효과 (투사체 도착·스킬 타격·도약 착지)
var events: Array = []
var input := Vector2.ZERO       # 직접 이동 입력 (길이 0~1, 화면 오른쪽=+x, 아래=+y)
var stats: Dictionary = {}
var gold_mult := 1.0
var boss_time := 0.0            # 보스·레이드 남은 시간
var boss_wait := 0.0            # 보스 (재)등장까지
var fails := 0                  # 보스 연속 실패
var raid_damage := 0.0
var raid_hp := 1.0
var raid_level := 1
var time := 0.0
var on_kill: Callable           # (boss: bool) -> void
var on_raid_end: Callable       # (damage: float) -> void
## 분당 획득량 (최근 RATE_WINDOW초 합계를 1분 기준으로 환산). secs = 측정한 시간, full = 1분을 꽉 채움
var rate := {"gold": 0.0, "exp": 0.0, "kills": 0.0, "secs": 0.0, "full": false}
var s: GameState
var rng: RandomNumberGenerator
var log: Array

var _raid_prev := 0
var _gen := 0                   # 맵이 바뀔 때마다 증가 (진행 중 반복문 중단용)
var _acc := 0.0
var _dirty := true
var _next_id := 1
var _gains: Array = []          # 최근 획득 기록 [시각, 골드, 경험치, 처치 수]
var _rate_start := 0.0
var _rate_tick := 0.0
var _record_t := -99.0
var _field_downs: Array = []    # 지금 일반맵에서 쓰러진 시각 (최근 FIELD_DOWNS_WINDOW초)


func _init(state: GameState, r: RandomNumberGenerator, l: Array) -> void:
	s = state
	rng = r
	log = l


func emit(e: Dictionary) -> void:
	if events.size() >= MAX_EVENTS:
		events = events.slice(MAX_EVENTS / 2)
	events.append(e)


## 편성·장비·각인이 바뀌면 호출 → 다음 틱에 출전 영웅 능력치를 다시 계산
func mark_dirty() -> void:
	_dirty = true


func set_input(v: Vector2) -> void:
	input = v.limit_length(1.0)


func map_def() -> Dictionary:
	return GC.map_def(map_id)


func leader_unit():
	return heroes[0] if not heroes.is_empty() else null


func boss_unit():
	for m in mobs:
		if m.boss:
			return m
	return null


# ═════════════════════ 맵 입장 ═════════════════════
func can_enter(id: int) -> String:
	if id < 0 or id >= GC.MAPS.size():
		return "잘못된 맵입니다."
	var md := GC.map_def(id)
	if md.region > s.bosses_cleared:
		var prev := GC.boss_map_of(md.region - 1)
		return "아직 열리지 않은 지역입니다. (%s 처치 필요)" % GC.map_def(prev).boss_name
	if mode == Mode.RAID:
		return "레이드 중에는 이동할 수 없습니다."
	if s.party.is_empty():
		return "출전할 영웅이 없습니다."
	return ""


## 저장된 현재 맵에서 시작 (세션 시작·불러오기)
func restart() -> void:
	_setup_map()


func enter_map(id: int) -> String:
	var err := can_enter(id)
	if err != "":
		return err
	s.map = id
	if not GC.is_boss_map(id):
		s.last_field = id
	fails = 0
	_setup_map()
	return ""


func _setup_map() -> void:
	_gen += 1
	map_id = s.map
	var md := map_def()
	mode = Mode.BOSS if md.kind == "boss" else Mode.FIELD
	half = GC.ARENA_HALF if mode == Mode.BOSS else GC.FIELD_HALF
	mobs.clear()
	teles.clear()
	pending.clear()
	_field_downs.clear()
	input = Vector2.ZERO
	_reset_rates()
	_build_heroes(true)
	if mode == Mode.FIELD:
		for i in GC.field_mobs(s.mob_up):   # 영웅 둘레 고리에서 생겨나 모두 영웅에게 몰려온다
			mobs.append(_new_mob())
		boss_time = 0.0
	else:
		boss_wait = 1.2
		boss_time = GC.BOSS_TIME
	emit({"t": Ev.MAP_ENTER, "map": map_id, "mode": mode})
	if mode == Mode.BOSS:
		log.append("%s 입장! 보스 장판을 피하세요." % md.name)


func entrance(slot: int) -> Vector2:
	var base := Vector2(-half.x + 2.5, 0.0)
	return base + [Vector2.ZERO, Vector2(-0.9, -1.3), Vector2(-0.9, 1.3)][mini(slot, 2)]


## 출전 영웅 유닛 구성: 일반맵 = 대표 1명, 보스맵·레이드 = 파티 최대 3명
func _build_heroes(reset_pos: bool) -> void:
	stats = HeroSystem.leader_stats(s) if mode == Mode.FIELD else HeroSystem.party_stats(s)
	var old := {}
	for u in heroes:
		old[u.uid] = u
	var out: Array = []
	for i in stats.members.size():
		var m: Dictionary = stats.members[i]
		var d: Dictionary = m.def
		var u: Dictionary
		var prev = old.get(m.hero.uid)
		if prev != null and not reset_pos:
			u = prev
			var ratio: float = u.hp / maxf(1.0, u.max_hp)
			u.max_hp = m.hp
			u.hp = m.hp * ratio if u.alive else 0.0
		else:
			u = {"pos": entrance(i), "face": Vector2(1, 0), "vel": Vector2.ZERO, "moving": false, "hp": m.hp, "max_hp": m.hp,
				"shield": 0.0, "alive": true, "down_t": 0.0, "act": Act.NONE, "act_t": 0.0, "target": -1, "hurt_t": 99.0,
				"dodge_t": 0.0, "dodging": false, "manual_t": 0.0, "retarget_t": 0.0, "atk_t": 0.3 + i * 0.17, "ready_t": 0.0, "blink_t": 0.0}
		u.slot = i
		u.uid = m.hero.uid
		u.cls = m.hero.cls
		u.rar = m.hero.rar
		u.key = d.key
		u.role = d.role
		u.def = d
		u.atk = m.atk
		u.elv = m.elv
		u.emult = HeroSystem.engrave_mult(m.elv)
		u.area = HeroSystem.engrave_area(m.elv)
		u.cd = d.cd * HeroSystem.engrave_cd(m.elv)
		u.range = GC.RANGE_BY_ROLE[d.role]
		if not u.has("skill_t") or reset_pos:
			u.skill_t = u.cd * 0.5
		out.append(u)
	heroes = out
	_dirty = false


## 일반맵 몹 생성 자리: 대표 영웅 둘레 SPAWN_MIN~SPAWN_MAX 고리 (영웅이 쓰러져 있으면 입구 둘레).
## 맵 밖으로 나가는 자리는 다른 각도로 다시 고르고, 끝내 못 고르면 가장 덜 잘리는 자리를 맵 안으로 당긴다.
func _spawn_pos() -> Vector2:
	var c: Vector2 = entrance(0)
	var u = leader_unit()
	if u != null and u.alive:
		c = u.pos
	var lim := half - Vector2(0.6, 0.6)
	var best := c
	var best_cut := 1e9
	for k in 10:
		var p := c + Vector2.from_angle(rng.randf() * TAU) * rng.randf_range(GC.SPAWN_MIN, GC.SPAWN_MAX)
		var q := Vector2(clampf(p.x, -lim.x, lim.x), clampf(p.y, -lim.y, lim.y))
		var cut := q.distance_to(p)
		if cut < 0.01:
			return q
		if cut < best_cut:
			best_cut = cut
			best = q
	return best


func _new_mob() -> Dictionary:
	var md := map_def()
	var kinds: Array = md.mobs
	var p := _spawn_pos()
	var u = leader_unit()
	var chase: bool = u != null and u.alive
	var m := {"id": _next_id, "kind": rng.randi_range(0, kinds.size() - 1) if rng.randf() < 0.55 else 0, "boss": false,
		"pos": p, "home": p, "camp": -1, "face": Vector2(-1, 0), "vel": Vector2.ZERO, "hp": GC.mob_hp(md.lv),
		"max_hp": GC.mob_hp(md.lv), "atk": GC.mob_atk(md.lv), "alive": true, "dead_t": 0.0, "r": GC.MOB_RADIUS,
		"speed": GC.MOB_SPEED * rng.randf_range(0.9, 1.1), "state": MobState.CHASE if chase else MobState.IDLE,
		"target": 0 if chase else -1, "atk_t": rng.randf_range(0.0, 0.6), "act_t": 0.0,
		"wander_t": rng.randf_range(0.5, 3.0), "wander_to": p, "taunt_t": 0.0}
	if chase:
		m.face = ((u.pos as Vector2) - p).normalized()
	_next_id += 1
	return m


func _spawn_boss() -> void:
	var md := map_def()
	var raid := mode == Mode.RAID
	var lv: int = md.lv
	var hp := raid_hp if raid else GC.mob_hp(lv) * GC.BOSS_HP_MULT
	# 레이드 보스 공격력은 레이드 HP와 같은 비율로 오른다 (레벨을 올릴 만큼 강해진 파티 기준으로 버틸 수 있게)
	var atk := GC.RAID_BASE_ATK * pow(GC.RAID_HP_GROWTH, raid_level - 1) if raid else GC.mob_atk(lv)
	var b := {"id": _next_id, "kind": 0, "boss": true, "pos": Vector2(half.x - 3.5, 0.0), "home": Vector2(half.x - 3.5, 0.0), "camp": -1,
		"face": Vector2(-1, 0), "vel": Vector2.ZERO, "hp": hp, "max_hp": hp, "atk": atk * GC.BOSS_ATK_MULT, "alive": true,
		"dead_t": 0.0, "r": GC.BOSS_RADIUS, "speed": GC.BOSS_SPEED, "state": MobState.CHASE, "target": -1, "atk_t": 1.0, "act_t": 0.0,
		"cast_t": 0.0, "pattern_t": 3.0, "taunt_t": 0.0}
	_next_id += 1
	mobs = [b]
	teles.clear()
	pending.clear()
	for u in heroes:   # 새 도전: 입구에서 전원 정비
		u.pos = entrance(u.slot)
		u.alive = true
		u.hp = u.max_hp
		u.shield = 0.0
		u.act = Act.NONE
		u.down_t = 0.0
		u.skill_t = u.cd * 0.5
	if not raid:
		boss_time = GC.BOSS_TIME
	emit({"t": Ev.BOSS_SPAWN, "id": b.id, "raid": raid})


# ═════════════════════ 레이드 ═════════════════════
func start_raid(hp: float, level: int) -> void:
	_raid_prev = s.map
	raid_hp = hp
	raid_level = level
	raid_damage = 0.0
	mode = Mode.RAID
	half = GC.ARENA_HALF
	mobs.clear()
	_reset_rates()
	_build_heroes(true)
	boss_time = GC.RAID_DURATION
	_spawn_boss()
	emit({"t": Ev.RAID_START, "level": level})


func _end_raid() -> void:
	if mode != Mode.RAID:
		return
	for m in mobs:
		m.alive = false
	emit({"t": Ev.RAID_END, "v": raid_damage})
	var dmg := raid_damage
	s.map = _raid_prev
	_setup_map()
	if on_raid_end.is_valid():
		on_raid_end.call(dmg)


# ═════════════════════ 진행 ═════════════════════
func tick(dt: float) -> void:
	if _dirty:
		_build_heroes(false)
	_acc += dt
	var guard := 0
	while _acc >= STEP and guard < 4000:
		_acc -= STEP
		guard += 1
		_step(STEP)
	if guard >= 4000:
		_acc = 0.0


func _step(dt: float) -> void:
	time += dt
	if heroes.is_empty():
		return
	if mode != Mode.FIELD:
		if boss_unit() == null or not boss_unit().alive:
			boss_wait -= dt
			if boss_wait <= 0:
				_spawn_boss()
		else:
			boss_time -= dt
			if boss_time <= 0:
				if mode == Mode.RAID:
					_end_raid()
					return
				_boss_fail("시간 초과")
				return
	var gen := _gen
	_update_heroes(dt)
	if gen == _gen:
		_update_pending(dt)
	if gen == _gen:
		_update_mobs(dt)
	if gen == _gen:
		_update_teles(dt)
	if gen == _gen:
		_update_rates(dt)


# ═════════════════════ 영웅 ═════════════════════
func _update_heroes(dt: float) -> void:
	var gen := _gen
	for u in heroes:
		if gen != _gen:
			return
		if not u.alive:
			u.down_t -= dt
			if u.down_t <= 0 and (mode == Mode.FIELD or boss_unit() != null):
				_revive(u)
			continue
		u.hurt_t += dt
		u.atk_t -= dt
		u.skill_t -= dt
		u.blink_t -= dt
		u.ready_t = u.ready_t + dt if u.skill_t <= 0 else 0.0
		u.retarget_t -= dt
		if mode == Mode.FIELD and u.hurt_t >= GC.REGEN_DELAY and u.hp < u.max_hp:
			u.hp = minf(u.max_hp, u.hp + u.max_hp * GC.REGEN_RATE * dt)
		if u.act != Act.NONE:
			u.act_t -= dt
			if u.act_t <= 0:
				_finish_act(u)
		var manual: bool = u.slot == 0 and input.length() > 0.15
		var want := Vector2.ZERO
		if manual:
			u.manual_t = GC.MANUAL_HOLD
			want = input * GC.HERO_SPEED
		elif u.slot == 0 and u.manual_t > 0:
			u.manual_t -= dt
		elif u.slot != 0 or s.auto_hunt:
			want = _ai_move(u, dt)
		if u.act == Act.SKILL:
			want = Vector2.ZERO
		elif u.act == Act.ATTACK and want.length() > 0.01:
			if manual:
				u.act = Act.NONE
				u.atk_t = minf(u.atk_t, 0.1)
				emit({"t": Ev.ATK_CANCEL, "h": u.slot})
			else:
				want = Vector2.ZERO
		u.vel = want
		u.moving = want.length() > 0.05
		if u.moving:
			u.pos += want * dt
			u.face = want.normalized()
		_push_out(u)
		u.pos = Vector2(clampf(u.pos.x, -half.x + 0.5, half.x - 0.5), clampf(u.pos.y, -half.y + 0.5, half.y - 0.5))
		if not u.moving and u.act == Act.NONE:
			_try_act(u)


## 영웅이 몹 몸 안으로 들어가지 않게 밀어낸다 (보스는 크게)
func _push_out(u: Dictionary) -> void:
	for m in mobs:
		if not m.alive:
			continue
		var d: Vector2 = u.pos - m.pos
		var min_d: float = m.r + GC.HERO_RADIUS
		var l := d.length()
		if l < min_d:
			u.pos = m.pos + (d / l if l > 0.001 else Vector2(-1, 0)) * min_d
	for o in heroes:
		if o == u or not o.alive:
			continue
		var d2: Vector2 = u.pos - o.pos
		var l2 := d2.length()
		if l2 < 0.7 and l2 > 0.001:
			u.pos += d2 / l2 * (0.7 - l2) * 0.5


## 자동 이동: 일반맵은 가까운 몹에게, 보스전은 역할별 자리 + 장판 회피
func _ai_move(u: Dictionary, dt: float) -> Vector2:
	if mode != Mode.FIELD:
		var tl = _tele_at(u.pos, 0.35)
		if tl != null:
			# 장판 안: 반응 시간이 지나면 바깥으로 달아난다 (그 전에는 하던 일을 계속)
			if not u.dodging:
				u.dodging = true
				u.dodge_t = rng.randf_range(GC.AI_REACT.x, GC.AI_REACT.y)
			u.dodge_t -= dt
			if u.dodge_t <= 0:
				var away: Vector2 = u.pos - tl.pos
				if away.length() < 0.05:
					away = Vector2(-1, 0).rotated(u.slot * 2.1)
				if u.blink_t <= 0.0 and u.act != Act.SKILL:   # 블링크가 준비돼 있으면 한 번에 빠져나간다
					_do_blink(u, u.pos + away.normalized() * GC.BLINK_DIST)
					return Vector2.ZERO
				return away.normalized() * GC.HERO_SPEED
			return Vector2.ZERO
		u.dodging = false
		if u.act != Act.NONE:
			return Vector2.ZERO
		var spot := _ai_spot(u)
		var d: Vector2 = spot - u.pos
		if d.length() > 0.3:
			var v: Vector2 = d.normalized() * GC.HERO_SPEED * minf(1.0, d.length() * 1.5)
			if _tele_at(u.pos + v * 0.25, 0.35) != null:
				return Vector2.ZERO   # 장판 안으로 걸어 들어가지 않는다
			return v
		return Vector2.ZERO
	if u.act != Act.NONE:
		return Vector2.ZERO
	if _nearest_mob(u, u.range - 0.1) != null:
		return Vector2.ZERO   # 사거리 안에 몹이 있으면 그 자리에서 싸운다 (둘러싸인 채 다른 무리로 가려다 막혀 맞기만 하지 않게)
	var t = _field_target(u)
	if t == null:
		return Vector2.ZERO
	var d2: Vector2 = t.pos - u.pos
	var edge: float = d2.length() - t.r - GC.HERO_RADIUS
	if edge > u.range - 0.15:
		if u.blink_t <= 0.0 and edge > u.range + GC.BLINK_AUTO_GAP:
			# 멀리 있는 무리에는 블링크로 붙는다 (사거리 안쪽에 내려앉음)
			var stop: float = t.r + GC.HERO_RADIUS + maxf(0.3, u.range * 0.6)
			_do_blink(u, u.pos + d2.normalized() * minf(GC.BLINK_DIST, d2.length() - stop))
			return Vector2.ZERO
		return d2.normalized() * GC.HERO_SPEED
	return Vector2.ZERO


## 직접 조작 블링크 (대표 영웅): 주어진 방향 → 이동 입력 방향 → 바라보는 방향 순으로 BLINK_DIST만큼 순간이동
func blink(dir := Vector2.ZERO) -> bool:
	var u = leader_unit()
	if u == null or not u.alive or u.blink_t > 0.0 or u.act == Act.SKILL:
		return false
	var d: Vector2 = dir if dir.length() > 0.15 else (input if input.length() > 0.15 else (u.face as Vector2))
	if d.length() < 0.01:
		d = Vector2(1, 0)
	_do_blink(u, u.pos + d.normalized() * GC.BLINK_DIST)
	u.manual_t = GC.MANUAL_HOLD
	return true


## 블링크 재사용까지 남은 시간 (대표 영웅, 없으면 0)
func blink_wait() -> float:
	var u = leader_unit()
	return maxf(0.0, u.blink_t) if u != null else 0.0


func _do_blink(u: Dictionary, to: Vector2) -> void:
	var from: Vector2 = u.pos
	to = Vector2(clampf(to.x, -half.x + 0.5, half.x - 0.5), clampf(to.y, -half.y + 0.5, half.y - 0.5))
	if u.act == Act.ATTACK:
		u.act = Act.NONE
		u.atk_t = minf(u.atk_t, 0.1)
		emit({"t": Ev.ATK_CANCEL, "h": u.slot})
	u.pos = to
	_push_out(u)
	u.blink_t = GC.BLINK_CD
	if (to - from).length() > 0.01:
		u.face = (to - from).normalized()
	emit({"t": Ev.BLINK, "h": u.slot, "from": from, "to": u.pos})


## 골드로 일반맵 몹 수 +1 (모든 일반맵 공통). 일반맵에 있으면 바로 한 마리가 더 나온다.
func buy_mob_up() -> String:
	if s.mob_up >= GC.MOB_UP_MAX:
		return "몹 수가 최대(%d마리)입니다." % GC.field_mobs(GC.MOB_UP_MAX)
	var cost := GC.mob_up_cost(s.mob_up)
	if s.gold < cost:
		return "골드가 부족합니다. (%s 필요)" % Fmt.num(cost)
	s.gold -= cost
	s.mob_up += 1
	var n := GC.field_mobs(s.mob_up)
	if mode == Mode.FIELD:   # 사냥 중이면 영웅 둘레에 바로 한 마리 추가
		var m := _new_mob()
		mobs.append(m)
		emit({"t": Ev.MOB_SPAWN, "id": m.id})
	emit({"t": Ev.MOB_UP, "n": n})
	log.append("일반맵 몹 수 +1 → %d마리 (골드 %s)" % [n, Fmt.num(cost)])
	return ""


func _field_target(u: Dictionary):
	var cur = _mob_by_id(u.target)
	if cur != null and cur.alive and u.retarget_t > 0:
		return cur
	u.retarget_t = 0.5
	var best = null
	var best_d := 1e9
	for m in mobs:
		if not m.alive:
			continue
		var dd: float = (m.pos - u.pos).length()
		if m.state == MobState.CHASE and m.target == u.slot:
			dd -= 2.5   # 나를 쫓는 몹 우선
		if m.state == MobState.RETURN:
			dd += 6.0
		dd -= _crowd(m.pos, 2.5, m.id) * 0.9   # 많이 모인 무리 쪽으로 (한 번에 여러 마리)
		if dd < best_d:
			best_d = dd
			best = m
	u.target = best.id if best != null else -1
	return best


## p 둘레 r 안의 살아 있는 몹 수 (skip_id 제외)
func _crowd(p: Vector2, r: float, skip_id := -1) -> int:
	var n := 0
	for o in mobs:
		if o.alive and o.id != skip_id and (o.pos as Vector2).distance_to(p) <= r:
			n += 1
	return n


## 보스전 자리: 근접은 보스 바로 앞, 원거리·마법·지원은 사거리 끝. 세 명이 각도를 나눠 선다.
func _ai_spot(u: Dictionary) -> Vector2:
	var b = boss_unit()
	if b == null or not b.alive:
		return entrance(u.slot)
	var base := Vector2(-1, 0)
	var ang: float = base.angle() + [0.0, -0.75, 0.75][mini(u.slot, 2)]
	var dist: float
	if u.role == GC.Role.TANK or u.role == GC.Role.MELEE:
		dist = b.r + GC.HERO_RADIUS + u.range * 0.6
	else:
		dist = b.r + u.range - 0.4
	return b.pos + Vector2.from_angle(ang) * dist


func _tele_at(p: Vector2, margin: float):
	for tl in teles:
		if p.distance_to(tl.pos) < tl.r + margin:
			return tl
	return null


func _mob_by_id(id: int):
	if id < 0:
		return null
	for m in mobs:
		if m.id == id:
			return m
	return null


func _edge(u: Dictionary, m: Dictionary) -> float:
	return (m.pos - u.pos).length() - m.r - GC.HERO_RADIUS


func _in_combat() -> bool:
	if mode != Mode.FIELD:
		return boss_unit() != null and boss_unit().alive
	for m in mobs:
		if m.alive and m.state == MobState.CHASE:
			return true
	return false


## 멈춰 있을 때: 스킬 → 기본 공격 순으로 시도. 자동 조작 영웅은 장판 안에서는 피하는 게 먼저.
func _try_act(u: Dictionary) -> void:
	var d: Dictionary = u.def
	var manual: bool = u.slot == 0 and (input.length() > 0.15 or u.manual_t > 0 or not s.auto_hunt)
	if not manual and mode != Mode.FIELD and _tele_at(u.pos, 0.35) != null:
		return
	if u.skill_t <= 0:
		match int(d.stype):
			GC.Skill.HEAL:
				var hurt := false
				for o in heroes:
					if o.alive and o.hp < o.max_hp * 0.85:
						hurt = true
				if hurt:
					_cast(u, null)
					return
			GC.Skill.SHIELD:
				if _in_combat():
					_cast(u, null)
					return
			_:
				var t = _skill_target(u)
				if t != null:
					_cast(u, t)
					return
	if u.atk_t > 0:
		return
	var tgt = _mob_by_id(u.target)
	if tgt == null or not tgt.alive or _edge(u, tgt) > u.range:
		tgt = _nearest_mob(u, u.range)
	if tgt == null:
		return
	u.target = tgt.id
	u.act = Act.ATTACK
	u.act_t = d.windup
	u.atk_t = d.interval
	u.face = (tgt.pos - u.pos).normalized()
	var travel := 0.0
	if d.proj > 0:
		travel = maxf(0.05, (tgt.pos - u.pos).length() / d.proj)
	u.travel = travel
	emit({"t": Ev.ATK, "h": u.slot, "id": tgt.id, "wind": d.windup, "travel": travel})


## 공격 스킬 대상: 사거리 안에서 둘레에 가장 많이 모인 적. 일반맵은 FIELD_SKILL_PACK마리 이상 모였을 때 쓴다
## (스킬이 준비된 지 FIELD_SKILL_WAIT초가 지나면 무리가 없어도 쓴다).
func _skill_target(u: Dictionary):
	var reach: float = SKILL_REACH.get(u.def.key, 6.0)
	if mode != Mode.FIELD:
		return _nearest_mob(u, reach)
	var best = null
	var best_n := 0
	var rr: float = 2.4 * u.area
	for m in mobs:
		if not m.alive or _edge(u, m) > reach:
			continue
		var n := _crowd(m.pos, rr)
		if n > best_n:
			best_n = n
			best = m
	if best != null and (best_n >= GC.FIELD_SKILL_PACK or u.ready_t >= GC.FIELD_SKILL_WAIT):
		return best
	return null


func _nearest_mob(u: Dictionary, reach: float):
	var best = null
	var best_d := 1e9
	for m in mobs:
		if not m.alive:
			continue
		var e := _edge(u, m)
		if e <= reach and e < best_d:
			best_d = e
			best = m
	return best


func _roll_crit() -> bool:
	return rng.randf() < stats.crit


func _finish_act(u: Dictionary) -> void:
	var a: int = u.act
	u.act = Act.NONE
	if a != Act.ATTACK:
		return
	var tgt = _mob_by_id(u.target)
	if tgt == null or not tgt.alive:
		return
	var crit := _roll_crit()
	var dmg: float = u.atk * (GC.CRIT_DAMAGE if crit else 1.0)
	if u.def.proj > 0:
		pending.append({"t": u.travel, "kind": "basic", "id": tgt.id, "at": tgt.pos, "from": u.pos, "dmg": dmg, "crit": crit, "h": u.slot})
	elif _edge(u, tgt) <= u.range + 0.6:
		_basic_hit(u, tgt, tgt.pos, u.pos, dmg, crit)


## 기본 공격: 맞은 적 + 클래스별 범위(부채꼴·원·관통 직선) 안의 다른 적 전원에게 같은 피해
func _basic_hit(u: Dictionary, tgt, at: Vector2, from: Vector2, dmg: float, crit: bool) -> void:
	var d: Dictionary = u.def
	var hits: Array = []
	var ids := {}
	if tgt != null and tgt.alive:
		hits.append(tgt)
		ids[tgt.id] = true
	var shape: String = d.get("aoe", "")
	var r: float = d.get("aoe_r", 0.0)
	var dir: Vector2 = (at - from).normalized() if (at - from).length() > 0.01 else (u.face as Vector2)
	var line_to: Vector2 = from + dir * ((at - from).length() + 3.0)
	if shape != "" and r > 0.0:
		var cos_half := cos(deg_to_rad(float(d.get("aoe_arc", 360.0)) * 0.5))
		for m in mobs:
			if not m.alive or ids.has(m.id):
				continue
			var ok := false
			match shape:
				"arc":
					var v: Vector2 = m.pos - from
					var l := v.length()
					ok = l - m.r <= r and (l < 0.001 or v.dot(dir) / l >= cos_half)
				"circle":
					ok = (m.pos as Vector2).distance_to(at) <= r + m.r
				"line":
					ok = _seg_dist(m.pos, from, line_to) <= r + m.r
			if ok:
				hits.append(m)
				ids[m.id] = true
	if shape != "":
		emit({"t": Ev.SPLASH, "h": u.slot, "shape": shape, "at": at, "from": from, "to": line_to, "r": r, "n": hits.size()})
	var gen := _gen
	for m in hits:
		if gen != _gen:
			return
		_damage_mob(m, dmg, crit, u.slot, false)


# ═════════════════════ 스킬 ═════════════════════
func _cast(u: Dictionary, t) -> void:
	var d: Dictionary = u.def
	var c: float = d.cast
	u.act = Act.SKILL
	u.act_t = c
	u.skill_t = u.cd
	var total: float = u.atk * d.power * stats.skill_mult * u.emult
	var crit := _roll_crit()
	if crit:
		total *= GC.CRIT_DAMAGE
	var ev := {"t": Ev.SKILL, "h": u.slot, "key": d.key, "elv": u.elv, "crit": crit, "id": t.id if t != null else -1}
	if t != null:
		u.face = (t.pos - u.pos).normalized()
		u.target = t.id
	var dir: Vector2 = u.face
	match d.key:
		"berserker":   # 도약해 적 앞에 착지 → 착지 지점 범위 강타
			var land: Vector2 = t.pos - dir * (t.r + 0.6)
			var at: Vector2 = land + dir * 0.8
			ev.to = land
			ev.at = at
			pending.append({"t": 0.62 * c, "kind": "move", "h": u.slot, "to": land})
			pending.append({"t": 0.66 * c, "kind": "area", "at": at, "r": 2.2 * u.area, "dmg": total, "crit": crit, "h": u.slot})
		"swordsman":   # 적을 꿰뚫는 돌진 경로에 검기 1회 + 교차 베기 여러 번
			var length: float = minf(5.5, (t.pos - u.pos).length() + t.r + 1.0)
			var to: Vector2 = u.pos + dir * length
			ev.to = to
			var n := HeroSystem.engrave_hits(4, u.elv)
			ev.n = n
			pending.append({"t": 0.27 * c, "kind": "line", "from": u.pos, "to": to, "w": 1.5 * u.area, "dmg": total * 0.4, "crit": crit, "h": u.slot})
			for j in n:
				pending.append({"t": (0.36 + j * 0.4 / n) * c, "kind": "line", "from": u.pos, "to": to, "w": 1.5 * u.area, "dmg": total * 0.15, "crit": crit, "h": u.slot})
		"rogue":       # 순간이동하며 대상 주변 적을 차례로 벤다
			var n := HeroSystem.engrave_hits(4, u.elv)
			ev.n = n
			for j in n:
				pending.append({"t": (0.25 + j * 0.62 / n) * c, "kind": "near", "at": t.pos, "r": 2.6 * u.area, "k": j, "id": t.id, "dmg": total / 4.0, "crit": crit, "h": u.slot})
		"archer":      # 하늘로 쏜 화살비(범위) + 정면 관통 화살(직선)
			var at: Vector2 = t.pos
			ev.at = at
			ev.n = 8 + 2 * u.elv
			var reach: float = (t.pos - u.pos).length() + 4.0
			ev.to = u.pos + dir * reach
			pending.append({"t": 0.6 * c, "kind": "area", "at": at, "r": 2.4 * u.area, "dmg": total * 0.6, "crit": crit, "h": u.slot})
			pending.append({"t": 0.64 * c, "kind": "line", "from": u.pos, "to": u.pos + dir * reach, "w": 1.1 * u.area, "dmg": total * 0.4, "crit": crit, "h": u.slot})
		"elementalist":  # 운석 여러 개: 대상 주변 무작위 지점에 떨어져 범위 피해
			var n := HeroSystem.engrave_hits(4, u.elv)
			var pts := []
			for j in n:
				var p: Vector2 = t.pos + Vector2.from_angle(rng.randf() * TAU) * rng.randf_range(0.0, 1.5 * u.area)
				var when := (0.3 + j * 0.4 / n) * c + 0.36
				pts.append([p, when])
				pending.append({"t": when, "kind": "area", "at": p, "r": 1.8 * u.area, "dmg": total / 4.0, "crit": crit, "h": u.slot})
			ev.pts = pts
			ev.at = t.pos
		"shaman":      # 대상 주변 모든 적 발밑에서 가시 덩굴
			var ids := []
			var j := 0
			for m in mobs:
				if m.alive and (m.pos as Vector2).distance_to(t.pos) <= 3.2 * u.area + m.r:
					ids.append(m.id)
					pending.append({"t": (0.3 + j * 0.06) * c, "kind": "single", "id": m.id, "dmg": total, "crit": crit, "h": u.slot, "skill": true})
					j += 1
			ev.ids = ids
			ev.at = t.pos
		"healer":
			pending.append({"t": 0.25 * c, "kind": "heal", "h": u.slot, "v": d.power * stats.heal_mult * u.emult})
		"guardian":
			pending.append({"t": 0.4 * c, "kind": "shield", "h": u.slot, "v": d.power * u.emult})
	emit(ev)


func _update_pending(dt: float) -> void:
	var i := 0
	while i < pending.size():
		var p: Dictionary = pending[i]
		p.t -= dt
		if p.t > 0:
			i += 1
			continue
		pending.remove_at(i)
		var gen := _gen
		_apply(p)
		if gen != _gen:
			return


func _apply(p: Dictionary) -> void:
	var src: int = p.get("h", -1)
	if src >= heroes.size():
		return
	match p.kind:
		"basic":   # 투사체 기본 공격 도착: 대상이 이미 쓰러졌으면 그 자리에서 터진다
			var u0 = _hero(src)
			if u0 == null or not u0.alive:
				return
			var m0 = _mob_by_id(p.id)
			var alive0: bool = m0 != null and m0.alive
			_basic_hit(u0, m0 if alive0 else null, m0.pos if alive0 else p.at, p.from, p.dmg, p.crit)
		"single":
			var m = _mob_by_id(p.id)
			if m != null and m.alive:
				_damage_mob(m, p.dmg, p.crit, src, p.get("skill", false))
		"area":
			var gen := _gen
			for m in mobs.duplicate():
				if gen == _gen and m.alive and (m.pos as Vector2).distance_to(p.at) <= p.r + m.r:
					_damage_mob(m, p.dmg, p.crit, src, true)
		"line":
			var gen2 := _gen
			for m in mobs.duplicate():
				if gen2 == _gen and m.alive and _seg_dist(m.pos, p.from, p.to) <= p.w * 0.5 + m.r:
					_damage_mob(m, p.dmg, p.crit, src, true)
		"near":
			var near := []
			for m in mobs:
				if m.alive and (m.pos as Vector2).distance_to(p.at) <= p.r + m.r:
					near.append(m)
			if not near.is_empty():
				near.sort_custom(func(a, b): return a.id < b.id)
				var m2: Dictionary = near[int(p.k) % near.size()]
				_damage_mob(m2, p.dmg, p.crit, src, true)
		"move":
			var u: Dictionary = heroes[src]
			if u.alive:
				u.pos = Vector2(clampf(p.to.x, -half.x + 0.5, half.x - 0.5), clampf(p.to.y, -half.y + 0.5, half.y - 0.5))
				emit({"t": Ev.MOVE, "h": src})
		"heal":
			var total := 0.0
			for o in heroes:
				if o.alive:
					var before: float = o.hp
					o.hp = minf(o.max_hp, o.hp + o.max_hp * p.v)
					total += o.hp - before
			emit({"t": Ev.HEAL, "h": src, "v": total})
		"shield":
			for o in heroes:
				if o.alive:
					o.shield = maxf(o.shield, o.max_hp * p.v)
			var g: Dictionary = heroes[src]
			for m in mobs:   # 도발: 주변 적이 수호기사를 노린다
				if m.alive and (m.pos as Vector2).distance_to(g.pos) < 7.0:
					m.taunt_t = 4.0
					m.target = src
					if not m.boss:
						m.state = MobState.CHASE
			emit({"t": Ev.SHIELD, "h": src, "v": g.shield})


static func _seg_dist(p: Vector2, a: Vector2, b: Vector2) -> float:
	var ab := b - a
	var l2 := ab.length_squared()
	if l2 < 1e-6:
		return p.distance_to(a)
	var k := clampf((p - a).dot(ab) / l2, 0.0, 1.0)
	return p.distance_to(a + ab * k)


# ═════════════════════ 피해 ═════════════════════
func _damage_mob(m: Dictionary, dmg: float, crit: bool, src: int, skill: bool) -> void:
	if not m.alive:
		return
	emit({"t": Ev.HIT, "id": m.id, "v": dmg, "crit": crit, "skill": skill, "h": src})
	if mode == Mode.RAID:
		raid_damage += dmg
		m.hp = maxf(0.0, raid_hp - raid_damage)
		if raid_damage >= raid_hp:
			_end_raid()
		return
	m.hp -= dmg
	if not m.boss and m.state != MobState.CHASE:
		_aggro_camp(m, maxi(src, 0))
	if m.hp <= 0:
		_kill(m, src)


## 몹이 영웅을 쫓기 시작 (무리 번호가 있으면 같은 무리 전체가 함께. 지금 일반맵 몹은 무리 없이 모두 처음부터 쫓는다)
func _aggro_camp(m: Dictionary, slot: int) -> void:
	m.state = MobState.CHASE
	m.target = slot
	if m.camp < 0:
		return
	for o in mobs:
		if o.alive and not o.boss and o.state == MobState.IDLE and o.camp == m.camp:
			o.state = MobState.CHASE
			o.target = slot


func _damage_hero(u: Dictionary, dmg: float, src_id: int) -> void:
	if not u.alive:
		return
	if u.role == GC.Role.TANK:
		dmg *= 1.0 - GC.TANK_REDUCTION
	var absorbed := minf(u.shield, dmg)
	u.shield -= absorbed
	dmg -= absorbed
	u.hp -= dmg
	u.hurt_t = 0.0
	emit({"t": Ev.HERO_HIT, "h": u.slot, "v": dmg, "absorbed": absorbed, "id": src_id})
	if u.hp <= 0:
		_hero_down(u)


func _hero_down(u: Dictionary) -> void:
	u.alive = false
	u.hp = 0.0
	u.shield = 0.0
	u.act = Act.NONE
	u.down_t = GC.HERO_REVIVE if mode == Mode.FIELD else GC.BOSS_REVIVE
	emit({"t": Ev.HERO_DOWN, "h": u.slot})
	for m in mobs:
		if m.alive and m.target == u.slot and not m.boss:
			m.state = MobState.IDLE   # 다른 영웅이 있으면 다음 틱에 그쪽으로, 없으면 부활할 때까지 서성인다
	if mode == Mode.FIELD:
		_field_downs.append(time)
		while not _field_downs.is_empty() and time - float(_field_downs[0]) > GC.FIELD_DOWNS_WINDOW:
			_field_downs.pop_front()
		var lower := _lower_field(map_id)
		if _field_downs.size() >= GC.FIELD_DOWNS_TO_LEAVE and lower >= 0:
			log.append("%d초 안에 %d번 쓰러져 한 단계 낮은 사냥터 %s(으)로 옮깁니다. 영웅을 강화한 뒤 다시 오세요." % [int(GC.FIELD_DOWNS_WINDOW), _field_downs.size(), GC.map_def(lower).name])
			emit({"t": Ev.RETREAT, "from": map_id, "to": lower, "n": _field_downs.size()})
			s.map = lower
			s.last_field = lower
			_setup_map()
			return
		log.append("%s이(가) 쓰러졌습니다. 잠시 후 입구에서 다시 출발합니다." % u.def.name)
		return
	for o in heroes:
		if o.alive:
			return
	if mode == Mode.RAID:
		log.append("파티 전멸로 레이드가 일찍 끝났습니다.")
		_end_raid()
	else:
		_boss_fail("전멸")


func _revive(u: Dictionary) -> void:
	u.alive = true
	u.hp = u.max_hp
	u.shield = 0.0
	u.act = Act.NONE
	u.hurt_t = 99.0
	u.pos = entrance(u.slot)
	u.target = -1
	emit({"t": Ev.HERO_UP, "h": u.slot})


func _kill(m: Dictionary, src := -1) -> void:
	m.alive = false
	m.hp = 0.0
	var md := map_def()
	if m.boss:
		_boss_killed(m)
		return
	m.dead_t = GC.MOB_RESPAWN
	var gold := floorf(GC.gold_per_kill(md.lv) * gold_mult)
	var xp := GC.exp_per_kill(md.lv)
	s.gold += gold
	s.add_stat(GameState.Stat.KILLS)
	_gain(gold, xp, 1)
	emit({"t": Ev.KILL, "id": m.id, "v": gold, "x": xp, "boss": false, "h": src})
	var u = _hero(src)
	if u != null and u.alive and mode == Mode.FIELD:
		u.hp = minf(u.max_hp, u.hp + u.max_hp * GC.HEAL_PER_KILL)
	add_exp(xp)
	if on_kill.is_valid():
		on_kill.call(false)
	if rng.randf() < GC.EQUIP_DROP_CHANCE:
		var e = EquipSystem.drop(s, rng, md.drop, log)
		if e != null:
			emit({"t": Ev.DROP, "v": e.rar, "id": m.id})
			_dirty = true


func _boss_killed(m: Dictionary) -> void:
	var md := map_def()
	var gold := floorf(GC.gold_per_kill(md.lv) * GC.BOSS_GOLD_MULT * gold_mult)
	var xp := GC.exp_per_kill(md.lv) * GC.BOSS_EXP_MULT
	s.gold += gold
	s.gems += GC.BOSS_GEMS
	s.add_stat(GameState.Stat.BOSS_KILLS)
	fails = 0
	teles.clear()
	_gain(gold, xp, 1)
	emit({"t": Ev.KILL, "id": m.id, "v": gold, "x": xp, "boss": true, "h": -1})
	add_exp(xp)
	if on_kill.is_valid():
		on_kill.call(true)
	var msg := "%s 처치! 골드 +%s, 보석 +%d" % [md.boss_name, Fmt.num(gold), GC.BOSS_GEMS]
	if rng.randf() * 100.0 < md.stone:
		s.skill_stones += 1
		msg += ", 스킬 각인석 +1!"
		emit({"t": Ev.STONE, "id": m.id})
	log.append(msg)
	if md.region == s.bosses_cleared:
		s.bosses_cleared += 1
		s.gems += GC.BOSS_FIRST_GEMS
		if s.bosses_cleared < GC.BIOMES.size():
			log.append("첫 처치 보상 보석 +%d · 새 지역 [%s] 해금!" % [GC.BOSS_FIRST_GEMS, GC.BIOMES[s.bosses_cleared].name])
		else:
			log.append("첫 처치 보상 보석 +%d · 모든 지역을 정복했습니다!" % GC.BOSS_FIRST_GEMS)
		emit({"t": Ev.UNLOCK, "region": s.bosses_cleared})
	boss_wait = GC.BOSS_RESPAWN


func _boss_fail(reason: String) -> void:
	fails += 1
	teles.clear()
	pending.clear()
	var md := map_def()
	emit({"t": Ev.BOSS_FAIL, "reason": reason})
	if fails >= GC.BOSS_FAILS_TO_LEAVE:
		log.append("%s 도전 실패(%s) %d회 → %s(으)로 돌아갑니다. 영웅을 강화한 뒤 다시 도전하세요." % [md.boss_name, reason, fails, GC.map_def(s.last_field).name])
		s.map = s.last_field
		fails = 0
		_setup_map()
		return
	log.append("%s 도전 실패 (%s). 잠시 후 다시 도전합니다." % [md.boss_name, reason])
	for m in mobs:
		m.alive = false
	boss_wait = 3.0


# ═════════════════════ 경험치·분당 획득량 ═════════════════════
## 원정대 경험치: 다음 레벨 필요량을 채울 때마다 레벨업 (모든 영웅 공격력·HP 증가 → 능력치 다시 계산)
func add_exp(v: float) -> void:
	s.exp += v
	s.exp_total += v
	var ups := 0
	while s.acc_level < GC.ACC_MAX_LEVEL and s.exp >= GC.exp_to_next(s.acc_level):
		s.exp -= GC.exp_to_next(s.acc_level)
		s.acc_level += 1
		ups += 1
		if s.acc_level % 10 == 0:
			log.append("원정대 레벨 %d 달성! 모든 영웅 공격력·HP +%d%%" % [s.acc_level, roundi(HeroSystem.acc_bonus(s) * 100)])
	if ups > 0:
		_dirty = true
		emit({"t": Ev.LEVEL_UP, "lv": s.acc_level, "n": ups})


func _gain(gold: float, xp: float, kills: int) -> void:
	_gains.append([time, gold, xp, kills])


func _reset_rates() -> void:
	_gains.clear()
	_rate_start = time
	_rate_tick = 0.0
	rate = {"gold": 0.0, "exp": 0.0, "kills": 0.0, "secs": 0.0, "full": false}


## 1초마다 최근 1분 합계를 계산. 1분을 꽉 채운 값으로 맵별 최고 기록·방치 보상 기준을 갱신하고, 전체 최고 기록을 넘으면 알린다.
func _update_rates(dt: float) -> void:
	_rate_tick -= dt
	if _rate_tick > 0:
		return
	_rate_tick = 1.0
	var cut := time - GC.RATE_WINDOW
	var i := 0
	while i < _gains.size() and _gains[i][0] < cut:
		i += 1
	if i > 0:
		_gains = _gains.slice(i)
	var g := 0.0
	var x := 0.0
	var k := 0
	for e in _gains:
		g += e[1]
		x += e[2]
		k += e[3]
	var secs := minf(GC.RATE_WINDOW, time - _rate_start)
	var full := secs >= GC.RATE_WINDOW - 0.01
	var sc := 60.0 / maxf(secs, 10.0)
	rate = {"gold": g * sc, "exp": x * sc, "kills": k * sc, "secs": secs, "full": full}
	if not full or mode == Mode.RAID:
		return
	var prev_best := best_gpm_all()
	if rate.gold > float(s.best_gpm[map_id]):
		s.best_gpm[map_id] = rate.gold
	if rate.exp > float(s.best_xpm[map_id]):
		s.best_xpm[map_id] = rate.exp
	if mode == Mode.FIELD:
		s.rate_map = map_id
		s.rate_kpm = rate.kills
		s.rate_gpm = rate.gold
		s.rate_xpm = rate.exp
	if prev_best > 0.0 and rate.gold > prev_best and time - _record_t >= 20.0:
		_record_t = time
		emit({"t": Ev.RATE_RECORD, "v": rate.gold, "prev": prev_best})


## 모든 맵을 통틀어 최고 분당 골드
func best_gpm_all() -> float:
	var b := 0.0
	for v in s.best_gpm:
		b = maxf(b, float(v))
	return b


# ═════════════════════ 몹 ═════════════════════
func _update_mobs(dt: float) -> void:
	var gen := _gen
	for m in mobs:
		if gen != _gen:
			return
		if not m.alive:
			if mode == Mode.FIELD:   # 횟수 제한 없이 다시 생긴다 (영웅 둘레 고리)
				m.dead_t -= dt
				if m.dead_t <= 0:
					_respawn(m)
			continue
		m.atk_t -= dt
		m.taunt_t -= dt
		if m.boss:
			_update_boss(m, dt)
			continue
		if m.act_t > 0:   # 공격 준비 중에는 서서 기다린다
			m.act_t -= dt
			if m.act_t <= 0:
				var u = _hero(m.target)
				if u != null and u.alive and (u.pos - m.pos).length() - m.r - GC.HERO_RADIUS <= GC.MOB_REACH + 0.5:
					_damage_hero(u, m.atk, m.id)
			continue
		match int(m.state):
			MobState.IDLE:
				# 영웅이 쓰러져 있는 동안만 제자리 근처를 서성이고, 영웅이 다시 서면 곧바로 몰려간다
				m.wander_t -= dt
				if m.wander_t <= 0:
					m.wander_t = rng.randf_range(2.0, 4.0)
					m.wander_to = (m.pos as Vector2) + Vector2.from_angle(rng.randf() * TAU) * rng.randf_range(0.0, 1.0)
				_move_mob(m, m.wander_to, m.speed * 0.4, dt)
				var near = _nearest_hero(m.pos)
				if near != null:
					_aggro_camp(m, near.slot)
			MobState.CHASE:
				var u = _hero(m.target)
				if u == null or not u.alive:
					u = _nearest_hero(m.pos)
					if u == null:
						m.state = MobState.IDLE
						continue
					m.target = u.slot
				var edge: float = (u.pos - m.pos).length() - m.r - GC.HERO_RADIUS
				if edge > GC.MOB_REACH * 0.85:
					_move_mob(m, u.pos, m.speed, dt)
				else:
					m.vel = Vector2.ZERO
					m.face = (u.pos - m.pos).normalized()
					if m.atk_t <= 0:
						m.atk_t = GC.ENEMY_INTERVAL
						m.act_t = GC.MOB_WINDUP
						emit({"t": Ev.MOB_ATK, "id": m.id, "h": u.slot, "wind": GC.MOB_WINDUP})
			MobState.RETURN:
				_move_mob(m, m.home, m.speed * 1.4, dt)
				m.hp = minf(m.max_hp, m.hp + m.max_hp * 0.5 * dt)
				if (m.pos - m.home).length() < 0.3:
					m.state = MobState.IDLE
	# 몹끼리 겹치지 않게
	for i in mobs.size():
		var a: Dictionary = mobs[i]
		if not a.alive or a.boss:
			continue
		for j in range(i + 1, mobs.size()):
			var b: Dictionary = mobs[j]
			if not b.alive or b.boss:
				continue
			var d: Vector2 = a.pos - b.pos
			var l := d.length()
			if l < 0.85 and l > 0.001:
				var push := d / l * (0.85 - l) * 0.5
				a.pos += push
				b.pos -= push


func _move_mob(m: Dictionary, to: Vector2, spd: float, dt: float) -> void:
	var d: Vector2 = to - m.pos
	var l := d.length()
	if l < 0.05:
		m.vel = Vector2.ZERO
		return
	var step := minf(l, spd * dt)
	m.vel = d / l * spd
	m.pos += d / l * step
	m.face = d / l
	m.pos = Vector2(clampf(m.pos.x, -half.x + 0.4, half.x - 0.4), clampf(m.pos.y, -half.y + 0.4, half.y - 0.4))


func _hero(slot: int):
	return heroes[slot] if slot >= 0 and slot < heroes.size() else null


## id보다 앞에 있는 일반맵 중 가장 높은 맵 (없으면 -1)
func _lower_field(id: int) -> int:
	for i in range(id - 1, -1, -1):
		if not GC.is_boss_map(i):
			return i
	return -1


func _nearest_hero(p: Vector2):
	var best = null
	var best_d := 1e9
	for u in heroes:
		if u.alive and (u.pos as Vector2).distance_to(p) < best_d:
			best_d = (u.pos as Vector2).distance_to(p)
			best = u
	return best


## 같은 칸을 새 몹으로 채운다 (새 id → 화면은 새 모델을 만든다)
func _respawn(m: Dictionary) -> void:
	var fresh := _new_mob()
	for k in fresh:
		m[k] = fresh[k]
	emit({"t": Ev.MOB_SPAWN, "id": m.id})


# ═════════════════════ 보스 ═════════════════════
func _update_boss(b: Dictionary, dt: float) -> void:
	var tgt = _hero(b.target)
	if b.taunt_t <= 0 or tgt == null or not tgt.alive:
		tgt = null
		var best_d := 1e9
		for u in heroes:
			if u.alive and (u.pos - b.pos).length() < best_d:
				best_d = (u.pos - b.pos).length()
				tgt = u
		b.target = tgt.slot if tgt != null else -1
	if tgt == null:
		return
	if b.cast_t > 0:
		b.cast_t -= dt
		return
	b.pattern_t -= dt
	if b.pattern_t <= 0:
		var every := GC.RAID_TELE_EVERY if mode == Mode.RAID else GC.TELE_EVERY
		if b.hp < b.max_hp * GC.ENRAGE_HP and mode != Mode.RAID:
			every *= 0.7
		b.pattern_t = every
		b.cast_t = 0.6
		b.act_t = 0.0
		_make_teles(b)
		return
	if b.act_t > 0:
		b.act_t -= dt
		if b.act_t <= 0:
			var u = _hero(b.target)
			if u != null and u.alive and (u.pos - b.pos).length() - b.r - GC.HERO_RADIUS <= GC.BOSS_REACH + 0.6:
				_damage_hero(u, b.atk, b.id)
		return
	var edge: float = (tgt.pos - b.pos).length() - b.r - GC.HERO_RADIUS
	b.face = (tgt.pos - b.pos).normalized()
	if edge > GC.BOSS_REACH * 0.85:
		_move_mob(b, tgt.pos, b.speed, dt)
	elif b.atk_t <= 0:
		b.vel = Vector2.ZERO
		b.atk_t = GC.BOSS_INTERVAL
		b.act_t = GC.BOSS_WINDUP
		emit({"t": Ev.MOB_ATK, "id": b.id, "h": tgt.slot, "wind": GC.BOSS_WINDUP})
	else:
		b.vel = Vector2.ZERO


## 장판 예고: 살아 있는 영웅 위치에 원형 장판. 지역이 높을수록 개수 증가.
func _make_teles(b: Dictionary) -> void:
	var region: int = map_def().region
	var n := 2 if mode == Mode.RAID else 1 + (1 if region >= 2 else 0) + (1 if region >= 4 else 0)
	var alive := []
	for u in heroes:
		if u.alive:
			alive.append(u)
	for i in range(alive.size() - 1, 0, -1):   # 같은 시드면 같은 결과가 나오도록 rng로 섞는다
		var j := rng.randi_range(0, i)
		var tmp = alive[i]
		alive[i] = alive[j]
		alive[j] = tmp
	for i in n:
		var p: Vector2
		if i < alive.size():
			p = alive[i].pos
		else:
			p = b.pos + Vector2.from_angle(rng.randf() * TAU) * rng.randf_range(2.0, 4.0)
		var tl := {"id": _next_id, "pos": p, "r": GC.TELE_RADIUS, "t": GC.TELE_WINDUP, "dur": GC.TELE_WINDUP, "dmg": b.atk * GC.TELE_DMG}
		_next_id += 1
		teles.append(tl)
		emit({"t": Ev.TELE, "id": tl.id, "pos": p, "r": tl.r, "dur": tl.dur, "boss": b.id})


func _update_teles(dt: float) -> void:
	var i := 0
	while i < teles.size():
		var tl: Dictionary = teles[i]
		tl.t -= dt
		if tl.t > 0:
			i += 1
			continue
		teles.remove_at(i)
		emit({"t": Ev.BLAST, "id": tl.id, "pos": tl.pos, "r": tl.r})
		var gen := _gen
		for u in heroes:
			if gen != _gen:
				return
			if u.alive and (u.pos as Vector2).distance_to(tl.pos) <= tl.r + GC.HERO_RADIUS * 0.5:
				_damage_hero(u, tl.dmg, -1)

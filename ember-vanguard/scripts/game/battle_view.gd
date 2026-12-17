class_name BattleView
extends Node2D
## 화면 상단 3D 사냥터. Core(BattleSystem)의 유닛 위치와 이벤트를 받아 3D 모델·이펙트로 연출만 한다 (로직은 건드리지 않음).
## 일반맵: 대표 영웅 1명이 넓은 맵을 돌아다니며 무리 지은 몹을 사냥한다. 보스맵·레이드: 파티 최대 3명 vs 보스 (바닥 장판 예고).
## 키보드(WASD·방향키) 또는 터치 조이스틱(hud가 joy_vec에 넣어 줌)으로 대표 영웅을 직접 움직일 수 있다.
## 피해 숫자·HP 바·컷인·배너·화면 번쩍임은 3D 화면 위 2D 층에 그린다.
## 대량 사냥 연출: 기본 공격 범위(부채꼴 검기·폭발 원·관통 화살), 한꺼번에 쓰러뜨리면 "N 처치!", 끊기지 않고 잡으면 연속 처치 수,
## 처치 보상은 0.3초씩 모아 대표 영웅 위에 "+골드 / +경험치"로 한 번에 보여 준다.

const W := 720.0
const H := 500.0
const MAX_TEXTS := 40
const CUTIN_W := 470.0                 # 스킬 컷인 띠 폭: 화면 왼쪽 일부만 덮어 전투가 가려지지 않게
const CUTIN_DUR := 0.95
const TEXT_RISE := 48.0
const TEXT_TOP_FIELD := 158.0
const TEXT_TOP := 96.0                 # 떠오르는 글자의 상한(보스 체력바 아래)
const YAW_BIAS := 0.4                  # 캐릭터가 카메라 쪽으로 몸을 살짝 트는 정도
const GENERIC_MOBS := ["mon_slime", "mon_goblin", "mon_bat"]
## 지역 기본 몹이 아닌 공용 몹은 지역 색을 살짝 입힌다
const BIOME_TINT := {"meadow": Color.WHITE, "desert": Color(1.0, 0.9, 0.75), "snow": Color(0.86, 0.94, 1.0),
	"volcano": Color(1.0, 0.75, 0.68), "void": Color(0.9, 0.8, 1.0), "raid": Color.WHITE}
const ROLE_GLOW := {"guardian": Color(0.5, 0.75, 1), "berserker": Color(1, 0.45, 0.25), "swordsman": Color(0.65, 0.85, 1),
	"archer": Color(0.7, 1, 0.5), "rogue": Color(0.85, 0.5, 1), "elementalist": Color(1, 0.55, 0.15),
	"shaman": Color(0.6, 1, 0.35), "healer": Color(1, 0.95, 0.6)}
const BIG_ANIMS := ["leap", "dash", "blink", "volley", "big_cast", "heal_cast", "guard"]
## 보스 모델 크기 (Core 보스 반지름 1.1에 맞춤)
const BOSS_SCALE := {"boss_moss": 1.75, "boss_stage": 1.8, "mon_scorpion": 2.6, "mon_yeti": 2.3, "boss_raid": 1.95}
## 지역별 장판 폭발 색
const BLAST_COLOR := [Color(0.55, 1.0, 0.35), Color(1.0, 0.7, 0.3), Color(0.55, 0.85, 1.0), Color(1.0, 0.45, 0.15), Color(0.8, 0.45, 1.0)]

var session: GameSession
var sv: SubViewport
var view: TextureRect
var px := 1.0
var stage: Stage3D
var units: Node3D
var fx: Fx3D
var biome_key := ""
var map_sig := ""
var hv := {}                         # 영웅 uid → 화면 유닛
var mv := {}                         # 몹 id → 화면 유닛
var tv := {}                         # 장판 id → {node, mat}
var joy_vec := Vector2.ZERO          # 터치 조이스틱 입력 (hud)
var demo_input := Vector2.ZERO       # 검증용 고정 입력 (--input=x,y)
var hitstop := 0.0
var later: Array = []                # 지연 실행 [{t, f}]
var texts: Array = []
var text_pool: Array = []
var text_layer: Node2D
var bars: Node2D
var vignette: Sprite2D
var flash: Sprite2D
var flash_t := 0.0
var flash_color := Color.WHITE
var cutin: Node2D
var cutin_t := 0.0
var cutin_cd := 0.0
var banner: Node2D
var banner_t := 0.0
var banner_q: Array = []
var _retreat_to := -1   # 후퇴로 들어가는 맵 (그 맵의 입장 배너는 생략)
var clock := 0.0
var combo_label: Label               # 연속 처치 수 (오른쪽)
var streak := 0                      # 연속 처치 (3초 안에 다음 처치가 이어질 때)
var streak_t := 0.0
var streak_pop := 0.0
var _mk_n := 0                       # 0.3초 안에 쓰러진 수 → "N 처치!"
var _mk_sum := Vector3.ZERO
var _gain_gold := 0.0                # 모아서 보여 줄 처치 보상
var _gain_exp := 0.0
var _gain_t := -1.0
var _num_budget := 99                # 범위 기본 공격 한 번에 피해 숫자 개수 제한 (일반맵 1개, 그 밖 2개)
var _look := Vector3.ZERO            # 일반맵 카메라를 공격 대상 쪽으로 당기는 양 (원거리 영웅)
var _blink_key := false
var feed_box: VBoxContainer          # 왼쪽 획득 알림 줄 (장비·불씨): 머리 위 처치 글자와 겹치지 않게 따로 모음
var feed: Array = []
const FEED_LIFE := 2.6
var lv_label: Label                  # 원정대 레벨업 글자 (대표 영웅 발밑, 보상 글자와 겹치지 않게 아래쪽)
var gain_label: Label                # 대표 영웅 머리 위 고정 자리: 이번 묶음의 골드 (새 묶음마다 숫자가 바뀌며 튐)
var gain_exp_label: Label            # 〃 경험치
var multi_label: Label               # 〃 그 위: N 처치!
var _gain_show := 0.0
var _gain_pop := 0.0
var _multi_show := 0.0
var _multi_pop := 0.0
var _lv_t := 0.0
var _lv_n := 0
var _lv_pop := 0.0
const LV_DUR := 1.6
const STREAK_GAP := 3.0
const KILL_WINDOW := 0.4
const STREAK_MILESTONES := [50, 100, 200, 300, 500, 1000, 2000]
var _tele_mesh: QuadMesh
var _tele_shader: Shader


func setup(g: GameSession) -> void:
	session = g


func _ready() -> void:
	px = _pixel_scale()
	sv = SubViewport.new()
	sv.own_world_3d = true
	sv.msaa_3d = Viewport.MSAA_4X
	sv.size = Vector2i(roundi(W * px), roundi(H * px))
	sv.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	add_child(sv)
	stage = Stage3D.new()
	sv.add_child(stage)
	units = Node3D.new()
	stage.add_child(units)
	fx = Fx3D.new()
	stage.add_child(fx)
	fx.cam = stage.cam
	view = TextureRect.new()
	view.texture = sv.get_texture()
	view.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	view.stretch_mode = TextureRect.STRETCH_SCALE
	view.size = Vector2(W, H)
	view.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(view)
	bars = Node2D.new()
	bars.z_index = 700
	bars.draw.connect(_draw_bars)
	add_child(bars)
	text_layer = Node2D.new()
	text_layer.z_index = 800
	add_child(text_layer)
	vignette = Sprite2D.new()
	vignette.texture = FxKit.vignette()
	vignette.centered = false
	vignette.scale = Vector2(W / 256.0, H / 256.0)
	vignette.z_index = 900
	add_child(vignette)
	flash = Sprite2D.new()
	flash.texture = FxKit.glow(64, 0.4)
	flash.material = FxKit.additive()
	flash.position = Vector2(W / 2, H / 2)
	flash.scale = Vector2(W / 20.0, H / 20.0)
	flash.z_index = 910
	flash.modulate.a = 0
	add_child(flash)
	_tele_mesh = QuadMesh.new()
	_tele_mesh.size = Vector2(2, 2)
	_tele_shader = load("res://assets/shaders/fx_tele.gdshader")
	_build_cutin()
	_build_banner()
	_build_combo()
	_build_lv_label()
	_build_feed()
	gain_label = _hud_label(24, Color(1, 0.85, 0.25), HORIZONTAL_ALIGNMENT_RIGHT, Vector2(240, 40))
	gain_exp_label = _hud_label(19, Color(0.55, 0.9, 1.0), HORIZONTAL_ALIGNMENT_LEFT, Vector2(240, 40))
	multi_label = _hud_label(30, Color(1, 0.95, 0.75), HORIZONTAL_ALIGNMENT_CENTER, Vector2(480, 50))
	get_tree().root.size_changed.connect(_on_resize)


func _pixel_scale() -> float:
	var ws := Vector2(get_window().size) if get_window() else Vector2(W, 1280)
	return clampf(minf(ws.x / 720.0, ws.y / 1280.0), 0.5, 2.0)


func _on_resize() -> void:
	px = _pixel_scale()
	sv.size = Vector2i(roundi(W * px), roundi(H * px))


## 3D 위치 → 전투 화면 좌표
func scr(p: Vector3) -> Vector2:
	return stage.cam.unproject_position(p) / px


## Core 지면 좌표 (x, y) → 3D (x, 0, z)
static func _v3(p: Vector2) -> Vector3:
	return Vector3(p.x, 0.0, p.y)


static func _flat_dir(v: Vector3) -> Vector3:
	var d := Vector3(v.x, 0.0, v.z)
	return d / d.length() if d.length() > 0.001 else Vector3(1, 0, 0)


func _yaw_for(d: Vector3) -> float:
	var dd := _flat_dir(d) + Vector3(0, 0, YAW_BIAS)
	return atan2(-dd.z, dd.x)


func _core_hero(slot: int):
	var hs: Array = session.battle.heroes
	return hs[slot] if slot >= 0 and slot < hs.size() else null


## Core 출전 순번 → 화면 영웅
func _hu(slot: int):
	var ch = _core_hero(slot)
	return hv.get(ch.uid) if ch != null else null


func _mu(id):
	return mv.get(int(id)) if id != null else null


func _leader_pos() -> Vector3:
	var u = _hu(0)
	return u.pos if u != null else Vector3.ZERO


# ═══════════════════ 메인 루프 ═══════════════════
func _process(dt: float) -> void:
	if session == null:
		return
	clock += dt
	hitstop = maxf(0.0, hitstop - dt)
	_read_input()
	_sync_map()
	_sync_heroes()
	_drain(session.battle.events)
	_sync_mobs()
	for i in range(later.size() - 1, -1, -1):
		later[i].t -= dt
		if later[i].t <= 0:
			var f: Callable = later[i].f
			later.remove_at(i)
			f.call()
	_update_heroes(dt)
	_update_mobs(dt)
	_update_teles()
	_update_follow(false)
	_update_texts(dt)
	_update_kill_feedback(dt)
	_update_screen_fx(dt)
	fx.coin_magnet = true
	fx.coin_target = _leader_pos()
	stage.update_camera(dt)
	bars.queue_redraw()


## 키보드(WASD·방향키) > 터치 조이스틱 > 검증용 고정 입력. 화면 오른쪽 = +x, 아래 = +y.
func _read_input() -> void:
	var k := Vector2(
		float(Input.is_physical_key_pressed(KEY_D) or Input.is_physical_key_pressed(KEY_RIGHT)) - float(Input.is_physical_key_pressed(KEY_A) or Input.is_physical_key_pressed(KEY_LEFT)),
		float(Input.is_physical_key_pressed(KEY_S) or Input.is_physical_key_pressed(KEY_DOWN)) - float(Input.is_physical_key_pressed(KEY_W) or Input.is_physical_key_pressed(KEY_UP)))
	var v := demo_input
	if k != Vector2.ZERO:
		v = k.normalized()
	elif joy_vec.length() > 0.05:
		v = joy_vec
	session.battle.set_input(v)
	var bk := Input.is_physical_key_pressed(KEY_SPACE) or Input.is_physical_key_pressed(KEY_SHIFT)
	if bk and not _blink_key:
		request_blink()
	_blink_key = bk


## 블링크 요청 (버튼·키보드). 재사용 대기 중이면 아무 일도 없다
func request_blink() -> void:
	session.battle.blink()


## 맵·모드가 바뀌면 무대를 다시 만들고 몹·장판·예약 연출을 비운다
func _sync_map() -> void:
	var b := session.battle
	var sig := "%d:%d" % [b.map_id, b.mode]
	if sig == map_sig:
		return
	map_sig = sig
	biome_key = "raid" if b.mode == BattleSystem.Mode.RAID else GC.BIOMES[GC.map_def(b.map_id).region].key
	stage.build_map(biome_key, b.half, b.mode != BattleSystem.Mode.FIELD)
	for id in mv:
		(mv[id].model as Node).queue_free()
	mv.clear()
	for id in tv:
		(tv[id].node as Node).queue_free()
	tv.clear()
	later.clear()
	for uid in hv:
		_reset_anim(hv[uid])
	_snap_heroes()
	_update_follow(true)


func _snap_heroes() -> void:
	for ch in session.battle.heroes:
		var u = hv.get(ch.uid)
		if u != null:
			u.pos = _v3(ch.pos)


func _reset_anim(u: Dictionary) -> void:
	u.anim = ""
	u.fires = []
	u.lock = false
	u.vis = 1.0
	u.ghost_t = 0.0


## 카메라: 일반맵 = 대표 영웅, 보스전 = 파티 중심과 보스 사이
func _update_follow(snap: bool) -> void:
	var b := session.battle
	var p := Vector3.ZERO
	if b.mode == BattleSystem.Mode.FIELD:
		p = _leader_pos() + Vector3(0, 0, -1.1)   # 영웅을 화면 가운데보다 조금 아래에 (머리 위 글자·앞쪽 시야 확보)
		# 원거리 영웅이 멀리 있는 무리를 칠 때는 카메라를 그쪽으로 조금 당겨 영웅과 무리가 함께 보이게
		var want := Vector3.ZERO
		var lu = b.leader_unit()
		if lu != null and lu.alive:
			var m = _mu(lu.target)
			if m != null and m.alive:
				var off: Vector3 = (m.pos as Vector3) - _leader_pos()
				off.y = 0.0
				if off.length() > 2.5:
					want = (off * 0.5).limit_length(3.5)
		_look = want if snap else _look.lerp(want, clampf(get_process_delta_time() * 2.5, 0.0, 1.0))
		p += _look
	else:
		var c := Vector3.ZERO
		var n := 0
		for ch in b.heroes:
			var u = hv.get(ch.uid)
			if u != null and ch.alive:
				c += u.pos
				n += 1
		c = c / n if n > 0 else _v3(b.entrance(0))
		var boss = _boss_view()
		p = c.lerp(boss.pos, 0.42) if boss != null and boss.alive else c
	stage.set_follow(p, snap)


func _boss_view():
	for id in mv:
		if mv[id].boss:
			return mv[id]
	return null


func _after(t: float, f: Callable) -> void:
	later.append({"t": t, "f": f})


func _kick(v: float) -> void:
	stage.kick(v)


# ═══════════════════ 영웅 ═══════════════════
func _sync_heroes() -> void:
	var seen := {}
	for ch in session.battle.heroes:
		seen[ch.uid] = true
		var u = hv.get(ch.uid)
		if u == null or u.key != ch.key:
			if u != null:
				(u.model as Node).queue_free()
			u = _make_hero(ch)
			hv[ch.uid] = u
		u.slot = ch.slot
		if u.rar != ch.rar:
			u.rar = ch.rar
			_set_aura(u)
	for uid in hv.keys():
		if not seen.has(uid):
			(hv[uid].model as Node).queue_free()
			hv.erase(uid)


func _make_hero(ch: Dictionary) -> Dictionary:
	var m := CharModels.hero(ch.key)
	units.add_child(m)
	var u := {"model": m, "key": ch.key, "uid": ch.uid, "slot": ch.slot, "rar": -1, "pos": _v3(ch.pos), "yaw": _yaw_for(_v3(ch.face)),
		"anim": "", "at": 0.0, "adur": 1.0, "fires": [], "lock": false, "hit_t": 0.0, "phase": randf() * TAU, "gait": randf() * TAU,
		"aura": null, "sparkle": null, "bubble": null, "combo": 0, "vis": 1.0, "from": Vector3.ZERO, "to": Vector3.ZERO,
		"ghost_t": 0.0, "ghost_col": Color.WHITE, "ghost_acc": 0.0, "face": _v3(ch.face), "dir": _flat_dir(_v3(ch.face)), "aim": [], "hits": []}
	u.bubble = _make_bubble(m)
	return u


func _update_heroes(dt: float) -> void:
	var adt := dt * (0.08 if hitstop > 0 else 1.0)
	for ch in session.battle.heroes:
		var u = hv.get(ch.uid)
		if u == null:
			continue
		var m: Model3D = u.model
		u.hit_t -= dt
		var target := _v3(ch.pos)
		if not u.lock:
			u.pos = (u.pos as Vector3).lerp(target, 1.0 - exp(-dt * 16.0))
			if (u.pos - target).length() > 4.0:   # 부활·재입장 등 순간 이동
				u.pos = target
		var spd: float = (ch.vel as Vector2).length()
		var running: bool = ch.moving and u.anim == "" and ch.alive
		u.gait += adt * 12.0 * clampf(spd / GC.HERO_SPEED, 0.4, 1.2) if running else 0.0
		var pose := _hero_pose(u, adt, running)
		var fdir: Vector3 = u.face if u.anim != "" else _v3(ch.face)
		u.yaw = lerp_angle(u.yaw, _yaw_for(fdir), clampf(dt * 14.0, 0, 1))
		if not ch.alive:
			pose = {"lean": -1.45, "off": Vector3(-0.1, -0.12, 0), "squint": true, "ar": 160.0, "al": 150.0, "lr": 20.0, "ll": -10.0}
		m.position = u.pos
		m.rotation.y = u.yaw
		m.visible = u.vis > 0.03
		m.apply(pose, adt)
		if m.extra.has("arrow"):
			(m.extra["arrow"] as Node3D).visible = pose.get("arrow", false)
		if m.extra.has("halo"):
			(m.extra["halo"] as Node3D).rotation.y += dt * 1.5
			(m.extra["halo"] as Node3D).position.y = 0.92 + sin(clock * 2.0 + u.phase) * 0.03
		if u.hit_t > 0:
			m.set_flash(0.55, Color(1, 0.25, 0.2))
		else:
			m.set_flash(0.0)
		m.set_tint(Color(0.55, 0.55, 0.65) if not ch.alive else Color.WHITE)
		if u.aura != null:
			var pulse := 0.85 + 0.15 * sin(clock * 3.0 + u.phase)
			(u.aura as Node3D).scale = Vector3.ONE * pulse * (1.0 + 0.08 * u.rar)
			(u.aura as Node3D).visible = ch.alive
		(u.bubble as Node3D).visible = ch.shield > 0 and ch.alive
		if u.ghost_t > 0:
			u.ghost_t -= dt
			u.ghost_acc += dt
			if u.ghost_acc >= 0.045:
				u.ghost_acc = 0.0
				fx.ghost(m, u.ghost_col, 0.28)



func _hero_pose(u: Dictionary, dt: float, running: bool) -> Dictionary:
	var m: Model3D = u.model
	var t: float = clock + u.phase
	var br: Vector2 = m.base_arm_r
	var bl: Vector2 = m.base_arm_l
	var p := {"ar": br.x + sin(t * 2.2) * 4.0, "wr": br.y, "al": bl.x + sin(t * 2.2 + 1.0) * 4.0, "wl": bl.y,
		"sy": 1.0 + sin(t * 3.0) * 0.018, "sx": 1.0 - sin(t * 3.0) * 0.01, "off": Vector3.ZERO, "lean": 0.0,
		"lr": 0.0, "ll": 0.0, "head": -10.0 + sin(t * 1.7) * 3.0, "spin": 0.0, "vis": 1.0, "mouth": 0.0}
	u.vis = 1.0
	if running:
		var g: float = u.gait
		p.lr = sin(g) * 40.0
		p.ll = -sin(g) * 40.0
		p.off = Vector3(0, absf(cos(g)) * 0.07, 0)
		p.lean = 0.18
		p.ar = br.x - sin(g) * 22.0
		p.al = bl.x + sin(g) * 22.0
		p.sy = 1.0
		p.sx = 1.0
	if u.anim == "":
		return p
	u.at += dt
	var k: float = clampf(u.at / u.adur, 0.0, 1.0)
	for f in u.fires:
		if not f.done and k >= f.k:
			f.done = true
			(f.f as Callable).call()
	var off := Vector3.ZERO
	match u.anim:
		"slash":   # 내려베기 (검객은 번갈아 가로베기)
			var horiz: bool = u.key == "swordsman" and u.combo % 2 == 1
			if k < 0.35:
				var q := ease(k / 0.35, 0.5)
				if horiz:
					p.ar = lerpf(br.x, 95.0, q); p.wr = lerpf(br.y, -15.0, q); p.spin = 1.0 * q
				else:
					p.ar = lerpf(br.x, 205.0, q); p.wr = lerpf(br.y, 15.0, q); p.spin = 0.3 * q
				off.x = -0.08 * q; p.lean = -0.1 * q
			elif k < 0.55:
				var q := (k - 0.35) / 0.2
				var e := ease(q, 0.4)
				if horiz:
					p.ar = 95.0; p.wr = lerpf(-15.0, 10.0, e); p.spin = lerpf(1.0, -1.1, e)
				else:
					p.ar = lerpf(205.0, 45.0, e); p.wr = lerpf(15.0, 45.0, e); p.spin = lerpf(0.3, -0.25, e)
				off.x = lerpf(-0.08, 0.32, q); p.lean = 0.22; p.mouth = 0.7; p.lr = 28.0; p.ll = -22.0
			else:
				var q := (k - 0.55) / 0.45
				if horiz:
					p.ar = lerpf(95.0, br.x, ease(q, -2.0)); p.wr = lerpf(10.0, br.y, q); p.spin = -1.1 * (1.0 - ease(q, 0.5))
				else:
					p.ar = lerpf(45.0, br.x, ease(q, -2.0)); p.wr = lerpf(45.0, br.y, q); p.spin = -0.25 * (1.0 - q)
				off.x = 0.32 * (1.0 - q); p.lean = 0.22 * (1.0 - q); p.lr = 28.0 * (1.0 - q); p.ll = -22.0 * (1.0 - q)
		"slam":    # 점프해서 내려찍기
			if k < 0.4:
				var q := k / 0.4
				off.y = 0.55 * sin(q * PI * 0.5); p.ar = lerpf(br.x, 205.0, q); p.wr = lerpf(br.y, 40.0, q)
				p.sx = 0.92; p.sy = 1.08; p.lean = -0.15 * q; p.lr = -20.0 * q; p.ll = 25.0 * q
			elif k < 0.52:
				var q := (k - 0.4) / 0.12
				off.y = lerpf(0.55, 0.0, q * q); off.x = 0.35 * q; p.ar = lerpf(205.0, 70.0, q); p.wr = lerpf(40.0, 60.0, q)
				p.lean = 0.32; p.mouth = 0.9
			else:
				var q := (k - 0.52) / 0.48
				off.x = 0.35 * (1.0 - q); p.ar = lerpf(70.0, br.x, ease(q, -2.0)); p.wr = lerpf(60.0, br.y, q)
				p.sx = lerpf(1.22, 1.0, ease(q, 0.4)); p.sy = lerpf(0.8, 1.0, ease(q, 0.4)); p.lean = 0.32 * (1.0 - q)
				p.mouth = 0.9 * (1.0 - q)
		"stab":    # 쌍검 3연속 찌르기 (좌우 번갈아)
			if k < 0.85:
				var n := k / 0.85 * 3.0
				var ph := fmod(n, 1.0)
				var th := sin(ph * PI)
				if int(n) % 2 == 0:
					p.ar = lerpf(br.x, 98.0, th); p.wr = lerpf(br.y, -8.0, th); p.spin = -0.35 * th
				else:
					p.al = lerpf(bl.x, 98.0, th); p.wl = lerpf(bl.y, -8.0, th); p.spin = 0.35 * th
				off.x = 0.28 * th; p.lean = 0.18 * th; p.mouth = 0.5 * th; p.lr = 20.0 * th; p.ll = -15.0 * th
		"shoot":   # 활 당기기 → 발사 반동
			if k < 0.45:
				var q := ease(k / 0.45, 0.5)
				p.al = lerpf(bl.x, 92.0, q); p.wl = 0.0; p.ar = lerpf(br.x, 95.0, q); p.wr = 0.0
				off.x = -0.06 * q; p.lean = -0.06 * q; p.arrow = true; p.spin = 0.25 * q
			elif k < 0.6:
				var q := (k - 0.45) / 0.15
				p.al = 92.0; p.wl = 0.0; p.ar = lerpf(95.0, 50.0, q); p.wr = 0.0; off.x = lerpf(-0.06, -0.16, q); p.lean = -0.1; p.spin = 0.25
				p.mouth = 0.4
			else:
				var q := (k - 0.6) / 0.4
				p.al = lerpf(92.0, bl.x, q); p.ar = lerpf(50.0, br.x, q); off.x = -0.16 * (1.0 - q); p.spin = 0.25 * (1.0 - q)
		"cast":    # 지팡이 들어 올렸다가 앞으로 내뻗음
			if k < 0.4:
				var q := ease(k / 0.4, 0.5)
				p.ar = lerpf(br.x, 165.0, q); p.wr = lerpf(br.y, 120.0, q); off.y = 0.08 * q; p.sy = 1.0 + 0.05 * q; p.head = -8.0 * q
			elif k < 0.55:
				var q := (k - 0.4) / 0.15
				p.ar = lerpf(165.0, 100.0, q); p.wr = lerpf(120.0, 60.0, q); off.x = 0.14 * q; off.y = 0.08; p.lean = 0.14; p.mouth = 0.6
			else:
				var q := (k - 0.55) / 0.45
				p.ar = lerpf(100.0, br.x, q); p.wr = lerpf(60.0, br.y, q); off.x = 0.14 * (1.0 - q); off.y = 0.08 * (1.0 - q)
				p.lean = 0.14 * (1.0 - q)
		"leap":    # 광전사 스킬: 도약 → 공중제비 → 내려찍기
			if k < 0.15:
				var q := k / 0.15
				p.sx = 1.0 + 0.15 * q; p.sy = 1.0 - 0.2 * q; p.ar = lerpf(br.x, 160.0, q); p.wr = lerpf(br.y, 60.0, q); p.lr = 30.0 * q; p.ll = -30.0 * q
			elif k < 0.62:
				var q := (k - 0.15) / 0.47
				u.pos = (u.from as Vector3).lerp(u.to, q)
				off.y = 2.2 * sin(q * PI); p.lean = TAU * ease(q, 0.8); p.ar = 205.0; p.wr = 40.0; p.sy = 1.05; p.mouth = 0.6
				p.lr = -40.0; p.ll = 50.0
			elif k < 0.72:
				p.ar = 70.0; p.wr = 70.0; p.sx = 1.25; p.sy = 0.78; u.pos = u.to; p.lean = 0.35; p.mouth = 0.9; p.lr = 35.0; p.ll = -35.0
			else:
				var q := (k - 0.72) / 0.28
				p.ar = lerpf(70.0, br.x, q); p.wr = lerpf(70.0, br.y, q); p.sx = lerpf(1.25, 1.0, q); p.sy = lerpf(0.78, 1.0, q)
				p.lean = 0.35 * (1.0 - q)
		"dash":    # 검객 스킬: 무리 관통 돌진 → 돌아서 연속 베기 → 귀환
			if k < 0.15:
				var q := k / 0.15
				off.x = -0.15 * q; p.sy = 0.9; p.sx = 1.1; p.ar = lerpf(br.x, 95.0, q); p.wr = lerpf(br.y, -80.0, q); p.spin = 0.6 * q; p.lean = 0.3
			elif k < 0.3:
				var q := (k - 0.15) / 0.15
				u.pos = (u.from as Vector3).lerp(u.to, ease(q, 0.3)); p.ar = 95.0; p.wr = 10.0; p.spin = lerpf(0.6, -0.9, q); p.lean = 0.45
				p.mouth = 0.8; p.lr = 45.0; p.ll = -45.0
			elif k < 0.75:
				u.face = -(u.dir as Vector3)
				var ph := fmod((k - 0.3) / 0.45 * 3.0, 1.0)
				p.ar = lerpf(210.0, 40.0, ease(ph, 0.4)); p.wr = lerpf(10.0, 50.0, ph); p.spin = lerpf(0.4, -0.4, ph); p.lean = 0.2; p.mouth = 0.6
			else:
				var q := (k - 0.75) / 0.25
				u.face = u.dir
				u.pos = (u.to as Vector3).lerp(u.from, ease(q, 0.4)); p.lean = 0.3 * (1.0 - q); p.lr = 30.0 * (1.0 - q); p.ll = -30.0 * (1.0 - q)
		"blink":   # 도적 스킬: 사라졌다가 대상 주변 적 곁에 차례로 나타나 벤다 (각인 단계가 오르면 타격 수 증가)
			var hits: Array = u.hits
			var n := hits.size()
			var last: float = hits.back() if n > 0 else 0.8
			if k < 0.18 or n == 0:
				var ph := clampf(k / 0.18, 0, 1)
				u.vis = 1.0 - ph; p.sy = 1.0 + 0.3 * ph; p.sx = 1.0 - 0.4 * ph
			elif k < last + 0.08:
				var j := 0
				for i in n:
					if k >= float(hits[i]) - 0.07:
						j = i
				var ph := clampf((k - (float(hits[j]) - 0.07)) / 0.14, 0, 1)
				var mp: Vector3 = _aim_pos(u, j)
				var a: float = float(j) * 2.4 + u.phase
				u.pos = mp + Vector3(cos(a), 0, sin(a)) * 0.95
				u.face = _flat_dir(mp - u.pos)
				u.vis = clampf(ph * 5.0, 0, 1) * clampf((1.0 - ph) * 5.0, 0, 1)
				var th := sin(ph * PI)
				p.ar = lerpf(br.x, 100.0, th); p.wr = lerpf(br.y, -10.0, th); p.al = lerpf(bl.x, 70.0, th); p.wl = 20.0
				off.x = 0.3 * th; p.lean = 0.25 * th; p.spin = -0.5 * th; p.mouth = 0.6
			else:
				var ph := clampf((k - last - 0.08) / maxf(0.01, 1.0 - last - 0.08), 0, 1)
				u.face = u.dir
				u.pos = u.from
				u.vis = ph; p.sy = 1.3 - 0.3 * ph; p.sx = 0.6 + 0.4 * ph
			p.vis = u.vis
		"volley":  # 궁수 스킬: 뒤로 공중제비 → 하늘로 화살비 → 정면 관통 화살
			if k < 0.4:
				var q := k / 0.4
				off.x = -0.6 * q; off.y = 0.9 * sin(q * PI); p.lean = -TAU * ease(q, 0.7); p.al = lerpf(bl.x, 150.0, q); p.wl = 0.0
				p.lr = 40.0; p.ll = -30.0
			elif k < 0.7:
				var q := (k - 0.4) / 0.3
				off.x = -0.6; p.al = lerpf(150.0, 92.0, q); p.wl = 0.0; p.ar = 95.0; p.wr = 0.0; p.arrow = q < 0.75; p.spin = 0.25; p.mouth = 0.5
			else:
				var q := (k - 0.7) / 0.3
				off.x = -0.6 * (1.0 - q); p.al = lerpf(92.0, bl.x, q); p.ar = lerpf(60.0, br.x, q)
		"big_cast", "heal_cast":  # 공중 부양 + 지팡이 높이
			var lift := sin(clampf(k / 0.25, 0, 1) * PI * 0.5) * (1.0 - clampf((k - 0.8) / 0.2, 0, 1))
			off.y = 0.42 * lift + sin(u.at * 10.0) * 0.03 * lift
			p.ar = lerpf(br.x, 165.0, lift) + (sin(u.at * 18.0) * 6.0 if k > 0.3 and k < 0.8 else 0.0)
			p.wr = lerpf(br.y, 15.0, lift)
			p.al = lerpf(bl.x, 125.0, lift); p.wl = 0.0
			p.lr = 18.0 * lift; p.ll = -12.0 * lift; p.head = -12.0 * lift; p.mouth = 0.5 * lift
			p.sy = 1.0 + 0.04 * lift
		"guard":   # 수호기사 스킬: 웅크렸다 일어서며 검을 치켜들고 방벽
			if k < 0.3:
				var q := k / 0.3
				p.sx = 1.0 + 0.15 * q; p.sy = 1.0 - 0.15 * q; p.ar = lerpf(br.x, 60.0, q); p.al = lerpf(bl.x, 90.0, q); p.wl = 0.0
				p.lr = 25.0 * q; p.ll = -25.0 * q
			else:
				var q := clampf((k - 0.3) / 0.25, 0, 1)
				p.sx = lerpf(1.15, 1.0, q); p.sy = lerpf(0.85, 1.05, q); p.ar = lerpf(60.0, 178.0, ease(q, 0.4)); p.wr = lerpf(br.y, 2.0, q)
				p.al = 90.0; p.wl = 0.0; off.y = 0.12 * q; p.mouth = 0.7 * q; p.head = -10.0 * q
		"hurt":
			off.x = -0.18 * (1.0 - k); p.lean = -0.25 * (1.0 - k); p.ar = br.x + 25.0 * (1.0 - k); p.squint = true
	p.off = (p.off as Vector3) + off
	if u.at >= u.adur:
		u.anim = ""
		u.lock = false
		u.face = u.dir
		u.fires = []
		u.vis = 1.0
	return p



func _make_bubble(m: Model3D) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 1.0
	sm.height = 2.0
	sm.radial_segments = 20
	sm.rings = 10
	mi.mesh = sm
	var mat := ShaderMaterial.new()
	mat.shader = load("res://assets/shaders/fx_fresnel.gdshader")
	mat.set_shader_parameter("noise", load("res://assets/art3d/noise.png"))
	mat.set_shader_parameter("color", Color(0.45, 0.75, 1.0, 0.8))
	mat.set_shader_parameter("mode", 0)
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.position = Vector3(0, 0.85, 0)
	mi.scale = Vector3(0.95, 1.0, 0.95)
	mi.visible = false
	m.add_child(mi)
	return mi


## 희귀 이상: 발밑 빛 원, 전설 이상: 반짝이 입자
func _set_aura(u: Dictionary) -> void:
	var m: Model3D = u.model
	if u.aura != null:
		(u.aura as Node).queue_free()
		u.aura = null
	if u.sparkle != null:
		(u.sparkle as Node).queue_free()
		u.sparkle = null
	if u.rar < GC.Rar.RARE:
		return
	var c: Color = GC.RARITY_COLORS[u.rar]
	var mi := MeshInstance3D.new()
	var q := QuadMesh.new()
	q.size = Vector2(1.5, 1.5)
	mi.mesh = q
	var mat := ShaderMaterial.new()
	mat.shader = load("res://assets/shaders/fx_add.gdshader")
	mat.set_shader_parameter("tex", FxKit.glow(128, 1.2))
	mat.set_shader_parameter("billboard", false)
	mat.set_shader_parameter("color", Color(c, 0.55 + 0.12 * u.rar))
	mi.material_override = mat
	mi.rotation.x = -PI / 2
	mi.position.y = 0.03
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	m.add_child(mi)
	u.aura = mi
	if u.rar >= GC.Rar.LEGEND:
		var p := CPUParticles3D.new()
		p.amount = 14
		p.lifetime = 1.2
		p.emission_shape = CPUParticles3D.EMISSION_SHAPE_RING
		p.emission_ring_axis = Vector3.UP
		p.emission_ring_radius = 0.55
		p.emission_ring_inner_radius = 0.3
		p.emission_ring_height = 0.0
		p.direction = Vector3.UP
		p.spread = 10.0
		p.gravity = Vector3(0, 0.8, 0)
		p.initial_velocity_min = 0.4
		p.initial_velocity_max = 0.9
		var qm := QuadMesh.new()
		qm.size = Vector2(0.1, 0.1)
		p.mesh = qm
		var pm := StandardMaterial3D.new()
		pm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		pm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		pm.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
		pm.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
		pm.vertex_color_use_as_albedo = true
		pm.albedo_texture = FxKit.dot()
		pm.disable_fog = true
		p.material_override = pm
		var g := Gradient.new()
		g.offsets = PackedFloat32Array([0.0, 0.3, 1.0])
		g.colors = PackedColorArray([Color(c.lightened(0.5), 0.0), Color(c.lightened(0.4), 1.0), Color(c, 0.0)])
		p.color_ramp = g
		p.position.y = 0.1
		m.add_child(p)
		u.sparkle = p



# ═══════════════════ 몹·보스 ═══════════════════
func _sync_mobs() -> void:
	var seen := {}
	for cm in session.battle.mobs:
		seen[cm.id] = true
		var u = mv.get(cm.id)
		if u == null:
			if cm.alive:
				mv[cm.id] = _make_mob(cm)
			continue
		if u.alive and not cm.alive:
			_kill_mob(u, cm.boss)   # 처치 이벤트를 놓친 경우
	for id in mv.keys():
		var u: Dictionary = mv[id]
		if u.alive and not seen.has(id):   # 레이드 종료·보스 재도전 등으로 사라짐 → 조용히 줄어들며 없어진다
			u.alive = false
			u.fade = true
			u.die_t = 0.35


func _make_mob(cm: Dictionary) -> Dictionary:
	var b := session.battle
	var md := b.map_def()
	var kind: String
	var sc := 1.0
	var tint := Color.WHITE
	if cm.boss:
		kind = "boss_raid" if b.mode == BattleSystem.Mode.RAID else String(md.get("boss", "boss_stage"))
		sc = BOSS_SCALE.get(kind, 1.8)
		if b.mode == BattleSystem.Mode.RAID:
			tint = Color(1.0, 0.85, 1.0)
	else:
		var kinds: Array = md.get("mobs", GENERIC_MOBS)
		kind = kinds[clampi(int(cm.kind), 0, kinds.size() - 1)]
		sc = randf_range(0.92, 1.08)
		if kind in GENERIC_MOBS:
			tint = BIOME_TINT.get(biome_key, Color.WHITE)
	var model := CharModels.mob(kind)
	units.add_child(model)
	model.scale = Vector3.ONE * sc * 0.2
	model.set_tint(tint)
	var p := _v3(cm.pos)
	model.position = p
	model.rotation.y = _yaw_for(_v3(cm.face))
	var u := {"model": model, "id": cm.id, "kind": kind, "boss": cm.boss, "pos": p, "alive": true, "hit_t": 0.0, "flash_t": 0.0,
		"atk_t": 0.0, "atk_dur": 0.7, "atk_wind": 0.4, "cast_t": 0.0, "die_t": 0.0, "vel": Vector3.ZERO, "spin": Vector3.ZERO,
		"phase": randf() * TAU, "kb": Vector3.ZERO, "sc": sc, "h": model.height * sc, "spawn_t": 0.35, "fade": false, "boom": 0}
	if not cm.boss and b.mode == BattleSystem.Mode.FIELD and fx.busy() < 120:
		# 일반 몹이 생겨나는 자리: 보랏빛 바닥 고리 + 빛 + 흙먼지 (영웅 둘레에서 끊임없이 다시 생김)
		fx.ring(p, Color(0.62, 0.42, 1.0), 0.45, 0.3, 1.6)
		fx.glow(p + Vector3(0, 0.3, 0), Color(0.55, 0.4, 1.0), 0.3, 0.5, 1.3)
		if fx.busy() < 90:
			fx.burst(p + Vector3(0, 0.2, 0), Color(0.75, 0.68, 0.6), 5, 2.2, 3.0, 0.6)
	if cm.boss:
		u.spawn_t = 0.8
		fx.decal("fx_magic_circle", p, Color(1, 0.3, 0.3), 1.2, 1.5, 5.0, 1.2)
		fx.ring(p, Color(1, 0.35, 0.3), 0.7, 1.0, 7.0)
		fx.burst(p + Vector3(0, 0.6, 0), Color(0.35, 0.2, 0.3), 40, 6.0, 4.0, 1.6)
		stage.kick(0.3, 0.6, p + Vector3(0, 1.0, 0))
	else:
		fx.burst(p + Vector3(0, 0.25, 0), Color(0.9, 0.85, 0.7), 8, 2.2, 6.0, 0.9)
	return u


func _mob_center(m: Dictionary) -> Vector3:
	return (m.pos as Vector3) + Vector3(0, m.h * 0.5, 0)


func _kill_mob(m: Dictionary, big: bool) -> void:
	if not m.alive:
		return
	m.alive = false
	m.flash_t = 0.07
	var c := _mob_center(m)
	if big:   # 보스: 뒤로 쓰러지며 연쇄 폭발
		m.die_t = 1.8
		for i in 4:
			_after(0.25 + i * 0.32, _boss_boom.bind(m, i))
	else:
		m.die_t = 0.6
		var away := _flat_dir((m.pos as Vector3) - _leader_pos())
		m.vel = away * randf_range(3.5, 5.5) + Vector3(0, randf_range(6.5, 8.5), 0)
		m.spin = Vector3(randf_range(-6, 6), randf_range(-8, 8), randf_range(-12, -6))
	fx.glow(c, Color(1, 0.85, 0.5), 0.3, 0.8, 2.6 if not big else 5.0)
	fx.burst(c, Color(1, 0.75, 0.35), 16 if not big else 48, 5.5 if not big else 8.0)
	fx.sprite(Art.tex("fx_star4"), c, 0.35, 0.6, 2.2, Color(1, 0.95, 0.8))
	for i in (2 if not big else 10):
		fx.coin(c, Vector3(randf_range(-1.6, 1.6), randf_range(4.5, 6.5), randf_range(-1.2, 1.4)))


func _boss_boom(m: Dictionary, i: int) -> void:
	if not is_instance_valid(m.model):
		return
	var c := _mob_center(m) + Vector3(randf_range(-0.8, 0.8), randf_range(-0.3, 0.6), randf_range(-0.5, 0.5))
	fx.sprite(Art.tex("fx_explosion"), c, 0.5, 1.0, 3.6 + i * 0.4, Color.WHITE)
	fx.burst(c, Color(1, 0.55, 0.2), 30, 7.0)
	stage.kick(0.22 + i * 0.05)
	if i == 3:
		_ground_wave(m.pos, Color(1, 0.7, 0.3), 2.4)
		flash_screen(Color(1, 0.85, 0.55), 0.45)
		hitstop = 0.12


func _hit_mob(m, strong: bool, src) -> void:
	if m == null or not m.alive:
		return
	m.hit_t = 0.12
	var from: Vector3 = src.pos if src != null else _leader_pos()
	m.kb = _flat_dir((m.pos as Vector3) - from) * (0.35 if strong else 0.16) * (0.35 if m.boss else 1.0)
	if strong:
		m.flash_t = 0.05


func _update_mobs(dt: float) -> void:
	var core := {}
	for cm in session.battle.mobs:
		core[cm.id] = cm
	var adt := dt * (0.08 if hitstop > 0 else 1.0)
	for id in mv.keys():
		var m: Dictionary = mv[id]
		var md: Model3D = m.model
		if not m.alive:
			m.die_t -= dt
			m.flash_t -= dt
			if m.fade:
				md.scale = Vector3.ONE * maxf(0.001, m.sc * clampf(m.die_t / 0.35, 0.0, 1.0))
			elif m.boss:
				var q := 1.0 - clampf(m.die_t / 1.8, 0, 1)
				md.apply({"lean": -1.3 * ease(clampf(q / 0.5, 0, 1), 0.5), "off": Vector3(0, -0.3 * q, 0), "squint": true, "mouth": 1.0,
					"ar": 150.0, "al": 140.0}, dt)
				md.scale = Vector3.ONE * maxf(0.001, m.sc * (1.0 - clampf((q - 0.8) / 0.2, 0, 1)))
				md.set_flash(0.5 if fmod(m.die_t, 0.2) < 0.1 else 0.1)
			else:
				m.vel.y -= 16.0 * dt
				m.pos += m.vel * dt
				md.position = m.pos
				md.rotation += (m.spin as Vector3) * dt
				md.scale = Vector3.ONE * maxf(0.001, m.sc * clampf(m.die_t / 0.4, 0.0, 1.0))
				md.set_flash(0.6 if m.flash_t > 0 else 0.0)
				md.apply({"squint": true, "mouth": 0.8}, dt)
			if m.die_t <= 0:
				md.queue_free()
				mv.erase(id)
			continue
		var cm = core.get(id)
		if cm == null:
			continue
		m.hit_t -= adt
		m.flash_t -= adt
		m.atk_t -= adt
		m.cast_t -= adt
		m.spawn_t -= dt
		m.kb = (m.kb as Vector3).move_toward(Vector3.ZERO, adt * 2.6)
		m.pos = (m.pos as Vector3).lerp(_v3(cm.pos), 1.0 - exp(-dt * 14.0))
		var walking: bool = (cm.vel as Vector2).length() > 0.2
		var p := _mob_pose(m, md, clock + m.phase, walking)
		if m.atk_t > 0:   # 공격: 움츠렸다가(예고) 덤벼들기
			var k: float = 1.0 - m.atk_t / m.atk_dur
			var w: float = m.atk_wind / m.atk_dur
			var reach := 0.8 if m.boss else 0.6
			if k < w:
				var q := k / w
				p.off = (p.off as Vector3) + Vector3(-0.12 * q, 0.05 * q, 0)
				p.lean = p.get("lean", 0.0) - 0.2 * q
				if md.humanoid:
					p.ar = lerpf(30.0, 175.0, ease(q, 0.6))
					p.al = lerpf(20.0, 120.0, ease(q, 0.6)) if m.boss else p.get("al", 20.0)
			else:
				var q := (k - w) / maxf(0.01, 1.0 - w)
				var lunge := sin(clampf(q * 1.6, 0, 1) * PI * 0.5) * (1.0 - clampf((q - 0.5) / 0.5, 0, 1))
				p.off = (p.off as Vector3) + Vector3(lunge * reach, lunge * 0.1, 0)
				p.lean = p.get("lean", 0.0) + lunge * 0.32
				p.mouth = 0.8
				if md.humanoid:
					p.ar = lerpf(175.0, 40.0, clampf(q * 2.0, 0, 1))
					if m.boss:
						p.al = lerpf(120.0, 30.0, clampf(q * 2.0, 0, 1))
		if m.cast_t > 0:   # 보스 장판 시전: 팔을 치켜들고 떨린다
			var q2 := clampf(m.cast_t / 0.6, 0, 1)
			p.off = (p.off as Vector3) + Vector3(randf_range(-0.03, 0.03), 0.1 * (1.0 - q2), randf_range(-0.03, 0.03))
			p.mouth = 1.0
			p.lean = -0.18
			if md.humanoid:
				p.ar = 170.0
				p.al = 160.0
			elif md.extra.has("tail"):
				(md.extra["tail"] as Node3D).rotation.z = 0.5
		var sp := 1.0
		if m.spawn_t > 0:
			var q3: float = 1.0 - m.spawn_t / (0.8 if m.boss else 0.35)
			sp = ease(clampf(q3, 0, 1), 0.4) * (1.0 + 0.15 * sin(clampf(q3, 0, 1) * PI))
		md.scale = Vector3.ONE * m.sc * maxf(0.05, sp)
		md.position = (m.pos as Vector3) + (m.kb as Vector3)
		md.rotation.y = lerp_angle(md.rotation.y, _yaw_for(_v3(cm.face)), clampf(dt * 9.0, 0, 1))
		md.apply(p, adt)
		if m.flash_t > 0:
			md.set_flash(0.35 if m.boss else 0.65)
		elif m.hit_t > 0:
			md.set_flash(0.18 if m.boss else 0.3, Color(1, 0.3, 0.25))
		elif m.cast_t > 0:
			md.set_flash(0.25 + 0.2 * sin(clock * 30.0), Color(1, 0.2, 0.15))
		else:
			md.set_flash(0.0)


func _mob_pose(m: Dictionary, md: Model3D, t: float, walking: bool) -> Dictionary:
	var p := {"off": Vector3.ZERO}
	var spd := 1.6 if walking else 1.0
	match m.kind:
		"mon_slime":
			var hop := absf(sin(t * 4.0 * spd))
			p.off = Vector3(0, hop * 0.2, 0)
			p.sy = 1.0 - (1.0 - hop) * 0.14 + hop * 0.06
			p.sx = 1.0 + (1.0 - hop) * 0.12
		"mon_mushroom":
			var hop := absf(sin(t * 4.5 * spd))
			p.off = Vector3(0, hop * 0.14, 0)
			p.sy = 1.0 - (1.0 - hop) * 0.08
			p.sx = 1.0 + (1.0 - hop) * 0.06
			if md.extra.has("cap"):
				(md.extra["cap"] as Node3D).rotation.z = sin(t * 9.0) * 0.08
		"mon_bat":
			p.off = Vector3(0, sin(t * 3.0) * 0.12, 0)
			var fl := sin(t * 18.0)
			if md.extra.has("wing_r"):
				(md.extra["wing_r"] as Node3D).rotation.x = -0.35 - fl * 0.7
				(md.extra["wing_l"] as Node3D).rotation.x = 0.35 + fl * 0.7
		"mon_scorpion":
			p.off = Vector3(0, absf(sin(t * 7.0 * spd)) * 0.03, 0)
			if md.extra.has("tail"):
				(md.extra["tail"] as Node3D).rotation.z = sin(t * 2.5) * 0.18
		"mon_imp":
			p.off = Vector3(0, sin(t * 2.5) * 0.1 + 0.05, 0)
			p.sy = 1.0 + sin(t * 9.0) * 0.05
			p.sx = 1.0 - sin(t * 9.0) * 0.03
		"mon_wisp":
			p.off = Vector3(0, sin(t * 2.0) * 0.15 + 0.1, 0)
			p.lean = sin(t * 1.5) * 0.12
		_:   # 사람형 (고블린·설인·보스)
			var g := t * (7.0 if walking else 3.0)
			p.off = Vector3(0, absf(sin(g)) * (0.06 if walking else 0.025), 0)
			p.ar = 25.0 + sin(g) * (25.0 if walking else 8.0)
			p.al = 20.0 - sin(g) * (25.0 if walking else 8.0)
			p.lr = sin(g) * (30.0 if walking else 0.0)
			p.ll = -sin(g) * (30.0 if walking else 0.0)
			p.sy = 1.0 + sin(t * 2.2) * 0.02
			if m.boss:
				p.head = sin(t * 1.3) * 4.0
			if md.extra.has("wing_r"):
				var fl := sin(t * 3.0)
				(md.extra["wing_r"] as Node3D).rotation.x = -0.85 - fl * 0.18
				(md.extra["wing_l"] as Node3D).rotation.x = 0.85 + fl * 0.18
	return p



# ═══════════════════ 보스 장판 ═══════════════════
## Core의 장판 목록과 맞춘다 (진행도 = 예고 시간 경과 비율). 폭발 연출은 BLAST 이벤트에서.
func _update_teles() -> void:
	var live := {}
	for tl in session.battle.teles:
		live[tl.id] = true
		if not tv.has(tl.id):
			_make_tele(tl)
		var v: Dictionary = tv[tl.id]
		(v.mat as ShaderMaterial).set_shader_parameter("progress", clampf(1.0 - tl.t / maxf(0.01, tl.dur), 0.0, 1.0))
	for id in tv.keys():
		if not live.has(id):
			(tv[id].node as Node).queue_free()
			tv.erase(id)


func _make_tele(tl: Dictionary) -> void:
	var mi := MeshInstance3D.new()
	mi.mesh = _tele_mesh
	var mat := ShaderMaterial.new()
	mat.shader = _tele_shader
	mat.set_shader_parameter("seed", randf() * 10.0)
	var region: int = GC.map_def(session.battle.map_id).region
	var c := Color(1.0, 0.22, 0.14) if session.battle.mode == BattleSystem.Mode.RAID or region != 4 else Color(1.0, 0.25, 0.55)
	mat.set_shader_parameter("color", c)
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.rotation.x = -PI / 2
	mi.scale = Vector3.ONE * float(tl.r)
	mi.position = _v3(tl.pos) + Vector3(0, 0.05 + 0.002 * (tv.size() % 5), 0)
	stage.add_child(mi)
	tv[tl.id] = {"node": mi, "mat": mat}


func _blast_color() -> Color:
	if session.battle.mode == BattleSystem.Mode.RAID:
		return Color(0.85, 0.45, 1.0)
	return BLAST_COLOR[GC.map_def(session.battle.map_id).region]


# ═══════════════════ 이벤트 ═══════════════════
func _drain(events: Array) -> void:
	if events.is_empty():
		return
	var list := events.duplicate()
	events.clear()
	for e in list:
		_handle(e)


func _handle(e: Dictionary) -> void:
	match int(e.t):
		BattleSystem.Ev.ATK:
			_on_atk(e)
		BattleSystem.Ev.ATK_CANCEL:
			var u = _hu(e.h)
			if u != null and not (u.anim in BIG_ANIMS):
				_reset_anim(u)
		BattleSystem.Ev.HIT:
			_on_hit(e)
		BattleSystem.Ev.KILL:
			var m = _mu(e.id)
			if m != null:
				var c := _mob_center(m)
				_kill_mob(m, e.boss)
				if e.boss:
					text3(c + Vector3(0, 0.9, 0), "+%s G" % Fmt.num(e.v), Color(1, 0.85, 0.25), 34, 1.3)
					text3(c + Vector3(0, 0.3, 0), "+%s EXP" % Fmt.num(e.get("x", 0.0)), Color(0.55, 0.9, 1.0), 26, 1.3)
				else:
					_on_field_kill(c, float(e.v), float(e.get("x", 0.0)))
		BattleSystem.Ev.SPLASH:
			_on_splash(e)
		BattleSystem.Ev.LEVEL_UP:
			_on_level_up(e)
		BattleSystem.Ev.BLINK:
			_on_blink(e)
		BattleSystem.Ev.MOB_UP:
			_feed("일반맵 몹 +1 → %d마리" % int(e.n), Color(0.6, 1.0, 0.7))
		BattleSystem.Ev.RATE_RECORD:
			show_banner("분당 골드 신기록!", "%s → %s / 분" % [Fmt.num(e.prev), Fmt.num(e.v)], Color(1, 0.82, 0.3))
			flash_screen(Color(1, 0.85, 0.4), 0.25)
		BattleSystem.Ev.MOB_ATK:
			var m2 = _mu(e.id)
			if m2 != null:
				m2.atk_wind = float(e.wind)
				m2.atk_dur = float(e.wind) + (0.45 if m2.boss else 0.3)
				m2.atk_t = m2.atk_dur
		BattleSystem.Ev.HERO_HIT:
			_on_hero_hit(e)
		BattleSystem.Ev.HEAL:
			var caster = _hu(e.h)
			if caster != null:
				_heal_fx(caster)
				text3(hero_head(caster) + Vector3(0, 0.7, 0), ("회복 +" + Fmt.num(e.v)) if e.v >= 1 else "회복", Color(0.45, 1, 0.5), 22, 1.1)
		BattleSystem.Ev.SHIELD:
			var g = _hu(e.h)
			if g != null:
				_guard_fx(g)
				text3(hero_head(g) + Vector3(0, 0.7, 0), "보호막 · 도발", Color(0.5, 0.8, 1), 22, 1.0)
		BattleSystem.Ev.SKILL:
			_on_skill(e)
		BattleSystem.Ev.HERO_DOWN:
			var d = _hu(e.h)
			if d != null:
				_reset_anim(d)
				fx.burst((d.pos as Vector3) + Vector3(0, 0.6, 0), Color(0.6, 0.6, 0.7), 16, 3.0)
				text3(hero_head(d), "쓰러짐", Color(0.75, 0.75, 0.85), 22, 1.0)
		BattleSystem.Ev.HERO_UP:
			var r = _hu(e.h)
			var ch = _core_hero(e.h)
			if r != null and ch != null:
				r.pos = _v3(ch.pos)
				fx.pillar(r.pos, Color(1, 0.95, 0.7), 0.6, 4.0, 0.9)
				fx.ring(r.pos, Color(1, 0.9, 0.6), 0.5, 0.5, 3.0)
				text3(hero_head(r), "부활!", Color(1, 0.95, 0.6), 22, 1.0)
		BattleSystem.Ev.TELE:
			var bm = _mu(e.boss)
			if bm != null and bm.cast_t <= 0:
				bm.cast_t = 0.6
				fx.glow(_mob_center(bm), Color(1, 0.3, 0.2), 0.6, 1.5, 4.5)
				fx.ring(bm.pos, Color(1, 0.3, 0.2), 0.5, 1.0, 5.0)
		BattleSystem.Ev.BLAST:
			_on_blast(e)
		BattleSystem.Ev.BOSS_SPAWN:
			_snap_heroes()
			for uid in hv:
				_reset_anim(hv[uid])
			if not e.raid:
				show_banner("⚠ WARNING ⚠", "%s 출현!" % session.battle.map_def().boss_name, Color(1, 0.25, 0.3))
				flash_screen(Color(1, 0.2, 0.2), 0.25)
		BattleSystem.Ev.BOSS_FAIL:
			add_text(Vector2(W / 2, 250), "도전 실패 (%s)" % e.reason, Color(1, 0.55, 0.4), 32, 1.8)
		BattleSystem.Ev.RETREAT:
			# 일반맵에서 연달아 쓰러져 한 단계 낮은 맵으로: 맵 이름 배너 대신 후퇴 배너 (뒤따르는 MAP_ENTER 배너는 생략)
			var to_md := GC.map_def(int(e.to))
			_retreat_to = int(e.to)
			show_banner("후퇴", "%d번 쓰러짐 → %s (몹 Lv.%d)" % [int(e.n), to_md.name, to_md.lv], Color(1, 0.6, 0.45))
		BattleSystem.Ev.MAP_ENTER:
			var md := GC.map_def(int(e.map))
			if md.kind == "boss":
				add_text(Vector2(W / 2, 200), md.name, Color(1, 0.7, 0.6), 30, 1.4)
			elif int(e.map) == _retreat_to:
				_retreat_to = -1   # 후퇴 배너가 이미 이 맵 이름을 보여 줌
			else:
				show_banner(md.name, "%s · 몹 Lv.%d" % [GC.BIOMES[md.region].name, md.lv], Color(0.55, 0.9, 1))
		BattleSystem.Ev.RAID_START:
			stage.kick(0.3)
			show_banner("RAID BATTLE", "레이드 Lv.%d · %d초 동안 최대 피해!" % [e.level, int(GC.RAID_DURATION)], Color(0.75, 0.45, 1))
			flash_screen(Color(0.7, 0.4, 1), 0.3)
		BattleSystem.Ev.RAID_END:
			var tier := RaidSystem.tier_for(float(e.v) / maxf(1.0, session.battle.raid_hp))
			show_banner("RAID CLEAR" if tier >= 0 else "RAID END", ("%d단계 달성!" % (tier + 1)) if tier >= 0 else "보상 단계 미달", Color(1, 0.8, 0.35))
		BattleSystem.Ev.DROP:
			_on_drop(e)
		BattleSystem.Ev.TOKEN:
			_feed("불씨 +%d" % e.v, Color(1, 0.6, 0.25))
		BattleSystem.Ev.STONE:
			_on_stone(e)
		BattleSystem.Ev.UNLOCK:
			var rg: int = e.region
			if rg < GC.BIOMES.size():
				show_banner("NEW AREA", "[%s] 지역이 열렸습니다!" % GC.BIOMES[rg].name, Color(0.5, 0.9, 1))
			else:
				show_banner("ALL CLEAR", "모든 지역을 정복했습니다!", Color(1, 0.85, 0.35))
			flash_screen(Color.WHITE, 0.5)
		BattleSystem.Ev.MOVE:
			var mu = _hu(e.h)
			var mc = _core_hero(e.h)
			if mu != null and mc != null and mu.anim != "leap":
				mu.pos = _v3(mc.pos)


func _on_hero_hit(e: Dictionary) -> void:
	var u = _hu(e.h)
	if u == null:
		return
	u.hit_t = 0.2
	if u.anim == "":
		_play(u, "hurt", 0.25)
	var hp: Vector3 = (u.pos as Vector3) + Vector3(0, 0.9, 0)
	fx.sprite(Art.tex("fx_hit"), hp, 0.2, 0.7, 1.2, Color(1, 0.5, 0.5))
	fx.burst(hp, Color(1, 0.4, 0.35), 8, 3.0)
	if e.v >= 1:
		text3(hero_head(u), "-" + Fmt.num(e.v), Color(1, 0.35, 0.35), 24 if e.id < 0 else 21, 0.8)
	elif e.absorbed > 0:
		text3(hero_head(u), "막음", Color(0.55, 0.85, 1), 20, 0.7)
	var bm = _mu(e.id)
	if e.id < 0 or (bm != null and bm.boss):
		stage.kick(0.14)


func _on_blast(e: Dictionary) -> void:
	var p := _v3(e.pos)
	var r: float = e.r
	var c := _blast_color()
	var s := r / 2.3
	fx.sprite(Art.tex("fx_explosion"), p + Vector3(0, 0.6, 0), 0.5, 1.4, 4.2 * s, Color.WHITE)
	fx.ring(p, c, 0.45, 0.6, r * 2.4)
	fx.ring(p, Color(1, 0.95, 0.85), 0.3, 0.4, r * 1.6)
	fx.burst(p + Vector3(0, 0.3, 0), c, 34, 7.0, 10.0, 1.5)
	fx.burst(p + Vector3(0, 0.1, 0), Color(0.55, 0.45, 0.4), 18, 4.0, 12.0, 1.6)
	stage.kick(0.24, 0.3, p)


func _on_drop(e: Dictionary) -> void:
	var rar: int = e.v
	var m = _mu(e.id)
	var p: Vector3 = m.pos if m != null else _leader_pos()
	var c: Color = GC.RARITY_COLORS[rar]
	fx.pillar(p, c, 0.32 + 0.08 * rar, 3.0 + rar * 0.7, 1.0 + 0.25 * rar)
	fx.glow(p + Vector3(0, 1.0, 0), c, 0.9, 1.0, 3.0 + rar)
	fx.burst(p + Vector3(0, 1.0, 0), c, 14 + rar * 8, 4.0 + rar)
	_feed("%s 장비 획득!" % GC.RARITY_NAMES[rar], c.lightened(0.2))
	if rar >= GC.Rar.EPIC:
		flash_screen(c, 0.12 + 0.05 * rar)


func _on_stone(e: Dictionary) -> void:
	var m = _mu(e.id)
	var p: Vector3 = m.pos if m != null else _leader_pos()
	var gold := Color(1, 0.78, 0.3)
	var violet := Color(0.75, 0.5, 1.0)
	fx.pillar(p, gold, 0.9, 7.0, 2.4)
	fx.pillar(p, violet, 0.5, 7.5, 2.6)
	fx.decal("fx_magic_circle", p, gold, 2.2, 2.0, 5.0, 1.5)
	fx.burst(p + Vector3(0, 1.2, 0), gold, 60, 7.0)
	fx.burst(p + Vector3(0, 1.2, 0), violet, 30, 5.0, -2.0)
	text3(p + Vector3(0, 3.0, 0), "✦ 스킬 각인석 ✦", gold.lightened(0.3), 32, 2.2)
	show_banner("스킬 각인석 획득!", "영웅 탭 → 스킬 각인에서 스킬을 강화하세요", gold)
	flash_screen(Color(1, 0.85, 0.5), 0.5)


# ═══════════════════ 대량 사냥 연출 ═══════════════════
## 일반 몹 처치: 보상 합산·연속 처치·다중 처치 집계.
## 처치가 시작되고 KILL_WINDOW초 동안 모인 처치를 한 번에 보여 준다 (한 번 휘두른 공격에 쓰러진 무리 = 한 묶음)
func _on_field_kill(c: Vector3, gold: float, xp: float) -> void:
	if _gain_t < 0.0:
		_gain_t = KILL_WINDOW
		_mk_n = 0
		_mk_sum = Vector3.ZERO
	_gain_gold += gold
	_gain_exp += xp
	_mk_n += 1
	_mk_sum += c
	streak += 1
	streak_t = STREAK_GAP
	streak_pop = 1.0
	if streak in STREAK_MILESTONES:
		# 오른쪽 연속 처치 숫자 바로 아래에 크게 (머리 위 처치 글자와 겹치지 않게)
		add_text(Vector2(W - 100, 290), "%d 연속!" % streak, Color(1, 0.8, 0.3), 34, 1.4)
		streak_pop = 2.0
		flash_screen(Color(1, 0.85, 0.5), 0.18)


func _update_kill_feedback(dt: float) -> void:
	_update_lv_label(dt)
	_update_feed(dt)
	if _gain_t >= 0.0:
		_gain_t -= dt
		if _gain_t < 0.0:
			gain_label.text = "+%s G" % Fmt.num(_gain_gold)
			gain_exp_label.text = "+%s EXP" % Fmt.num(_gain_exp) if _gain_exp > 0 else ""
			_gain_show = 1.0
			_gain_pop = 1.0
			if _mk_n >= 3:
				_show_multi(_mk_n, _mk_sum / float(_mk_n))
			_gain_gold = 0.0
			_gain_exp = 0.0
	var anchor := _head_anchor()
	_gain_show = maxf(0.0, _gain_show - dt)
	_gain_pop = maxf(0.0, _gain_pop - dt * 6.0)
	var ga := clampf(_gain_show / 0.3, 0.0, 1.0)
	var gs := 1.0 + 0.35 * _gain_pop
	gain_label.visible = ga > 0.0
	gain_exp_label.visible = ga > 0.0 and gain_exp_label.text != ""
	gain_label.position = anchor + Vector2(-240 + 4, -20)
	gain_label.scale = Vector2(gs, gs)
	gain_label.modulate.a = ga
	gain_exp_label.position = anchor + Vector2(14, -18)
	gain_exp_label.scale = Vector2(gs, gs)
	gain_exp_label.modulate.a = ga
	_multi_show = maxf(0.0, _multi_show - dt)
	_multi_pop = maxf(0.0, _multi_pop - dt * 5.0)
	multi_label.visible = _multi_show > 0.0
	multi_label.position = anchor + Vector2(-240, -36 - 25 - 10.0 * (1.0 - _multi_show))
	var ms := 1.0 + 0.45 * _multi_pop
	multi_label.scale = Vector2(ms, ms)
	multi_label.modulate.a = clampf(_multi_show / 0.25, 0.0, 1.0)
	streak_t -= dt
	if streak_t <= 0.0:
		streak = 0
	streak_pop = maxf(0.0, streak_pop - dt * 5.0)
	var show := streak >= 5 and session.battle.mode == BattleSystem.Mode.FIELD
	combo_label.visible = show
	if show:
		combo_label.text = "연속 처치\n%d" % streak
		var sc := 1.0 + 0.25 * streak_pop
		combo_label.scale = Vector2(sc, sc)
		combo_label.modulate.a = clampf(streak_t / 0.6, 0.0, 1.0)
		var hot := clampf(streak / 200.0, 0.0, 1.0)
		combo_label.label_settings.font_color = Color(1, 0.95, 0.7).lerp(Color(1, 0.45, 0.2), hot)


## 머리 위 고정 자리 (영웅을 따라다님). 위쪽 가이드 상자에 닿지 않게 하한을 둔다
func _head_anchor() -> Vector2:
	var a := scr(_leader_pos() + Vector3(0, 2.6, 0))
	a.y = maxf(a.y, TEXT_TOP_FIELD + 62.0)
	return a


func _build_feed() -> void:
	feed_box = VBoxContainer.new()
	feed_box.position = Vector2(14, 152)
	feed_box.add_theme_constant_override("separation", 0)
	feed_box.z_index = 812
	feed_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(feed_box)


## 왼쪽 획득 알림 한 줄 (최근 4줄, 2.6초 뒤 사라짐)
func _feed(text: String, c: Color) -> void:
	var l := Label.new()
	var ls := LabelSettings.new()
	ls.font = Art.font(true)
	ls.font_size = 20
	ls.outline_size = 7
	ls.outline_color = Color(0.05, 0.02, 0.08)
	ls.font_color = c
	l.label_settings = ls
	l.text = text
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	feed_box.add_child(l)
	feed.append({"label": l, "t": 0.0})
	while feed.size() > 4:
		feed.pop_front().label.queue_free()


func _update_feed(dt: float) -> void:
	for i in range(feed.size() - 1, -1, -1):
		var f: Dictionary = feed[i]
		f.t += dt
		var l: Label = f.label
		l.modulate.a = clampf((FEED_LIFE - float(f.t)) / 0.5, 0.0, 1.0)
		l.position.x = -40.0 * maxf(0.0, 1.0 - float(f.t) / 0.15)   # 왼쪽에서 살짝 밀려 들어옴
		if f.t >= FEED_LIFE:
			l.queue_free()
			feed.remove_at(i)


func _hud_label(size: int, color: Color, align: HorizontalAlignment, sz: Vector2) -> Label:
	var l := Label.new()
	l.horizontal_alignment = align
	l.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	l.size = sz
	l.pivot_offset = Vector2(sz.x if align == HORIZONTAL_ALIGNMENT_RIGHT else (0.0 if align == HORIZONTAL_ALIGNMENT_LEFT else sz.x / 2), sz.y / 2)
	l.z_index = 816
	var ls := LabelSettings.new()
	ls.font = Art.font(true)
	ls.font_size = size
	ls.outline_size = 8
	ls.outline_color = Color(0.05, 0.02, 0.08)
	ls.font_color = color
	l.label_settings = ls
	l.visible = false
	add_child(l)
	return l


## 한꺼번에 쓰러뜨린 수: 많을수록 크게, 8마리 이상은 순간 정지·번쩍임 (글자는 영웅 머리 위 고정 자리, 효과는 쓰러진 무리 가운데)
func _show_multi(n: int, at: Vector3) -> void:
	multi_label.label_settings.font_size = 28 if n < 5 else (34 if n < 8 else 38)
	multi_label.label_settings.font_color = Color(1, 0.95, 0.75) if n < 5 else (Color(1, 0.72, 0.3) if n < 8 else Color(1, 0.45, 0.25))
	multi_label.text = "%d 처치!" % n if n < 8 else "%d 처치! 싹쓸이!" % n
	_multi_show = 1.0
	_multi_pop = 1.0
	if n >= 5:
		stage.kick(0.08 + 0.01 * mini(n, 12))
	if n >= 8:
		hitstop = maxf(hitstop, 0.06)
		flash_screen(Color(1, 0.8, 0.5), 0.12)
		fx.ring(Vector3(at.x, 0.05, at.z), Color(1, 0.8, 0.4), 0.45, 1.0, 7.0)


## 기본 공격 범위 연출: 부채꼴(근접) = 바닥에 가까운 넓은 검기, 원(마법·광전사) = 폭발 원, 직선(궁수) = 관통 화살 자국
func _on_splash(e: Dictionary) -> void:
	# 일반맵은 한 번 휘두를 때 피해 숫자 1개만 (처치 글자·코인이 보상을 보여 주므로 숫자로 화면을 덮지 않게)
	_num_budget = 1 if session.battle.mode == BattleSystem.Mode.FIELD else 2
	var u = _hu(e.h)
	if u == null:
		return
	var gc: Color = ROLE_GLOW.get(u.key, Color(1, 0.8, 0.5))
	var r: float = e.r
	match String(e.shape):
		"arc":
			var dir := _flat_dir(_v3(e.at) - _v3(e.from))
			var yaw := atan2(-dir.z, dir.x)
			var bas := Basis(Vector3.UP, yaw) * Basis(Vector3(1, 0, 0), -PI / 2) * Basis(Vector3(0, 0, 1), -0.475)
			fx.swoosh((u.pos as Vector3) + Vector3(0, 0.45, 0), bas, r + 0.35, gc.lerp(Color.WHITE, 0.25), 0.24, 0.85)
			if int(e.n) >= 3 and fx.busy() < 150:
				fx.burst((u.pos as Vector3) + dir * (r * 0.6) + Vector3(0, 0.4, 0), gc, 10, 4.0, 6.0, 0.9)
		"circle":
			var p := _v3(e.at)
			var g := Vector3(p.x, 0.05, p.z)
			fx.ring(g, gc, 0.35, 0.6, r * 2.1)
			fx.ring(g, Color(1, 0.97, 0.85), 0.22, 0.4, r * 1.3)
			if u.key == "elementalist" or u.key == "berserker":
				fx.sprite(Art.tex("fx_explosion"), g + Vector3(0, 0.5, 0), 0.4, 0.8, r * 1.7, Color.WHITE)
			if fx.busy() < 150:
				fx.burst(g + Vector3(0, 0.3, 0), gc, 8 + 2 * int(e.n), 4.0, 8.0, 1.0)
		"line":
			var a := _v3(e.from) + Vector3(0, 1.0, 0)
			var b := _v3(e.to) + Vector3(0, 1.0, 0)
			for i in 5:
				var gl := fx.glow(a.lerp(b, (i + 1) / 6.0), gc, 0.22, 0.7, 0.25)
				gl.t = -i * 0.025


## 블링크: 출발점에 잔상·빛 조각, 두 점 사이 빛 줄, 도착점에 고리·번쩍임. 화면 위치는 바로 옮긴다
func _on_blink(e: Dictionary) -> void:
	var u = _hu(e.h)
	if u == null:
		return
	var a := _v3(e.from)
	var b := _v3(e.to)
	var c := Color(0.55, 0.85, 1.0)
	var m: Node3D = u.model
	# 잔상: 출발점과 경로 위 두 곳에 지금 자세를 남긴다 (출발점이 가장 오래 남음)
	for i in 3:
		m.position = a.lerp(b, i / 3.0)
		fx.ghost(m, c, 0.45 - i * 0.1)
	u.pos = b
	m.position = b
	fx.ring(Vector3(a.x, 0.05, a.z), c, 0.3, 0.5, 1.8)
	# 빛 꼬리: 출발점 쪽부터 사라진다
	var n := int(clampf(a.distance_to(b) * 2.2, 4.0, 12.0))
	for i in n:
		var gl := fx.glow(a.lerp(b, (i + 0.5) / n) + Vector3(0, 0.8, 0), c, 0.3, 1.0, 0.3)
		gl.t = -i * 0.015
	# 도착: 빛 기둥 + 바닥 고리 + 섬광
	fx.pillar(b, Color(0.7, 0.9, 1.0), 0.45, 2.6, 0.35)
	fx.ring(Vector3(b.x, 0.05, b.z), c, 0.4, 0.6, 2.8)
	fx.glow(b + Vector3(0, 0.9, 0), Color(0.9, 0.97, 1.0), 0.28, 1.2, 2.4)
	if fx.busy() < 160:
		fx.burst(a + Vector3(0, 0.9, 0), c, 12, 3.5, 3.0, 0.8)
		fx.burst(b + Vector3(0, 0.9, 0), c, 20, 5.5, 6.0, 0.9)


## 원정대 레벨업: 대표 영웅 발밑 빛 기둥 + 발밑 글자 하나 (짧은 사이에 여러 번 오르면 한 글자로 합침).
## 10의 배수 레벨을 넘으면 배너로 보너스를 알린다.
func _on_level_up(e: Dictionary) -> void:
	var lv: int = e.lv
	var n: int = e.n
	if _lv_t <= 0.0:
		_lv_n = 0
		var p := _leader_pos()
		fx.pillar(p, Color(1, 0.88, 0.45), 0.5, 4.0, 0.9)
		fx.ring(Vector3(p.x, 0.05, p.z), Color(1, 0.85, 0.4), 0.5, 0.7, 4.0)
		if fx.busy() < 150:
			fx.burst(p + Vector3(0, 1.0, 0), Color(1, 0.9, 0.5), 16, 4.5, -2.0)
	_lv_n += n
	_lv_t = LV_DUR
	_lv_pop = 1.0
	lv_label.text = ("LEVEL UP! ×%d" % _lv_n if _lv_n > 1 else "LEVEL UP!") + "\n원정대 Lv.%d" % lv
	var ten := (lv / 10) * 10
	if ten >= 10 and ten > lv - n:
		show_banner("원정대 Lv.%d" % lv, "모든 영웅 공격력·HP +%d%%" % roundi(HeroSystem.acc_bonus(session.s) * 100), Color(1, 0.85, 0.4))


func _update_lv_label(dt: float) -> void:
	if _lv_t <= 0.0:
		lv_label.visible = false
		return
	_lv_t -= dt
	_lv_pop = maxf(0.0, _lv_pop - dt * 4.0)
	var k := 1.0 - _lv_t / LV_DUR
	var at := scr(_leader_pos()) + Vector2(0, 58)
	lv_label.visible = true
	lv_label.position = at + Vector2(-200, -40 - 16.0 * k)
	var sc := 1.0 + 0.3 * _lv_pop
	lv_label.scale = Vector2(sc, sc)
	lv_label.modulate.a = 1.0 if k < 0.75 else maxf(0.0, (1.0 - k) / 0.25)


func _build_lv_label() -> void:
	lv_label = Label.new()
	lv_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	lv_label.size = Vector2(400, 80)
	lv_label.pivot_offset = Vector2(200, 40)
	lv_label.z_index = 818
	var ls := LabelSettings.new()
	ls.font = Art.font(true)
	ls.font_size = 26
	ls.line_spacing = -8
	ls.outline_size = 9
	ls.outline_color = Color(0.08, 0.04, 0.0)
	ls.font_color = Color(1, 0.88, 0.4)
	lv_label.label_settings = ls
	lv_label.visible = false
	add_child(lv_label)


func _build_combo() -> void:
	combo_label = Label.new()
	combo_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	combo_label.position = Vector2(W - 170, 128)
	combo_label.size = Vector2(160, 90)
	combo_label.pivot_offset = Vector2(80, 45)
	combo_label.z_index = 820
	var ls := LabelSettings.new()
	ls.font = Art.font(true)
	ls.font_size = 30
	ls.line_spacing = -6
	ls.outline_size = 9
	ls.outline_color = Color(0.05, 0.02, 0.08)
	ls.font_color = Color(1, 0.95, 0.7)
	combo_label.label_settings = ls
	combo_label.visible = false
	add_child(combo_label)


# ═══════════════════ 영웅 공격 ═══════════════════
## Core 공격 이벤트(ATK)에 맞춰 동작을 시작한다. 공격 준비 시간(wind)이 끝나는 순간 = 동작의 타격 프레임.
func _on_atk(e: Dictionary) -> void:
	var u = _hu(e.h)
	if u == null:
		return
	var m = _mu(e.id)
	var tp: Vector3 = m.pos if m != null else (u.pos as Vector3) + (u.dir as Vector3)
	u.dir = _flat_dir(tp - (u.pos as Vector3))
	u.face = u.dir
	if u.anim in BIG_ANIMS:
		return
	var wind: float = e.wind
	var travel: float = e.travel
	match u.key:
		"guardian", "swordsman":
			u.combo += 1
			_play(u, "slash", wind / 0.48, [[0.4, _swing_fx.bind(u)]])
		"berserker":
			_play(u, "slam", wind / 0.52, [[0.42, _swing_fx.bind(u)], [0.52, _slam_ground.bind(u, 0.8)]])
		"rogue":
			_play(u, "stab", wind / 0.75, [[0.15, _stab_fx.bind(e.id)], [0.45, _stab_fx.bind(e.id)]])
		"archer":
			_play(u, "shoot", wind / 0.48, [[0.48, _fire.bind(u, e.id, "arrow", travel)]])
		_:
			var kind := "orb_fire" if u.key == "elementalist" else ("orb_light" if u.key == "healer" else "orb_curse")
			_play(u, "cast", wind / 0.5, [[0.5, _fire.bind(u, e.id, kind, travel)]])


func _on_hit(e: Dictionary) -> void:
	var m = _mu(e.id)
	if m == null:
		return
	var src = _hu(e.h)
	var key: String = src.key if src != null else ""
	var crit: bool = e.crit
	var skill: bool = e.skill
	_hit_mob(m, crit or skill, src)
	var at := _mob_center(m) + Vector3(randf_range(-0.15, 0.15), randf_range(-0.15, 0.2), randf_range(-0.1, 0.1))
	var gc: Color = ROLE_GLOW.get(key, Color(1, 0.8, 0.5))
	var big := crit or skill
	if not skill and key in ["guardian", "swordsman", "berserker", "rogue"]:
		fx.sprite(Art.tex("fx_slash"), at, 0.2, 0.9, 1.4, gc.lerp(Color.WHITE, 0.4)).spin = randf_range(-0.5, 0.4)
	fx.sprite(Art.tex("fx_crit" if crit else "fx_hit"), at, 0.18, 0.9 if crit else 0.6, 1.8 if crit else 1.1, Color.WHITE)
	fx.glow(at, gc, 0.22, 0.6, 2.2 if big else 1.3)
	if fx.busy() < 140:
		fx.burst(at, gc.lerp(Color(1, 0.8, 0.4), 0.5), 12 if big else 6, 5.0 if big else 3.0, 6.0, 0.9)
	if big and not skill:
		fx.ring(at, Color(1, 0.7, 0.3), 0.3, 0.4, 2.2, false)
	if crit:
		hitstop = maxf(hitstop, 0.05)
		flash_screen(Color(1, 0.9, 0.7), 0.05)
		stage.kick(0.05)
	var col := Color(1, 0.6, 0.15) if crit else (Color(1, 0.95, 0.5) if skill else Color.WHITE)
	if not skill:
		_num_budget -= 1
		if _num_budget < 0:
			return
	var sp := scr(at) + Vector2(randf_range(-30, 30), -16 - randf_range(0, 30))
	if session.battle.mode == BattleSystem.Mode.FIELD:
		# 머리 위 처치·보상 글자 자리에 떨어지는 숫자는 옆으로 비켜 띄운다
		var hc := _head_anchor()
		if absf(sp.x - hc.x) < 120.0 and sp.y > hc.y - 80.0 and sp.y < hc.y + 40.0:
			sp.x = hc.x + (130.0 if sp.x >= hc.x else -130.0)
	add_text(sp, Fmt.num(e.v) + ("!" if crit else ""), col, 30 if skill else (28 if crit else 21), 0.8)


## 무기 궤적: 내려베기는 세로 호, 검객의 가로베기는 가로 호
func _swing_fx(u: Dictionary) -> void:
	var gc: Color = ROLE_GLOW.get(u.key, Color.WHITE)
	var fwd := _fwd(u)
	var bas := Basis(Vector3.UP, u.yaw)
	var center: Vector3 = (u.pos as Vector3) + fwd * 0.35 + Vector3(0, 1.0, 0)
	if u.key == "swordsman" and u.combo % 2 == 1:
		fx.swoosh(center + Vector3(0, -0.15, 0), bas * Basis(Vector3(1, 0, 0), -PI / 2 + 0.25), 1.15, gc, 0.2)
	else:
		fx.swoosh(center, bas * Basis(Vector3(1, 0, 0), -0.45), 1.25 if u.key == "berserker" else 1.05, gc, 0.22)


func _stab_fx(id) -> void:
	var m = _mu(id)
	if m == null or not m.alive:
		return
	var at := _mob_center(m) + Vector3(randf_range(-0.2, 0.1), randf_range(-0.2, 0.2), 0)
	fx.swoosh_screen(at, 0.55, Color(0.85, 0.55, 1), randf_range(-0.6, 0.6), 0.14)
	fx.sprite(Art.tex("fx_hit"), at, 0.14, 0.4, 0.8, Color(0.9, 0.7, 1))
	m.hit_t = 0.08


func _slam_ground(u: Dictionary, s: float) -> void:
	_ground_wave((u.pos as Vector3) + _fwd(u) * 0.8, Color(1, 0.6, 0.3), s)


func _ground_wave(p: Vector3, c: Color, s: float) -> void:
	var g := Vector3(p.x, 0.0, p.z)
	fx.ring(g, c, 0.42, 0.5, 4.0 * s)
	fx.ring(g, Color(1, 0.95, 0.8), 0.3, 0.3, 2.4 * s)
	fx.burst(g + Vector3(0, 0.15, 0), Color(0.85, 0.72, 0.55), int(12 * s), 4.0, 12.0, 1.4)


## 투사체: 손(활)·무기 끝에서 대상 쪽으로. Core의 비행 시간(travel)에 맞춰 날아가며, 피해 표시는 HIT 이벤트가 한다.
func _fire(u: Dictionary, id, kind: String, travel: float) -> void:
	var m = _mu(id)
	var md: Model3D = u.model
	if m == null or not is_instance_valid(md):
		return
	var gc: Color = ROLE_GLOW.get(u.key, Color.WHITE)
	var from: Vector3
	if u.key == "archer":
		from = md.hand_l.global_position if md.hand_l else md.center()
	else:
		from = md.weapon_tip(1.08)
		fx.decal("fx_magic_circle", u.pos, gc, 0.5, 1.2, 1.7, 1.5)
		fx.glow(from, gc, 0.25, 0.4, 1.2)
	if fx.busy() > 150:
		return
	if u.key == "archer":
		fx.projectile("arrow", from, _mob_center(m), maxf(0.06, travel), 0.25, Callable())
	else:
		fx.projectile(kind, from, _mob_center(m), maxf(0.08, travel), 0.5, Callable(), gc)


func hero_head(u: Dictionary) -> Vector3:
	return (u.pos as Vector3) + Vector3(0, 2.05, 0)


func _fwd(u: Dictionary) -> Vector3:
	var y: float = u.yaw
	return Vector3(cos(y), 0, -sin(y))


func _play(u: Dictionary, anim: String, dur: float, fires := [], lock := false) -> void:
	u.anim = anim
	u.at = 0.0
	u.adur = maxf(0.05, dur)
	u.lock = lock
	var fs := []
	for f in fires:
		fs.append({"k": f[0], "f": f[1], "done": false})
	u.fires = fs


# ═══════════════════ 스킬 ═══════════════════
## Core 스킬 이벤트에 맞춰 연출. 타격 시점은 Core의 예약 시점과 같게 맞춘다 (피해 숫자는 HIT 이벤트).
## 스킬 각인 단계(elv)가 오르면 이펙트가 커지고 금빛 오라가 더해진다.
func _on_skill(e: Dictionary) -> void:
	var u = _hu(e.h)
	var ch = _core_hero(e.h)
	if u == null or ch == null:
		return
	var d: Dictionary = ch.def
	var elv: int = e.get("elv", 0)
	var gc: Color = ROLE_GLOW.get(d.key, Color.WHITE)
	var big := 1.0 + 0.12 * elv
	var c: float = d.cast
	var title: String = d.skill + (("  각인 %d" % elv) if elv > 0 else "")
	var tcol := Color(1, 0.95, 0.4) if elv == 0 else Color(1, 0.78, 0.3)
	if session.battle.mode == BattleSystem.Mode.FIELD:
		# 일반맵: 머리 위는 처치·보상 글자 자리라서 스킬 이름은 화면 아래 가운데에 띄운다
		add_text(Vector2(W / 2, H - 100), title, tcol, 26 + mini(elv, 5), 1.0)
	else:
		text3(hero_head(u), title, tcol, 22 + mini(elv, 5), 1.0)
	# 컷인은 보스전·레이드에서만 (일반맵 사냥 중에는 화면을 가리지 않게)
	if ch.rar >= GC.Rar.LEGEND and cutin_cd <= 0 and session.battle.mode != BattleSystem.Mode.FIELD:
		show_cutin({"cls": ch.cls, "rar": ch.rar}, d.skill)
	if elv > 0:
		_engrave_flare(u, elv)
	var m = _mu(e.get("id", -1))
	var tp: Vector3 = m.pos if m != null else (u.pos as Vector3) + _fwd(u) * 2.0
	if (tp - (u.pos as Vector3)).length() > 0.05:
		u.dir = _flat_dir(tp - (u.pos as Vector3))
	u.face = u.dir
	u.combo = 0
	match d.key:
		"berserker":   # 분노의 일격: 도약 → 공중제비 → 착지 범위 강타
			u.from = u.pos
			u.to = _v3(e.to)
			u.ghost_t = 0.6
			u.ghost_col = gc
			_play(u, "leap", c, [[0.66, _sk_slam.bind(_v3(e.at), gc, big)]], true)
		"swordsman":   # 연속 베기: 적을 꿰뚫는 돌진 + 교차 검기 (각인 2단계마다 +1회)
			u.from = u.pos
			u.to = _v3(e.to)
			u.ghost_t = 0.9
			u.ghost_col = gc
			var n: int = e.get("n", 4)
			var fires := [[0.25, _sk_wave_line.bind(u.from, u.to, gc, big)]]
			for j in n:
				fires.append([0.36 + j * 0.4 / n, _sk_cross_slash.bind(u.from, u.to, gc, big)])
			fires.append([0.77, _kick.bind(0.18)])
			_play(u, "dash", c, fires, true)
		"rogue":       # 쌍검 난무: 대상 주변 적 곁으로 순간이동하며 연속 베기
			var n2: int = e.get("n", 4)
			u.from = u.pos
			u.aim = _near_ids(tp, 2.6 * HeroSystem.engrave_area(elv))
			u.hits = []
			var fires2 := []
			for j in n2:
				var k: float = 0.25 + j * 0.62 / n2
				u.hits.append(k)
				fires2.append([k, _sk_blink_hit.bind(u, j, gc, big)])
			u.ghost_t = c
			u.ghost_col = gc
			_play(u, "blink", c, fires2, true)
		"archer":      # 화살비(범위) + 정면 관통 화살(직선)
			var at := _v3(e.at)
			var n3: int = e.get("n", 8)
			var fires3 := []
			for j in n3:
				fires3.append([0.3 + j * 0.26 / n3, _sk_rain_arrow.bind(at, 2.4 * HeroSystem.engrave_area(elv))])
			fires3.append([0.62, _sk_pierce.bind(u, _v3(e.to), gc, big)])
			_play(u, "volley", c, fires3)
		"elementalist":  # 화염 폭풍: 마법진 + 운석 (각인 2단계마다 +1개). 운석은 Core 낙하 시점에 맞춰 떨어진다.
			_play(u, "big_cast", c, [[0.15, _sk_big_circle.bind(u, _v3(e.at), gc, true, big)]])
			for pt in e.get("pts", []):
				_after(maxf(0.0, float(pt[1]) - 0.36), _sk_meteor.bind(_v3(pt[0]), gc, big))
			_after(c * 0.85, flash_screen.bind(gc, 0.22))
		"shaman":      # 저주: 대상 주변 모든 적 발밑에서 가시 덩굴
			_play(u, "big_cast", c, [[0.15, _sk_big_circle.bind(u, _v3(e.at), gc, false, big)]])
			var j2 := 0
			for id in e.get("ids", []):
				_after((0.3 + j2 * 0.06) * c, _sk_thorns.bind(id, big))
				j2 += 1
			_after(0.8 * c, _kick.bind(0.15))
		"healer":      # 치유의 빛: 효과는 HEAL 이벤트에서
			_play(u, "heal_cast", c)
		"guardian":    # 철벽: 효과는 SHIELD 이벤트에서
			_play(u, "guard", c)
		_:
			_play(u, "cast", 0.45)


## 각인 효과: 시전자 발밑에 금빛 문양 + 상승하는 빛 (단계가 높을수록 크게)
func _engrave_flare(u: Dictionary, elv: int) -> void:
	var p: Vector3 = u.pos
	var gold := Color(1, 0.8, 0.35)
	fx.decal("fx_magic_circle", p, gold, 0.8, 1.2, 2.0 + 0.35 * elv, 2.5)
	fx.ring(p, gold, 0.5, 0.6, 2.2 + 0.4 * elv)
	fx.burst(p + Vector3(0, 0.4, 0), gold, 10 + 4 * elv, 2.5, -3.0, 0.9)
	if elv >= 3:
		fx.pillar(p, gold, 0.45, 3.0, 0.7)


## 화면 안의 살아 있는 몹 중 center 반경 r 안 (id 순) — Core의 순간이동 대상 고르기와 같은 기준
func _near_ids(center: Vector3, r: float) -> Array:
	var out := []
	for cm in session.battle.mobs:
		if cm.alive and _v3(cm.pos).distance_to(center) <= r + float(cm.r):
			out.append(int(cm.id))
	out.sort()
	return out


func _aim_pos(u: Dictionary, j: int) -> Vector3:
	var ids: Array = u.aim
	if not ids.is_empty():
		var m = _mu(ids[j % ids.size()])
		if m != null:
			return m.pos
	return (u.from as Vector3) + (u.dir as Vector3) * 1.6


func _mobs_near(p: Vector3, r: float) -> Array:
	var out := []
	for id in mv:
		var m: Dictionary = mv[id]
		if m.alive and (m.pos as Vector3).distance_to(Vector3(p.x, 0, p.z)) <= r:
			out.append(m)
	return out


func _mobs_on_line(a: Vector3, b: Vector3, w: float) -> Array:
	var out := []
	var a2 := Vector2(a.x, a.z)
	var b2 := Vector2(b.x, b.z)
	for id in mv:
		var m: Dictionary = mv[id]
		if m.alive:
			var p2 := Vector2(m.pos.x, m.pos.z)
			if BattleSystem._seg_dist(p2, a2, b2) <= w:
				out.append(m)
	return out


func _sk_slam(at: Vector3, gc: Color, big: float) -> void:
	fx.sprite(Art.tex("fx_explosion"), at + Vector3(0, 0.6, 0), 0.5, 1.2, 3.4 * big, Color.WHITE)
	_ground_wave(at, gc, 1.6 * big)
	_ground_wave(at, Color(1, 0.9, 0.6), 1.0 * big)
	fx.burst(at + Vector3(0, 0.2, 0), Color(0.6, 0.45, 0.35), 30, 7.0, 16.0, 1.8)
	for mm in _mobs_near(at, 2.4 * big):
		_hit_mob(mm, true, null)
	stage.kick(0.3, 0.7, at)
	hitstop = 0.1
	flash_screen(gc, 0.2)


func _sk_wave_line(a: Vector3, b: Vector3, gc: Color, big: float) -> void:
	for i in 7:
		var p := a.lerp(b, (i + 1) / 8.0) + Vector3(0, 0.9, 0)
		var g := fx.glow(p, gc, 0.35, 1.0 * big, 0.3)
		g.t = -i * 0.025
	for mm in _mobs_on_line(a, b, 1.0 * big):
		fx.swoosh_screen(_mob_center(mm), 1.1 * big, gc, -0.3, 0.24)
		_hit_mob(mm, true, null)
	hitstop = 0.08


func _sk_cross_slash(a: Vector3, b: Vector3, gc: Color, big: float) -> void:
	for mm in _mobs_on_line(a, b, 1.0 * big):
		var c := _mob_center(mm) + Vector3(randf_range(-0.2, 0.2), randf_range(-0.2, 0.2), 0)
		var ang := randf() * TAU
		fx.swoosh_screen(c, 0.85 * big, gc.lerp(Color.WHITE, 0.3), ang, 0.18)
		fx.swoosh_screen(c, 0.85 * big, gc.lerp(Color.WHITE, 0.3), ang + 1.7, 0.18)


func _sk_blink_hit(u: Dictionary, j: int, gc: Color, big: float) -> void:
	var p := _aim_pos(u, j)
	var c := p + Vector3(0, 0.6, 0)
	fx.swoosh_screen(c, 0.8 * big, gc, randf_range(-0.4, 0.4), 0.16)
	fx.swoosh_screen(c, 0.8 * big, gc, PI + randf_range(-0.4, 0.4), 0.16)
	fx.sprite(Art.tex("fx_star4"), c, 0.25, 0.6, 2.0 * big, Color(1, 0.9, 1))
	hitstop = 0.05


func _sk_rain_arrow(at: Vector3, r: float) -> void:
	var a := randf() * TAU
	var tgt := at + Vector3(cos(a), 0, sin(a)) * randf_range(0.0, r) + Vector3(0, 0.05, 0)
	fx.projectile("arrow", tgt + Vector3(-1.0, 7.0, -0.6), tgt, 0.24, 0.0, _arrow_land.bind(tgt))


func _arrow_land(tgt: Vector3) -> void:
	fx.sprite(Art.tex("fx_hit"), tgt + Vector3(0, 0.2, 0), 0.15, 0.4, 0.8, Color.WHITE)
	fx.burst(tgt + Vector3(0, 0.1, 0), Color(0.9, 0.85, 0.6), 5, 2.5, 10.0)


func _sk_pierce(u: Dictionary, to: Vector3, gc: Color, big: float) -> void:
	var md: Model3D = u.model
	if not is_instance_valid(md):
		return
	var from: Vector3 = md.hand_l.global_position if md.hand_l else md.center()
	var end := Vector3(to.x, from.y, to.z)
	fx.projectile("arrow_big", from, end, 0.3, 0.0, Callable(), gc, 1.6 * big)
	for i in 6:
		var g := fx.glow(from.lerp(end, (i + 1) / 7.0), gc, 0.35, 1.2 * big, 0.4)
		g.t = -i * 0.03
	for mm in _mobs_on_line(from, end, 0.8 * big):
		_hit_mob(mm, true, u)
	stage.kick(0.12)
	hitstop = 0.06


func _sk_big_circle(u: Dictionary, at: Vector3, gc: Color, orb: bool, big: float) -> void:
	fx.decal("fx_magic_circle", u.pos, gc, 1.0, 2.0, 3.0, 1.2)
	fx.decal("fx_magic_circle", at, gc, 1.0, 3.0 * big, 4.4 * big, -0.8)
	if orb and is_instance_valid(u.model):
		fx.glow((u.model as Model3D).weapon_tip(1.08), gc, 0.9, 1.0, 2.6)


func _sk_meteor(tgt: Vector3, gc: Color, big: float) -> void:
	var t := tgt + Vector3(0, 0.3, 0)
	fx.projectile("meteor", t + Vector3(-3.2, 8.5, -1.5), t, 0.36, 0.0, _meteor_land.bind(t, gc, big), Color(1, 0.5, 0.15), 1.25 * big)


func _meteor_land(tgt: Vector3, gc: Color, big: float) -> void:
	fx.sprite(Art.tex("fx_explosion"), tgt + Vector3(0, 0.7, 0), 0.45, 1.0, 3.0 * big, Color.WHITE)
	_ground_wave(tgt, gc, 1.0 * big)
	fx.burst(tgt + Vector3(0, 0.3, 0), Color(1, 0.55, 0.2), 24, 6.0, 9.0, 1.4)
	for mm in _mobs_near(tgt, 1.9 * big):
		_hit_mob(mm, true, null)
	stage.kick(0.18, 0.25, tgt)
	hitstop = 0.05


func _sk_thorns(id, big: float) -> void:
	var mm = _mu(id)
	if mm == null or not mm.alive:
		return
	var p: Vector3 = mm.pos
	var s := 1.0 if not mm.boss else 1.8
	for q in 4:
		var a := q * TAU / 4.0 + randf() * 0.5
		var r := (0.45 + randf() * 0.2) * s
		fx.thorn(p + Vector3(cos(a) * r, 0, sin(a) * r), (0.8 + randf() * 0.4) * big, false, q * 0.04)
	fx.thorn(p + Vector3(0.05, 0, 0.0), 1.25 * big * s, false, 0.06)
	var cs := fx.sprite(Art.tex("fx_curse"), _mob_center(mm), 0.6, 1.0, 2.6 * big, Color(0.8, 1, 0.6))
	cs.spin_v = 6.0
	fx.decal("fx_magic_circle", p, Color(0.6, 1, 0.35), 0.7, 1.4, 1.8 * s, 2.0)
	fx.burst(p + Vector3(0, 0.3, 0), Color(0.55, 0.85, 0.3), 12, 4.0, 10.0)


func _heal_fx(caster: Dictionary) -> void:
	fx.decal("fx_magic_circle", caster.pos, Color(1, 0.95, 0.6), 0.9, 2.0, 2.8, 1.0)
	for ch in session.battle.heroes:
		var u = hv.get(ch.uid)
		if u == null or not ch.alive:
			continue
		var p: Vector3 = u.pos
		fx.pillar(p, Color(1, 0.92, 0.55), 0.55, 3.6, 0.9)
		fx.decal("fx_magic_circle", p, Color(1, 0.95, 0.6), 0.8, 0.9, 1.3, 2.0)
		var hs := fx.sprite(Art.tex("fx_heal"), p + Vector3(randf_range(-0.2, 0.2), 1.0, 0), 0.9, 0.7, 0.7, Color.WHITE, false)
		hs.to = p + Vector3(0, 2.2, 0)
		fx.burst(p + Vector3(0, 0.8, 0), Color(0.7, 1, 0.6), 10, 2.0, -2.0)


func _guard_fx(g: Dictionary) -> void:
	_ground_wave(g.pos, Color(0.5, 0.8, 1), 1.8)
	fx.glow((g.pos as Vector3) + Vector3(0, 1.0, 0), Color(0.5, 0.8, 1), 0.5, 1.0, 4.0)
	for ch in session.battle.heroes:
		var u = hv.get(ch.uid)
		if u != null and ch.alive and is_instance_valid(u.model):
			fx.dome((u.pos as Vector3) + Vector3(0, 0.85, 0), Color(0.55, 0.85, 1.0), 1.05, 0.7, u.model)
	stage.kick(0.1)


## 검증용: 지정 클래스 영웅의 스킬 대기 시간을 0으로 → Core가 사거리 안에 적이 있으면 바로 시전
func demo_skill(key: String) -> void:
	for ch in session.battle.heroes:
		if ch.key == key:
			ch.skill_t = 0.0


# ═══════════════════ HP 바 (2D) ═══════════════════
func _draw_bars() -> void:
	if session == null:
		return
	var b := session.battle
	for cm in b.mobs:
		if not cm.alive or cm.boss or cm.hp >= cm.max_hp - 0.01:
			continue
		var m = mv.get(cm.id)
		if m == null or not m.alive:
			continue
		var sp := scr((m.pos as Vector3) + Vector3(0, m.h + 0.35, 0))
		if sp.x < -40 or sp.x > W + 40 or sp.y < 0 or sp.y > H:
			continue
		_bar_at(sp, 54.0, clampf(cm.hp / cm.max_hp, 0, 1), Color(0.95, 0.25, 0.22), 0.0)
	for ch in b.heroes:
		var u = hv.get(ch.uid)
		if u == null or not ch.alive:
			continue
		var sp2 := scr((u.pos as Vector3) + Vector3(0, 2.0, 0))
		_bar_at(sp2, 64.0, clampf(ch.hp / maxf(1.0, ch.max_hp), 0, 1), Color(0.35, 0.9, 0.4), clampf(ch.shield / maxf(1.0, ch.max_hp), 0, 1))


func _bar_at(sp: Vector2, w: float, v: float, c: Color, sh: float) -> void:
	var r := Rect2(sp.x - w / 2.0, sp.y - 4.0, w, 7.0)
	bars.draw_rect(r.grow(2.0), Color(0.05, 0.03, 0.1, 0.85))
	bars.draw_rect(Rect2(r.position, Vector2(w * v, r.size.y)), c)
	bars.draw_rect(Rect2(r.position, Vector2(w * v, 2.0)), c.lightened(0.45))
	if sh > 0.0:
		bars.draw_rect(Rect2(r.position + Vector2(0, -4), Vector2(w * sh, 3.0)), Color(0.55, 0.85, 1.0))


# ═══════════════════ 텍스트·화면 연출 ═══════════════════
# ── 떠오르는 텍스트 ──
func text3(p: Vector3, text: String, color: Color, size: int, dur: float) -> void:
	add_text(scr(p), text, color, size, dur)


func add_text(pos: Vector2, text: String, color: Color, size: int, dur: float) -> void:
	var l: Label
	if texts.size() >= MAX_TEXTS:
		l = texts.pop_front().label
	elif text_pool.size() > 0:
		l = text_pool.pop_back()
	else:
		l = Label.new()
		l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		l.size = Vector2(400, 60)
		var ls := LabelSettings.new()
		ls.font = Art.font(true)
		ls.outline_size = 8
		ls.outline_color = Color(0.05, 0.02, 0.08)
		l.label_settings = ls
		text_layer.add_child(l)
	l.visible = true
	l.text = text
	pos.x = clampf(pos.x, 70.0, W - 70.0)
	# 위쪽 보스 체력바·지역 이름과 겹치지 않게: 떠오르는 높이를 화면 위 여백만큼 줄인다
	# 일반맵은 왼쪽 위 가이드 상자 아래, 보스전은 보스 체력바 아래까지만 글자가 올라간다
	var top := TEXT_TOP_FIELD if session.battle.mode == BattleSystem.Mode.FIELD else TEXT_TOP
	pos.y = maxf(pos.y, top + 30.0 + TEXT_RISE)
	# 지금 떠 있는 글자와 거의 같은 자리면 한 줄씩 비켜 쌓는다 (한꺼번에 처치할 때 숫자 겹침 방지)
	for _k in 4:
		var clash := false
		for x in texts:
			var cy: float = x.pos.y - float(x.rise) * x.t / x.dur
			if x.t < 0.6 and absf(x.pos.x - pos.x) < 80.0 and absf(cy - pos.y) < 26.0:
				clash = true
				break
		if not clash:
			break
		pos.y = pos.y - 28.0 if pos.y - 28.0 >= top + 30.0 + TEXT_RISE else pos.y + 28.0
	var rise := TEXT_RISE   # 모든 글자가 같은 높이만큼 떠올라야 쌓인 줄이 서로 겹치지 않는다
	l.label_settings.font_size = size
	l.label_settings.font_color = color
	texts.append({"label": l, "pos": pos, "t": 0.0, "dur": dur, "size": size, "rise": rise})


func _update_texts(dt: float) -> void:
	for i in range(texts.size() - 1, -1, -1):
		var x: Dictionary = texts[i]
		x.t += dt
		var k: float = x.t / x.dur
		var l: Label = x.label
		var pop := 1.0 + (0.15 - k) * 3.0 if k < 0.15 else 1.0
		l.scale = Vector2(pop, pop)
		l.pivot_offset = Vector2(200, 30)
		l.position = x.pos + Vector2(-200, -30 - k * float(x.rise))
		l.modulate.a = 1.0 if k < 0.7 else 1.0 - (k - 0.7) / 0.3
		if x.t >= x.dur:
			l.visible = false
			texts.remove_at(i)
			text_pool.append(l)


# ═══════════════════ 화면 연출 ═══════════════════
func flash_screen(c: Color, strength: float) -> void:
	flash_color = c
	flash_t = maxf(flash_t, strength)


func _update_screen_fx(dt: float) -> void:
	flash_t = maxf(0.0, flash_t - dt * 1.6)
	flash.modulate = Color(flash_color, flash_t)
	cutin_cd -= dt
	if cutin_t > 0:
		cutin_t -= dt
		var k := 1.0 - cutin_t / CUTIN_DUR
		var x := 0.0
		if k < 0.15:
			x = lerpf(-CUTIN_W, 0, ease(k / 0.15, 0.3))
		elif k > 0.8:
			x = lerpf(0, -CUTIN_W, ease((k - 0.8) / 0.2, 2.5))
		cutin.position = Vector2(x, 112)
		cutin.visible = cutin_t > 0
	if banner_t <= 0.5 and not banner_q.is_empty():
		var nb: Array = banner_q.pop_front()
		_show_banner_now(nb[0], nb[1], nb[2])
	if banner_t > 0:
		banner_t -= dt
		var kb := 1.0 - banner_t / 1.6
		var sc := 1.0
		if kb < 0.12:
			sc = lerpf(1.6, 1.0, kb / 0.12)
		banner.scale = Vector2(sc, sc)
		banner.modulate.a = clampf(banner_t / 0.35, 0, 1) * clampf(kb / 0.08, 0, 1)
		banner.visible = banner_t > 0


func _build_cutin() -> void:
	cutin = Node2D.new()
	cutin.z_index = 950
	cutin.scale = Vector2(0.72, 0.72)   # 보스전 중 장판이 보이도록 화면 위쪽에 작게
	cutin.visible = false
	add_child(cutin)
	var bandspr := Sprite2D.new()
	bandspr.name = "Band"
	bandspr.centered = false
	bandspr.scale = Vector2(CUTIN_W / 0.72 / 256.0, 120 / 8.0)
	bandspr.skew = -0.25
	cutin.add_child(bandspr)
	var por := Sprite2D.new()
	por.name = "Portrait"
	por.scale = Vector2(0.62, 0.62)
	por.position = Vector2(150, 78)
	cutin.add_child(por)
	var lb := Label.new()
	lb.name = "Text"
	lb.position = Vector2(250, 22)
	lb.size = Vector2(460, 80)
	var ls := LabelSettings.new()
	ls.font = Art.title_font()
	ls.font_size = 46
	ls.outline_size = 10
	ls.outline_color = Color(0.05, 0.02, 0.1)
	ls.shadow_size = 6
	ls.shadow_color = Color(0, 0, 0, 0.5)
	lb.label_settings = ls
	cutin.add_child(lb)


func show_cutin(h: Dictionary, skill_name: String) -> void:
	var c: Color = GC.RARITY_COLORS[h.rar]
	(cutin.get_node("Band") as Sprite2D).texture = FxKit.band(c.darkened(0.55), c.darkened(0.15))
	(cutin.get_node("Portrait") as Sprite2D).texture = Art.hero(h.cls, true)
	var lb: Label = cutin.get_node("Text")
	lb.text = skill_name + "!"
	lb.label_settings.font_color = c.lightened(0.55)
	cutin_t = CUTIN_DUR
	cutin_cd = 5.0
	flash_screen(c, 0.2)


func _build_banner() -> void:
	banner = Node2D.new()
	banner.z_index = 960
	banner.position = Vector2(W / 2, 210)
	banner.visible = false
	add_child(banner)
	var bg := Sprite2D.new()
	bg.name = "Bg"
	bg.scale = Vector2(W / 256.0, 110 / 8.0)
	banner.add_child(bg)
	for nm in ["Title", "Sub"]:
		var lb := Label.new()
		lb.name = nm
		lb.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		lb.size = Vector2(W, 70)
		lb.position = Vector2(-W / 2, -58 if nm == "Title" else 4)
		var ls := LabelSettings.new()
		ls.font = Art.title_font() if nm == "Title" else Art.font(true)
		ls.font_size = 52 if nm == "Title" else 24
		ls.outline_size = 10 if nm == "Title" else 6
		ls.outline_color = Color(0.05, 0.02, 0.1)
		lb.label_settings = ls
		banner.add_child(lb)


## 배너는 겹치지 않게 차례로 보여 준다 (최대 3개 대기)
func show_banner(title: String, sub: String, c: Color) -> void:
	if banner_t > 0.5:
		banner_q.append([title, sub, c])
		if banner_q.size() > 3:
			banner_q.pop_front()
		return
	_show_banner_now(title, sub, c)


func _show_banner_now(title: String, sub: String, c: Color) -> void:
	(banner.get_node("Bg") as Sprite2D).texture = FxKit.band(Color(0, 0, 0, 0.55), Color(c.darkened(0.6), 0.75))
	var t: Label = banner.get_node("Title")
	t.text = title
	t.label_settings.font_color = c.lightened(0.3)
	var sb: Label = banner.get_node("Sub")
	sb.text = sub
	sb.label_settings.font_color = Color(1, 1, 1)
	banner_t = 1.6

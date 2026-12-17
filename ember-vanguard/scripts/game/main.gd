extends Node
## 루트: 세션 생성, 저장/불러오기, 앱 일시정지·복귀 처리, 전투 화면과 UI 배치.
## 명령줄(검증용): -- --shot=경로.png --wait=초 --tab=번호 --preset=rich|rich2 --map=맵번호 --auto=0 --input=x,y
##   --demo=boss|raid|stone|banner|cutin|maplist|deploy|engrave|heroes|summon10|offline|skill:<클래스키>:<초>  [--demo_at=초]
##   --leader=<클래스키> 그 클래스 영웅을 대표로, --mobs=N 일반맵 몹 수 N마리로 (몹 수 강화 단계 설정)

const SAVE_PATH := "user://save.json"
const AUTOSAVE := 10.0

var session: GameSession
var battle_view: BattleView
var hud: Hud
var battle_clip: Control
var _save_t := 0.0
var _save_soon := false
var _args := {}
var _shot_t := -1.0


func _ready() -> void:
	# 기본 글꼴은 코드에서 지정한다. project.godot 의 gui/theme/custom_font 는 새 프로젝트의 첫 가져오기 전에
	# 읽혀서 "글꼴을 열 수 없음" 오류를 남기므로 쓰지 않는다.
	var base_font := Art.font()
	ThemeDB.get_default_theme().default_font = base_font
	ThemeDB.fallback_font = base_font
	_parse_args()
	var st := _load()
	if _args.has("preset"):
		st = Presets.make(_args.preset)
	if st == null and (_args.has("map") or _args.has("auto")):
		st = GameSession.new_state()
	if _args.has("map"):   # 검증용: 해당 맵에서 시작 (지역이 잠겨 있으면 연다)
		var mid := clampi(int(_args.map), 0, GC.MAPS.size() - 1)
		st.bosses_cleared = maxi(st.bosses_cleared, GC.map_def(mid).region)
		st.map = mid
		if not GC.is_boss_map(mid):
			st.last_field = mid
	if _args.get("auto", "") == "0":
		st.auto_hunt = false
	if _args.has("mobs"):   # 검증용: 일반맵 몹 수 (--mobs=50)
		st.mob_up = clampi(int(_args.mobs) - GC.FIELD_MOBS_BASE, 0, GC.MOB_UP_MAX)
	if _args.has("leader"):   # 검증용: 해당 클래스(키) 영웅을 대표로 (--leader=elementalist)
		for h in st.heroes:
			if GC.cls(h.cls).key == _args.leader:
				HeroSystem.set_leader(st, h.uid)
				break
	session = GameSession.new(st)
	battle_clip = Control.new()
	battle_clip.clip_contents = true
	battle_clip.position = Vector2(0, Hud.TOP_H)
	battle_clip.size = Vector2(BattleView.W, Hud.VIEW_BOTTOM - Hud.TOP_H)
	battle_clip.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(battle_clip)
	battle_view = BattleView.new()
	battle_view.setup(session)
	battle_clip.add_child(battle_view)
	hud = Hud.new()
	hud.setup(self, session)
	add_child(hud)
	var reward := session.on_resume(_now(), _today())
	if not reward.is_empty() and (reward.gold > 0 or reward.stones > 0):
		hud.show_offline.call_deferred(reward)
	if _args.has("tab"):
		hud.select_tab.call_deferred(int(_args.tab))
	if _args.has("shot"):
		_shot_t = float(_args.get("wait", "3"))
	if _args.has("input"):   # 검증용: 조이스틱을 계속 기울인 상태 (--input=x,y)
		var xy: PackedStringArray = String(_args.input).split(",")
		battle_view.demo_input = Vector2(float(xy[0]), float(xy[1]) if xy.size() > 1 else 0.0)
	if _args.has("demo"):
		var at := float(_args.get("demo_at", "0"))
		if at > 0.0:   # --demo_at=초: 그만큼 사냥한 뒤 연출/메뉴를 연다 (기록이 쌓인 화면 확인용)
			get_tree().create_timer(at).timeout.connect(func(): _demo(_args.demo))
		else:
			_demo.call_deferred(_args.demo)
	save_now()


func _parse_args() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--") and "=" in a:
			var kv := a.substr(2).split("=", true, 1)
			_args[kv[0]] = kv[1]


func _now() -> int:
	return int(Time.get_unix_time_from_system())


func _today() -> String:
	return Time.get_date_string_from_system()


func _process(dt: float) -> void:
	session.set_clock(_now(), _today())
	session.tick(dt)
	_save_t += dt
	if _save_t >= AUTOSAVE or (_save_soon and _save_t >= 1.0):
		save_now()
	if _shot_t >= 0:
		_shot_t -= dt
		if _shot_t < 0:
			if _args.has("seq"):
				_shot_seq()
				return
			await RenderingServer.frame_post_draw
			get_viewport().get_texture().get_image().save_png(_args.shot)
			print("screenshot saved: ", _args.shot)
			get_tree().quit()


func save_soon() -> void:
	_save_soon = true


func save_now() -> void:
	if _args.has("preset"):
		return   # 검증용 실행은 저장하지 않음
	_save_t = 0.0
	_save_soon = false
	session.s.last_save_unix = _now()
	var f := FileAccess.open(SAVE_PATH, FileAccess.WRITE)
	if f:
		f.store_string(JSON.stringify(session.s.to_dict()))


func _load() -> GameState:
	if not FileAccess.file_exists(SAVE_PATH):
		return null
	var txt := FileAccess.get_file_as_string(SAVE_PATH)
	var d = JSON.parse_string(txt)
	if typeof(d) != TYPE_DICTIONARY:
		push_warning("저장 데이터를 읽지 못해 새로 시작합니다.")
		return null
	return GameState.from_dict(d)


func reset_game() -> void:
	DirAccess.remove_absolute(ProjectSettings.globalize_path(SAVE_PATH))
	get_tree().reload_current_scene()


func _notification(what: int) -> void:
	if session == null:
		return
	match what:
		NOTIFICATION_APPLICATION_PAUSED, NOTIFICATION_WM_CLOSE_REQUEST, NOTIFICATION_APPLICATION_FOCUS_OUT:
			save_now()
		NOTIFICATION_APPLICATION_RESUMED:
			var r := session.on_resume(_now(), _today())
			if not r.is_empty() and (r.gold > 0 or r.stones > 0):
				hud.show_offline(r)


## 검증용: 특정 연출을 즉시 재생
func _demo(what: String) -> void:
	match what:
		"cutin":
			battle_view.show_cutin(session.s.heroes[1], GC.cls(session.s.heroes[1].cls).skill)
		"raid":
			session.raid.start()
		"boss":   # 현재 지역 보스맵으로
			session.battle.enter_map(GC.boss_map_of(GC.map_def(session.s.map).region))
		"stone":
			battle_view._on_stone({"id": -1})
		"blink":   # 대표 영웅이 오른쪽 위로 블링크 (재사용 대기 무시)
			var lu = session.battle.leader_unit()
			if lu != null:
				lu.blink_t = 0.0
			if not session.battle.blink(Vector2(1.0, -0.35)):   # 스킬 시전 중이면 잠시 뒤 다시
				get_tree().create_timer(0.3).timeout.connect(func(): _demo("blink"))
			elif _args.has("seq") and _shot_t > 0.0:   # 연속 촬영은 블링크 순간부터
				_shot_t = 0.001
		"banner":
			battle_view.show_banner("NEW AREA", "[%s] 지역이 열렸습니다!" % GC.BIOMES[GC.map_def(session.s.map).region].name, Color(0.5, 0.9, 1))
		_ when what.begins_with("skill:"):
			# skill:<클래스키>:<지연초> — 해당 클래스 스킬 연출을 강제 재생
			var parts := what.split(":")
			var delay := float(parts[2]) if parts.size() > 2 else 1.0
			get_tree().create_timer(delay).timeout.connect(func(): battle_view.demo_skill(parts[1]))
		_:
			if hud.has_method("demo"):
				hud.demo(what)


## 검증용: 전투 화면을 일정 간격으로 여러 장 찍어 한 장의 격자 이미지로 저장 (--seq=장수 --seq_dt=간격초)
func _shot_seq() -> void:
	var n := int(_args.seq)
	var gap := float(_args.get("seq_dt", "0.1"))
	var cols := int(_args.get("seq_cols", "3"))
	var fw := int(_args.get("seq_w", "360"))
	var fh := int(fw * 500 / 720.0)
	var frames: Array = []
	for i in n:
		await RenderingServer.frame_post_draw
		var img := get_viewport().get_texture().get_image()
		var sc := img.get_width() / 720.0
		var crop := img.get_region(Rect2i(0, int(Hud.TOP_H * sc), img.get_width(), int((Hud.VIEW_BOTTOM - Hud.TOP_H) * sc)))
		crop.resize(fw, fh, Image.INTERPOLATE_BILINEAR)
		frames.append(crop)
		await get_tree().create_timer(gap).timeout
	var rows := ceili(n / float(cols))
	var out := Image.create(fw * cols, fh * rows, false, Image.FORMAT_RGBA8)
	for i in frames.size():
		out.blit_rect(frames[i], Rect2i(0, 0, fw, fh), Vector2i((i % cols) * fw, (i / cols) * fh))
	out.save_png(_args.shot)
	print("screenshot saved: ", _args.shot)
	get_tree().quit()

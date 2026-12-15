extends Node

const Pickup := preload("res://scripts/run/pickup.gd")
## 헤드리스 점검: 휴대폰 뒤로가기·앱 전환 처리
## 실행: godot --headless --path . res://tests/mobile_test.tscn

var main
var errors: Array[String] = []
var step := 0
var t := 0.0
var _coin_probe


func _check(cond: bool, msg: String) -> void:
	print(("PASS " if cond else "FAIL ") + msg)
	if not cond:
		errors.append(msg)


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	GameData.reset_save()
	GameData.total_runs = 1  # 출석·미션 등 모든 메뉴 칸이 보이는 상태로 폭 점검
	main = load("res://scripts/main.gd").new()
	add_child(main)


func _process(delta: float) -> void:
	t += delta
	match step:
		0:
			if t > 0.3:
				var menu = main.current.get_child(0)
				# 메뉴 내용이 화면 폭(720)을 넘으면 옆으로 밀려 잘림 (예전 버그 재발 방지)
				var mw: float = menu.get_child(1).get_child(0).get_combined_minimum_size().x
				_check(mw <= 720.0, "메뉴 내용 폭 %.0f ≤ 720" % mw)
				menu._open_attend()
				main._notification(NOTIFICATION_WM_GO_BACK_REQUEST)
				_check(menu.popup == null, "메뉴: 뒤로가기로 창 닫기")
				main.start_run("normal")
				step = 1
				t = 0.0
		1:
			if t > 0.5:
				var run = main.current
				main._notification(NOTIFICATION_WM_GO_BACK_REQUEST)
				_check(run.hud.is_paused and get_tree().paused, "전투: 뒤로가기로 일시정지")
				main._notification(NOTIFICATION_WM_GO_BACK_REQUEST)
				_check(not run.hud.is_paused and not get_tree().paused, "전투: 다시 뒤로가기로 계속")
				main._notification(NOTIFICATION_APPLICATION_FOCUS_OUT)
				_check(run.hud.is_paused, "앱 전환 시 자동 일시정지")
				run.hud.toggle_pause()
				for gq in [0, 1, 2]:
					GameData.gfx_quality = gq
					run.atmosphere.apply_quality()
					run.fx.burst(Vector2.ZERO, Color.WHITE, 10)
				_check(run.atmosphere.parts_node.items.size() == run.atmosphere.N_PARTS and run.atmosphere.overlay.visible, "그래픽 품질 낮음→높음 복귀")
				# 대시: 이동 + 무적 + 쿨타임, 대시 버튼 위 터치는 조이스틱이 가져가지 않음
				var p0: Vector2 = run.player.position
				run.try_dash()
				var hp0: float = run.player.hp
				run._hurt_player(10.0)
				_check(run.player.is_dashing() and run.player.hp == hp0 and run.player.dash_cd > 0.0, "대시 중 무적 + 쿨타임")
				run.try_dash()
				_check(run.player.dash_cd > 2.0, "쿨타임 중 대시 불가")
				var tev := InputEventScreenTouch.new()
				tev.pressed = true
				tev.index = 3
				tev.position = run.hud.dash_btn.get_global_rect().get_center()
				run.joystick._input(tev)
				_check(run.joystick.touch_index == -1, "대시 버튼 터치는 조이스틱 무시")
				run.player.position = p0
				GameData.left_hand = true
				run.hud.place_dash_button()
				var lx: float = run.hud.dash_btn.get_global_rect().position.x
				GameData.left_hand = false
				run.hud.place_dash_button()
				_check(lx < 100.0 and run.hud.dash_btn.get_global_rect().position.x > 400.0, "왼손 모드: 대시 버튼 위치 바뀜")
				# 부활 깃털 + 보스 2페이즈 + 콤보
				run.revives = 1
				run.player.invuln = 0.0
				run.player.dash_t = 0.0
				run._hurt_player(1e6)
				_check(not run.player.dead and not run.finished and absf(run.player.hp - run.player.max_hp * 0.4) < 0.01 and run.revives == 0, "부활 깃털로 한 번 부활")
				var b = run._spawn_enemy("queen", run.player.position + Vector2(0, -900))
				b.hp = b.max_hp * 0.4
				b.update(0.016, run.player.position)
				_check(b.enraged, "보스 체력 50% 미만이면 2페이즈")
				b.dead = true
				for i in 12:
					var j = run._spawn_enemy("jelly", run.player.position + Vector2(0, 2000))
					run._kill(j)
				run.hud.update_info(run)
				_check(run.streak == 12 and run.hud.streak_label.visible, "연속 처치 콤보 표시")
				# 정예 특성
				var el = run._spawn_enemy("elite", run.player.position + Vector2(0, 3000))
				var hp0e: float = el.max_hp
				el.apply_affix("giant")
				_check(el.max_hp > hp0e * 2.0 and el.visual_scale().x > 1.2, "거대 정예: 체력·크기 증가")
				var el2 = run._spawn_enemy("elite", run.player.position + Vector2(0, 3000))
				el2.apply_affix("regen")
				el2.hp = el2.max_hp * 0.5
				el2.update(1.0, run.player.position)
				_check(el2.hp > el2.max_hp * 0.52, "재생 정예: 체력 회복")
				el.dead = true
				el2.dead = true
				# 행운의 제단: 버프 적용 → 시간이 지나면 원래대로
				var dm0: float = run.player.damage_mult
				run._start_buff("might")
				_check(absf(run.player.damage_mult - dm0 - 0.5) < 0.001 and run.buff_t > 19.0, "제단 버프 적용")
				run.hud.update_info(run)
				_check(run.hud.buff_label.visible, "버프 남은 시간 표시")
				run._start_buff("swift")
				_check(absf(run.player.damage_mult - dm0) < 0.001, "버프 교체 시 이전 버프 해제")
				run._end_buff()
				var sh = run._drop("shrine", run.player.position + Vector2(0, 2000), 1)
				_check(sh != null and sh.kind == "shrine", "제단 생성")
				sh.dead = true
				# 승리 시 바닥 코인 자동 회수 (보스 처치 함수 직접 호출 전에 코인만 확인)
				var cpk := Pickup.new()
				cpk.kind = "coin"
				cpk.value = 7
				cpk.position = run.player.position + Vector2(3000, 0)
				run.pickups.append(cpk)
				_coin_probe = cpk
				# 폭탄 사탕 / 얼음 시계
				var near = run._spawn_enemy("mush", run.player.position + Vector2(150, 0))
				var far = run._spawn_enemy("mush", run.player.position + Vector2(3000, 0))
				var pk := Pickup.new()
				pk.kind = "bomb"
				run._collect(pk)
				_check(near.dead and not far.dead, "폭탄 사탕: 화면 안 적만 처치")
				pk = Pickup.new()
				pk.kind = "clock"
				run._collect(pk)
				_check(far.freeze_t >= 2.9, "얼음 시계: 모든 적 얼림")
				GameData.vibrate(10)
				_check(GameData.safe_margins(get_viewport())["top"] == 0.0, "데스크톱 안전 영역 0")
				var c0: int = run.coins
				run.boss = run._spawn_enemy("boss", run.player.position + Vector2(0, -2000))
				run.boss.hp = 1.0
				run.deal_damage(run.boss, 100.0, Vector2.ZERO, 0.0)
				_check(run.finished and _coin_probe.dead and run.coins >= c0 + 7, "승리하면 바닥 코인 자동 회수")
				print("RESULT OK" if errors.is_empty() else "RESULT FAIL %s" % str(errors))
				get_tree().quit()

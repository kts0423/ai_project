## 플레이어의 낚시: 던지기 → 기다리기 → 입질(찌가 잠김) → 챔질 → 감기. 누르고 있으면 감기고 줄이 팽팽해지며, 놓으면 느슨해지는 대신 끌려간다.
## 잡은 것과 미끼·낚싯대 닳음은 GameCommands가 처리한다.
class_name Fishing
extends RefCounted

enum { IDLE, FLY, WAIT, BITE, REEL }

var state := IDLE
var bait := ""  # 고른 미끼("" = 없음)
var hooked: Dictionary = {}  # 물린 것(fishing.json catch 항목)
var water := ""
var at := Vector3.ZERO  # 찌 자리
var line := 0.0  # 풀린 줄(m)
var tension := 0.0  # 1이면 끊어짐
var surging := false
var rng := RandomNumberGenerator.new()
var _left := 0.0
var _surge := 0.0
var _used_bait := ""
var _click_block := false  # 챌 때 누른 버튼으로 바로 감지 않게
var _view: FishingLine
var _reel_sound := 0.0


func active() -> bool:
	return state != IDLE


## 공격 버튼을 막 눌렀을 때.
func click(p: Player) -> void:
	match state:
		IDLE:
			GameCommands.gather.request_cast(p)
		WAIT, FLY:
			stop(p)
			Sfx.play_ui("reel", -4.0)
		BITE:
			state = REEL
			tension = float(FishingDB.cfg()["reel"]["start"])
			_surge = rng.randf_range(0.8, 1.6)
			surging = false
			Sfx.play("fish_bite", at)
			p.view_model.play_attack(0.5)


## 찌를 던진다(GameCommands가 물을 확인한 뒤 부름).
func cast(p: Player, to: Vector3, p_water: String, used_bait: String) -> void:
	at = to
	water = p_water
	_used_bait = used_bait
	state = FLY
	_left = float(FishingDB.cfg()["cast"]["sec"])
	line = p.get_eye_position().distance_to(to)
	tension = 0.0
	hooked = {}
	if _view == null or not is_instance_valid(_view):
		_view = FishingLine.new()
		p.get_parent().add_child(_view)
	_view.show_cast(tip(p), to, _left)
	p.view_model.play_attack(float(FishingDB.cfg()["cast"]["sec"]))
	Sfx.play_ui("swing", -4.0)


func stop(p: Player) -> void:
	if state == IDLE:
		return
	state = IDLE
	hooked = {}
	tension = 0.0
	if _view != null and is_instance_valid(_view):
		_view.visible = false
	if is_instance_valid(p):
		p.view_model.set_pull(0.0)


## 낚싯대 끝(월드).
func tip(p: Player) -> Vector3:
	return p.view_model.weapon.global_transform * Vector3(0, 0, -1.44)


func update(p: Player, delta: float) -> void:
	if state == IDLE:
		return
	var c := FishingDB.cfg()
	var eye := p.get_eye_position()
	if not FishingDB.is_rod(p.equipped_id) or p.stats.dead or p.water.swimming or p.build.active or eye.distance_to(at) > float(c["cast"]["leash"]) + 6.0:
		stop(p)
		return
	_left -= delta
	match state:
		FLY:
			if _left <= 0.0:
				state = WAIT
				_left = wait_time()
				Sfx.play("float_drop", at)
				Fx.burst("splash", at)
		WAIT:
			if _left <= 0.0:
				hooked = FishingDB.pick(water, _used_bait, rng)
				state = BITE
				_left = float(c["bite"])
				Sfx.play("fish_bite", at)
				Fx.burst("splash", at)
		BITE:
			if _left <= 0.0:
				GameCommands.gather.lose_bait(p, _used_bait)
				EventBus.notification.emit(L.t("입질을 놓쳤습니다") if _used_bait.is_empty() else L.t("입질을 놓쳤습니다. 미끼를 빼앗겼습니다"))
				stop(p)
				return
		REEL:
			_reel(p, delta)
	if state != IDLE and _view != null:
		_view.pose(tip(p), at, state, tension, delta)
		p.view_model.set_pull(tension if state == REEL else 0.0)


## 다음 입질까지의 시간(초).
func wait_time() -> float:
	var c := FishingDB.cfg()
	return rng.randf_range(float(c["wait"][0]), float(c["wait"][1])) / (float(c["baits"][_used_bait]["speed"]) * FishingDB.activity(WorldTime.hour, WorldTime.is_wet()))


func _reel(p: Player, delta: float) -> void:
	var c: Dictionary = FishingDB.cfg()["reel"]
	var power := float(hooked["power"])
	_surge -= delta
	if _surge <= 0.0:
		surging = not surging and power > 0.0
		var span: Array = c["surge_sec"] if surging else c["surge_every"]
		_surge = rng.randf_range(float(span[0]), float(span[1]))
		if surging:
			Fx.burst("splash", at)
	var pull := power * (float(c["surge"]) if surging else 1.0)
	var eye := p.get_eye_position()
	var dir := Vector3(eye.x - at.x, 0, eye.z - at.z)
	var gap := dir.length()
	dir = dir.normalized()
	if p.attack_held:
		tension += (float(c["strain"]) * (0.35 + power) + float(c["pull"]) * pull * (1.0 if surging else 0.35)) * delta
		at += dir * float(c["speed"]) * (1.0 - 0.45 * clampf(pull, 0.0, 1.0)) * delta
		_reel_sound -= delta
		if _reel_sound <= 0.0:
			_reel_sound = 0.42
			Sfx.play_ui("reel", -6.0)
	else:
		tension -= float(c["ease"]) * delta
		var away := at - dir * float(c["run"]) * pull * delta
		if not FishingDB.water_at(p.water.gen_of(p), away).is_empty():
			at = away
	tension = maxf(tension, 0.0)
	var g := p.water.gen_of(p)
	if g != null and g.water_level(at.x, at.z) > -INF:
		at.y = g.water_level(at.x, at.z)
	line = eye.distance_to(at)
	if tension >= 1.0:
		GameCommands.gather.break_line(p, _used_bait)
		stop(p)
	elif gap > float(c["max_line"]):
		GameCommands.gather.lose_bait(p, _used_bait)
		EventBus.notification.emit(L.t("줄이 다 풀려 놓쳤습니다"))
		stop(p)
	elif gap < float(c["land"]) or (g != null and FishingDB.water_at(g, at).is_empty() and gap < float(FishingDB.cfg()["cast"]["range"][1]) + 2.0):
		var got := hooked
		stop(p)
		GameCommands.gather.request_land_fish(p, got, _used_bait)


## 다음 미끼(가진 것만). 고른 미끼.
func next_bait(inv: Inventory) -> String:
	var order: Array = FishingDB.cfg()["bait_order"]
	var i := order.find(bait)
	for k in order.size():
		i = (i + 1) % order.size()
		if str(order[i]).is_empty() or inv.count_item(order[i]) > 0:
			bait = order[i]
			break
	return bait


## 지금 쓸 미끼: 고른 것이 떨어졌으면 없음.
func current_bait(inv: Inventory) -> String:
	return bait if not bait.is_empty() and inv.count_item(bait) > 0 else ""


## HUD 안내("" = 낚싯대를 들지 않음).
func hint(p: Player) -> String:
	if not FishingDB.is_rod(p.equipped_id):
		return ""
	match state:
		IDLE:
			var b := current_bait(p.inventory)
			return L.t("[좌클릭] 던지기 · [%s] 미끼: %s") % [InputSetup.first_key("reload"), L.t("없음") if b.is_empty() else "%s x%d" % [ItemDB.get_display_name(b), p.inventory.count_item(b)]]
		WAIT, FLY:
			return L.t("찌가 물속으로 쑥 들어가면 [좌클릭]")
		BITE:
			return L.t("입질! [좌클릭]")
	return L.t("[좌클릭] 누르고 있으면 감기 · 줄이 붉어지면 놓기 (%dm)") % ceili(line)

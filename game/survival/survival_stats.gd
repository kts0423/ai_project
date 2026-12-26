## 생존 수치: 체력·허기·갈증·스태미나·체온·출혈. 노드가 아닌 데이터 객체(테스트·서버 계산용).
## 수치끼리 연동된다: 허기/갈증 0 → 체력 감소, 갈증 낮음 → 스태미나 회복·이동 속도 감소,
## 허기·갈증 충분 → 체력 자연 회복, 출혈 → 체력 감소,
## 추위(체온 낮음) → 스태미나 회복 감소·허기 증가, 저체온 → 체력 감소, 더위 → 갈증 증가.
## 감염(좀비에 물림) → 점점 심해져 발열(체온↑ → 갈증↑)·체력 회복 멈춤·체력 감소, 항생제로 낮춘다.
## 피로(깨어 있으면 쌓임, 침대에서 자면 풀림) → 스태미나 회복 감소, 심하면 이동 속도·체력 회복 감소.
## 백신(감염을 없애고 한동안 걸리지 않게 함).
## 골절(높은 곳에서 떨어짐·내려치기·돌·깔림) → 다리: 느려지고 달리지 못함, 팔: 조준이 흔들리고 손이 느려짐.
## 부목을 대면 덜 불편하고 빨리 붙는다. 진통제는 잠시 덜 아프게 한다.
## 중독(독한 공기·오염체) → 기침(좀비가 들음)·스태미나 회복 감소, 심하면 체력 감소. 맑은 공기에서 서서히 빠지고 해독제가 낮춘다.
class_name SurvivalStats
extends RefCounted

signal changed
signal died
signal injured(part: String)
signal healed(part: String)

const CONFIG_PATH := "res://data/survival.json"

var cfg: Dictionary
var health: float
var hunger: float
var thirst: float
var stamina: float
## 체온(°C)
var body_temp: float
var bleeding := false
var bleed_left := 0.0  # 붕대가 없어도 이만큼(초) 지나면 피가 멎는다. 다시 물리면 처음부터
var dead := false
## 감염 0~100(0 = 감염 안 됨). 100이면 빠르게 죽는다.
var infection := 0.0
## 피로 0~100(0 = 푹 잠).
var fatigue := 0.0
## 백신이 듣는 남은 시간(초). 있는 동안에는 물려도 감염되지 않는다.
var immune_left := 0.0
## 마지막 apply_effects에서 배탈이 났는가(끓이지 않은 빗물 등, 효과 "upset")
var last_upset := false
## 배탈이 난 뒤 이만큼(초)은 다시 나지 않는다: 목말라 거푸 마실 때 허기까지 바닥나지 않게
const UPSET_REST := 120.0
var _upset_rest := 0.0
## 부러진 곳 {"leg"/"arm": {"left": 나을 때까지 남은 정도 1~0, "splint": 부목을 댔는가}}
var fractures: Dictionary = {}
## 진통제가 듣는 남은 시간(초)
var numb_left := 0.0
## 지금 있는 곳의 아늑함 0~100(Player가 적는다)과, 푹 쉰 효과가 남은 시간(초)
var comfort := 0.0
var rested := 0.0
## 섞는 요리의 힘이 남은 시간(초): 종류(data/survival.json meal) -> 초
var meals: Dictionary = {}
## 중독 0~100과, 지금 몸에 들어오는 독 0~1(Breathing이 적는다)
var toxin := 0.0
var toxic_dose := 0.0
## 배탈·골절 확률 굴림(시험은 seed를 정해 결과를 고정)
var rng := RandomNumberGenerator.new()

var _stamina_regen_wait := 0.0


func _init(config: Dictionary = {}) -> void:
	rng.randomize()
	cfg = config if not config.is_empty() else DataFiles.load_dict(CONFIG_PATH)
	reset()


func reset() -> void:
	health = max_of("health")
	hunger = max_of("hunger")
	thirst = max_of("thirst")
	stamina = max_of("stamina")
	body_temp = _c("temperature", "normal")
	bleeding = false
	dead = false
	infection = 0.0
	immune_left = 0.0
	fatigue = 0.0
	fractures = {}
	numb_left = 0.0
	meals = {}
	toxin = 0.0
	toxic_dose = 0.0
	_stamina_regen_wait = 0.0
	changed.emit()


## 쓰러졌다 깨어난다(data/survival.json respawn). 배고픔·목마름·피로·감염은 이어지고, 골절·출혈만 낫는다.
func revive() -> void:
	var kept := [hunger, thirst, fatigue, infection, immune_left]
	reset()
	health = _c("respawn", "health")
	hunger = maxf(kept[0], _c("respawn", "hunger"))
	thirst = maxf(kept[1], _c("respawn", "thirst"))
	fatigue = kept[2]
	infection = minf(kept[3] * _c("respawn", "infection"), _c("respawn", "infection_top"))
	immune_left = kept[4]
	changed.emit()


func max_of(stat: String) -> float:
	return float(cfg[stat]["max"])


func _c(section: String, key: String) -> float:
	return float(cfg[section][key])


## 매 물리 프레임 호출. sprinting = 실제로 달리는 중(입력+이동).
## ambient_c = 몸이 느끼는 기온, wet = 젖은 정도(0~1).
func tick(delta: float, sprinting: bool, ambient_c: float = 20.0, wet: float = 0.0) -> void:
	if dead:
		return
	_digest(delta)
	_update_body_temp(delta, sprinting, ambient_c, wet)
	var hunger_rate := _c("hunger", "decay_per_sec") * (_c("hunger", "sprint_multiplier") if sprinting else 1.0)
	var thirst_rate := _c("thirst", "decay_per_sec") * (_c("thirst", "sprint_multiplier") if sprinting else 1.0)
	if is_cold():
		hunger_rate *= _c("temperature", "cold_hunger_multiplier")
	if is_hot():
		thirst_rate *= _c("temperature", "heat_thirst_multiplier")
	hunger_rate *= meal_power("drain")
	thirst_rate *= meal_power("drain")
	hunger = maxf(0.0, hunger - hunger_rate * delta)
	thirst = maxf(0.0, thirst - thirst_rate * delta)
	var tiring := _c("fatigue", "per_sec") * (_c("fatigue", "sprint_multiplier") if sprinting else 1.0)
	if rested > 0.0:
		tiring *= _c("comfort", "rested_fatigue")
	fatigue = clampf(fatigue + (tiring * (1.0 - coziness()) - _c("comfort", "rest") * coziness()) * delta, 0.0, max_of("fatigue"))
	_update_rested(delta)
	_grow_infection(delta)
	_absorb_toxin(delta)
	numb_left = maxf(0.0, numb_left - delta)
	_upset_rest = maxf(0.0, _upset_rest - delta)
	if not sprinting:  # 다친 다리로 뛰는 동안에는 낫지 않는다
		_knit(delta)
	tick_stamina(delta, sprinting)
	_health_step(delta)
	changed.emit()


## 스태미나만. 남의 방에 온 사람은 이것만 스스로 셈한다(달리기·점프가 늦지 않게).
func tick_stamina(delta: float, sprinting: bool) -> void:
	if sprinting:
		stamina = maxf(0.0, stamina - _c("stamina", "sprint_cost_per_sec") * delta)
		_stamina_regen_wait = _c("stamina", "regen_delay_sec")
	elif _stamina_regen_wait > 0.0:
		_stamina_regen_wait = maxf(0.0, _stamina_regen_wait - delta)
	else:
		var regen := _c("stamina", "regen_per_sec") * meal_power("stamina")
		if rested > 0.0:
			regen *= _c("comfort", "rested_stamina")
		if is_thirsty():
			regen *= _c("thirst", "low_stamina_regen_multiplier")
		if is_cold():
			regen *= _c("temperature", "cold_stamina_regen_multiplier")
		if is_hot():
			regen *= _c("temperature", "hot_stamina_regen_multiplier")
		if is_fevered():
			regen *= _c("infection", "stamina_regen_multiplier")
		if is_poisoned():
			regen *= _c("toxin", "stamina_regen_multiplier")
		if is_exhausted():
			regen *= _c("fatigue", "exhausted_stamina_regen_multiplier")
		elif is_tired():
			regen *= _c("fatigue", "tired_stamina_regen_multiplier")
		stamina = minf(max_of("stamina"), stamina + regen * delta)


func _digest(delta: float) -> void:
	for kind: String in meals.keys():
		meals[kind] -= delta
		if meals[kind] <= 0.0:
			meals.erase(kind)


## 먹은 요리가 주는 힘(배율). 그런 요리를 먹지 않았으면 none.
func meal_power(what: String, none := 1.0) -> float:
	for kind: String in meals:
		if cfg["meal"][kind].has(what):
			return float(cfg["meal"][kind][what])
	return none


## 아늑함이 몸에 주는 힘 0~1. 침대 하나만 놓인 곳처럼 home보다 낮으면 0.
func coziness() -> float:
	return clampf(comfort / _c("comfort", "max"), 0.0, 1.0) if is_home() else 0.0


## 아늑한 집에 있는가(푹 쉼이 줄지 않고 쌓인다).
func is_home() -> bool:
	return comfort >= _c("comfort", "home")


## 푹 쉼: 아늑한 집에서 쌓이고, 나가 있는 동안 줄어든다.
func _update_rested(delta: float) -> void:
	if is_home():
		var cap := _c("comfort", "rested_max") * coziness()
		if rested < cap:
			rested = minf(cap, rested + _c("comfort", "fill") * delta)
	else:
		rested = maxf(0.0, rested - delta)


## 체력 감소(굶주림·탈수·출혈·저체온·감염) 또는 자연 회복.
func _health_step(delta: float) -> void:
	var dmg := 0.0
	if hunger <= 0.0:
		dmg += _c("hunger", "starve_damage_per_sec")
	if thirst <= 0.0:
		dmg += _c("thirst", "dehydrate_damage_per_sec")
	if bleeding:
		dmg += _c("bleeding", "damage_per_sec")
		if bleed_left <= 0.0:
			bleed_left = _c("bleeding", "stops_after_sec")
		bleed_left -= delta
		bleeding = bleed_left > 0.0
	if is_hypothermic():
		dmg += _c("temperature", "hypothermia_damage_per_sec")
	if is_heatstruck():
		dmg += _c("temperature", "heatstroke_damage_per_sec")
	dmg += infection_drain() + toxin_drain()
	if dmg > 0.0:
		_apply_damage(dmg * delta)
	elif can_regen_health():
		health = minf(max_of("health"), health + _c("health", "regen_per_sec") * (1.0 + _c("comfort", "health_regen") * coziness()) * delta)


## 자연 회복 조건: 배·목이 충분하고, 열이 없고, 기진맥진하지 않음.
func can_regen_health() -> bool:
	return hunger > _c("health", "regen_needs_hunger_above") and thirst > _c("health", "regen_needs_thirst_above") \
		and not is_fevered() and not is_exhausted() and not is_poisoned()


func _grow_infection(delta: float) -> void:
	immune_left = maxf(0.0, immune_left - delta)
	if infection > 0.0:
		infection = minf(max_of("infection"), infection + _c("infection", "growth_per_sec") * delta)


## 독한 공기에서는 들이마신 만큼 쌓이고, 맑은 공기에서는 서서히 빠진다.
func _absorb_toxin(delta: float) -> void:
	if toxic_dose > 0.01:
		toxin = minf(max_of("toxin"), toxin + toxic_dose * _c("toxin", "per_sec") * delta)
	elif toxin > 0.0:
		toxin = maxf(0.0, toxin - _c("toxin", "recover_per_sec") * delta)


## 독이 한꺼번에 들어온다(오염체에게 맞음).
func poison(amount: float) -> void:
	if not dead and amount > 0.0:
		toxin = minf(max_of("toxin"), toxin + amount)
		changed.emit()


## 기침이 나는 정도.
func is_poisoned() -> bool:
	return toxin >= _c("toxin", "cough_at")


func is_badly_poisoned() -> bool:
	return toxin >= _c("toxin", "drain_at")


## 중독 단계별 초당 체력 감소.
func toxin_drain() -> float:
	if toxin >= max_of("toxin"):
		return _c("toxin", "terminal_drain_per_sec")
	return _c("toxin", "drain_per_sec") if is_badly_poisoned() else 0.0


## 감염 단계별 초당 체력 감소(50 이상 조금, 75 이상 많이, 100이면 매우 빠르게).
func infection_drain() -> float:
	if infection >= max_of("infection"):
		return _c("infection", "terminal_drain_per_sec")
	if infection >= _c("infection", "severe_at"):
		return _c("infection", "severe_drain_per_sec")
	if infection >= _c("infection", "drain_at"):
		return _c("infection", "drain_per_sec")
	return 0.0


## 잠자는 동안 1단계(침대, 시간 건너뛰기): 피로가 풀리고 허기·갈증은 천천히 줄고 감염은 그대로 진행한다.
## ambient_c = 잠자리 기온(지붕 아래라 젖지 않음).
func sleep_tick(delta: float, ambient_c: float = 20.0) -> void:
	if dead:
		return
	_digest(delta)
	_update_body_temp(delta, false, ambient_c, 0.0)
	hunger = maxf(0.0, hunger - _c("hunger", "decay_per_sec") * _c("fatigue", "sleep_hunger_multiplier") * meal_power("drain") * delta)
	thirst = maxf(0.0, thirst - _c("thirst", "decay_per_sec") * _c("fatigue", "sleep_thirst_multiplier") * meal_power("drain") * delta)
	fatigue = maxf(0.0, fatigue - _c("fatigue", "sleep_recover_per_sec") * (1.0 + _c("comfort", "sleep") * coziness()) * delta)
	_update_rested(delta)
	_grow_infection(delta)
	_absorb_toxin(delta)
	numb_left = maxf(0.0, numb_left - delta)
	_knit(delta * _c("injury", "sleep_heal_multiplier"))
	stamina = max_of("stamina")
	_stamina_regen_wait = 0.0
	_health_step(delta)
	changed.emit()


## 기온·젖음·달리기로 정해지는 목표 체온.
func target_body_temp(ambient_c: float, wet: float, sprinting: bool) -> float:
	var t := _c("temperature", "normal")
	if is_fevered():
		t += _c("infection", "fever_temp_c")
	var lo := _c("temperature", "comfort_low_c")
	var hi := _c("temperature", "comfort_high_c")
	if ambient_c < lo:
		ambient_c = minf(lo, ambient_c + meal_power("ambient", 0.0))
		t -= (lo - ambient_c) * _c("temperature", "cold_per_degree")
	elif ambient_c > hi:
		t += (ambient_c - hi) * _c("temperature", "heat_per_degree")
	t -= _c("temperature", "wet_penalty") * wet
	if sprinting:
		t += _c("temperature", "sprint_bonus")
	return clampf(t, _c("temperature", "min"), _c("temperature", "max"))


func _update_body_temp(delta: float, sprinting: bool, ambient_c: float, wet: float) -> void:
	body_temp = move_toward(body_temp, target_body_temp(ambient_c, wet, sprinting), _c("temperature", "change_per_sec") * delta)


func is_cold() -> bool:
	return body_temp < _c("temperature", "cold_threshold")


func is_hypothermic() -> bool:
	return body_temp < _c("temperature", "hypothermia_threshold")


## 열사병: 더위에 달리거나 두껍게 입고 오래 있으면 온다. 열이 나는 것(감염)만으로는 여기까지 오르지 않는다.
func is_heatstruck() -> bool:
	return body_temp > _c("temperature", "heatstroke_threshold")


func is_hot() -> bool:
	return body_temp > _c("temperature", "heat_threshold")


func is_thirsty() -> bool:
	return thirst < _c("thirst", "low_threshold")


func is_immune() -> bool:
	return immune_left > 0.0


func is_infected() -> bool:
	return infection > 0.0


## 감염이 열이 날 만큼 진행됨(체온↑, 체력 회복 멈춤, 스태미나 회복 감소).
func is_fevered() -> bool:
	return infection >= _c("infection", "fever_at")


func is_severely_infected() -> bool:
	return infection >= _c("infection", "severe_at")


func is_tired() -> bool:
	return fatigue >= _c("fatigue", "tired_at")


func is_exhausted() -> bool:
	return fatigue >= _c("fatigue", "exhausted_at")


# --- 골절 ---

## hit 방식으로 amount만큼 다쳤을 때(방어구가 막고 난 뒤의 피해) 뼈가 부러지는지 굴린다. 부러진 곳("leg"/"arm"), 아니면 "".
func try_injure(hit: String, amount: float) -> String:
	var c: Dictionary = (cfg["injury"]["causes"] as Dictionary).get(hit, {})
	if dead or c.is_empty() or amount <= float(c["from"]):
		return ""
	if rng.randf() >= (amount - float(c["from"])) / (float(c["full"]) - float(c["from"])):
		return ""
	var parts: Dictionary = c["parts"]
	var total := 0.0
	for part: String in parts:
		total += float(parts[part])
	var r := rng.randf() * total
	for part: String in parts:
		r -= float(parts[part])
		if r <= 0.0:
			fracture(part)
			return part
	return ""


## 부러진다. 낫던 중이면 처음부터 다시, 댔던 부목도 망가진다.
func fracture(part: String) -> void:
	fractures[part] = {"left": 1.0, "splint": false}
	injured.emit(part)
	changed.emit()


## 부목을 댄다: 안 댄 곳 가운데 다리 먼저. 댈 곳이 없으면 false.
func splint() -> bool:
	for part: String in ["leg", "arm"]:
		if fractures.has(part) and not fractures[part]["splint"]:
			fractures[part]["splint"] = true
			return true
	return false


func _knit(delta: float) -> void:
	for part: String in fractures.keys():
		var f: Dictionary = fractures[part]
		f["left"] -= delta / _c("injury", "splint_heal_sec" if f["splint"] else "heal_sec")
		if f["left"] <= 0.0:
			fractures.erase(part)
			healed.emit(part)


## 그곳을 다쳐 불편한 정도 0(멀쩡)~1(부러진 채). 부목과 진통제가 줄인다.
func _penalty(part: String) -> float:
	if not fractures.has(part):
		return 0.0
	return (_c("injury", "splint_penalty") if fractures[part]["splint"] else 1.0) * (_c("injury", "numb_penalty") if numb_left > 0.0 else 1.0)


func leg_penalty() -> float:
	return _penalty("leg")


func arm_penalty() -> float:
	return _penalty("arm")


## 재장전·활 당기기에 걸리는 시간 배율.
func arm_slowdown() -> float:
	return lerpf(1.0, _c("injury", "arm_slowdown"), arm_penalty())


## 휘두르는 힘 배율.
func arm_strength() -> float:
	return lerpf(1.0, _c("injury", "arm_strength"), arm_penalty())


func jump_multiplier() -> float:
	return lerpf(1.0, _c("injury", "leg_jump"), leg_penalty())


func _can_run() -> bool:
	return leg_penalty() <= _c("injury", "run_below")


## 이동 속도 배율(갈증 낮음·기진맥진·심한 감염·다리 골절이면 감소, 곱해짐).
func speed_multiplier() -> float:
	var m := _c("thirst", "low_speed_multiplier") if is_thirsty() else 1.0
	if is_exhausted():
		m *= _c("fatigue", "exhausted_speed_multiplier")
	if is_severely_infected():
		m *= _c("infection", "severe_speed_multiplier")
	return m * lerpf(1.0, _c("injury", "leg_speed"), leg_penalty())


func can_start_sprint() -> bool:
	return stamina >= _c("stamina", "sprint_min_to_start") and _can_run()


func can_keep_sprinting() -> bool:
	return stamina > 0.0 and _can_run()


## 스태미나를 쓴다. 모자라면 쓰지 않고 false.
func spend_stamina(amount: float) -> bool:
	if dead or stamina < amount:
		return false
	stamina -= amount
	_stamina_regen_wait = _c("stamina", "regen_delay_sec")
	changed.emit()
	return true


func jump_cost() -> float:
	return _c("stamina", "jump_cost")


func take_damage(amount: float, cause_bleeding := false, cause_infection := false) -> void:
	if dead or amount <= 0.0:
		return
	if cause_bleeding:
		bleeding = true
		bleed_left = _c("bleeding", "stops_after_sec")
	if cause_infection:
		infect()
	_apply_damage(amount)
	changed.emit()


## 물려서 감염: 처음이면 시작 값, 이미 감염됐으면 더 심해진다. 처음 감염이면 true.
func infect() -> bool:
	if dead or is_immune():
		return false
	var first := infection <= 0.0
	infection = minf(max_of("infection"), _c("infection", "start") if first else infection + _c("infection", "rebite_add"))
	changed.emit()
	return first


## 아이템 사용 효과 적용. 적용된 항목이 하나라도 있으면 true.
func apply_effects(effects: Dictionary) -> bool:
	last_upset = false
	if dead or effects.is_empty():
		return false
	var applied := false
	for key: String in effects:
		var v: Variant = effects[key]
		match key:
			"health":
				health = clampf(health + float(v), 0.0, max_of("health"))
				applied = true
			"hunger":
				hunger = clampf(hunger + float(v), 0.0, max_of("hunger"))
				applied = true
			"thirst":
				thirst = clampf(thirst + float(v), 0.0, max_of("thirst"))
				applied = true
			"stamina":
				stamina = clampf(stamina + float(v), 0.0, max_of("stamina"))
				applied = true
			"stop_bleeding":
				if bool(v):
					bleeding = false
					applied = true
			"cure_infection":
				# 감염이 없으면 쓰지 않는다(항생제를 헛되이 먹지 않게)
				if infection > 0.0:
					infection = maxf(0.0, infection - float(v))
					applied = true
			"cure_toxin":
				# 중독되지 않았으면 쓰지 않는다
				if toxin > 0.0:
					toxin = maxf(0.0, toxin - float(v))
					applied = true
			"vaccine":
				infection = 0.0
				immune_left = maxf(immune_left, float(v))
				applied = true
			"splint":
				# 부러진 곳이 없으면 쓰지 않는다
				applied = splint() or applied
			"numb":
				numb_left = maxf(numb_left, float(v))
				applied = true
			"fatigue":
				fatigue = clampf(fatigue + float(v), 0.0, max_of("fatigue"))
				applied = true
			"body_temp":
				var t: Dictionary = cfg.get("temperature", {})
				body_temp = clampf(body_temp + float(v), float(t.get("min", 30.0)), float(t.get("normal", 37.0)) + 0.5)
				applied = true
			"meal":
				var kind := str(v["kind"])
				meals[kind] = maxf(float(meals.get(kind, 0.0)), float(v["sec"]))
				applied = true
			"upset":
				pass  # 다른 효과를 다 적용한 뒤 굴린다(아래)
			_:
				push_warning("SurvivalStats: 모르는 효과 '%s'" % key)
	var drink := float(effects.get("thirst", 0.0))
	if applied and drink > 0.0 and body_temp > _c("temperature", "normal"):  # 더울 때 마시면 몸이 식는다
		body_temp = maxf(_c("temperature", "normal"), body_temp - drink * _c("temperature", "drink_cool"))
	# 배탈: {chance, hunger, thirst} — chance 확률로 허기·갈증을 잃는다(먹은 효과 뒤에 적용)
	var up: Variant = effects.get("upset")
	if applied and _upset_rest <= 0.0 and typeof(up) == TYPE_DICTIONARY and rng.randf() < float(up.get("chance", 0.0)):
		last_upset = true
		_upset_rest = UPSET_REST
		hunger = clampf(hunger + float(up.get("hunger", 0.0)), 0.0, max_of("hunger"))
		thirst = clampf(thirst + float(up.get("thirst", 0.0)), 0.0, max_of("thirst"))
	if health <= 0.0:
		_die()
	changed.emit()
	return applied


func _apply_damage(amount: float) -> void:
	health = maxf(0.0, health - amount)
	if health <= 0.0:
		_die()


func _die() -> void:
	if dead:
		return
	dead = true
	bleeding = false
	died.emit()


func to_dict() -> Dictionary:
	return {"health": health, "hunger": hunger, "thirst": thirst, "stamina": stamina, "body_temp": body_temp, "bleeding": bleeding, "bleed_left": bleed_left, "dead": dead,
		"infection": infection, "fatigue": fatigue, "fractures": fractures.duplicate(true), "numb": numb_left,
		"immune": immune_left, "rested": rested, "meals": meals.duplicate(), "toxin": toxin}


func from_dict(d: Dictionary) -> void:
	health = clampf(float(d.get("health", max_of("health"))), 0.0, max_of("health"))
	hunger = clampf(float(d.get("hunger", max_of("hunger"))), 0.0, max_of("hunger"))
	thirst = clampf(float(d.get("thirst", max_of("thirst"))), 0.0, max_of("thirst"))
	stamina = clampf(float(d.get("stamina", max_of("stamina"))), 0.0, max_of("stamina"))
	body_temp = clampf(float(d.get("body_temp", _c("temperature", "normal"))), _c("temperature", "min"), _c("temperature", "max"))
	bleeding = bool(d.get("bleeding", false))
	bleed_left = clampf(float(d.get("bleed_left", _c("bleeding", "stops_after_sec"))), 0.0, _c("bleeding", "stops_after_sec")) if bleeding else 0.0
	infection = clampf(float(d.get("infection", 0.0)), 0.0, max_of("infection"))  # 예전 저장은 0
	immune_left = maxf(0.0, float(d.get("immune", 0.0)))
	rested = clampf(float(d.get("rested", 0.0)), 0.0, _c("comfort", "rested_max"))
	fatigue = clampf(float(d.get("fatigue", 0.0)), 0.0, max_of("fatigue"))
	numb_left = maxf(0.0, float(d.get("numb", 0.0)))
	toxin = clampf(float(d.get("toxin", 0.0)), 0.0, max_of("toxin"))
	toxic_dose = 0.0
	meals = {}
	var eaten: Variant = d.get("meals")
	if eaten is Dictionary:
		for kind: Variant in eaten:
			if cfg.get("meal", {}).has(kind) and str(kind) != "_comment" and float(eaten[kind]) > 0.0:
				meals[str(kind)] = float(eaten[kind])
	fractures = {}
	var broken: Variant = d.get("fractures")
	if broken is Dictionary:
		for part: String in ["leg", "arm"]:
			if broken.get(part) is Dictionary:
				fractures[part] = {"left": clampf(float(broken[part].get("left", 1.0)), 0.01, 1.0), "splint": bool(broken[part].get("splint", false))}
	dead = bool(d.get("dead", false)) or health <= 0.0
	_stamina_regen_wait = 0.0
	changed.emit()

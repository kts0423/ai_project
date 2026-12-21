## 생존 수치: 체력·허기·갈증·스태미나·체온·출혈. 노드가 아닌 데이터 객체(테스트·서버 계산용).
## 수치끼리 연동된다: 허기/갈증 0 → 체력 감소, 갈증 낮음 → 스태미나 회복·이동 속도 감소,
## 허기·갈증 충분 → 체력 자연 회복, 출혈 → 체력 감소,
## 추위(체온 낮음) → 스태미나 회복 감소·허기 증가, 저체온 → 체력 감소, 더위 → 갈증 증가.
class_name SurvivalStats
extends RefCounted

signal changed
signal died

const CONFIG_PATH := "res://data/survival.json"

var cfg: Dictionary
var health: float
var hunger: float
var thirst: float
var stamina: float
## 체온(°C)
var body_temp: float
var bleeding := false
var dead := false
## 마지막 apply_effects에서 배탈이 났는가(끓이지 않은 빗물 등, 효과 "upset")
var last_upset := false
## 배탈 확률 굴림(시험은 seed를 정해 결과를 고정)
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
	_stamina_regen_wait = 0.0
	changed.emit()


func max_of(stat: String) -> float:
	return float(cfg[stat]["max"])


func _c(section: String, key: String) -> float:
	return float(cfg[section][key])


## 매 물리 프레임 호출. sprinting = 실제로 달리는 중(입력+이동).
## ambient_c = 바깥 기온, wet = 비에 젖는 중.
func tick(delta: float, sprinting: bool, ambient_c: float = 20.0, wet: bool = false) -> void:
	if dead:
		return
	_update_body_temp(delta, sprinting, ambient_c, wet)
	var hunger_rate := _c("hunger", "decay_per_sec") * (_c("hunger", "sprint_multiplier") if sprinting else 1.0)
	var thirst_rate := _c("thirst", "decay_per_sec") * (_c("thirst", "sprint_multiplier") if sprinting else 1.0)
	if is_cold():
		hunger_rate *= _c("temperature", "cold_hunger_multiplier")
	if is_hot():
		thirst_rate *= _c("temperature", "heat_thirst_multiplier")
	hunger = maxf(0.0, hunger - hunger_rate * delta)
	thirst = maxf(0.0, thirst - thirst_rate * delta)

	if sprinting:
		stamina = maxf(0.0, stamina - _c("stamina", "sprint_cost_per_sec") * delta)
		_stamina_regen_wait = _c("stamina", "regen_delay_sec")
	elif _stamina_regen_wait > 0.0:
		_stamina_regen_wait = maxf(0.0, _stamina_regen_wait - delta)
	else:
		var regen := _c("stamina", "regen_per_sec")
		if is_thirsty():
			regen *= _c("thirst", "low_stamina_regen_multiplier")
		if is_cold():
			regen *= _c("temperature", "cold_stamina_regen_multiplier")
		stamina = minf(max_of("stamina"), stamina + regen * delta)

	var dmg := 0.0
	if hunger <= 0.0:
		dmg += _c("hunger", "starve_damage_per_sec")
	if thirst <= 0.0:
		dmg += _c("thirst", "dehydrate_damage_per_sec")
	if bleeding:
		dmg += _c("bleeding", "damage_per_sec")
	if is_hypothermic():
		dmg += _c("temperature", "hypothermia_damage_per_sec")
	if dmg > 0.0:
		_apply_damage(dmg * delta)
	elif hunger > _c("health", "regen_needs_hunger_above") and thirst > _c("health", "regen_needs_thirst_above"):
		health = minf(max_of("health"), health + _c("health", "regen_per_sec") * delta)
	changed.emit()


## 기온·젖음·달리기로 정해지는 목표 체온.
func target_body_temp(ambient_c: float, wet: bool, sprinting: bool) -> float:
	var t := _c("temperature", "normal")
	var lo := _c("temperature", "comfort_low_c")
	var hi := _c("temperature", "comfort_high_c")
	if ambient_c < lo:
		t -= (lo - ambient_c) * _c("temperature", "cold_per_degree")
	elif ambient_c > hi:
		t += (ambient_c - hi) * _c("temperature", "heat_per_degree")
	if wet:
		t -= _c("temperature", "wet_penalty")
	if sprinting:
		t += _c("temperature", "sprint_bonus")
	return clampf(t, _c("temperature", "min"), _c("temperature", "max"))


func _update_body_temp(delta: float, sprinting: bool, ambient_c: float, wet: bool) -> void:
	body_temp = move_toward(body_temp, target_body_temp(ambient_c, wet, sprinting), _c("temperature", "change_per_sec") * delta)


func is_cold() -> bool:
	return body_temp < _c("temperature", "cold_threshold")


func is_hypothermic() -> bool:
	return body_temp < _c("temperature", "hypothermia_threshold")


func is_hot() -> bool:
	return body_temp > _c("temperature", "heat_threshold")


func is_thirsty() -> bool:
	return thirst < _c("thirst", "low_threshold")


## 이동 속도 배율(갈증 낮으면 감소).
func speed_multiplier() -> float:
	return _c("thirst", "low_speed_multiplier") if is_thirsty() else 1.0


func can_start_sprint() -> bool:
	return stamina >= _c("stamina", "sprint_min_to_start")


func can_keep_sprinting() -> bool:
	return stamina > 0.0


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


func take_damage(amount: float, cause_bleeding := false) -> void:
	if dead or amount <= 0.0:
		return
	if cause_bleeding:
		bleeding = true
	_apply_damage(amount)
	changed.emit()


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
			"body_temp":
				var t: Dictionary = cfg.get("temperature", {})
				body_temp = clampf(body_temp + float(v), float(t.get("min", 30.0)), float(t.get("normal", 37.0)) + 0.5)
				applied = true
			"upset":
				pass  # 다른 효과를 다 적용한 뒤 굴린다(아래)
			_:
				push_warning("SurvivalStats: 모르는 효과 '%s'" % key)
	# 배탈: {chance, hunger, thirst} — chance 확률로 허기·갈증을 잃는다(먹은 효과 뒤에 적용)
	var up: Variant = effects.get("upset")
	if applied and typeof(up) == TYPE_DICTIONARY and rng.randf() < float(up.get("chance", 0.0)):
		last_upset = true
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
	return {"health": health, "hunger": hunger, "thirst": thirst, "stamina": stamina, "body_temp": body_temp, "bleeding": bleeding, "dead": dead}


func from_dict(d: Dictionary) -> void:
	health = clampf(float(d.get("health", max_of("health"))), 0.0, max_of("health"))
	hunger = clampf(float(d.get("hunger", max_of("hunger"))), 0.0, max_of("hunger"))
	thirst = clampf(float(d.get("thirst", max_of("thirst"))), 0.0, max_of("thirst"))
	stamina = clampf(float(d.get("stamina", max_of("stamina"))), 0.0, max_of("stamina"))
	body_temp = clampf(float(d.get("body_temp", _c("temperature", "normal"))), _c("temperature", "min"), _c("temperature", "max"))
	bleeding = bool(d.get("bleeding", false))
	dead = bool(d.get("dead", false)) or health <= 0.0
	_stamina_regen_wait = 0.0
	changed.emit()

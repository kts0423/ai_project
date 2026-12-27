## 함께 하기 점검용 봇: play_through의 실제 입력으로 방의 목표를 따라간다. net_play.gd가 방장과 손님 게임에 하나씩 붙인다.
## 화면은 그리지 않는다. 목표는 방 모두의 것이라, 다른 사람이 이룬 일은 건너뛴다.
extends "res://tools/play_through.gd"

const TOOLS := {"axe": "stone_axe", "plan": "building_plan"}  # 목표는 한 사람만 이루면 되지만 도구는 저마다 있어야 한다

var _goal := ""  # 지금 하는 목표. 누가 먼저 이루면 하던 일을 그만둔다


func _ready() -> void:
	pass


func shot(_what: String) -> void:
	pass


## 손님은 부탁한 결과가 돌아올 때까지 더 기다린다.
func settle() -> void:
	await wait(5 if not p.mirror else 14 + int((Net.people[0] as NetPerson).lag * 0.06 * 1.5))


func _is_over() -> bool:
	return not _goal.is_empty() and p.objectives.current().get("id", "") != _goal


func go(to: Vector3, reach := 1.8, limit := 240.0) -> bool:
	return not _is_over() and await super(to, reach, limit)


func choose_piece(type: String) -> bool:
	return not _is_over() and await super(type)


func interact_with(n: Node3D, at := Vector3.INF) -> bool:
	return not _is_over() and await super(n, at)


## until 목표에 이르거나 sec초가 지날 때까지. {goal: 멈춘 목표, sec, done: 내가 하는 동안 이룬 목표들}
func play(sec: float) -> Dictionary:
	t0 = Time.get_ticks_msec()
	few = true
	max_tries = 40
	var heard := func(t: String) -> void: say("알림: " + t)
	EventBus.notification.connect(heard)
	_bind()
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
	var order: Array = Objectives.list().map(func(o: Dictionary) -> String: return o["id"])
	var done: Array = []
	var stop := func() -> bool: return Time.get_ticks_msec() - t0 > sec * 1000.0 or p.objectives.is_finished() or p.objectives.current()["id"] == until
	while not stop.call():
		var id: String = p.objectives.current()["id"]
		_bind()
		await _care()
		for tool: String in TOOLS:
			if order.find(id) > order.find(tool) and p.inventory.count_item(TOOLS[tool]) == 0:
				await call("do_" + tool)
		say("-- 목표 " + id)
		_goal = id
		await call("do_" + id)
		_goal = ""
		await settle()
		if p.objectives.current()["id"] != id:
			done.append(id)
	release_all()
	EventBus.notification.disconnect(heard)
	if p.build.active:
		await act("toggle_build")
	return {"goal": p.objectives.current().get("id", ""), "sec": (Time.get_ticks_msec() - t0) / 1000, "done": done}

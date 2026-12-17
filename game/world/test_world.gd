## Phase 1 테스트 월드. 빠른 저장/불러오기 입력과 월드 상태(주운 아이템) 저장을 맡는다.
extends Node3D

const PERSIST_KEY := "world"


func _ready() -> void:
	add_to_group("persist")
	var seen := {}
	for p in get_tree().get_nodes_in_group("pickups"):
		if p.pickup_id.is_empty() or seen.has(p.pickup_id):
			push_error("pickup_id가 비었거나 중복: '%s' (%s)" % [p.pickup_id, p.get_path()])
		seen[p.pickup_id] = true


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("quick_save"):
		SaveSystem.save_game("quicksave")
	elif event.is_action_pressed("quick_load"):
		SaveSystem.load_game("quicksave")


func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var pickups := {}
	for p in get_tree().get_nodes_in_group("pickups"):
		if is_ancestor_of(p):
			pickups[p.pickup_id] = p.quantity
	return {"pickups": pickups}


func load_state(data: Dictionary) -> void:
	var pickups: Variant = data.get("pickups", {})
	if typeof(pickups) != TYPE_DICTIONARY:
		return
	for p in get_tree().get_nodes_in_group("pickups"):
		if is_ancestor_of(p) and pickups.has(p.pickup_id):
			p.set_remaining(int(pickups[p.pickup_id]))

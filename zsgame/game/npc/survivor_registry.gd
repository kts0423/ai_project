## 생존자와 자판기의 상태 보관(청크가 내려가도 남는다): 남은 교환 횟수, 마지막으로 채운 날, 만났는지.
## 열린 월드의 "Survivors" 노드. 저장·불러오기("persist" 그룹)에 들어간다.
class_name SurvivorRegistry
extends Node

const PERSIST_KEY := "survivors"
const GROUP := "survivor_registry"

var states: Dictionary = {}


func _ready() -> void:
	add_to_group(GROUP)
	add_to_group("persist")


func get_persist_key() -> String:
	return PERSIST_KEY


## key의 상태(없으면 null). 돌려받은 Dictionary를 생존자가 직접 고친다(같은 객체).
func state_of(key: String) -> Variant:
	return states.get(key)


func put(key: String, state: Dictionary) -> void:
	states[key] = state


func save_state() -> Dictionary:
	return {"states": states.duplicate(true)}


## 생존자 기록이 없는 저장(v0.19 이전)을 불러올 때: 모두 처음 상태로.
func reset_state() -> void:
	load_state({})


func load_state(d: Dictionary) -> void:
	states = {}
	var s: Variant = d.get("states", {})
	if typeof(s) == TYPE_DICTIONARY:
		for k: String in s:
			if typeof(s[k]) == TYPE_DICTIONARY:
				states[k] = (s[k] as Dictionary).duplicate(true)
	# 이미 서 있는 생존자·자판기는 불러온 상태로 바꾼다
	for n in get_tree().get_nodes_in_group(Survivor.GROUP):
		(n as Survivor).reload_state()
	for n in get_tree().get_nodes_in_group(VendingMachine.GROUP):
		(n as VendingMachine).reload_state()


# ---------------------------------------------------------------- 함께 하기(NetSites)

func net_parts() -> Dictionary:
	return states


func follow(key: String, d: Variant, _at: float) -> void:
	if not d is Dictionary:
		return
	var mine: Dictionary = states.get_or_add(key, {})  # 서 있는 사람과 같은 객체라 내용만 바꾼다
	mine.clear()
	mine.merge((d as Dictionary).duplicate(true))
	for n in get_tree().get_nodes_in_group(Survivor.GROUP) + get_tree().get_nodes_in_group(VendingMachine.GROUP):
		if n.get("key") == key:
			n.call("reload_state")
	EventBus.settlers_changed.emit()

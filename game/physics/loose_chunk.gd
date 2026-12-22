## 떨어져 나온 물리 조각 하나(DebrisField가 만들고 치운다). 무너진 부품 통째이거나 부서진 조각이다.
class_name LooseChunk
extends RigidBody3D

const LAYER := 64  # 물리 레이어 7 "loose": 플레이어·좀비의 이동을 막지 않는다
const MASK := 1 | 16 | LAYER

var tier := "wood"
var whole := false  # 부품 통째(세게 부딪히면 쪼개진다)
var piece_type := ""
var depth := 1.0
var sides := 0
var age := 0.0
var life := 9.0
var speed_before := Vector3.ZERO  # 부딪히기 직전 속도
var hit_ids: Dictionary = {}  # 이미 다친 몸(한 번만)
var sinking := false
var knocks := 0


func _init() -> void:
	collision_layer = LAYER
	collision_mask = MASK
	contact_monitor = true
	max_contacts_reported = 3
	can_sleep = true
	angular_damp = 0.3
	linear_damp = 0.05

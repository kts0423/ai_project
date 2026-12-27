## 던진 신호 연막탄: 구르다가 심지가 타면 주황 연기를 뿜고, 그 자리로 보급 비행기를 부른다(AirDrops). 부를 수 없는 곳이면 다시 주울 수 있게 남는다.
class_name SmokeSignal
extends ThrownBomb

const SMOKE_SEC := 45.0

var item_id := ""


func _burn_out() -> void:
	var sys := AirDrops.find(get_tree())
	var cm := get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	var gen := cm.gen if cm != null else null
	var why := AirDrops.why_not(get_world_3d().direct_space_state, gen, global_position) if sys != null else "여기서는 비행기를 부를 수 없습니다"
	if not why.is_empty():
		if is_instance_valid(thrower):
			thrower.tell_with(func(_p: Player) -> String: return L.t(why))
		var root := get_tree().get_first_node_in_group("dynamic_pickups_root")
		if root != null:
			root.toss(item_id, 1, global_position + Vector3.UP * 0.1, Vector3.ZERO)
		queue_free()
		return
	freeze = true
	puff(self)
	Net.fight.smoke(global_position)
	sys.call_plane(global_position, true)
	EventBus.noise_emitted.emit(global_position, float(spec.get("noise", 20.0)))


## on에서 연기가 오르고, 다 타면 on이 사라진다.
static func puff(on: Node3D) -> void:
	Sfx.play("smoke_pop", on.global_position)
	var smoke := AirDrops.smoke_column()
	on.add_child(smoke)
	Sfx.loop_at("smoke_hiss_loop", smoke).play()
	on.get_tree().create_timer(SMOKE_SEC, false).timeout.connect(on.queue_free)

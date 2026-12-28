## Phase 7: 입자 효과(Fx autoload).
extends TestCase

var arena: Node3D
var player: Player
var spawner: ZombieSpawner
var ground: StaticBody3D


func before_each() -> void:
	var a := TestHelpers.make_nav_arena(self)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	ground = a["region"].get_child(0)
	await physics_frames(10)


func _count(kind: String) -> int:
	return int(Fx.burst_count.get(kind, 0))


func test_burst_pool_and_distance() -> void:
	var p := Fx.burst("dust", Vector3(0, 0.5, -4))
	assert_true(p != null and p.emitting, "가까우면 터짐")
	assert_true(Fx.burst("dust", Vector3(0, 0, -400)) == null, "멀면 건너뜀")
	var nodes := {}
	for i in 20:
		var q := Fx.burst("blood", Vector3(0, 1, -3))
		nodes[q.get_instance_id()] = true
	assert_eq(nodes.size(), Fx.pool_size("blood"), "정해진 개수만 돌려 씀")
	assert_true(Fx.burst("nope", Vector3.ZERO) == null, "모르는 효과는 무시")


func test_gameplay_triggers_effects() -> void:
	var z := spawner.spawn("walker", Vector3(0, 0, -1.2), 99)
	z.face(z.global_position + Vector3(0, 0, -1))
	await physics_frames(3)
	var blood0 := _count("blood")
	assert_true(player.try_attack()["hit"])
	assert_eq(_count("blood"), blood0 + 1, "맞히면 피")
	var b := spawner.spawn("bloater", Vector3(0, 0, -15), 98)
	var ex0 := _count("explosion")
	var sm0 := _count("smoke")
	b.explode()
	assert_eq(_count("explosion"), ex0 + 1, "폭발 불꽃")
	assert_eq(_count("smoke"), sm0 + 1, "폭발 연기")
	var bs := BuildingSystem.new()
	arena.add_child(bs)
	await physics_frames(3)
	player.inventory.add_item("wood", 20)
	var dust0 := _count("dust")
	var res := GameCommands.build.request_place(player, "foundation", {"collider": ground, "position": Vector3(4, 0, -4), "normal": Vector3.UP})
	assert_true(res["ok"])
	assert_eq(_count("dust"), dust0 + 1, "지으면 먼지")
	var deb0 := _count("debris")
	if res["ok"]:
		GameCommands.build.request_demolish(player, res["piece"])
	assert_eq(_count("debris"), deb0 + 1, "부수면 파편")


func test_flying_bits_have_real_shapes() -> void:
	for kind: String in Fx.KINDS:
		var k: Dictionary = Fx.KINDS[kind]
		var p: CPUParticles3D = Fx._pools[kind][0]
		assert_true(p.mesh is QuadMesh, "%s: 네모 상자가 아님" % kind)
		if k.has("shape"):
			var row: int = Fx.SHAPES[k["shape"]]
			for at: float in [p.anim_offset_min, p.anim_offset_max]:
				assert_eq(int(at * Fx.SHAPES.size()), row, "%s: 제 줄의 그림만" % kind)

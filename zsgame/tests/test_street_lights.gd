extends TestCase
## 가로등 밤 불빛(v0.17): 상태(고장·켜짐·깜빡임), 전구 갓 발광, 가까운 가로등만 실제 빛.

const X0 := Vector2i(IslandRoads.AXIS, 0)  # 첫 마을이 있는 X 도로


## MultiMesh 사용자 값(갓 밝기)은 렌더링 서버에 저장된다. --headless(가짜 렌더링 서버)에선 읽으면 늘 0이라
## 그 확인은 화면 있는 실행(xvfb + lavapipe)에서만 한다.
func _can_read_instance_data() -> bool:
	return DisplayServer.get_name() != "headless"


func _town_world() -> Dictionary:
	var cm := ChunkManager.new()
	add_child(cm)
	var rn := cm.gen.roads
	var town := cm.gen.atlas.town(X0, 0)
	var mid := rn.point(X0, float(town["t0"]) + 30.0)
	cm.load_around_now(Vector3(mid.x, 0, mid.y), 1)
	var sl := StreetLights.new()
	add_child(sl)
	return {"cm": cm, "sl": sl, "town": town}


func _all_lamps(cm: ChunkManager) -> Array:
	var out: Array = []
	for c: Vector2i in cm.chunks:
		var ch: TerrainChunk = cm.chunks[c]
		for lamp: Dictionary in ch.lamps:
			lamp["world"] = ch.to_global(lamp["local"])
			out.append(lamp)
	return out


func test_lamp_state_is_fixed_by_position_and_mixed() -> void:
	var n := [0, 0, 0]
	var total := 0
	for i in range(-30, 30):
		for j in range(-30, 30):
			var p := Vector3(i * 7.5, 3.0, j * 6.0)  # 반올림 칸(0.5m) 가운데
			var a := StreetLights.lamp_info(p)
			var b := StreetLights.lamp_info(p + Vector3(0.1, 2.0, -0.1))  # 같은 칸 안(높이는 상관없음)
			assert_eq(a["state"], b["state"], "같은 자리 = 같은 상태 %s" % [p])
			assert_eq(a["seed"], b["seed"])
			assert_true(a["seed"] >= 0.0 and a["seed"] <= 1.0)
			assert_eq(a["value"], 0.0 if a["state"] == StreetLights.BROKEN else 1.0, "고장 = 꺼짐(0), 나머지 = 켜짐(1)")
			n[a["state"]] += 1
			total += 1
	var broken := float(n[StreetLights.BROKEN]) / total
	var flick := float(n[StreetLights.FLICKER]) / total
	print("    [정보] 가로등 %d곳: 고장 %.1f%%, 깜빡임 %.1f%%, 켜짐 %.1f%%" % [total, broken * 100.0, flick * 100.0, 100.0 * n[StreetLights.ON] / total])
	assert_almost(broken, StreetLights.BROKEN_CHANCE, 0.04, "고장 비율")
	assert_almost(flick, StreetLights.FLICKER_CHANCE, 0.04, "깜빡임 비율")


func test_flicker_is_mostly_on_with_dropouts_and_not_in_sync() -> void:
	var seeds := [0.11, 0.52, 0.93]
	var patterns: Array = []
	for s: float in seeds:
		var full := 0
		var dark := 0
		var pattern := PackedFloat32Array()
		for k in 60 * 60:
			var v := StreetLights.flicker(k / 60.0, s)
			assert_true(v == 1.0 or v == 0.5 or v == 0.04, "밝기 값 %f" % v)
			full += 1 if v == 1.0 else 0
			dark += 1 if v < 0.1 else 0
			pattern.append(v)
		print("    [정보] 깜빡임 seed %.2f: 1분 중 다 켜짐 %.0f%%, 꺼짐 %.0f%%" % [s, 100.0 * full / 3600.0, 100.0 * dark / 3600.0])
		assert_gt(float(full) / 3600.0, 0.6, "대부분은 켜져 있음")
		assert_gt(dark, 30, "가끔 꺼짐")
		patterns.append(pattern)
	assert_true(patterns[0] != patterns[1] and patterns[1] != patterns[2], "가로등마다 다르게 깜빡임")


func test_lamps_turn_on_at_dusk_and_off_at_dawn() -> void:
	WorldTime.set_hour(12.0)
	assert_eq(StreetLights.on_factor(WorldTime.darkness()), 0.0, "정오 꺼짐")
	WorldTime.set_hour(7.5)
	assert_eq(StreetLights.on_factor(WorldTime.darkness()), 0.0, "아침 꺼짐")
	for h in [22.0, 0.0, 3.0]:
		WorldTime.set_hour(h)
		assert_eq(StreetLights.on_factor(WorldTime.darkness()), 1.0, "%.1f시 켜짐" % h)
	var prev := -1.0
	for k in 21:
		WorldTime.set_hour(16.5 + k * 0.1)
		var f := StreetLights.on_factor(WorldTime.darkness())
		assert_true(f >= prev, "해 질 녘 점점 밝아짐(%.1f시)" % WorldTime.hour)
		prev = f
	WorldTime.set_hour(18.0)
	var dusk := StreetLights.on_factor(WorldTime.darkness())
	assert_true(dusk > 0.2 and dusk < 1.0, "18시는 켜지는 중: %f" % dusk)


func test_town_lamps_registered_with_glow_surface() -> void:
	var w := _town_world()
	var cm: ChunkManager = w["cm"]
	var rn := cm.gen.roads
	var lamp_def := ModelLibrary.prop_lamp("street_light")
	assert_false(lamp_def.is_empty(), "가로등 전구 설정")
	var palette := ModelLibrary.palette_material("quaternius_town")
	var lamps := 0
	var states := [0, 0, 0]
	for c: Vector2i in cm.chunks:
		var ch: TerrainChunk = cm.chunks[c]
		var mmi := ch.get_node_or_null("Prop_street_light") as MultiMeshInstance3D
		if ch.lamps.is_empty():
			assert_true(mmi == null, "가로등 없는 청크 %s" % [c])
			assert_false(ch.is_in_group(StreetLights.GROUP))
			continue
		assert_true(ch.is_in_group(StreetLights.GROUP), "가로등 청크는 무리에 들어감")
		assert_true(mmi != null, "가로등 MultiMesh")
		var mm := mmi.multimesh
		assert_eq(mm.instance_count, ch.lamps.size(), "가로등마다 전구 하나")
		assert_true(mm.use_custom_data, "가로등마다 밝기 값")
		assert_true(mmi.material_override == null, "덮어쓰기 재질이 없어야 갓 재질이 보임")
		var mesh := mm.mesh
		var glow := mesh.surface_get_material(lamp_def["surface"]) as ShaderMaterial
		assert_true(glow != null and glow.shader == StreetLights.GLOW_SHADER, "갓 면 = 발광 셰이더")
		assert_eq(glow.get_shader_parameter("albedo_tex"), palette.albedo_texture, "낮에는 팔레트 색 그대로")
		for s in mesh.get_surface_count():
			if s != lamp_def["surface"]:
				assert_eq(mesh.surface_get_material(s), palette, "나머지 면 = 팔레트 재질")
		var poles: Array = []
		for cs in ch.get_node("PropsBody").get_children():
			poles.append((cs as CollisionShape3D).global_position)
		for lamp: Dictionary in ch.lamps:
			lamps += 1
			states[lamp["state"]] += 1
			if _can_read_instance_data():
				var cd := mm.get_instance_custom_data(lamp["index"])
				assert_almost(cd.r, lamp["value"], 0.001, "밝기 값")
				assert_almost(cd.g, 1.0 if lamp["state"] == StreetLights.BROKEN else 0.0, 0.001, "고장 표시")
			var bulb := ch.to_global(lamp["local"])
			assert_eq(lamp["state"], StreetLights.lamp_info(bulb)["state"], "상태는 월드 위치로 정해짐(청크 기준 아님)")
			# 전구는 기둥 꼭대기 팔 끝(기둥에서 2.4m, 충돌 상자 가운데(3.3m)보다 3m 위), 도로 쪽
			var best := 1e9
			var pole := Vector3.ZERO
			for p: Vector3 in poles:
				var d := Vector2(p.x - bulb.x, p.z - bulb.z).length()
				if absf(d - 2.39) < absf(best - 2.39):
					best = d
					pole = p
			assert_almost(best, 2.39, 0.1, "전구-기둥 거리")
			assert_almost(bulb.y - pole.y, 6.296 - 3.3, 0.1, "전구 높이")
			assert_lt(rn.distance(X0, bulb.x, bulb.z), rn.distance(X0, pole.x, pole.z) - 1.5, "팔이 도로 쪽으로")
	if not _can_read_instance_data():
		print("    [건너뜀] 헤드리스라 갓 밝기 값(MultiMesh 사용자 값) 확인은 화면 있는 실행에서만")
	print("    [정보] 첫 마을 둘레 가로등 %d개: 고장 %d, 켜짐 %d, 깜빡임 %d" % [lamps, states[0], states[1], states[2]])
	assert_gt(lamps, 3, "마을 가로등")
	# 발광 셰이더는 월드를 올릴 때 미리 준비됨(보이지 않는 인스턴스, 같은 메시)
	var warm := (w["sl"] as StreetLights).get_node_or_null("WarmUp") as MultiMeshInstance3D
	assert_true(warm != null and warm.multimesh.mesh == ModelLibrary.prop_parts("street_light")[lamp_def["part"]]["mesh"], "미리 준비용 가로등 인스턴스")
	assert_true(warm.multimesh.use_custom_data and warm.material_override == null, "실제 가로등과 같은 그리기 방식")
	assert_lt(warm.multimesh.get_instance_transform(0).origin.y if _can_read_instance_data() else -500.0, -100.0, "땅속 깊이(안 보임)")
	assert_gt(states[StreetLights.ON] + states[StreetLights.FLICKER], 0, "켜지는 가로등")


func test_nearest_working_lamps_get_real_lights_only_at_night() -> void:
	var w := _town_world()
	var cm: ChunkManager = w["cm"]
	var sl: StreetLights = w["sl"]
	var lamps := _all_lamps(cm)
	var working: Array = lamps.filter(func(l: Dictionary) -> bool: return l["state"] != StreetLights.BROKEN)
	assert_gt(working.size(), 0)
	var focus: Vector3 = working[0]["world"] + Vector3(1.0, -4.5, 0.5)
	sl.focus_override = focus
	# 낮: 빛 없음, 갓도 안 빛남
	WorldTime.set_hour(12.0)
	sl.refresh()
	assert_eq(sl.lit_lamps().size(), 0, "낮에는 실제 빛 없음")
	for l in sl.lights:
		assert_false(l.visible)
	assert_eq(StreetLights.glow_material(ModelLibrary.palette_material("quaternius_town")).get_shader_parameter("night"), 0.0)
	# 밤
	WorldTime.set_hour(22.0)
	sl.refresh()
	assert_eq(StreetLights.glow_material(ModelLibrary.palette_material("quaternius_town")).get_shader_parameter("night"), 1.0, "밤 = 갓 발광")
	var in_range: Array = working.filter(func(l: Dictionary) -> bool: return (l["world"] as Vector3).distance_to(focus) <= StreetLights.LIGHT_RADIUS)
	in_range.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return (a["world"] as Vector3).distance_to(focus) < (b["world"] as Vector3).distance_to(focus))
	var lit := sl.lit_lamps()
	var expect := mini(StreetLights.MAX_LIGHTS, in_range.size())
	print("    [정보] 반경 %.0fm 안 켜지는 가로등 %d개 → 실제 빛 %d개" % [StreetLights.LIGHT_RADIUS, in_range.size(), lit.size()])
	# 깜빡이는 등이 막 꺼진 순간이면 빛이 잠깐 안 보일 수 있어 맡은 수로 센다
	var assigned := 0
	for i in sl.lights.size():
		assigned += 1 if sl._assigned[i] != null else 0
	assert_eq(assigned, expect, "가까운 가로등 %d개에 빛" % expect)
	var keys := {}
	for i in expect:
		keys[in_range[i]["key"]] = true
	for i in sl.lights.size():
		var lamp: Variant = sl._assigned[i]
		var l := sl.lights[i]
		if lamp == null:
			assert_false(l.visible, "남는 빛은 꺼짐")
			continue
		assert_true(keys.has(lamp["key"]), "가장 가까운 것들만")
		assert_true(lamp["state"] != StreetLights.BROKEN, "고장 난 가로등엔 빛 없음")
		assert_true(l.global_position.distance_to((lamp["world"] as Vector3) + StreetLights.LIGHT_OFFSET) < 0.01, "빛은 전구 바로 아래")
		assert_true((-l.global_transform.basis.z).distance_to(Vector3.DOWN) < 0.001, "빛은 아래를 비춤")
		assert_false(l.shadow_enabled, "그림자 없음(성능)")
		assert_true(l.distance_fade_enabled, "멀면 서서히 사라짐")
		if lamp["state"] == StreetLights.ON:
			assert_true(l.visible, "켜진 가로등 빛")
			assert_almost(l.light_energy, StreetLights.LIGHT_ENERGY, 0.001)
	assert_true(sl.lights[0].visible or sl.lights.any(func(l: SpotLight3D) -> bool: return l.visible), "빛 하나 이상")
	assert_lt(StreetLights.FADE_BEGIN + StreetLights.FADE_LENGTH, StreetLights.LIGHT_RADIUS, "후보 반경 끝에선 이미 다 사라짐(바꿔 달 때 안 튐)")
	# 조금 움직여도 같은 빛이 같은 가로등을 맡음
	var before: Array = []
	for i in sl.lights.size():
		before.append(null if sl._assigned[i] == null else sl._assigned[i]["key"])
	sl.focus_override = focus + Vector3(0.8, 0, -0.6)
	sl.refresh()
	var same := 0
	var had := 0
	for i in sl.lights.size():
		if before[i] != null:
			had += 1
			if sl._assigned[i] != null and sl._assigned[i]["key"] == before[i]:
				same += 1
	assert_gt(same, had - 2, "빛이 이리저리 옮겨 다니지 않음(%d/%d 그대로)" % [same, had])
	# 멀리 가면 빛 없음
	sl.focus_override = focus + Vector3(0, 0, 900)
	sl.refresh()
	assert_eq(sl.lit_lamps().size(), 0, "가로등에서 멀면 빛 없음")
	# 새벽이 오면 꺼짐
	sl.focus_override = focus
	WorldTime.set_hour(9.0)
	sl.refresh()
	assert_eq(sl.lit_lamps().size(), 0, "아침에 꺼짐")
	assert_eq(StreetLights.glow_material(ModelLibrary.palette_material("quaternius_town")).get_shader_parameter("night"), 0.0)


func test_flickering_lamp_updates_glow_and_light() -> void:
	var w := _town_world()
	var cm: ChunkManager = w["cm"]
	var sl: StreetLights = w["sl"]
	var lamps := _all_lamps(cm)
	var target: Dictionary = {}
	for l: Dictionary in lamps:
		if l["state"] == StreetLights.FLICKER:
			target = l
			break
	if target.is_empty():
		# 이 둘레에 깜빡이는 등이 없으면 하나를 바꿔 갱신 경로를 시험(값 -1 = 첫 갱신에서 반드시 다시 씀)
		target = lamps[0]
		target["state"] = StreetLights.FLICKER
		target["value"] = -1.0
	sl.focus_override = target["world"]
	WorldTime.set_hour(23.0)
	var mm := (target["mmi"] as MultiMeshInstance3D).multimesh
	var seen := {}
	var lit_seen := {}
	for k in 600:
		sl.step(1.0 / 30.0)
		var v: float = target["value"]
		seen[v] = true
		if _can_read_instance_data():
			assert_almost(mm.get_instance_custom_data(target["index"]).r, v, 0.0001, "갓 밝기 = 현재 값")
		for i in sl.lights.size():
			if sl._assigned[i] != null and sl._assigned[i]["key"] == target["key"]:
				assert_almost(sl.lights[i].light_energy, StreetLights.LIGHT_ENERGY * v, 0.0001, "빛 세기도 같이 깜빡임")
				lit_seen[v] = true
	print("    [정보] 20초 동안 깜빡임 값: %s" % [seen.keys()])
	assert_true(seen.has(1.0) and seen.size() >= 2, "켜졌다 꺼졌다 함")
	assert_true(lit_seen.size() >= 2, "실제 빛도 깜빡임")


func test_open_world_has_street_lights() -> void:
	var st := (load("res://game/world/open_world.tscn") as PackedScene).get_state()
	var found := false
	for i in st.get_node_count():
		if st.get_node_name(i) == "StreetLights":
			for p in st.get_node_property_count(i):
				if st.get_node_property_name(i, p) == "script":
					found = (st.get_node_property_value(i, p) as Script).resource_path == "res://game/world/street_lights.gd"
	assert_true(found, "오픈월드 장면에 가로등 관리 노드")
	assert_lt(StreetLights.MAX_LIGHTS + 2, 9, "모바일 렌더러 물체당 빛 8개 안(모닥불·총구 불빛 포함)")


func test_only_nearest_lamps_and_lights_stay_on_their_lamp() -> void:
	var w := _town_world()
	var cm: ChunkManager = w["cm"]
	var sl: StreetLights = w["sl"]
	WorldTime.set_hour(22.0)
	var working: Array = _all_lamps(cm).filter(func(l: Dictionary) -> bool: return l["state"] != StreetLights.BROKEN)
	assert_gt(working.size(), 2, "켜지는 가로등 3개 이상")
	# 빛 수를 2개로 줄이면 가장 가까운 2개만
	# 목록 맨 뒤 가로등 옆에 서면 가까운 2개가 목록 앞 2개와 달라 순서대로 고르는지 드러난다
	sl.max_active = 2
	var focus: Vector3 = working[working.size() - 1]["world"] + Vector3(0.5, -5.0, 0.5)
	sl.focus_override = focus
	sl.refresh()
	var by_dist := working.duplicate()
	by_dist.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return (a["world"] as Vector3).distance_to(focus) < (b["world"] as Vector3).distance_to(focus))
	assert_true(by_dist[0]["key"] != working[0]["key"] and by_dist[1]["key"] != working[0]["key"], "시험 배치: 가까운 2개가 목록 첫 가로등이 아님")
	var got := {}
	for i in sl.lights.size():
		if sl._assigned[i] != null:
			got[sl._assigned[i]["key"]] = true
	assert_eq(got.size(), 2, "빛 2개")
	assert_true(got.has(by_dist[0]["key"]) and got.has(by_dist[1]["key"]), "가장 가까운 2개")
	# 같은 가로등들이 계속 후보면, 가까운 순서가 바뀌어도 빛은 맡던 가로등에 그대로
	sl.max_active = StreetLights.MAX_LIGHTS
	var checked := 0
	for a: Dictionary in working:
		for b: Dictionary in working:
			if a == b or checked > 0:
				continue
			var fa: Vector3 = a["world"] + Vector3(0, -5.0, 0)
			var fb: Vector3 = b["world"] + Vector3(0, -5.0, 0)
			var set_a := _nearest_keys(working, fa)
			var set_b := _nearest_keys(working, fb)
			if set_a != set_b or set_a.size() < 2:
				continue
			sl.focus_override = fa
			sl.refresh()
			var first: Array = []
			for i in sl.lights.size():
				first.append(null if sl._assigned[i] == null else sl._assigned[i]["key"])
			sl.focus_override = fb
			sl.refresh()
			for i in sl.lights.size():
				var now: Variant = null if sl._assigned[i] == null else sl._assigned[i]["key"]
				assert_eq(now, first[i], "빛 %d은 맡던 가로등 그대로" % i)
			checked += 1
	assert_eq(checked, 1, "순서만 바뀌는 두 위치를 찾아 확인함")


func _nearest_keys(working: Array, focus: Vector3) -> Array:
	var near: Array = working.filter(func(l: Dictionary) -> bool: return (l["world"] as Vector3).distance_to(focus) <= StreetLights.LIGHT_RADIUS)
	near.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return (a["world"] as Vector3).distance_to(focus) < (b["world"] as Vector3).distance_to(focus))
	var keys: Array = []
	for i in mini(StreetLights.MAX_LIGHTS, near.size()):
		keys.append(near[i]["key"])
	keys.sort()
	return keys

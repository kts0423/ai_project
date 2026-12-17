extends TestCase


func test_native_module_loaded() -> void:
	assert_true(NativeStatus.is_loaded(), "bin/의 C++ 모듈이 로드되어야 함 (native/ 빌드 필요)")


func test_native_version() -> void:
	if not NativeStatus.is_loaded():
		_fail("모듈 없음")
		return
	var probe: Object = ClassDB.instantiate("ZSNativeProbe")
	assert_eq(probe.call("get_version"), "zs_core 0.1.0")
	assert_eq(NativeStatus.describe(), "OK (zs_core 0.1.0)")


func test_native_matches_gdscript() -> void:
	if not NativeStatus.is_loaded():
		_fail("모듈 없음")
		return
	var probe: Object = ClassDB.instantiate("ZSNativeProbe")
	var values := PackedFloat32Array()
	var expected := 0.0
	for i in 1000:
		var v := float(i) * 0.5 - 100.0
		values.append(v)
		expected += v * v
	assert_almost(probe.call("sum_of_squares", values), expected, 0.001, "C++ 결과 = GDScript 결과")
	assert_almost(probe.call("sum_of_squares", PackedFloat32Array()), 0.0, 0.0, "빈 배열")

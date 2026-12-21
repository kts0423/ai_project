## C++ GDExtension(native/) 로드 여부를 확인한다. 화면 디버그 정보와 테스트에서 쓴다.
class_name NativeStatus
extends RefCounted

const PROBE_CLASS := "ZSNativeProbe"

static var _cached := ""


static func is_loaded() -> bool:
	return ClassDB.class_exists(PROBE_CLASS)


static func describe() -> String:
	if _cached.is_empty():
		if not is_loaded():
			_cached = L.t("없음")
		else:
			var probe: Object = ClassDB.instantiate(PROBE_CLASS)
			_cached = "OK (%s)" % str(probe.call("get_version"))
	return _cached

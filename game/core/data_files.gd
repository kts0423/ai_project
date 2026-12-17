## JSON 데이터 파일 읽기 도우미.
class_name DataFiles
extends RefCounted


## 최상위가 객체인 JSON을 읽는다. 실패하면 빈 Dictionary와 오류 출력.
static func load_dict(path: String) -> Dictionary:
	var text := FileAccess.get_file_as_string(path)
	if text.is_empty():
		push_error("데이터 파일을 읽을 수 없음: %s" % path)
		return {}
	var data: Variant = JSON.parse_string(text)
	if typeof(data) != TYPE_DICTIONARY:
		push_error("데이터 파일 형식 오류: %s" % path)
		return {}
	return data

class_name Art
extends RefCounted
## assets/art 의 PNG(벡터 원본 tools/vector_src 에서 고해상도 래스터화)를 텍스처로 불러오고 캐시한다.

## 벡터 원본을 2배 해상도로 래스터화했으므로 화면 표시는 0.5배
const VEC := 0.5

static var _cache := {}


static func tex(name: String) -> Texture2D:
	if _cache.has(name):
		return _cache[name]
	var path := "res://assets/art/%s.png" % name
	var t: Texture2D = null
	if ResourceLoader.exists(path):
		t = load(path)
	if t == null:
		push_warning("그래픽 없음: " + path)
		var img := Image.create(8, 8, false, Image.FORMAT_RGBA8)
		img.fill(Color.MAGENTA)
		t = ImageTexture.create_from_image(img)
	_cache[name] = t
	return t


static func has(name: String) -> bool:
	return ResourceLoader.exists("res://assets/art/%s.png" % name)


static func hero(cls_id: int, attack: bool) -> Texture2D:
	return tex("hero_%s_%d" % [GC.cls(cls_id).key, 1 if attack else 0])


static func font(bold := false) -> Font:
	return load("res://assets/fonts/NotoSansKR-ExtraBold.ttf" if bold else "res://assets/fonts/NotoSansKR-Medium.ttf")


static func title_font() -> Font:
	return load("res://assets/fonts/BlackHanSans-Regular.ttf")

## 번역 도우미. 코드의 한국어 문구가 그대로 번역 키(msgid)이고, 영어는 locale/en.po에 있다.
## L.t(문구) = 지금 언어로 바꾼 문구. 글자를 한 번만 정하는 라벨·버튼은 L.set_text로 키를 기억해 두면
## 언어를 바꿀 때 L.retranslate(부모)가 다시 쓴다. 새 문구를 넣으면 python3 tools/i18n/extract.py --update 후 en.po를 채운다.
class_name L
extends RefCounted

const META := &"l_msgid"


## 글을 읽을 사람의 언어("" = 이 컴퓨터의 언어). 다른 화면의 사람이 한 일을 여기서 계산하는 동안에만 바뀐다(read_as).
static var _reader := ""


static func t(text: String) -> String:
	if text.is_empty():
		return text
	if not _reader.is_empty():
		for tr: Translation in TranslationServer.find_translations(_reader, false):
			var said := String(tr.get_message(text))
			if not said.is_empty():
				return said
		return text
	return String(TranslationServer.translate(text))


## 다른 화면의 사람이 읽을 글을 만드는 중인가. 키 이름({interact} 같은 자리)은 그 사람의 컴퓨터가 채운다(InputSetup).
static func is_abroad() -> bool:
	return not _reader.is_empty()


## work를 하는 동안 만드는 글을 lang으로 쓴다. work가 돌려준 값을 그대로 돌려준다.
static func read_as(lang: String, work: Callable) -> Variant:
	var was := _reader
	_reader = lang
	var out: Variant = work.call()
	_reader = was
	return out


## 다 채운 문장의 "이(가)", "을(를)", "(으)로"를 앞 글자 받침에 맞는 하나로 바꾼다. 앞이 한글이 아니면 그대로 둔다.
static func josa(text: String) -> String:
	for pair: Array in [["이(가)", "이", "가"], ["을(를)", "을", "를"], ["(으)로", "으로", "로"]]:
		var i := text.find(pair[0])
		while i > 0:
			var at := i - 1
			while at > 0 and text[at] == ")":  # "리스 (요리사)"는 괄호 안 끝 글자를 따른다
				at -= 1
			var c := text.unicode_at(at) - 0xAC00
			if c < 0 or c >= 11172:
				i = text.find(pair[0], i + 1)
				continue
			var tail := c % 28  # 0 = 받침 없음, 8 = ㄹ("로"는 ㄹ 뒤에서도 그대로)
			var word: String = pair[1] if tail != 0 and not (pair[0] == "(으)로" and tail == 8) else pair[2]
			text = text.substr(0, i) + word + text.substr(i + str(pair[0]).length())
			i = text.find(pair[0], i + word.length())
	return text


## 라벨·버튼 글자를 번역해 넣고, 언어가 바뀌면 다시 쓸 수 있게 원문을 기억한다.
static func set_text(c: Control, msgid: String) -> void:
	c.set_meta(META, msgid)
	c.set("text", t(msgid))


## root 아래에서 L.set_text로 정한 글자를 지금 언어로 다시 쓴다.
static func retranslate(root: Node) -> void:
	if root.has_meta(META):
		root.set("text", t(str(root.get_meta(META))))
	for c in root.get_children(true):
		retranslate(c)


## 한글은 엔진이 낱말 가운데에서도 줄을 바꾸므로, 폭에 맞춰 띄어쓰기에서만 줄을 바꾼 글을 돌려준다.
static func wrap_words(l: Label, text: String, width: float) -> String:
	var font := l.get_theme_font("font")
	var size := l.get_theme_font_size("font_size")
	var out: PackedStringArray = []
	for para in text.split("\n"):
		var line := ""
		for word in para.split(" "):
			var more := word if line.is_empty() else line + " " + word
			if not line.is_empty() and font.get_string_size(more, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x > width - 2.0:
				out.append(line)
				line = word
			else:
				line = more
		out.append(line)
	return "\n".join(out)

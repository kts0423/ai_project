## 번역 도우미. 코드의 한국어 문구가 그대로 번역 키(msgid)이고, 영어는 locale/en.po에 있다.
## L.t(문구) = 지금 언어로 바꾼 문구. 글자를 한 번만 정하는 라벨·버튼은 L.set_text로 키를 기억해 두면
## 언어를 바꿀 때 L.retranslate(부모)가 다시 쓴다. 새 문구를 넣으면 python3 tools/i18n/extract.py --update 후 en.po를 채운다.
class_name L
extends RefCounted

const META := &"l_msgid"


static func t(text: String) -> String:
	if text.is_empty():
		return text
	return String(TranslationServer.translate(text))


## 다 채운 문장의 "이(가)", "을(를)", "(으)로"를 앞 글자 받침에 맞는 하나로 바꾼다. 앞이 한글이 아니면 그대로 둔다.
static func josa(text: String) -> String:
	for pair: Array in [["이(가)", "이", "가"], ["을(를)", "을", "를"], ["(으)로", "으로", "로"]]:
		var i := text.find(pair[0])
		while i > 0:
			var c := text.unicode_at(i - 1) - 0xAC00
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

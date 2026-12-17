class_name Fmt
extends RefCounted
## 숫자/시간 표기.

const UNITS := ["", "K", "M", "B", "T", "aa", "ab", "ac", "ad", "ae"]


static func num(v: float) -> String:
	var u := 0
	while absf(v) >= 1000.0 and u < UNITS.size() - 1:
		v /= 1000.0
		u += 1
	if u == 0:
		return str(int(floorf(v)))
	var t := "%.2f" % v
	t = t.rstrip("0").rstrip(".")
	return t + UNITS[u]


static func time(secs: float) -> String:
	var t := int(secs)
	var h := t / 3600
	var m := (t % 3600) / 60
	var sec := t % 60
	if h > 0:
		return "%d시간 %d분" % [h, m]
	if m > 0:
		return "%d분 %d초" % [m, sec]
	return "%d초" % sec

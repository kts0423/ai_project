## 개발·시험 기능(F7 즉시 습격, 시작할 때 F3 정보 표시)을 켤지 정한다.
## 에디터·자동 시험처럼 내보내지 않은 실행에서는 항상 켜진다.
## 내보낸 게임(출시 빌드)에서는 꺼져 있고, `-- --dev`로 실행했을 때만 켜진다(run_dev.bat).
class_name DevMode
extends RefCounted

const ARG := "--dev"

## 시험용: null이 아니면 실행 환경과 상관없이 이 값을 쓴다.
static var forced: Variant = null


static func enabled() -> bool:
	if forced != null:
		return bool(forced)
	return decide(OS.has_feature("template"), OS.get_cmdline_user_args())


## exported = 내보낸 게임인가(OS.has_feature("template")), user_args = `--` 뒤 실행 옵션.
static func decide(exported: bool, user_args: PackedStringArray) -> bool:
	return not exported or user_args.has(ARG)

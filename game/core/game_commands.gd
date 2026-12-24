## 게임 상태를 바꾸는 요청의 단일 입구. 요청은 하는 일에 따라 묶음으로 나뉜다(game/core/commands/).
## 지금은 로컬에서 바로 실행하지만, 멀티플레이 때는 서버가 같은 검증을 거쳐 실행한다(서버 권한 구조).
## 묶음은 모두 이 노드의 자식이다: 나중에 원격 호출(RPC)을 받으려면 노드 경로가 있어야 한다.
extends Node

var gather := GatherCommands.new()  ## 줍기·채집·상자·물·낚시
var items := ItemCommands.new()  ## 쓰기·입기·들기·옮기기·버리기
var craft := CraftCommands.new()  ## 제작·연구·작업대
var combat := CombatCommands.new()  ## 근접·총·활·던지기·부착물
var build := BuildCommands.new()  ## 건축·문
var machines := MachineCommands.new()  ## 기계·보관함·전기·연결선
var rides := RideCommands.new()  ## 말·차·배
var sites := SiteCommands.new()  ## 시설·볼거리의 장치
var people := PeopleCommands.new()  ## 거래·기지 식구
var rest := RestCommands.new()  ## 잠·침대


func _init() -> void:
	for group: CommandGroup in [gather, items, craft, combat, build, machines, rides, sites, people, rest]:
		group.name = (group.get_script() as Script).get_global_name()
		add_child(group)

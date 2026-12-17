ZSGame 프로토타입 v0.2.0 (Phase 2: 생존 및 좀비, Windows 64비트)

[실행]
1. 압축을 아무 폴더에 풉니다(바탕화면 등).
2. ZSGame.exe 를 실행합니다.
   - "Windows의 PC 보호" 파란 창이 뜨면: 추가 정보 → 실행.
     (서명하지 않은 개발용 파일이라 뜨는 경고입니다.)
3. 화면을 클릭하면 마우스가 시점에 고정됩니다. Esc로 해제합니다.

[조작]
WASD 이동 / Shift 달리기 / Space 점프 / 왼쪽 클릭 공격
E 줍기·채집(나무, 바위, 고철 더미, 덤불)
Tab 또는 I 인벤토리 (더블클릭/Enter: 먹기·마시기·무기 장착)
C 제작 (더블클릭/Enter: 제작)
F5 저장 / F9 불러오기 / F3 정보 표시 / R 사망 후 다시 시작

[해 볼 것]
- 나무를 E로 베어 나무를 모으고 C 제작 창에서 나무 몽둥이·돌도끼 만들기
- 무기를 인벤토리에서 장착하고 좀비(워커·러너·브루트) 상대하기
- 채집·공격 소리에 좀비가 모여듭니다. 출혈은 붕대로 멈춥니다.

[느리거나 안 켜질 때]
- run_mobile.bat : 가벼운 렌더러로 실행
- run_compatibility.bat : 그래도 안 켜지면 OpenGL로 실행
- selfcheck.bat : 약 5초 자체 점검 후 결과 표시

[확인해 주실 것]
F3 정보의 FPS (기본 실행과 run_mobile.bat 각각), 네이티브 모듈 줄(OK 여부).

[저장 파일 위치]
%APPDATA%\Godot\app_userdata\ZSGame\saves\

[라이선스]
THIRD_PARTY_NOTICES.md, licenses 폴더 참고.

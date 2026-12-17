ZSGame Phase 1 프로토타입 (Windows 64비트)

[실행]
1. 압축을 아무 폴더에 풉니다(바탕화면 등).
2. ZSGame.exe 를 실행합니다.
   - "Windows의 PC 보호" 파란 창이 뜨면: 추가 정보 → 실행.
     (서명하지 않은 개발용 파일이라 뜨는 경고입니다.)
3. 화면을 클릭하면 마우스가 시점에 고정됩니다. Esc로 해제합니다.

[조작]
WASD 이동 / Shift 달리기 / Space 점프 / E 줍기
Tab 또는 I 인벤토리 / F5 저장 / F9 불러오기 / F3 정보 표시 켜기·끄기

[느리거나 안 켜질 때]
- run_mobile.bat : 가벼운 렌더러로 실행
- run_compatibility.bat : 그래도 안 켜지면 OpenGL로 실행
- selfcheck.bat : 3초 자체 점검 후 결과 표시

[확인해 주실 것]
화면 오른쪽 위 정보(F3)의 FPS, 렌더러, GPU, 네이티브 모듈 줄.
기본 실행과 run_mobile.bat 각각의 FPS를 알려 주시면 기본 렌더러를 정합니다.

[저장 파일 위치]
%APPDATA%\Godot\app_userdata\ZSGame\saves\

[라이선스]
THIRD_PARTY_NOTICES.md, licenses 폴더 참고.

# 온라인 랭킹 서버 (무한 모드)

무한 모드 최고 기록(생존 시간)을 모아 순위를 보여 주는 서버 설정입니다.
**Firebase 익명 인증(게스트 로그인) + Cloud Firestore** 를 쓰고, 게임은 별도 SDK 없이 REST API로 접속합니다
(`scripts/autoload/online.gd`).

## 개인정보 관점에서 하는 일 / 하지 않는 일

- 게스트 계정은 이메일·이름·전화번호 없이 만들어집니다. 기기에 저장된 토큰으로만 같은 사람임을 확인합니다.
- 서버에 올라가는 값: 플레이어가 정한 닉네임, 생존 시간, 처치한 보스 수, 레벨, 처치 수, 캐릭터, 게임 버전, 기록 시각.
- 플레이어는 랭킹 창의 "내 기록 삭제"로 서버의 기록과 게스트 계정을 직접 지울 수 있습니다.
- 랭킹 창을 열어 보는 것만으로는 계정이 만들어지지 않습니다. "게스트로 참여"를 눌렀을 때만 만들어집니다.
- 게임을 지우면 기기의 토큰도 사라지므로, 다시 설치하면 새 게스트로 시작합니다.

> 스토어에 출시할 때 개인정보처리방침·데이터 보안 양식 등 필요한 절차는 출시 시점의 스토어 정책과 법령을 따로 확인해야 합니다.

## 1. Firebase 프로젝트 만들기 (한 번만)

1. <https://console.firebase.google.com> 에서 프로젝트를 만듭니다. (무료 Spark 요금제, 결제 수단 불필요)
2. **Authentication** → 시작하기 → 로그인 방법(Sign-in method) → **익명(Anonymous)** 사용 설정.
3. **Firestore Database** → 데이터베이스 만들기 → 프로덕션 모드, 위치는 가까운 곳(예: `asia-northeast3` 서울).
4. Firestore의 **규칙(Rules)** 탭에 [`firebase/firestore.rules`](firebase/firestore.rules) 내용을 그대로 붙여 넣고 게시합니다.
   (Firebase CLI가 있으면 `cd game/backend/firebase && firebase deploy --only firestore:rules --project <프로젝트ID>`)
5. 프로젝트 설정 → 일반 → 내 앱 → 웹 앱(</>) 추가 → 표시되는 `apiKey`, `projectId` 값을 확인합니다.

## 2. 게임에 연결

`game/online_config.example.cfg` 를 `game/online_config.cfg` 로 복사하고 값을 채웁니다.

```
[firebase]
api_key="AIza..."
project_id="my-project-id"
```

- `online_config.cfg` 는 `.gitignore` 에 들어 있어 저장소에 올라가지 않습니다. Android 내보내기 설정(`export_presets.cfg`)에
  이 파일이 포함되도록 되어 있고, 인터넷 권한도 켜져 있습니다.
- Firebase 웹 API 키는 비밀번호가 아니라 프로젝트를 가리키는 값입니다(Firebase 문서: "API keys for Firebase services
  do not need to be treated as secrets"). 데이터 보호는 보안 규칙이 맡습니다.
- 파일이 없으면 랭킹 기능만 꺼지고 게임은 그대로 동작합니다.

## 3. 보안 규칙이 막는 것

| 요청 | 결과 |
|---|---|
| 로그인 없이 기록 쓰기 | 거절 |
| 남의 문서(uid)에 쓰기 | 거절 |
| 내 기록을 더 낮은 값으로 덮어쓰기 | 거절 |
| 닉네임 2~12자 밖, 정해진 필드 외 추가 | 거절 |
| 생존 시간 0 이하 또는 10시간 초과 | 거절 |
| 보스 수가 생존 시간으로 불가능한 값(2분 30초당 1마리 + 1 초과) | 거절 |
| 기록 시각을 클라이언트가 임의로 지정 | 거절 (서버 시각만 허용) |
| 랭킹 읽기 | 누구나 가능 (닉네임·기록만 있음) |

한계: 점수는 게임(클라이언트)이 계산해서 보내므로, 앱을 변조하면 규칙 범위 안의 가짜 기록은 막을 수 없습니다.
서버에서 플레이를 검증하려면 Cloud Functions(유료 Blaze 요금제)나 별도 서버가 필요합니다.
문제가 되는 기록은 Firebase 콘솔의 Firestore 화면에서 `endless_scores` 문서를 직접 지우면 됩니다.

## 4. 데이터 구조

컬렉션 `endless_scores`, 문서 ID = 게스트 uid (한 사람당 최고 기록 1개)

| 필드 | 형식 | 설명 |
|---|---|---|
| nickname | string | 2~12자 (한글·영문·숫자·공백·_·-) |
| time_ds | int | 생존 시간, 0.1초 단위 (순위 기준) |
| bosses | int | 처치한 보스 수 |
| level | int | 도달 레벨 |
| kills | int | 처치 수 |
| char | string | 캐릭터 id |
| ver | string | 게임 버전 |
| updated | timestamp | 서버 기록 시각 |

순위 = 나보다 생존 시간이 긴 사람 수 + 1 (Firestore count 집계). 상위 50명을 보여 줍니다.
정렬 필드가 하나라 별도 복합 색인은 필요 없습니다.

## 5. 로컬 테스트 서버로 점검 (Firebase Emulator)

실제 Firebase 프로젝트 없이, 같은 보안 규칙을 적용한 로컬 서버로 전체 흐름을 확인할 수 있습니다.
필요: Java 11 이상, Node.js, `npm i -g firebase-tools`.

```
GODOT=<godot 경로> game/tests/run_online.sh
```

게스트 참여, 오프라인 보관 후 재전송, 순위 계산, 닉네임 변경, 토큰 재발급, 계정 삭제, 보안 규칙 거절(남의 문서·기록 낮추기·
불가능한 보스 수·짧은 닉네임·비로그인)을 확인하고 `RESULT OK` 를 출력합니다.

에뮬레이터를 띄운 상태에서(`cd game/backend/firebase && firebase emulators:start --project demo-mallang`)
`online_config.cfg` 에 아래처럼 쓰면 데스크톱 게임에서 직접 눌러 볼 수 있습니다.

```
[firebase]
api_key="fake-api-key"
project_id="demo-mallang"
auth_emulator="127.0.0.1:9099"
firestore_emulator="127.0.0.1:8080"
```

화면 캡처: `xvfb-run -a godot --path game --rendering-driver opengl3 res://tests/online_ui_tour.tscn -- <폴더>`

# Task Strategy: Ground-Truth Code + Exp 0 Live Evidence

본 전략은 추측이 아니라 **DexBench 실제 소스코드**와 **2026-12-15 컨테이너 Exp 0 실제 결과**에 근거합니다.

---

## 1. 3과제 정밀 스펙 & Exp 0 기준선 요약

| 과제 | 코드 성공 조건 & 단계 (`score_delta`) | 즉사 종료 (`terminated_by`) | Exp 0 실제 결과 (컨테이너) | 현재 레짐 & 우선순위 |
|---|---|---|---|---|
| **L1** (`pick_polybag_from_conveyor.py`) | 순서대로 앞 **2개 봉투** 토트 적재<br>단계: 봉투당 `lifted` → `over_tote` → `accepted` (2봉투 총 6단계, 봉투당 0.5, 최소 delta `0.167`) | `stream_failed` (봉투 놓침·낙하·잘못된 토트·**상자 건드림**) | `ep=0`: **0.50** (`stream_failed`, len 909)<br>`ep=1`: **0.50** (`stream_failed`, len 944)<br>`ep=2`: **1.00** (`success`, len 1592)<br>*(ep 3–4 진행 중)* | **🥇 1순위 (실전 개선 트랙)**<br>명확한 실패 구간 존재 (1봉투 후 2봉투 구간) |
| **M5** (`place_part_in_moving_kit_box.py`) | 부품 1개 픽업 → 빈 칸 착지 → **손 힘 ≤1N으로 0.5초 뗌**<br>단계: `lifted` → `in_compartment` → `accepted` (3단계, delta `0.333`) | `kit_box_reached_belt_end` (~23초, ~1389 steps) | **4/5 성공 (80.0%)**<br>`ep=0,1,3,4`: **1.00**<br>`ep=2`: **0.00** (`evs=[]`, 부품 자체를 못 들어올림) | **🥈 2순위 (`adopt only` 트랙)**<br>0.80 + 0.333 > 1.0 → 공개 5판으로 채택 불가. `ep=2` 픽업 정체 분석 + `--dev` 변형판 `adopt` 전략 |
| **R2** (`retrieve_from_clutter.py`) | 목표 음료 꺼내 바구니 안 1초 정지<br>단계: `lifted` → `past_plane` → `over_basket` → `placed` (4단계, delta `0.25`) | `target_dropped`, `target_outside_workspace`, `wrong_pick`, `neighbor_toppled` | `ep=0`: **1.00** (`success`, `R=1.31`)<br>*(ep 1–4 추가 측정 예정)* | **🥉 3순위 (방어 우선)**<br>실패 판 확인 시에만 최소 개입 |

---

## 2. 개입 사다리 (A → B → C → D)

모든 과제는 아래 순서를 지키며, **이전 단계가 해결 못 하는 실패가 데이터로 입증될 때만** 다음 단계로 내려갑니다.

- **Level A — Watcher (관찰 전용, 첫 버전 필수)**:
  - `source = "base"` 고정, OpenWAM 출력을 1비트도 바꾸지 않음.
  - 관절(`state`)과 손가락 잔차(`‖q_cmd - q_actual‖`)만으로 `phase`와 실패 징후(`events`)를 기록.
  - `replay.py`로 성공 판과 실패 판을 정확히 가르는지 검증.
- **Level B — Observation-Guided Handoff (기하학 위임, `arXiv:2612.12633`)**:
  - 접촉(파지/놓기)은 OpenWAM에 맡기고, **접촉이 없는 순수 이동 구간**(예: L1 1봉투 투하 완료 직후 초기 대기 자세 복귀)만 기하학 보간(`kinematics.py`)으로 단축.
  - **핵심 장점**: 계산 구간에서는 `obs.base()`를 호출하지 않아 실시간 비율 `R`까지 동시에 개선됨!
- **Level C — Selective Proprioceptive Recovery (`AgenticTactileVLA`, `arXiv:2610.04391` + `HORA`)**:
  - 파지 시도 후 손가락 추적 잔차가 비어있음(헛집음) 또는 손목이 장시간 정체(`stuck`)일 때만 **로봇 초기 자세가 아닌, 해당 단계 직전 자세(hand-width back)**로 후퇴해 모델에 1회 재시도 기회 제공(최대 2회, 이후 모델 전권).
  - 단, `dexbench-spec` 경고 준수: **2회차 감지는 별도 검증 전까지 금지**, 물체를 기다리며 정지한 상태는 정체로 오인 금지.
- **Level D — Target Grounding / Dynamic Interception (`DYNAMIT`, `TR2026-146`)**:
  - 양안 ZED Mini 스테레오(`kinematics.py` + `look.py`)로 물체 위치·속도를 측정해, 측정 체크(`gap < 1.5cm`, 교란 테스트 불변)를 통과한 경우에만 접근 밴드 이탈 보정 또는 이동 표적 선행 오프셋 적용.

---

## 3. 과제별 구체적 공략

### 🥇 L1 (`pick_polybag_from_conveyor`)
- **Exp 0 관찰**: `ep=0,1` 모두 1번째 봉투는 `step 517~635`에 성공적으로 토트에 넣었지만, 그 직후 2번째 봉투 구간(`step 909~944`)에서 `stream_failed`로 종료. 반면 `ep=2`는 `step 562`에 1봉투 완료 → `step 848`에 2봉투 리프트 → `step 1592` 성공.
- **먼저 확인할 팩트 (HDF5 + 영상)**:
  1. `ep=0,1`에서 `stream_failed`의 정확한 원인이 **① 1봉투 투하 후 손이 토트에서 느리게 돌아와 2봉투를 놓친 것**인지, **② 2봉투 잡으려다 지나가는 상자를 건드린 것**인지, **③ 2봉투를 잡다 떨어뜨린 것**인지 확정.
- **원인별 최소 개입 (고정 좌표 0개)**:
  - **원인 ①(느린 복귀)일 경우 — Level B (Verified-Release Fast Return)**:
    - Monitor가 `over_tote → fingers_opened` 완료를 확인한 직후(성공 판에서 이미 끝난 구간과 겹치지 않도록 `G=0` 게이트), **이번 판 `call 0`에서 기록한 `start_state`(로봇 준비 자세)**로 1~2콜 동안 부드럽게 보간 복귀(`interpolate` + `C¹` 연속성) 후 즉시 OpenWAM에 제어권 반환.
    - OpenWAM 호출 1~2회 절감 → 시간 단축 + `R` 개선.
  - **원인 ②(상자 접촉)일 경우 — Level D (STC Box Clearance Gate)**:
    - 양안 카메라에서 상자(큰 직사각형/갈색 톤) 통과 구간 감지 시, 팔 하강(`z` 감소)만 현재 높이로 클램핑하고, 측정 불확실 시 즉시 양보.

### 🥈 M5 (`place_part_in_moving_kit_box`)
- **Exp 0 관찰**: 공개 5판 중 **4/5 (80%) 성공**. 성공한 4판은 부품을 들어올린 뒤 **100% (4/4)** 움직이는 키트박스 빈 칸에 정확히 안착시킴. 유일한 실패 `ep=2`는 `evs=[]`로 **끝까지 부품을 들어올리지 못함**.
- **전략 (`adopt only` 준수)**:
  - 공개 5판 평균이 `0.80`이므로 샘플 채택 불가(`0.80 + 0.333 > 1.0`).
  - **1단계**: `ep=2`의 HDF5와 프레임으로 왜 부품을 못 잡았는지 규명(노란 부품함 안에서 손가락이 헛집고 멈췄는지 / 볼트 옆을 계속 긁었는지).
  - **2단계**: `ep=2`와 같은 픽업 정체가 재발할 때만(정상 4판에서 발화 횟수 `G=0`) 발동하는 **Level C Selective Bin-Pickup Retry**(손 벌리고 손목 `5cm` 수직 상승 후 OpenWAM 재개)를 설계.
  - **3단계**: `--dev` 변형 스타트(초기 팔/몸통 소폭 변형)에서 바닥(`--floor`)과 대결시켜 `+1 stage` 이상 이득이 증명될 때만 `h.py adopt`로 채택. **증명 못 하면 M5는 깔끔하게 `base` 유지(80% 바닥 방어).**

### 🥉 R2 (`retrieve_from_clutter`)
- **전략**:
  - `base` 5판(starts 0–4) 완료 후 실패 판이 있는 경우에만 개입.
  - 만약 5판 모두 성공하거나 4/5 이상이면 `adopt only` 트랙 — 프롬프트 단어 치환 프로브(`METHOD.md` step 2)로 모델이 프롬프트를 무시하고 시각 습관으로 가는지 먼저 점검.
  - 선반 안쪽 고정 좌표·강한 그립·놓기 가드는 `dexbench-spec` 실패 사례에 따라 **원천 금지**.

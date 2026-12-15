# Memory & Dual Feedback Loop RSI Architecture

## 왜 지금 로봇이 실패하는가? (한 문장 요약)

**OpenWAM은 기억이 없는(Stateless) 모델입니다.**
매 0.53초마다 "지금 이 순간 사진 4장 + 관절 62개"만 보고 다음 행동을 찍기 때문에,
- 방금 1번째 봉투를 넣었는지(L1),
- 손가락이 볼트를 잡았는지 허공을 쥐었는지(M5),
- 팔이 3초째 같은 자리에 멈춰 있는지(M5 `ep=2`)
를 **스스로 모릅니다.**

그래서 우리 하네스의 핵심은 **두 개의 메모리 + 피드백 루프**를 붙여 로봇과 개발 루프 모두를 **기억하고 스스로 고치는 구조(RSI)**로 만드는 것입니다.

```mermaid
flowchart TB
  subgraph Online["루프 1: 런타임 메모리 + 실시간 피드백 (로봇 실행 중, <3ms, 에피소드마다 리셋)"]
    OBS["현재 입력\n(카메라 4장 + 62관절)"] --> EM["EpisodeMemory (submission/memory.py)\n• call 0 시작 자세 (고정좌표 0개)\n• 최근 손목 3D 궤적 링버퍼 (FK)\n• 손가락 명령 vs 실제 잔차 (촉각 대체)\n• 완료 사이클 수 / 정체 카운터 / 재시도 횟수\n• 컨베이어 속도 α-β 트래커"]
    EM --> MON["실시간 피드백 모니터\n• 정상인가? → OpenWAM 그대로 통과 (Zero-Harm)\n• 실패 확정인가? → 최소 기하학 개입(IK) / 재시도"]
    MON --> ACT["32x62 관절 명령 출력"]
    ACT -.->|다음 0.53초 뒤 결과 관측| OBS
  end

  subgraph Offline["루프 2: 오프라인 누적 메모리 + RSI 피드백 (판이 끝날 때마다 계속 학습)"]
    ACT -.->|KERNEL_REC + HDF5 + JSONL| LOG["1. 로그 자동 축적\n• harness/memory/episodes.jsonl\n• harness/memory/hypotheses.jsonl"]
    LOG --> DIAG["2. 물리 원인 자동 분해 (truth.py)\n• 어느 스텝에서 왜 실패했는가?\n• 눈(비전) 오차 vs 손(파지) 오차 vs 시간 오차"]
    DIAG --> RM["3. 조건부 오답노트 (repair_memory.json)\n• 성공 조건 / 반례(Counterevidence)\n• Tabu 목록 (실패한 수정 반복 금지)"]
    RM --> GEN["4. RSI 브리프 생성 (rsi_memory.py brief)\n→ Codex/에이전트가 근거 기반으로 새 버전 작성"]
    GEN --> GATE["5. 오프라인 재생(replay.py) + 심판(h.py)\n• 정상구간 오발화 G=0 통과 시에만 시뮬레이터\n• 3판↑ +1단계↑ 시 KEEP, 실패 시 Tabu 추가"]
    GATE -->|승/패 모두 다시 기록| LOG
  end
```

---

## 1. 루프 1: Online 메모리 (`submission/memory.py`)

시뮬레이터가 판(에피소드) 번호나 리셋 신호를 주지 않으므로, 커널(`wrapper.py`)이 에피소드 경계를 자동 감지해 매 판마다 깨끗한 `EpisodeMemory`를 생성합니다 (에피소드 간 정보 누수 0% → 규정 완벽 준수).

| 기억 항목 | 어떻게 계산하나? | 실시간 피드백으로 쓰는 용도 |
|---|---|---|
| `start_state` | 이번 판 `call 0`의 62관절 측정값 | **로봇 고정 좌표 0개**로 "준비 자세 고속 복귀" 구현 (L1) |
| `wrist_pos_hist` | 매 콜 `kinematics.fk_arm()`으로 계산한 양손목 3D 위치 링버퍼 | **정체(Stuck) 감지**: 최근 $K$콜 동안 손목 이동 `< 1.5cm`인데 목표 미달 → 복구 트리거 (M5 `ep=2`) |
| `finger_cmd_hist` & `finger_lag_hist` | 이전 콜의 손가락 명령 vs 이번 콜 실제 관절(`max(0, q_cmd - q_actual)`) | **촉각 없는 파지 감지 (`AgenticTactileVLA`/`HORA`)**: 잔차 큼 = 물체 쥠, 잔차 ≈ 0 + 높은 굴곡 = 헛집음 |
| `phase_hist` & `completed_cycles` | 손목 높이 변화 + 손가락 열림/닫힘 전이 기록 | **단계 기억**: L1에서 1번째 봉투 투하 완료(`released`) 확정 후에만 고속 복귀 발동 |
| `target_kf` | 컨베이어 표적 위치·속도 $\alpha$-$\beta$ 트래커 | **지연 보상 (`DYNAMIT`)**: 0.53초 오픈루프 지연만큼 앞선 위치 추정 |
| `retry_count` & `cooldown` | 개입 발화 횟수(최대 2회) 및 마지막 개입 콜 | 무한 진동 방지: 2회 실패 후엔 OpenWAM에게 전권 반환 |

---

## 2. 루프 2: Offline RSI 메모리 (`harness/rsi_memory.py`)

한 판 돌릴 때마다 버리지 않고 **모든 실행의 로그(JSONL + HDF5 + `KERNEL_REC`)를 구조화된 메모리 3종에 누적**해, 다음 반복(Iteration)의 입력으로 자동 순환시킵니다.

1. **`harness/memory/episodes.jsonl`** (경험 로그):
   - 매 에피소드마다 `{run_id, task, version, start_idx, success, progress, R, score, terminated_by, stages, anatomy}` 누적.
   - `anatomy`: HDF5에서 뽑은 실제 물리 지표(`max_contact_force_N`, `wrist_displacement_m`, `stuck_windows`, `object_z_gain`, `failure_mode`).
2. **`harness/memory/hypotheses.jsonl`** (실험·가설 기록):
   - 매 버전마다 `{run_id, task, version, question, change, expect_event, active_draws, idle_draws, mean_score, best_score, verdict}` 누적.
3. **`harness/memory/repair_memory.json`** (조건부 교훈 & Tabu 메모리):
   - `KEEP` / `ADOPT`된 수정은 `proven_rules`(적용 조건 + 수치 이득)에 저장.
   - `REJECT` / `DROP`된 수정은 `tabu_rules`(무엇이 왜 망했는지 반례 + 금지 규칙)에 저장.
   - `python3 harness/rsi_memory.py brief <task>`를 치면 에이전트가 다음 버전을 짜기 직전에 읽어야 할 **압축된 RSI 피드백 리포트**가 자동 생성됨.

---

## 3. 왜 이것이 단순 튜닝이 아니라 RSI 하네스 엔지니어링인가?

- **로봇이 Stateful해짐**: OpenWAM을 재학습하지 않고도, `EpisodeMemory` + 실시간 모니터로 장기 다단계 과제(L1 2봉투, M5 헛집음 재시도)의 기억과 자기 교정을 부여.
- **로그가 사라지지 않고 진화 연료가 됨**: 시뮬레이터 1판(2~3분)을 돌릴 때마다 ① 오프라인 재생 테스트벤치(`pack`)가 커지고, ② `episodes.jsonl`에 물리 원인이 쌓이고, ③ `repair_memory.json`의 Tabu 규칙이 정교해져서, **반복할수록 에이전트의 수정 적중률이 올라가고 기존 성공 시드 회귀는 0건으로 수렴**합니다.

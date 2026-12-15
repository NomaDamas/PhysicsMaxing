# PhysicsMaxing Hybrid Execution Harness Specification (`exp/spec-harness`)

## 1. 한눈에 보는 목표 (쉬운 요약)

고정된 베이스 모델(**OpenWAM**)을 감싸는 `submission/wrapper.py`를 **절대 베이스라인보다 떨어지지 않게(Zero-Harm)** 지키면서, **실제로 실패하는 구간만 골라 물리·기하학 기반 코드(Code-as-Policy)로 보완**하는 실험 하네스입니다.

- **방어 규율 (`pilmokim/ralphthon-dexbench-spec`)**:
  - 어떤 오류·예외·형식 불일치가 나도 즉시 OpenWAM 원본 응답으로 폴백(절대 예외 발생 금지).
  - 로봇 기준 고정 좌표(`base-frame constants`) **0개** 강제 — 비공개 20개 스타트 일반화 생존 조건.
  - 시뮬레이터에 올리기 전 **오프라인 재생(`replay.py`)에서 정상 구간 오발화(`G`) = 0** 필수.
  - 심판(`h.py`)이 동일 스타트 3판 이상 + 최소 1단계(`score_delta`) 상승 시에만 채택. 이미 만점 1단계 이내(`adopt only`)인 과제는 변형 스타트(`--dev`)에서 floor 대비 1단계 이상 이득을 증명할 때만 `adopt`.
- **공격 무기 (2025–2026 최신 로보틱스·항공우주 SOTA 결합)**:
  - **순수 NumPy FK/IK + 스테레오 3D (`submission/kinematics.py`)**: 채점 컨테이너(`/usr/bin/python3`, GPU 없음, `numpy/cv2/PIL` 전용)에서 오차 `0.2mm`, `3ms`로 동작하는 작업공간(Task-Space) 엔진.
  - **Monitor-Guided Geometry–VLA Handoff (`arXiv:2612.12633`, 2026.12)**: 잡기/접촉은 OpenWAM, 접촉 전 정렬·투하 후 고속 복귀는 기하학 코드가 분담하며, 상태 모니터(Monitor)가 "잡힘 확정 / 놓기 완료"를 검증한 뒤에만 제어권을 넘김.
  - **Selective Proprioceptive Contact Supervision (`AgenticTactileVLA`, `arXiv:2610.04391`, 2026.10 + `HORA`)**: 촉각 센서 없이 손가락 명령각 vs 실제각 잔차($\|q_{\text{cmd}}-q_{\text{actual}}\|$)로 헛집음만 선별 감지. 정상 파지에는 개입 0(투명 통과), 실패 확정 시에만 제한된 재시도(최대 2회) 발동.
  - **DYNAMIT / SpaceX Lead-Pursuit & STC (`TR2026-146`, 2026.10)**: 컨베이어 이동 표적(L1/M5)에 대한 속도 추정·0.53초 오픈루프 지연 선행 보상 및 상태 기반 안전 게이트(상자 통과 잠금).
  - **조건부 오답노트 메모리 (`SnowBall` / `MEMENTO`)**: `harness/repair_memory.json`에 실패한 수정(Tabu)과 적용 조건을 기록해 같은 실패 반복을 차단.

---

## 2. 왜 이 방식이 기존 두 접근보다 나은가?

| 비교 항목 | `dexbench-spec` 단독 | 기존 세션 하이브리드안 단독 | **본 통합 스펙 (`exp/spec-harness`)** |
|---|---|---|---|
| **비공개 시드 안전성** | 최상 (폴백 + 고정좌표 0 + `adopt`) | 중간 (고정 좌표/강한 그립 과적합 위험) | **최상** (`dexbench-spec` 모든 게이트 유지) |
| **초반 구축 속도** | 느림 (도구 5종 + FK/IK 바닥부터 제작) | 빠름 (`kinematics.py` 이미 0.2mm 검증) | **최상** (검증된 `kinematics.py` 즉시 탑재) |
| **실패 구간 돌파력** | 보수적 (대부분 `base` 유지 위험) | 높음 (Task-Space + GNC + HORA) | **최상** (정상 구간 0개입 + 실패 구간만 SOTA 핀셋 개입) |
| **실시간 계수 `R ≤ 2`** | 비동기 기록, <0.2s preflight 강제 | 로컬 <5ms + OpenWAM (LLM 런타임 배제) | **최상** (로컬 <5ms, 계산 구간은 OpenWAM 호출 생략으로 R 단축 가능) |
| **반복 실패 방지** | `LANE.md` 자유 텍스트 | `repair_memory.json` (Tabu + 조건부) | **최상** (`h.py`와 연동되는 구조화 Tabu 메모리) |

---

## 3. 시스템 아키텍처

```mermaid
flowchart TB
  subgraph Runtime["채점 런타임 (submission/ — CPU 전용, GPU/네트워크 추가 호출 없음)"]
    REQ["POST /predict\n4x RGB(360x640), state(62), prompt"] --> KER["Kernel: submission/wrapper.py\n• 과제 라우팅 (r2/l1/m5)\n• 에피소드 경계 자동 감지\n• ctl_<task>/controller.py 핫리로드\n• 예외/shape/NaN 시 100% OpenWAM 폴백"]
    KER --> CTL["Task Controller (ctl_<task>)\n• Monitor: 단계/파지/정체 감지 (관절+비전)\n• Selective Gate: 불확실하면 즉시 base 양보\n• Geometry Handoff: kinematics.py (FK/IK/Stereo)"]
    CTL <-->|필요 시 최대 1회 호출| WAM["Shared OpenWAM\n(obs.base())"]
    KER -.->|KERNEL_REC 설정 시 비동기 스레드| REC["calls.jsonl + ep.npz + JPEGs"]
  end

  subgraph Offline["오프라인 검증 & 진화 루프 (harness/)"]
    REC --> TRUTH["truth.py\nHDF5 정답 궤적 추출"]
    REC --> REPLAY["replay.py & bench.py\n• Open-loop 재생 (정상구간 오발화 G=0)\n• 조명/노이즈/재도색 교란 검사\n• base-frame constants = 0 감사"]
    TRUTH --> MEM["repair_memory.json\n(Tabu + 조건부 교훈)"]
    REPLAY -->|통과 시에만 실행 허용| JUDGE["h.py 심판\n• 동시 최대 2샘플 큐잉\n• 3판 이상 +1단계↑ 시 KEEP\n• adopt-only 과제는 --dev 이득 시 ADOPT"]
    JUDGE -->|KEEP / ADOPT| GIT["team-entry 커밋"]
    JUDGE -->|REJECT / DROP| MEM
  end
```

---

## 4. 문서 구성

| 문서 | 내용 |
|---|---|
| `spec/SPEC.md` (본 문서) | 전체 설계 철학, SOTA 매핑, 시스템 아키텍처 |
| `spec/HARNESS_CONTRACT.md` | 커널(`wrapper.py`), 제어기 인터페이스, 심판(`h.py`), 오프라인 검증(`replay.py`/`bench.py`) 규격 |
| `spec/TASK_STRATEGY.md` | DexBench 실제 코드 & Exp 0 결과 기반 R2 / L1 / M5 과제별 공략과 개입 사다리 |
| `spec/EXPERIMENTS.md` | 실험 프로토콜, `--dev` 변형 스타트 검증, `repair_memory.json` 규격, 제출 체크리스트 |

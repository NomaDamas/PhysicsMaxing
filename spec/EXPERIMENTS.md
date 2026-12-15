# Experiment Protocol & Verification Checklist

## 1. 실험 운영 원칙

1. **시뮬레이터는 마지막 검증이다**:
   - 모든 제어기 버전(`lanes/<task>/vNN/`)은 먼저 저장된 기록에 대해 `replay.py` + `bench.py`를 통과해야 한다.
   - `replay.py`에서 **성공 구간 오발화 `G > 0`**이면 시뮬레이터 실행을 즉시 금지한다.
2. **한 번에 하나의 가설만 바꾼다**:
   - 모든 실행은 `--question`, `--change`, `--expect <event>`를 명시한다.
   - 실행 후 `truth.py`로 **실제 발화한 모든 호출**에 대해 3문항 검증:
     1) 트리거가 주장한 상황이 진짜였는가?
     2) 의도한 물리 동작에 도달했는가?
     3) 2콜 뒤에도 물체가 유지되거나 단계가 진행됐는가?
   - 라이브 발화가 3회 미만인 분기는 동결 전 제거한다.
3. **오답노트 Tabu 메모리 (`harness/repair_memory.json`)**:
   - 거절(`REJECT`) 또는 드롭(`DROP`)된 모든 시도는 아래 스키마로 누적 기록하며, 새 버전을 짜기 전 반드시 조회한다:
     ```json
     {
       "id": "run_004",
       "task": "l1",
       "version": "v02",
       "change": "fast_return threshold 0.12 rad",
       "status": "REJECTED",
       "condition": "bag_1 release detected early while bag still snagged on index finger",
       "counterevidence": "ep=0 dropped bag 1 outside tote (prog 0.33 vs base 0.50)",
       "tabu_rule": "Do not trigger fast_return before wrist z rises >= 4cm above tote rim AND fingers open for >= 2 consecutive calls"
     }
     ```

---

## 2. `--dev` 변형 스타트 / 타겟 프로토콜 (`adopt` 전용)

공개 5판이 이미 만점에 가까운 과제(예: M5 4/5 = 80%)는 다음 2가지 개발용 옵션을 사용한다 (`options`는 채점 시 항상 `{}`):

- **`altered_start` (`--dev '{"init_arm_delta_rad": 0.05}'`)**:
  - 에피소드 `call 0`에서만 팔/몸통을 소폭 이동한 뒤 과제를 시작.
  - 반드시 동일한 `--dev` 옵션으로 **`base` 바닥(`--floor`)**을 먼저 3판 이상 돌려 비교.
  - 주의: 매 콜 오프셋을 더하지 말 것(누적 발산 방지). `call 0` 1회만 이동하고 실제 도달한 자세를 기록.
- **`other_target` (`--dev '{"target_override": ...}'`)**:
  - 장면의 다른 물체/칸을 계산부가 조준하게 하여, 결과 JSON이 아닌 **HDF5 정답(`truth.py`)**으로 도달·파지·리프트 성공 여부를 검증.

---

## 3. 단계별 마일스톤

| 단계 | 작업 | 완료 기준 (객관적 증거) |
|---|---|---|
| **M0** | 격리 워크트리(`exp/spec-harness`), GitHub Issue 생성, `spec/*.md` 완성 | Issue URL + 4개 스펙 문서 커밋 |
| **M1** | 커널(`wrapper.py`), 기구학/스테레오(`kinematics.py`), 심판(`h.py`), 오프라인 도구(`truth.py`/`replay.py`/`bench.py`) 구축 | `kernel_test.py` → `OK`<br>`h.py selftest` → `OK n/n` |
| **M2** | Exp 0 바닥(L1/M5/R2 각 5판) HDF5 해부 완료 | 과제별 실패 원인(물리적 시점·원인) 수치 확정 |
| **M3** | L1 Watcher(`v01`) → 1차 핀셋 개입(`v02`) 오프라인 통과 + 라이브 검증 | `replay.py` `G=0`, 라이브 `h.py` 판정 기록 |
| **M4** | M5 `ep=2` 원인 규명 + `--dev` 검증(이득 시 `adopt`, 아니면 `base` 유지), R2 5판 바닥 점검 | `final` 표 확정 |
| **M5** | 최종 `h.py done --check` (fresh clone, CPU 전용, 무예외/무폴백, `<10MB`) + PR 생성 | PR URL (Issue 링크 포함) + 검증 출력 첨부 |

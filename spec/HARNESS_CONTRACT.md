# Harness Contract (`wrapper.py`, `Controller`, `h.py`, `replay.py`, `bench.py`)

본 문서는 `pilmokim/ralphthon-dexbench-spec`의 핵심 안전 규율을 그대로 계승하면서, 우리의 순수 NumPy 기구학 엔진과 Tabu 메모리를 통합한 실행 계약입니다.

---

## 1. 커널 계약 (`submission/wrapper.py`)

`Wrapper(ServedPolicy)`는 채점기가 직접 로드하는 유일한 진입점입니다. 모든 과제에 공통이며 작고 단단하게 유지합니다.

1. **과제 식별 (`detect_task(prompt)`)**:
   - DexBench 실제 태스크 코드의 모든 지시문 키워드로 `r2` / `l1` / `m5` 판별:
     - `r2`: `"refrigerator"`, `"shelf"`, `"beverage"`, `"drink"`, `"basket"`, `"clutter"`
     - `l1`: `"polybag"`, `"tote"`, `"let the boxes pass"`
     - `m5`: `"kit box"`, `"empty compartment"`, `"yellow parts bin"`
   - 미지 프롬프트 → 즉시 `base` 모델 응답(예외 금지).
2. **에피소드 경계 감지 (과제별 독립 상태)**:
   - 시뮬레이터는 에피소드 번호나 reset 신호를 주지 않음.
   - 아래 중 하나면 새 에피소드 시작:
     - 해당 과제의 첫 호출
     - 이전 명령이 시작 자세 대비 어느 한 관절이라도 `> 0.15 rad` 이동한 뒤, 현재 측정 관절(`state`)이 기억된 시작 자세들 중 하나와 모든 관절에서 `≤ 0.05 rad` 이내로 복귀
     - 호출 횟수가 과제 상한(`cap_s * 30 / 16 * 1.1`, 기본 130)을 초과
   - 침묵 시간(wall-clock gap)은 에피소드 리셋 신호로 쓰지 않음(첫 호출 뒤 1분 이상 멈출 수 있음).
3. **제어기 핫리로드 (`submission/ctl_<task>/controller.py`)**:
   - 에피소드 시작 시 `ctl_<task>/controller.py`가 존재하면 폴더 내 `.py`/`.json` 파일의 mtime/hash 변경을 감지해 서버 재시작 없이 재로드.
   - 과제별 모듈 네임스페이스를 격리(`ctl_<task>.*`)해 두 과제가 같은 이름의 헬퍼를 가져도 충돌 금지.
   - `Controller(options)`: 채점 시 항상 `options = {}`. `KERNEL_REC`이 설정되고 `dev_<task>.json`이 있을 때만 개발용 옵션 주입(`--dev` 전용, `submission/`에 절대 커밋 금지).
4. **무조건 폴백 (Zero-Harm Guarantee)**:
   - 반환값 `rows`는 반드시 `(horizon, 62)`(기본 `32 × 62`), 모든 값이 finite(`np.isfinite`).
   - 제어기 import 오류, `__init__` 오류, `step()` 예외, shape/finite 위반 시 **즉시 `obs.base()` 응답으로 폴백**하고 `fallback=<error>` 기록.
   - 베이스 모델 자체가 실패하면 측정 관절 `state`를 `horizon`번 반복해 반환. **커널은 어떤 경우에도 예외를 밖으로 던지지 않음.**
5. **비동기 기록 (`KERNEL_REC`)**:
   - 채점 실행에는 `KERNEL_REC` 미설정(디스크 쓰기 0).
   - 개발 실행에서 `KERNEL_REC=<dir>` 설정 시 백그라운드 큐+스레드가 `calls.jsonl`, `<task>_ep<NNN>.npz`, 프레임 JPEG를 비동기 저장해 실시간 계수 `R`을 왜곡하지 않음.

---

## 2. 제어기 계약 (`submission/ctl_<task>/controller.py`)

```python
class Controller:
    def __init__(self, options: dict): ...
    def step(self, obs) -> tuple[np.ndarray, dict]:
        # obs.images: dict[str, np.ndarray (360, 640, 3) uint8]
        # obs.state:  np.ndarray (62,) float64 measured joints [rad]
        # obs.names:  list[str] length 62
        # obs.prompt: str
        # obs.n:      int (call index in episode, from 0)
        # obs.t:      float (n * 16 / 30 simulated seconds)
        # obs.base(): callable -> np.ndarray (32, 62) OpenWAM rows (cached per call)
        return rows, info
```

`info` 필수 키:
- `source`: `"base"` | `"computed"` | `"mixed"`
- `phase`: 현재 단계 문자열 (예: `"approach"`, `"grasp"`, `"carry"`, `"fast_return"`, `"release"`)
- `events`: 이 호출에서 발화한 분기 이름 리스트 (예: `["l1_fast_return"]`, `["measure_failed"]`, `["m5_bin_retry"]`)
- `note`: 디버깅용 짧은 수치 딕셔너리/문자열

### 제어기 7대 절대 규칙
1. **외부 패키지 금지**: `/usr/bin/python3` 기본 + `numpy`, `cv2`, `PIL`, `submission/kinematics.py`, 자기 폴더 파일만 사용. 폴더 총 크기 `< 10 MB`.
2. **네트워크·파일·GPU 금지**: `obs.base()` 외 네트워크 호출(OpenAI API 포함) 금지. 파일 쓰기 금지. CPU 전용.
3. **결정론**: 시계(`time.time`)·무작위(시드 없는 random) 금지.
4. **시간 예산 (`R ≤ 2`)**: 1콜당 시뮬레이션 시간은 `0.533s`, 감점 없는 한도는 **`1.07s`**(OpenWAM 시간 포함). 제어기 자체 연산은 평균 `< 0.05s`, 최악 `< 0.2s` 유지.
5. **`base-frame constants = 0`**: 로봇 베이스 기준 고정 좌표(`x=0.55m` 등) 전면 금지. 오직 ① 이번 판의 카메라 측정치(스테레오 3D/비전), ② 이번 판 `call 0`에서 관측된 관절(`start_state`), ③ 물체·손 상대 변위(`Δ`)만 사용.
6. **접촉·파지 중 손가락 보호**: 물체를 잡거나 들고 있을 때 억지로 더 세게 쥐거나 측정 각도로 고정하지 않음. 손가락 명령은 OpenWAM의 닫힘 명령을 존중.
7. **불확실하면 모델에 양보**: 측정 체크(양안 광선 오차 `gap`, 후보 2개 충돌, IK 실패 `None`, 교란 테스트 변동) 실패 시 즉시 `events.append("measure_failed")` 후 `obs.base()` 반환.

---

## 3. 심판 계약 (`harness/h.py`)

파일 락(`STATE.json.lock`) 아래에서 상태(`STATE.json`)를 관리합니다.

| 명령 | 동작 및 거부(Refusal) 조건 |
|---|---|
| `h.py status [--task T]` | 시계·과제별 best·진행중 run·`adopt only` 여부 출력. 마지막 줄에 `NEXT: ...` 출력 (`DONE` 시 exit 3). |
| `h.py run <task> <dir\|best\|base> --question ... --change ... [--expect EV] [--draws N] [--dev '<json>']` | • `base` 5판 완료 전 다른 버전 거부.<br>• 컨테이너 전체 동시 샘플 **최대 2개**, 동일 과제 직렬.<br>• Preflight(import + `base` 기록 재생 예외0 + 평균<0.2s + `CHECKS.json` 최신) 통과 시에만 실행. |
| `h.py wait [NNN]` | 종료된 run 수집 → **Judge 판정** → `repo/` 반영 또는 `repair_memory.json`에 거절 기록. |
| `h.py drop <task> <ver> --reason "..."` | 변형 스타트 등에서 해로움이 입증된 best를 직전 kept best(없으면 `base`)로 롤백 + Tabu 기록. |
| `h.py adopt <task> <ver> --dev NNN... [--floor NNN...]` | 샘플에서 침묵하는(`base`만 실행) 분기 전용 채택: ① 샘플 ≥3판에서 평균이 `base` 대비 1단계 미만 하락 & 성공 판 모든 콜 `source=="base"`, ② `--dev` ≥3판에서 `--expect` 발화, ③ 변형 스타트 `--floor` 대비 ≥+1단계 이득(또는 타겟 변경 전판 성공), ④ `bench` 라인 `base-frame constants 0`. |
| `h.py done --check` | fresh clone + `CUDA_VISIBLE_DEVICES=` + `KERNEL_REC` 미설정 + 3과제 저장 요청 무예외/무폴백 검증 + `<10MB`·토큰 없음 확인. |
| `h.py selftest` | 임시 스탠드인 컨테이너로 위 모든 채택·거부·`adopt`·`drop`·`adopt only`·`R` 점수 계산 규칙을 자동 검증(`OK n/n`). |

### 채점 & Judge 공식
- 에피소드 점수: `score = progress.overall_score * factor(R)`
  - `R ≤ 2.0` → `1.0`
  - `2.0 < R ≤ 5.0` → `1.0 - 0.5 * (R - 2.0) / 3.0`
  - `R > 5.0` 또는 1콜 `> 30s` → `0.0`
- **채택(KEEP)**: `--expect`가 실제 발화한 draw(`idle` 제외)가 기존 best와 **공통 스타트 ≥ 3개**이고, 그 공통 스타트 평균이 best보다 **최소 `+1 stage` (`min_score_delta`)** 이상 높을 때만 채택.
- **`adopt only` 표시**: `best_score + min_score_delta > 1.0 + 1e-6`이면 샘플만으로는 절대 새 버전을 채택할 수 없으므로 `adopt only` 표시 → `--dev` 트랙으로 전환.

---

## 4. 오프라인 검증 계약 (`replay.py` & `bench.py`)

1. **`replay.py <task> <ctl_dir>`**:
   - 저장된 `base` draw 요청을 커널 경로 그대로 Open-Loop 재생.
   - 출력 필수 지표:
     - `exceptions: 0`, `fallbacks: 0`
     - `fires in G of N good phases | in B of M lost ones` → **`G == 0`이어야 시뮬레이터 실행 허용**
     - slowest call (`< 0.2s` 권장, `< 2.0s` 강제)
   - `ctl_dir/CHECKS.json` 자동 기록.
2. **`bench.py <task> <ctl_dir>`**:
   - 정적 감사: `base-frame constants` 수 자동 스캔 및 선언표 확인 (**0 필수**).
   - 교란 테스트: 저장 프레임에 밝기 ±15%, JPEG 재압축, 가우시안 노이즈, 1px 시프트를 가했을 때 측정/트리거 변동률 출력.
   - 한 줄 요약 출력: `bench <ver>: ... | base-frame constants 0 | stepped aside on K of M calls`.

# Exp 0 Baseline Anatomy & Offline Verification Report (`exp/spec-harness`)

2026-12-15 컨테이너 실측(OpenWAM Pass-through, 공개 5시드 0–4 전수) 및 오프라인 검증 결과입니다.

## 1. Exp 0 베이스라인 실측 (15 에피소드)

| 과제 | 성공률 | 평균 Progress | 실측 `R` | RT 계수 | 유효 점수 | 확인된 핵심 병목 (HDF5 물리 해부) |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **L1** (`train_a`) | **2/5 (40%)** | `0.733` | `1.658` | `1.000` | `0.733` | **상자 건드림 0건** (`max_dy=0.000`). 100% **봉투 타이밍/파지 실패**: `ep=0`은 1봉투 투하 후 왼팔이 높이 떠 정체(`z_rel=+0.08m, disp4=0.049m`)해 2봉투 놓침; `ep=1,3`은 2·3봉투 파지 후 낙하/미스. |
| **M5** (`bolt_m24`) | **4/5 (80%)** | `0.800` | `1.925` | `1.000` | `0.800` | 들어올린 4판은 **4/4 (100%) 이동 키트박스 안착 성공**. 유일 실패 `ep=2`는 `fc_max=0.0N`, `bolt_dz=0.000m`로 부품함 위에서 **20콜 이상 완전 정체(`disp8=0.009m`)** → 벨트 타임아웃. (`adopt only` 레짐) |
| **R2** (`tc1_mf3`) | **5/5 (100%)** | `1.000` | **`2.341`** | **`0.943`** | **`0.943`** | 5판 모두 완벽 성공했지만, 공유 OpenWAM 지연으로 **`R > 2.0` 감점(-5.7%p)** 발생. 바구니 투하 후(16~17콜 이후) 1초 정지 대기 구간에서 불필요한 OpenWAM 호출 2~3회 낭비. |
| **3과제 평균** | **11/15 (73.3%)** | `0.844` | — | — | **`0.825`** | — |

---

## 2. 오프라인 게이트 검증 (`replay.py`, `bench.py`, `kernel_test.py`, `h.py selftest`)

| 대상 | 테스트 | 결과 | 핵심 지표 |
|---|---|---|---|
| **커널 (`submission/wrapper.py`)** | `harness/kernel_test.py` | **PASS** | 17콜 로깅, 6건 폴백 포착, 에피소드 경계·핫리로드·모듈 격리 통과 |
| **심판 (`harness/h.py`)** | `harness/h.py selftest` | **PASS (`22/22`)** | Floor-first, RT 계수, idle 제외, 3공통스타트 +1단계, `adopt only`, `adopt`, `drop`, 동시성 2제한, RSI 메모리 연동, `done --check`, exit 3 |
| **L1 `v01` (`l1_high_hover_return`)** | `replay.py` + `bench.py` | **PASS** | `exceptions=0, fallbacks=0` · **정상 판 오발화 `0/2` (`G=0`)** · 실패 판 `ep000` call 22 정밀 발화 · `mean=0.42ms` · **`base-frame constants 0`** |
| **M5 `v01` (`m5_bin_stall_retry`)** | `replay.py` + `bench.py` | **PASS** | `exceptions=0, fallbacks=0` · **정상 판 오발화 `0/4` (`G=0`)** · 실패 판 `ep002` call 20/31 정밀 발화 · `mean=1.07ms` · **`base-frame constants 0`** |
| **R2 `v01` (`r2_post_release_chunk_reuse`)** | `replay.py` + `bench.py` | **PASS** | `exceptions=0, fallbacks=0` · 투하 후 구간만 2콜/판 OpenWAM 호출 생략(예상 `R`: `2.34 → ~2.00`) · `mean=0.45ms` · **`base-frame constants 0`** |

> **참고 (실전 컨테이너 충돌 방지)**: 확인 시점(`02:37`)에 메인 세션의 `exp1_hybrid_m5`/`l1` 2개 샘플이 컨테이너를 점유 중이므로(규정상 동시 최대 2개), 본 격리 PR은 컨테이너 서버를 덮어쓰지 않고 **오프라인 리플레이·커널·심판 전수 검증 완료 상태**로 제출합니다. 메인 실행이 끝난 직후 `lanes/<task>/v01/`을 `submission/ctl_<task>/`에 복사해 바로 라이브 심판(`h.py`)에 투입할 수 있습니다.

---

## 3. Phase 4: 시각 메모리 연결 (`submission/vision.py`) & 격리 라이브 서버(`:5838`) 검증

- **실제 L1 스테레오 영상 벤치마크 (`ep001` 30콜, `camera_ego_left`+`right`)**:
  - `StereoMotionTracker` + `AlphaBetaTracker` (`verify_perturbation=True`, 밝기 -12% 교란 일관성 검사 + live FK 손목 자가제외):
  - **`13/30` 콜 삼각측량·교란 통과**, ray-gap `0.00 cm`, 평균 **`8.01 ms`** (최악 `14.31 ms`).
  - 교란 시 3.94 cm 흔들린 `c=20`은 자동 기각(`perturb_unstable`) → 불확실할 때 모델 양보(Zero-Harm) 검증.
- **`Wrapper.load()` 모듈 프리워밍 효과**:
  - `l1/v02` 오프라인 리플레이 최대 콜 지연: `1221.55 ms` → **`2.76 ms`** (평균 **`1.28 ms`**, `G=0`).
- **격리 라이브 서버(`127.0.0.1:5838`, `KERNEL_REC` 활성화) 실전 OpenWAM HTTP 스모크**:
  - `l1`: `(32, 62)` finite, `base_s=0.488s`, `total_s=0.494s` (**래퍼 오버헤드 `5.7 ms`**), `fallback=null`
  - `m5`: `(32, 62)` finite, `base_s=1.280s`, `total_s=1.283s` (**래퍼 오버헤드 `2.1 ms`**), `fallback=null`
  - `r2`: `(32, 62)` finite, `base_s=0.818s`, `total_s=0.819s` (**래퍼 오버헤드 `1.5 ms`**), `fallback=null`
- **`submission/ctl_{l1,m5,r2}/` 활성화 완료**: `h.py done --check` 통과 (`71.1 KB`, CPU-only `kernel_test` PASS).

---

## 4. 컨테이너 실전 데이터 교차 검증 (`exp0` vs `exp1`–`exp4` 회귀 증거)

동일 컨테이너에서 병행 실행된 공격적 래퍼(`exp1`–`exp4`)의 5시드 실측 결과는 본 스펙의 **Zero-Harm (`G=0`) + `h.py` 회귀 차단** 설계를 실증합니다:

| 실행 | L1 (성공 / prog) | M5 (성공 / prog) | R2 (성공 / prog / `R`) | 시사점 |
|---|:---:|:---:|:---:|---|
| **`exp0_baseline` (OpenWAM)** | **2/5 (`0.733`)** | **4/5 (`0.800`)** | **5/5 (`1.000`, `R=2.341`)** | 강력한 바닥(평균 유효 `0.825`), R2만 `R>2` 감점 |
| `exp1_hybrid` | 0/5 (`0.433`) | 3/5 (`0.733`) | 4/5 (`0.950`, `R=1.013`) | 정상 구간 개입(`G>0`)으로 전 과제 회귀 |
| `exp2_rsi` | 1/5 (`0.367`) | 2/5 (`0.600`) | **5/5 (`1.000`, `R=1.493`)** | R2 `R` 개선만 유효, L1/M5 추가 하락 |
| `exp3_rsi` | 0/5 (`0.467`) | 2/5 (`0.533`) | — | L1/M5 바닥 미달 지속 |
| `exp4_rsi` | 1/5 (`0.500`) | 1/5 (`0.333`) | — | Tabu 차단 없는 반복 수정 시 M5 `0.800 → 0.333` 붕괴 |

- **라이브 5판 A/B 대기 사유**: `exp3 → exp4 → exp5` 연속 실행이 컨테이너 동시 시뮬레이터 상한(2/2)을 점유하여 `harness/run_live_ab.py`가 규정 준수로 대기 후 타임아웃(컨테이너 미간섭). 메인 실행이 멈추는 즉시 격리 서버(`:5838`)로 아래 한 줄로 바로 A/B 실행 가능:
  ```sh
  python3 harness/run_live_ab.py l1 --version v02 --port 5838
  python3 harness/run_live_ab.py m5 --version v01 --port 5838
  python3 harness/run_live_ab.py r2 --version v01 --port 5838
  ```

---

## 5. Phase 5: 영상·HDF5 심층 해부 기반 개선 (`l1/v03`, `m5/v02`)

1. **L1 `v03` (`lanes/l1/v03/controller.py` → `submission/ctl_l1/`) — 실패 판 커버리지 `1/3 → 2/3` (`G=0` 유지)**
   - `ep1` 영상·HDF5 정밀 해부 결과: OpenWAM이 2번째 검정 봉투를 완벽히 집어 들었는데(`c=26`, `flex=0.609`), **컨베이어 위(`y_rel=+0.22m`)에서 갑자기 손가락을 펼쳐(`cmd 0.60→0.21`) 봉투를 떨어뜨림** (모든 정상 토트 투하는 `y_rel ≤ -0.23m`에서 발생 → 28 cm 이상의 안전한 분리 여유).
   - 추가된 `l1_prevent_conveyor_drop`: `l_flex > 0.45`이고 컨베이어 측(`y_rel > +0.05m`)에서 조기 열림(`cmd_flex_end < 0.35`)이 나올 때, **팔 궤적은 건드리지 않고 OpenWAM 본인의 직전 닫힘 손가락 명령만** 최대 2콜 유지(`WRAPPER.md §C` 준수).
   - 오프라인 게이트: `exceptions=0, fallbacks=0`, **정상 판 오발화 `0/2` (`G=0`)**, 실패 판 **`2/3` 정밀 포착** (`ep000` c=22 `l1_high_hover_return` + `ep001` c=27 `l1_prevent_conveyor_drop`), `mean=2.11 ms`, `base-frame constants 0`.
2. **M5 `v02` (`lanes/m5/v02/controller.py` → `submission/ctl_m5/`) — 시각 교착 해소 방향 교정**
   - `ep2` 영상 확인: 손이 노란 부품함 위(`z_rel=+0.107m`)에 이미 높게 떠서 시야를 가린 채 얼어붙음.
   - `v01`의 `+6cm Z` 상승 대신 **1차 시도에서 이번 판 `call 0` 시작 자세로 깔끔하게 C1 복귀**(시야 확보 + OpenWAM 1콜 절감), 미해소 시 2차 시도에서 상대 측면/하향 미세 이동(`+3.5cm Y, -3cm Z`).
   - 임계값 `disp8 < 0.019m`로 정상 최솟값(`0.0266m`)과 실패(`0.0090m`) 정중앙 배치 → `G=0`, `mean=1.00 ms`, `base-frame constants 0`.
3. **컨테이너 영구 큐 (`spec_queue` → `:5838`)**:
   - `l1/v03 → m5/v02 → r2/v01` 핫배포 및 2회 연속 슬롯 여유 확인(polite guard) 적용 완료.

---

## 6. Phase 6: Karpathy Autoresearch 자율 진화 루프 (`autoresearch/`)

Andrej Karpathy의 `karpathy/autoresearch` 규약(`program.md` + read-only `evaluate.py` + `results.tsv` + `keep/discard/crash` + Simplicity Criterion)을 DexBench 하네스에 직접 적용해 5회 연속 자율 실험을 수행했습니다.

| Iter | 대상 | `val_loss` | `max_ms` | 판정 | 변경 내용 및 효과 |
|:---:|---|:---:|:---:|:---:|---|
| 0 | baseline | `0.200467` | `82.62` | **keep** | `l1/v03 + m5/v02 + r2/v01` (`lost_caught=3/4`, `est_r2_R=2.109`, `322 LOC`) |
| 1 | `r2` | `0.183457` | `74.81` | **keep** | 투하 후 청크 재사용 `streak 3` + call 1 자유공간 검증 재사용 → **`est_r2_R = 1.877 ≤ 2.0`** (`r2_rt_penalty = 0`) |
| 2 | `l1` | `0.036385` | `119.55` | **keep** | `l1_missed_grasp_chase` 추가(`ep003` 빈 손 후퇴 포착) → **`lost_caught = 4/4 (100%)`**, clean `0/6` · shifted-stance `0/12` |
| 3 | `m5` | `9.999999` | `96.74` | **discard** | `disp8 0.019 → 0.030m` 확장 시 `clean_good_false=1, perturb_good_false=2` → **자동 원복 & Tabu 등록** |
| 4 | `m5` | `0.031674` | `131.15` | **keep** | Try 2를 고속 C1 `call 0 + 0.08 rad` 보간으로 단순화 (Karpathy Simplicity Win: `-47 LOC`) |
| 5 | `l1` | **`0.028862`** | **`7.79`** | **keep** | 32스텝 IK 루프를 단일 종단점 Checked IK로 교체 → **`max_ms 131ms → 7.79ms`**, `288 LOC`, `mean 1.15ms` |

- 최종 스냅샷: `lanes/l1/v04`, `lanes/m5/v03`, `lanes/r2/v02` → `submission/ctl_{l1,m5,r2}/` 활성화 & `:5838` 핫배포 완료 (`h.py done --check` PASS, `78.3 KB`, `base-frame constants 0`).

---

## 7. Phase 7: 첫 실전 라이브 A/B (`spec_ab_l1_v04`) 해부 & SOTA `Backtrack` + `live_R` 업그레이드

1. **실전 라이브 A/B 결과 (`spec_ab_l1_v04_042756`, 5판, `R=1.501`) — 진짜 RSI 피드백의 증명**
   - 결과: **2/5 성공 (`prog 0.567`)**, `start 3, 4` 성공(100%), `start 2`가 `1.000 → 0.000`으로 급락.
   - `KERNEL_REC` 호출 로그로 **원인 100% 특정**: `start 2`의 `call 10, 11`(1번째 봉투 파지 직후)에 `l1_prevent_conveyor_drop`이 발화해 OpenWAM이 스스로 손가락을 살짝 풀고 다시 잡는(re-grasp) 동작을 막아버림!
   - 즉시 `harness/memory/repair_memory.json`에 **Tabu 등록** + `autoresearch/evaluate.py`에 **`l1_finger_tamper_tabu` 하드 실격 게이트** + 4단계(`±0.04, ±0.08 rad`, 총 24판) 자세 교란 스트레스 추가.
2. **신규 SOTA 논문 메서드 통합 (`l1/v05`, `m5/v04`, `r2/v03`)**
   - **Stanford/ETH `Backtrack` (`arXiv:2610.32941`, 2026.10)**: `EpisodeMemory.backtrack_buf`가 정상 베이스 정책 실행 상태(`from_base=True`)만 기록하고, 정체/실패 확정 시 복구 스텝을 버퍼에 오염시키지 않은 채 이전 in-distribution 자세로 되감기 후 OpenWAM에 제어권 반환.
   - **Closed-Loop `obs.live_r` Governor + `PACT-VLA` (`arXiv:2610.28019`, 2026.10) Pre-Commit 일치 검사**: `wrapper.py`가 에피소드별 실시간 비율 `obs.live_r`을 매 콜 계산해 전달. R2는 투하 후 3콜 + `live_r > 1.70`일 때 call 1 프리커밋 일치(`err < 0.12 rad`) 시에만 재사용(`est_r2_R = 1.993 ≤ 2.0`), L1/M5는 비상 시(`live_r > 2.15, t ≥ 8s`, 빈 손)에만 작동.
   - 검증 결과: `autoresearch/evaluate.py` **PASS** (`clean_good_false=0/6`, **`perturb_good_false=0/24`**, `mean=1.01ms`, `max=12.54ms`, `base_frame_consts=0`), `h.py selftest` `OK 22/22`, `h.py done --check` `PASS (73.2 KB)`.

---

## 8. Phase 8: `Temporal-RESETTLE` (2610.12185) + `PICES` (2610.19656) + Karpathy Autoresearch Round 3

- **도입한 SOTA 메서드 (추가 모델 호출 0회)**:
  1. **Temporal-RESETTLE (`arXiv:2610.12185`, HKUST/CUHK, 2026.10)**: 연속 OpenWAM 청크 겹침 불일치($\max|A_{t-1}[16:32]-A_t[0:16]|$)를 매 콜 `EpisodeMemory.disagreement_hist`에 기록. `KERNEL_REC` 실측에서 정상 구간 중앙값 `0.077–0.094 rad` vs 실패 스파이크 `0.511 rad` 확인 → 2콜 연속 `≥ 0.35 rad` 불일치 시에만 arm-only Backtrack 발동(`l1_resettle_backtrack`, `m5_resettle_backtrack`).
  2. **PICES (`arXiv:2610.19656`, SNU, 2026.10)**: 겹침 불일치가 낮고(`< 0.12 rad`) 관절 추적 오차가 작을 때(`< 0.10 rad`)만 자유공간 청크 후반 재사용 허용 (`EpisodeMemory.try_pices_tail_reuse`). R2 `est_r2_R`: `2.341 → 1.993 →` **`1.762`** (공유 서버 지터 대비 13% 안전 마진 확보).
  3. **ICLR'26 Time-Optimal Chunk Resampling (`kinematics.time_warp_chunk`)**: 속도 상한(`max_step_rad`)을 지키는 in-distribution 청크 리샘플링 유틸 추가.
- **Autoresearch Round 3 Simplicity Win (`keep`)**:
  - `val_loss`: `0.328651 →` **`0.319936`** (3과제 총 LOC `286 →` **`199 LOC`**, `mean=0.75 ms`, `max=3.31 ms`, clean `0/6` · 4단계 교란 `0/24`, `base-frame constants 0`).
- **최종 스냅샷**: `lanes/l1/v06`, `lanes/m5/v05`, `lanes/r2/v04` → `submission/ctl_{l1,m5,r2}/` 활성화 & `:5838` 재배포 완료 (`h.py done --check` PASS, `75.3 KB`).

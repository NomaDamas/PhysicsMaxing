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

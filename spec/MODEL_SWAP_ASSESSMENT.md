# Model Swapping & Runtime LLM Policy Evaluation (`spec/MODEL_SWAP_ASSESSMENT.md`)

사용자 질문: **"SOTA 모델 갈아끼울 수 있으면 해보고"**에 대한 컨테이너·공식 규칙(`AGENTS.md`, `/opt/dexbench-e2/`) 직접 확인 결과입니다.

---

## 1. 결론: 베이스 VLA 모델(OpenWAM) 교체는 규칙·환경상 불가능

| 확인 항목 | 실제 확인된 팩트 (2026-12-15 컨테이너) | 가능 여부 |
|---|---|:-:|
| **제공 체크포인트 (`/opt/dexbench-e2/checkpoints.json`)** | `RLWRLD/DexBench-GA-OpenWAM-alpha-multitask@4235fc56...` **단 1개**만 원격 엔드포인트로 제공됨. | ❌ 교체 불가 |
| **채점 컨테이너 GPU (`AGENTS.md` L8, L10)** | 채점 시 **GPU는 시뮬레이터 전용, `wrapper.py`는 CPU 전용(무GPU)** 실행. 외부 자체 서버(Self-hosted GPU) 호출 금지. | ❌ 로컬 VLA(`GR00T`, `pi0.5`, `RLDX-1`) 실행 불가 |
| **파일 커밋 제한 (`AGENTS.md` L11)** | 모델 가중치(weights) 커밋 금지 (`Do not commit tokens, weights`). | ❌ 가중치 번들링 불가 |
| **상용 LLM API (`AGENTS.md` L6)** | 채점 시 운영진이 `OPENAI_API_KEY`를 주입하므로 **OpenAI API 호출만 유일하게 허용**됨 (타 제공자 키 불가, `codex exec` 불가). | ⚠ 조건부 가능 (단, `R` 리스크 매우 큼) |

---

## 2. 그렇다면 우리가 실제로 쓸 수 있는 "모델 업그레이드" 2가지 레버

1. **오프라인 RSI 진화 엔진에 최강 추론 모델 투입 (추천, `R` 비용 0)**:
   - 시뮬레이터 실행이 끝날 때마다 `harness/memory/episodes.jsonl` + HDF5 물리 해부 + 실패 키프레임 3장을 OpenAI API(예: GPT-6/Astra) 또는 Codex에 넣어 **제어기 코드(`ctl_<task>/controller.py`)를 진화**시킴.
   - 런타임 `wrapper.py`에는 로컬 `<3ms` 코드 + 공유 OpenWAM만 남으므로 **실시간 계수 `R` 패널티 0**.
2. **런타임 1회/정체 시 제한적 OpenAI VLM 자문 (선택, `R` 안전장치 필수)**:
   - 매 콜(0.53초마다) LLM을 부르면 1콜당 2~5초 → 즉시 `R > 5`로 **0점 실격**.
   - 오직 **OpenWAM이 이미 정체(`stuck`)되어 실패가 확정적인 순간**에만 에피소드당 최대 1회 경량 호출(`timeout=4s`)하는 방식만 이론적으로 가능하며, 반드시 `R ≤ 2.0` 예산 내에서 `h.py` 심판 통과 시에만 채택.
3. **반대로 OpenWAM 호출 수를 줄여 `R` 점수 회복 (즉시 효과 — R2에서 발견!)**:
   - Exp 0 실측에서 **R2는 5/5 (100%) 성공했는데도 `R = 2.341`**이라 실시간 계수 감점(`0.943`, -5.7%p 손실)을 받고 있음.
   - 바구니에 음료를 놓은 뒤(Verified Release) 잔여 1초 대기 구간에서 OpenWAM이 이미 예측한 후반 청크(`rows[16:32]`)를 재사용하면, **모델을 갈아끼우지 않고도 R2의 유효 점수를 94.3% → ~100%로 즉시 끌어올릴 수 있음** (`lanes/r2/v01/controller.py`).

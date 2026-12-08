# [검토 요청] D → B: Activation·SAE 관련 확인 사항

- 보내는 사람: D (Steering·행동·인지 모델 담당)
- 받는 사람: B (Activation 추출·SAE 학습)
- 요청 번호: REQ-B-2026-12-08
- 기준 커밋: `cbc78771f5edfa0b173d9eb002aed9447d4a8fdb` (main)
- 회신 희망일: ____ (미정)

## 요청 배경
D의 steering은 B가 만든 activation 위치와 SAE checkpoint를 그대로 사용합니다. 그래서 둘이 맞지 않으면 결과를 해석할 수 없습니다.

선행 연구와 코드를 검토해 보니 미리 맞춰야 할 사항이 5개 있습니다. 코드 관련 내용은 소스를 읽고 판단한 것이고, 실제로 실행해 확인하지는 않았습니다.

## 회신 방법
1. 각 항목 아래 **[B 회신]** 칸을 채워 주세요.
   - 판단은 하나만 고르면 됩니다. `[ ]`를 `[x]`로 바꾸면 됩니다.
2. 바쁘면 맨 아래 **회신 요약표**만 채워도 됩니다.
3. 새로 논의하고 싶은 것이 있으면 **추가 논의 사항**에 적어 주세요.

판단 선택지:
- **동의**: 제안대로 진행
- **수정 제안**: 방향은 맞지만 다르게 하자
- **동의 안 함**: 문제가 아니거나 하지 말자
- **확인 필요**: 확인한 뒤 다시 답하겠다
- **이미 해결됨**: 이미 고쳤거나 처리했다

---

## B-01. [P0] activation 추출 token과 steering token이 다름

**내용**
- layer는 맞습니다. 추출과 steering 모두 `model.model.layers[L]` 출력(resid_post)에 hook을 겁니다.
- token 위치가 다릅니다.
  - `extract_activations.py`의 기본값은 `opening_delimiter`입니다. 즉 덧붙인 ` <<` token의 activation을 기록합니다. `docs/METHODOLOGY.md`도 이것을 기본으로 적었고, TEAM_HANDOFF 명령어도 따로 바꾸지 않습니다.
  - `evaluate_steering.py`는 prompt prefill의 마지막 token(`You press`의 `press`)에 한 번만 개입합니다(`token_index=-1, apply_once=True`).
  - 선택 확률은 그다음 cached step의 ` <<` 위치에서 읽는데, 그 위치에는 개입하지 않습니다.
- 결과적으로 ` <<`에서 학습한 feature를 다른 위치의 activation에 적용하는 셈입니다.

**요청 / 제안**
1. 최종 추출 위치를 정해 주세요(`opening_delimiter` 또는 `prompt_last`).
2. D의 제안은 이렇습니다.
   - B는 `opening_delimiter`를 그대로 유지합니다.
   - D는 steering을 고쳐서, `prompt + " <<"`까지 prefill한 뒤 그 마지막 token에 개입하고 분기 확률을 읽게 합니다.
3. layer 후보와 소규모 pilot 결과를 언제쯤 공유받을 수 있을까요?

**[B 회신]**
- 판단: [ ] 동의 [ ] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [ ] 이미 해결됨
- 답변 (확정 위치·layer 후보 포함):
- 담당 / 예정일:

---

## B-02. [P0] SAE checkpoint metadata와 dtype

**내용**
- `src/centaur_pipeline/sae.py` checkpoint config에 `layer`와 `token_position`이 저장되지 않습니다. 그래서 `evaluate_steering.py`의 layer 일치 검사가 항상 통과합니다.
- SAE는 float32이고 모델 hidden state는 bf16입니다. steering 중 SAE linear에서 dtype 불일치 오류가 날 가능성이 있습니다. 합성 테스트는 모두 float32라 이 문제를 잡지 못합니다.

**요청**
1. checkpoint에 다음 항목을 저장해 줄 수 있을까요?
   - `layer`, `token_position`, `prompt_variant`
   - normalization 통계
   - 학습 activation 파일 hash
2. dtype 변환은 SAE 쪽과 steering 쪽 중 어디서 처리할까요? D는 steering 쪽에서 명시적으로 변환하는 방안을 생각하고 있습니다.

**[B 회신]**
- 판단: [ ] 동의 [ ] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [ ] 이미 해결됨
- 답변:
- 담당 / 예정일:

---

## B-03. [P1] decoder 정규화·dead latent와 개입 강도 단위

**내용**
- decoder column에 unit-norm 제약이 없습니다. 그래서 같은 강도로 개입해도 feature마다 residual에 주는 변화 크기가 다릅니다.
- dead latent를 막는 장치가 없습니다.
  - Gao et al. 2024(arXiv 2406.04093)는 encoder를 decoder 전치로 초기화하고 AuxK loss를 씁니다.
  - Bricken et al. 2023은 resampling을 씁니다.
- 데이터는 수만 행 규모인데, 4×(16,384 latent) SAE는 약 1.34억 파라미터이고 20 epoch를 돕니다. 과적합 위험이 있습니다.
- normalization이 차원(column)별 z-score입니다. Gao 2024는 행(token) 단위 정규화를 씁니다.

**요청**
1. decoder unit-norm과 AuxK를 추가할 수 있을까요?
2. k ∈ {16, 32, 64}, expansion ∈ {2, 4} sweep 계획이 있나요? 내부 validation 기준입니다.
3. 개입 강도 단위 관련 요청입니다.
   - D는 amplify를 지금의 곱셈식 z·(1+s)에서 "feature 최대 activation의 배수를 더하는" 방식으로 바꾸려 합니다.
   - 지금 방식은 top-k에서 값이 0인 feature에는 효과가 없기 때문입니다.
   - 이를 위해 feature별 최대 activation과 백분위 activation을 checkpoint와 함께 받을 수 있을까요?

**[B 회신]**
- 판단: [ ] 동의 [ ] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [ ] 이미 해결됨
- 답변:
- 담당 / 예정일:

---

## B-04. [P1] CAA 비교용 activation

**내용**
- A와 CAA(Contrastive Activation Addition, Rimsky et al., ACL 2024)를 비교 기준으로 추가할지 논의 중입니다.
- 추가한다면, B가 뽑는 activation에서 대조 쌍의 평균 차이 벡터를 바로 만들 수 있습니다.
- 대조 기준 후보는 두 가지입니다.
  - 정보가 많은 arm을 고른 맥락과 적은 arm을 고른 맥락
  - horizon 6 맥락과 horizon 1 맥락
- 어느 쪽이든 label과 좌우가 섞이지 않게 균형을 맞춰야 합니다.

**요청**: SAE 학습과 같은 layer·위치의 Feature Validation activation과 정렬된 metadata를 함께 받을 수 있을까요? 벡터 계산은 D가 합니다.

**[B 회신]**
- 판단: [ ] 동의 [ ] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [ ] 이미 해결됨
- 답변:
- 담당 / 예정일:

---

## B-05. [P2] SAE splice-in 지표

**내용**
- `steering.py`에는 `reconstruction_only` 모드가 있지만 CLI에 노출되어 있지 않습니다.
- 이 모드를 쓰면 "SAE 재구성으로 바꿨을 때 선택 확률이 얼마나 변하는지"(KL, human-choice CE)를 잴 수 있습니다.
- SAEBench(Karvonen et al., 2025)에 따르면 reconstruction MSE 같은 proxy 지표만으로는 실제 유용성을 예측하기 어렵습니다. 그래서 이 지표가 SAE 품질을 더 잘 보여 줍니다.

**요청**: D가 CLI에 모드를 추가하면, SAE 학습 보고서에 이 지표를 넣어 줄 수 있을까요?

**[B 회신]**
- 판단: [ ] 동의 [ ] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [ ] 이미 해결됨
- 답변:
- 담당 / 예정일:

---

## 회신 요약표 (바쁘면 여기만)
| ID | 판단 | 한 줄 답변 | 담당 / 예정일 |
|---|---|---|---|
| B-01 | | | |
| B-02 | | | |
| B-03 | | | |
| B-04 | | | |
| B-05 | | | |

## 추가 논의 사항 (B → D)
- 

## 참고
근거로 쓴 조사 노트(논문 요약, 코드 대조)가 필요하면 말해 주세요. 파일로 보내겠습니다.

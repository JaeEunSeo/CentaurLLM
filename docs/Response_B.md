# [회신] B → D: Activation·SAE 관련 확인 사항

- 보내는 사람: B (Activation 추출·SAE 학습)
- 받는 사람: D (Steering·행동·인지 모델 담당)
- 회신 대상: REQ-B-2026-12-08 (`docs/Request_B.md`)
- 회신일: 2026-12-08
- 반영 브랜치: `feat/delimiter-steering-scalar-norm` (`031a137`) 위에 `feat/req-b-reply`를 쌓았습니다.
  - `031a137`: B-01 위치 정렬, B-03 decoder unit-norm과 정규화 방식 변경
  - `feat/req-b-reply`: B-02 metadata·dtype, B-03 AuxK·feature 통계, B-04 handoff hash 보완

## 요약

5개 항목 가운데 3개(B-01, B-02, B-04)는 코드에 이미 반영했습니다. B-03은 방향에 동의하지만 sweep 범위와 정규화 방식은 다르게 진행합니다. B-05는 동의하되, 지표를 잴 split을 하나 조정해 달라고 요청합니다.

D가 짚은 dtype 문제는 실제 버그였습니다. 이전 코드에 bf16 hidden state를 넣으면 `RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float`가 발생했고, 지금은 회귀 테스트로 막아 두었습니다.

---

## B-01. [P0] activation 추출 token과 steering token이 다름

**[B 회신]**
- 판단: [ ] 동의 [ ] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [x] 이미 해결됨
- 답변:
  - 확정 위치는 `opening_delimiter`(덧붙인 ` <<` token)입니다. 추출 쪽은 그대로 유지합니다.
  - steering 쪽도 `031a137`에서 같은 위치로 맞췄습니다. `evaluate_steering.py`에 `--token-position`을 추가했고 기본값은 `opening_delimiter`입니다. 이 설정에서 hook은 `apply_on_call=1, token_index=-1`로 동작합니다. `score_choice_pair`는 prompt를 prefill한 뒤 ` <<`를 첫 cached step으로 넣는데, hook은 바로 그 step 한 번에만 개입합니다. 분기 확률도 같은 step의 logits에서 읽습니다.
  - D가 제안한 방식(`prompt + " <<"`까지 prefill한 뒤 마지막 token에 개입)과 비교해 보면, 모델에 들어가는 token 열과 개입 위치가 같습니다. 그래서 D가 steering 구조를 따로 고칠 필요는 없습니다.
  - 개입 전에 두 가지를 검사합니다. ` <<`가 token 하나로 인코딩되는지 확인하고, 두 후보 continuation이 모두 그 token으로 시작하는지도 확인합니다. 조건이 맞지 않으면 오류를 내고 멈춥니다.
  - `run_b_pipeline.sh`의 `POSITION` 기본값도 `opening_delimiter`입니다. 추출과 steering이 같은 값을 쓰는지는 B-02의 checkpoint 검사가 강제합니다.
  - layer 후보는 `8,10,12,14,16,18,20`입니다(`LAYERS` 기본값). 최종 layer는 `select_layer.py`가 SAE Training split만 보고 고르며, 결과는 `handoff/layer_selection.json`으로 전달합니다.
  - pilot은 아직 돌리지 않았습니다. GPU 일정이 정해지면 layer 선택 결과와 함께 공유하겠습니다.
- 담당 / 예정일: B / 위치 정렬은 완료, layer 후보·pilot 공유는 ____

---

## B-02. [P0] SAE checkpoint metadata와 dtype

**[B 회신]**
- 판단: [ ] 동의 [ ] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [x] 이미 해결됨
- 답변:
  1. checkpoint metadata를 추가했습니다. `sae_checkpoint.pt['config']`에 다음 항목이 들어갑니다.
     - `layer`, `token_position`, `prompt_variant`
     - `train_activation_sha256`, `validation_activation_sha256`
     - normalization 통계는 이전부터 `sae_checkpoint.pt['normalization']`(`center`, `scale`, `convention`)에 저장하고 있었습니다.
     - `scripts/train_sae.py`에서 `--layer`, `--token-position`, `--prompt-variant`를 필수 인자로 바꿨고, `run_b_pipeline.sh`가 추출에 쓴 값을 그대로 넘깁니다. 세 값은 run manifest fingerprint에도 포함됩니다.
  2. `evaluate_steering.py`의 layer 검사를 엄격하게 바꿨습니다. 이전 코드는 checkpoint에 `layer`가 없으면 검사를 그냥 통과시켰습니다. 지금은 `layer`, `token_position`, `prompt_variant` 가운데 하나라도 없거나 CLI 인자와 다르면 오류를 냅니다.
  3. dtype 변환은 steering 쪽 `intervene_latent`(`src/centaur_pipeline/steering.py`)에서 처리했습니다. D가 제안한 위치와 같습니다.
     - hidden state를 SAE parameter dtype(float32)으로 올려서 계산하고, 결과를 원래 dtype(bf16/fp16)으로 되돌립니다. `reconstruction_only` 모드도 같은 방식으로 처리합니다.
     - delta가 0이면 bf16 → float32 → bf16 변환에서 값이 바뀌지 않습니다. 그래서 zero-strength 대조군은 baseline과 비트 단위로 같습니다.
     - `test_bf16_hidden_state_steers_through_float32_sae`를 추가했습니다. 이전 코드는 이 테스트에서 위의 RuntimeError로 실패하고, 수정한 코드는 통과합니다.
  - `steering.py`는 D가 맡은 파일이라 변경 내용을 한 번 검토해 주세요. 수정은 dtype 변환 세 줄과 `none`/`zero_strength`를 함수 앞에서 바로 반환하는 처리뿐입니다.
- 담당 / 예정일: B / 완료 (`feat/req-b-reply`)

---

## B-03. [P1] decoder 정규화·dead latent와 개입 강도 단위

**[B 회신]**
- 판단: [ ] 동의 [x] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [ ] 이미 해결됨
- 답변:
  1. **decoder unit-norm과 AuxK**: 둘 다 반영했습니다.
     - unit-norm은 `031a137`에서 넣었습니다. 매 step마다 각 decoder column 방향의 gradient 성분을 제거한 뒤 갱신하고, 갱신 후에 다시 정규화합니다.
     - encoder는 decoder 전치로 초기화합니다(Gao et al. 2024).
     - AuxK도 Gao 2024 설정을 따랐습니다. 기본값은 `k_aux = hidden/2`, 계수 1/32입니다. dead 판정 기준은 Gao가 쓴 1천만 token 대신 "학습 행 1 epoch 동안 한 번도 활성화되지 않음"으로 정했습니다. 우리 데이터가 수만 행이라 Gao의 기준은 적용할 수 없습니다. 기준은 `--dead-rows`로 바꿀 수 있습니다.
     - Bricken 2023의 resampling은 넣지 않았습니다. AuxK와 함께 쓰면 dead latent 처리 방법이 두 가지가 되어 효과를 구분하기 어렵습니다.
     - `training_report.json`의 epoch별 기록에 `train_aux_loss`와 `train_dead_features`를 추가했습니다.
  2. **sweep 범위**: 제안한 expansion ∈ {2, 4}는 쓰지 않고, dictionary 크기를 데이터 행 수에 맞춰 제한합니다.
     - hidden이 4096이므로 expansion 2와 4는 각각 8,192개, 16,384개 latent가 됩니다. 수만 행 데이터에는 너무 크다는 D의 과적합 지적에 동의합니다.
     - `run_b_pipeline.sh`는 dictionary를 {1024, 2048, 4096} 가운데 `학습 행 수 / 8` 이하인 값으로만 돌립니다. epoch 수는 고정하지 않고 Adam step이 약 1만 회가 되도록 계산합니다.
     - k는 D의 요청대로 {16, 32, 64}로 넓혔습니다(64는 이번에 추가).
     - 내부 validation은 SAE Training split 안에서 참가자 단위로 나눕니다. 선택 규칙은 학습 전에 고정했습니다: dead feature가 10% 이하인 run 가운데, explained variance가 최고값과 0.02 이내인 run에서 가장 작은 (dictionary, k)를 고릅니다. 선택한 설정은 seed 43, 44로 다시 학습해서 안정성을 확인합니다.
     - "4×16,384 latent, 20 epoch"는 `train_sae.py`를 직접 실행할 때 쓰는 CLI 기본값이고, 파이프라인은 이 값을 쓰지 않습니다.
  3. **정규화 방식**: 행 단위 정규화 대신 "차원별 평균을 빼고, 모든 차원에 같은 스칼라 하나로 나누는" 방식을 씁니다(`031a137`).
     - 차원별 z-score는 D의 지적대로 residual 공간의 기하 구조를 바꾸므로 폐기했습니다.
     - 행 단위 정규화를 쓰면 steering 시점에 token마다 다른 norm으로 역변환해야 합니다. 스칼라 하나로 나누면 decoder column이 곧 raw residual 공간에서 feature 방향이 되고, steering 역변환도 상수 하나로 끝납니다.
  4. **개입 강도 단위**: feature별 통계를 checkpoint에 넣었습니다. 위치는 `sae_checkpoint.pt['feature_stats']`입니다.
     - 항목: `frequency`, `max`, `p50`, `p90`, `p99` (각각 `[dictionary_size]` tensor), `rows`, `split`
     - 백분위는 해당 feature가 활성화된 행(z > 0)만 놓고 계산합니다. 한 번도 활성화되지 않은 feature는 `frequency`가 0이고 백분위는 NaN입니다.
     - 계산에는 SAE 내부 validation 행만 씁니다. Feature Discovery, Feature Validation, Final Steering Evaluation 데이터는 쓰지 않습니다.
     - 단위는 정규화된 SAE latent입니다. latent 값 v를 더하면 residual은 `normalization.scale × v × decoder column`만큼 바뀝니다. decoder column이 unit-norm이므로 residual에서 변화량의 크기는 `scale × v`입니다.
     - 덧셈 방식 amplify(`z + s × max`)로 바꾸는 데 동의합니다. top-k에서 0인 feature에도 효과가 생깁니다. 모드 구현은 D가 맡아 주세요.
- 담당 / 예정일: B / 1, 3, 4 완료, 2는 파이프라인에 반영 완료(실제 sweep은 GPU 일정에 따름: ____)

---

## B-04. [P1] CAA 비교용 activation

**[B 회신]**
- 판단: [ ] 동의 [ ] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [x] 이미 해결됨
- 답변:
  - `run_b_pipeline.sh` 7단계의 handoff에 이미 들어 있습니다. 모두 SAE와 같은 layer와 위치에서 뽑은 데이터입니다.
    - `handoff/validation.pt` + `handoff/validation_metadata.csv` (Feature Validation)
    - `handoff/discovery.pt` + `handoff/discovery_metadata.csv` (Feature Discovery)
  - tensor의 i번째 행과 metadata의 i번째 행은 같은 `unique_prompt_id`입니다. `assemble_activations.py`가 정렬을 검사하고, 어긋나면 멈춥니다.
  - 대조 쌍을 만들 때 쓸 metadata 열: `horizon`, `information_condition`, `target_human_choice`, `more_informative_arm`, `lower_observed_mean_arm`, `arm_a_original_label`, `arm_b_original_label`, `side_difference`, `information_difference`, `reward_mean_difference`, `participant_group_id`
  - 이번에 `SHA256SUMS`에 metadata CSV도 포함했습니다. 이전에는 `*.pt`와 `*.json`만 들어갔습니다.
  - 제안이 하나 있습니다. CAA 벡터는 Feature Discovery로 계산하고 Feature Validation으로 평가하면 좋겠습니다. C도 SAE feature를 Discovery에서 고르므로, 두 방법이 같은 데이터로 방향을 정하게 되어 비교가 공정해집니다.
- 담당 / 예정일: B / 완료 (파일은 파이프라인 실행 후 `$PRIVATE/role_b/handoff/`에 생성)

---

## B-05. [P2] SAE splice-in 지표

**[B 회신]**
- 판단: [x] 동의 [ ] 수정 제안 [ ] 동의 안 함 [ ] 확인 필요 [ ] 이미 해결됨
- 답변:
  - D가 CLI에 `reconstruction_only` 모드를 추가하면, KL과 human-choice CE를 SAE 학습 보고서에 넣겠습니다. 이 지표는 grid 후보를 비교할 때도 보조 지표로 쓰겠습니다.
  - 조건이 하나 있습니다. 지금 `evaluate_steering.py`는 Final Steering Evaluation split만 고릅니다. SAE 품질 지표를 Final 데이터로 재면 최종 평가 데이터가 SAE 선택 과정에 새어 들어갑니다. CLI를 추가할 때 split을 Feature Validation으로 지정하는 옵션(예: `--split`)도 함께 넣어 주세요. 그 split에 맞는 baseline CSV는 A에게 따로 요청해야 합니다.
  - `reconstruction_only`는 이번 dtype 수정으로 bf16 모델에서도 원래 dtype을 반환합니다.
- 담당 / 예정일: D(CLI 모드·split 옵션) → B(보고서 반영) / D 작업 완료 후 ____

---

## 회신 요약표
| ID | 판단 | 한 줄 답변 | 담당 / 예정일 |
|---|---|---|---|
| B-01 | 이미 해결됨 | 추출과 steering 모두 ` <<` 위치에서 동작합니다(`031a137`). layer 후보는 8–20 짝수 | B / pilot ____ |
| B-02 | 이미 해결됨 | checkpoint에 layer·position·variant·hash를 저장하고, 없거나 다르면 steering이 멈춥니다. bf16 버그를 steering 쪽에서 수정했습니다 | B / 완료 |
| B-03 | 수정 제안 | unit-norm·AuxK·feature 통계를 반영했습니다. sweep은 dictionary ≤ N/8, k ∈ {16,32,64}로 진행하고 정규화는 공유 스칼라를 씁니다 | B / 코드 완료, sweep ____ |
| B-04 | 이미 해결됨 | handoff에 정렬된 activation·metadata가 있습니다. CAA 벡터는 Discovery로 계산하자고 제안합니다 | B / 완료 |
| B-05 | 동의 | 보고서에 넣겠습니다. 단, Final이 아닌 Feature Validation으로 재야 합니다 | D → B / ____ |

## 추가 논의 사항 (B → D)
- **이전 checkpoint 사용 불가**: 이번 변경 전에 학습한 SAE checkpoint에는 `layer`·`token_position`·`prompt_variant`가 없어서 `evaluate_steering.py`가 거부합니다. 이전 checkpoint는 다시 학습해서 써 주세요. AuxK와 encoder 초기화도 바뀌었으므로 재학습하는 편이 맞습니다.
- **`steering.py` 변경 검토**: B-02의 dtype 수정은 D가 맡은 파일을 고친 것입니다. 덧셈 방식 amplify를 구현하면서 함께 검토해 주세요.
- **feature 통계 단위 확인**: `feature_stats`는 정규화된 latent 단위입니다. 강도를 residual 단위로 보고하려면 `normalization.scale`(모든 차원에 같은 값)을 곱해 주세요.

## 참고
- 변경 파일: `src/centaur_pipeline/sae.py`, `src/centaur_pipeline/steering.py`, `scripts/train_sae.py`, `scripts/evaluate_steering.py`, `scripts/run_b_pipeline.sh`, `docs/METHODOLOGY.md`, `docs/TEAM_HANDOFF.md`, `tests/test_pipeline_synthetic.py`
- 추가한 테스트: `test_checkpoint_records_activation_source_hashes_and_feature_stats`, `test_auxk_trains_dead_latents_only_on_residual_error`, `test_bf16_hidden_state_steers_through_float32_sae`
- 확인 범위: 합성 데이터 단위 테스트와 CPU에서 돌린 `train_sae.py` CLI 실행까지 확인했습니다. 실제 Minitaur(bf16, GPU)로 steering을 끝까지 돌려 보지는 않았습니다.

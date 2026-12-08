# RL Hedge

Heston 모형으로 생성한 시장에서 유럽형 콜옵션 매도 포지션을 주식과 분산 스왑으로 헤지합니다. 거래비용을 포함한 만기 손실로 RL 정책을 학습하고, 동일한 시장 경로에서 무헤지·델타 헤지·거래 밴드 전략과 순손익, 꼬리손실, 거래비용을 비교합니다.

## 설치

Git과 Python 3.12가 필요합니다. Windows는 x86-64, macOS는 Apple Silicon과 macOS 14 이상을 기준으로 합니다.

```bash
git clone --branch main https://github.com/EbanLee/RL_Hedge.git
cd RL_Hedge
```

**Windows 명령 프롬프트(CMD)**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

**macOS, Linux, WSL**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

가상환경을 활성화한 터미널에서 패키지를 설치합니다. 이후 명령도 `RL_Hedge` 폴더에서 실행합니다.

```bash
python -m pip install -r requirements.txt
```

## 실행 방법

### 1. 시장 데이터 생성

[heston_config.yaml](make_market/configs/heston_config.yaml)에서 시장과 시뮬레이션 설정을 지정합니다.

| 설정 | 의미 |
| --- | --- |
| `heston.mode` | `fixed`는 모든 경로에 같은 Heston 모수를 사용합니다. `random`은 경로별로 설정한 범위에서 모수를 균등 추출합니다. |
| `market.S0`, `market.K`, `market.maturity_days` | 초기 주가, 행사가, 만기 일수입니다. |
| `market.n_steps`, `market.substeps` | 헤지 구간 수와 각 구간 안에서 시뮬레이션을 세분화하는 횟수입니다. |
| `dataset.n_paths`, `dataset.train_ratio` | 전체 경로 수와 학습 데이터 비율입니다. 기본 분할은 학습 80%, 테스트 20%입니다. |
| `dataset.seed`, `dataset.split_seed` | 경로 생성과 학습·테스트 분할의 시드입니다. |

처음 동작을 확인할 때는 `dataset.n_paths`를 `10000`으로 설정하면 됩니다. 저장소 기본값은 500만 경로입니다.

```bash
python -m make_market.heston
```

터미널의 `Completed:` 뒤에 생성된 시장 ID인 `RUN_ID`가 출력됩니다. 기본 저장 경로에서 `MODE`는 `fixed` 또는 `random`입니다.

```text
data/heston/MODE/
├── train/market_RUN_ID.pt
├── test/market_RUN_ID.pt
└── metadata/RUN_ID.yaml
```

시장 파일에는 주가, 순간 분산, 누적 분산, 분산 스왑 가격, 잔존 만기, 콜옵션 지급액, 경로별 Heston 모수가 들어 있습니다. 분산 스왑 가격 시계열은 해당 시점의 누적 분산과 남은 기간의 기대 누적 분산을 합해 계산합니다.

### 2. RL 헤지 정책 학습

[RL_hedge.yaml](hedging/configs/RL_hedge.yaml)의 `data_dir`에 생성 모드 폴더를 지정하고, `data_id`에 생성 명령이 출력한 `RUN_ID`를 넣습니다. `random`으로 생성했다면 아래 두 항목을 적용합니다.

```yaml
data_dir: data/heston/random
data_id: "생성한_RUN_ID"
```

```bash
python -m hedging.RL_hedge
```

학습 파일의 약 10%를 검증에 사용하며, 검증 경로 수의 상한은 10,000개입니다. 검증 목적함수가 가장 낮은 모델을 `models/rl_hedge/MODE/모델_런_폴더/best.pt`에 저장한 뒤, 해당 모델을 테스트 파일로 평가합니다.

학습과 결과 저장을 짧게 확인하려면 `epoch`를 `1`로 설정합니다.

| 설정 | 의미 |
| --- | --- |
| `hidden_dim`, `block_num`, `head_dim` | 은닉층 너비, 공통 잔차 블록 수, 출력 헤드 내부 너비입니다. |
| `batch_size`, `eval_batch_size`, `epoch` | 학습 및 평가 배치 크기와 최대 학습 에폭입니다. |
| `ES_level`, `mean_loss_weight` | ES 신뢰수준과 평균손실의 가중치입니다. |
| `lr`, `lr_scheduler`, `early_stop_patience` | AdamW 학습률, 워밍업·코사인 스케줄, 조기 종료 기준입니다. |
| `market.stock_cost_rate`, `market.swap_cost_rate` | 주식과 분산 스왑의 거래비용률입니다. `0.0005`는 거래금액의 0.05%이며, 스왑 비용률이 `null`이면 주식 비용률을 사용합니다. |
| `market.swap_notation_price` | 스왑의 단위 환산 설정입니다. 기본값 `initial_sqrt_price_ratio`는 경로별 초기 주가를 초기 스왑 가격의 제곱근으로 나눈 값을 수량 배율로 사용합니다. |

모델과 같은 폴더에 결과를 저장합니다.

| 파일 | 내용 |
| --- | --- |
| `best.pt` | 검증 목적함수 기준 최적 모델과 학습 설정 |
| `training.png`, `training_history.csv` | 학습·검증 손실과 검증 보유량 및 헤지 효과 |
| `training_updates.csv` | 200회 업데이트 간격의 학습·검증 기록이 있을 때 생성 |
| `holdings_by_step.png`, `validation_holdings_by_step.csv` | 검증 경로의 헤지 시점별 보유량 |
| `test_holdings.png`, `test_holdings.csv`, `test_hedge_effect.csv` | 최적 모델의 테스트 보유량과 자산별 헤지 효과 |

### 3. 전략별 성과 비교

[evaluate.yaml](hedging/configs/evaluate.yaml)에서 `data_dir`과 `run_id`를 평가할 시장의 생성 폴더와 `RUN_ID`로 지정합니다. `split: test`로 테스트 경로를 평가합니다. `run_id`는 시장 생성 ID이고, `--checkpoint`는 학습 결과 폴더를 가리킵니다.

```bash
python -m hedging.evaluate_hedge
python -m hedging.evaluate_hedge --checkpoint "random/모델_런_폴더"
```

| 설정 또는 옵션 | 동작 |
| --- | --- |
| 기본 전략 | 무헤지, BS 델타, BS 델타 거래 밴드를 비교합니다. |
| `with_heston: true` | Heston 델타, 최소분산 델타, 분산 스왑 조합을 추가합니다. |
| `with_variance: true` | 학습 경로에서 스왑 계수를 추정하는 OLS 전략을 추가합니다. |
| `band_rule` | 밴드 안에서는 보유량을 유지합니다. 밴드를 벗어나면 `edge`는 경계까지, `reset`은 목표 보유량까지 거래합니다. `both`는 두 규칙을 모두 평가합니다. |
| `cost_rates`, `swap_cost_rates` | 비용률 조합별 순손익을 계산합니다. `swap_cost_rates: null`이면 해당 주식 비용률을 스왑에도 적용합니다. |
| `premium`, `es_level` | 전략 비교에 공통으로 적용할 프리미엄과 ES 신뢰수준입니다. `premium: null`이면 해당 시장의 기본 프리미엄을 사용합니다. |
| `--checkpoint` | 선택한 `best.pt`의 RL 주식·스왑 전략을 비교표에 추가합니다. |
| `--config`, `--all-paths` | 별도 YAML로 평가 설정을 덮어쓰거나, 경로 샘플링 없이 지정한 분할 전체를 평가합니다. 기본 샘플 상한은 10,000개입니다. |

비교표는 평균 순손익, 순손익 표준편차, 손실 ES, 평균 거래비용을 옵션 1개당 금액으로 출력합니다. 괄호 안의 백분율은 옵션 프리미엄 대비 비율입니다. 비용률을 여러 개 지정하면 RL 보유량을 한 번 산출하고 각 비용률로 순손익을 다시 계산합니다.

### 4. 체크포인트 진단

```bash
python -m hedging.diagnose_hedge --checkpoint "random/모델_런_폴더" --paths 3000
```

체크포인트에 기록한 시장의 테스트 파일을 사용합니다. 다른 테스트 파일을 지정하려면 `--test-market`을 사용합니다. `--paths`의 기본값은 10,000이며, `--step`은 보유량을 비교할 헤지 시점으로 0부터 셉니다. `--cost-rates 0.0005 0.001`처럼 비용률을 지정하면 주식과 스왑에 같은 요율을 적용해 비교합니다.

진단 결과는 `diagnose_graph/MODE/모델_런_폴더/market_RUN_ID/`에 저장합니다. 보유량 그래프(`*_hedge_quantities_step_*.png`)는 경로별 수량의 10·50·90백분위수와 선택한 시점의 시장 상태별 수량을 보여줍니다. 성과 그래프(`*_hedge_performance.png`)는 비용 차감 전후 손실 ES, 평균 손실, 자산별 거래비용을 보여줍니다.

## 정책과 손익 계산

정책은 주가와 행사가의 비율, 순간 변동성, 스왑 가격, 잔존 만기, 직전 주식·스왑 보유량을 입력으로 받습니다. 공통 잔차 블록을 거친 출력을 주식과 스왑의 개별 헤드로 보내 다음 구간의 보유량을 정합니다.

옵션 1개당 만기 순손익은 **프리미엄 − 콜옵션 지급액 + 주식·스왑 헤지 손익 − 거래비용**입니다. 헤지 손익은 각 구간의 보유량에 가격 변화를 곱해 합산합니다. 거래비용은 자산별 거래금액에 비용률을 곱하고, 만기에 주식 청산비용을 포함합니다. 프리미엄의 기본값은 해당 시장의 학습 경로 평균 옵션 지급액입니다.

학습 손실은 프리미엄 반영 전 경로별 손실을 초기 주가 S₀로 나눈 값으로 계산합니다. `mean_loss_weight`를 `w`로 두면 목적함수는 **(1 − w) × 손실 ES + w × 평균손실**입니다. 기본값은 ES 신뢰수준 95%, 평균손실 가중치 0.3입니다. ES95는 순손실이 가장 큰 5%의 평균을 뜻합니다.

검증과 테스트는 프리미엄을 포함한 손익을 사용합니다. 초기 주가가 모든 경로에서 같으면 학습 후 결과와 진단의 주요 금액을 초기 주가 대비 비율로도 표시합니다.

## 주요 파일

| 파일 | 역할 |
| --- | --- |
| [make_market/heston.py](make_market/heston.py) | Heston 경로 생성과 학습·테스트 데이터 저장 |
| [hedging/rl_core.py](hedging/rl_core.py) | 정책 모델, 거래 환경, 경로별 손익과 학습 |
| [hedging/RL_hedge.py](hedging/RL_hedge.py) | 학습 실행, 검증 모델 선택, 테스트 평가 |
| [hedging/evaluate_hedge.py](hedging/evaluate_hedge.py) | 기준 전략과 RL 체크포인트 성과 비교 |
| [hedging/diagnose_hedge.py](hedging/diagnose_hedge.py) | 테스트 경로의 헤지 수량과 비용 진단 |
| [hedging/training_report.py](hedging/training_report.py) | 학습·검증·테스트 결과의 CSV와 그래프 저장 |

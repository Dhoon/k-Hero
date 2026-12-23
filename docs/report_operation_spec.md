# 전력량계 데이터 위·변조 공격 탐지 모델 — 기능 · 규격 · 작동 방법

> 보고서 작성용 정리 문서입니다. 근거 자료:
> - 학습·평가: `campus-power-ad` `main` 브랜치 (`README.md`, `docs/pretrain_methodology.md`, `outputs/lstm/joint/all_type/`)
> - 에지 단말(SMGW) 배포판: `campus-power-ad` `deploy` 브랜치 (로컬 폴더 `campus-power-ad-deploy/`, `README.md`)

---

## 요약

교내 전력량계가 네트워크로 보내는 LP(Load Profile) 데이터를 24시간 단위로 받아서, **값이 위·변조된 구간인지 판정하고 공격 유형까지 분류**하는 AI 모델입니다.

- **모델**: 양방향 LSTM 2층 Encoder + 탐지 Head + 분류 Head (파라미터 143,622개)
- **학습**: 정상 데이터로 먼저 시계열 패턴을 익히는 사전학습(Autoencoder)을 한 뒤, 공격 데이터로 탐지·분류를 함께 학습(Joint Multi-task)
- **성능** (시험 데이터, 정상:공격 = 1:1): 탐지 F1 0.825, AUC-ROC 0.895, AUC-PR 0.921 / 유형 분류 macro-F1 0.668
- **배포**: Python 없이 C 언어만으로 동작합니다. 에지 단말(SMGW, ARM Cortex-A9)에서 **실행 파일 약 0.6 MB, 추가 메모리 100 KB 미만, 1회 판정 약 0.14초**입니다.
- **업데이트**: 재학습 후 가중치 헤더 파일 1개만 다시 만들어 단말에 복사·빌드하면 됩니다. C 코드는 고치지 않습니다.

```
 [PC / 서버]                                       [에지 단말 SMGW]
 원본 LP 데이터 ─ 전처리 ─ 사전학습 ─ 탐지·분류 학습      LP 데이터 CSV (15분, 4채널, 96시점)
                                   │                         │
                         model.pt (PyTorch 가중치)            ▼
                                   │              lstm_joint (C 실행 파일, 가중치 내장)
                     export_c.py ──▶ model_weights.h ──복사·빌드──▶ │
                     verify_c.py (PyTorch와 결과 일치 검증)          ▼
                                                     공격 확률 · 공격 여부 · 공격 유형
```

---

## 1. 기능

### 1.1 주요 기능

| 기능 | 내용 |
|---|---|
| 공격 탐지 (Detection) | 24시간 구간(15분 × 96시점)이 위·변조됐는지 판정합니다. 공격 확률(0~1)과 공격 여부(0/1)를 출력합니다. |
| 공격 유형 분류 (Classification) | 공격으로 판정된 구간이 아래 5종 중 무엇인지 분류합니다. |
| 연속 감시 | `--all` 옵션을 쓰면 긴 데이터를 15분씩 밀면서 모든 24시간 구간을 판정합니다. |
| 적산값 입력 처리 | `--cumulative` 옵션을 쓰면 계량기 원본 누적값을 구간 사용량(차분)으로 바꿔서 판정합니다. |
| 단말 독립 실행 | 외부 라이브러리, Python, 네트워크 없이 단말 안에서 판정합니다. |

### 1.2 탐지 대상 공격 유형 (5종)

| 유형 | 공격 방식 | 학습 데이터 생성 조건 |
|---|---|---|
| Scale Down | 일정 시간 측정값을 일정 비율로 줄여 보냄 (사용량 축소) | 30~70%로 축소, 2~12시간 |
| Ramp | 값을 서서히 줄였다가 되돌림 (점진적 이탈) | 최저 20~60%까지 V자, 1~12시간 |
| Pulse Plateau | 정상보다 높은 값을 일정 시간 유지 | 직전 값의 2.5~5배, 2~12시간 |
| Replay | 과거 정상 구간을 복사해 다시 보냄 | 같은 구간 내 다른 시점 복사, 2~12시간 |
| Instant Spike | 1~2 시점만 순간적으로 크게 튐 | 국소 최대값의 3.5~6배, 15~30분 |

공격 데이터는 실제 정상 데이터에 위 규칙으로 변조를 주입해서 만들었습니다 (`configs/data/attack_injection.yaml`).

---

## 2. 규격

### 2.1 입력

| 항목 | 규격 |
|---|---|
| 데이터 | 전력량계 LP 데이터, 수전 4채널: 유효 / 지상무효 / 진상무효 / 피상 전력량 |
| 시간 간격 | 15분 (결측 없이 연속) |
| 판정 단위 | 96시점 = 24시간 |
| 파일 형식 | CSV. 한 줄 = 한 시점, 오래된 시점이 위. 각 줄 끝의 숫자 4개를 읽음 |
| 구분자 | 쉼표 `,`, 탭, 세미콜론 `;` |
| 최소 길이 | 96줄 (`--cumulative`면 97줄) |
| 정규화 | 채널별 평균·표준편차로 표준화 (단말 프로그램이 자동 처리) |

### 2.2 출력

| 항목 | 내용 |
|---|---|
| `end_row` | 판정한 24시간 구간의 마지막 행 번호 |
| `p_attack` | 공격 확률 (0~1) |
| `is_attack` | 최종 판정. `p_attack` > 0.391이면 1(공격), 아니면 0(정상) |
| `type` | 공격 유형 5종 중 하나. 정상이면 `normal` |
| `score_*` | 유형별 점수 (참고용) |

판정 기준 0.391은 검증 데이터에서 F1이 최대가 되는 값입니다.

출력 예시 (`examples/` 샘플):

```
end_row  p_attack  is_attack  type        ...
     95  0.064271          0  normal      ...   ← 정상 샘플
     95  0.999987          1  scale_down  ...   ← 공격 샘플
```

### 2.3 모델

| 항목 | 값 |
|---|---|
| 구조 | LSTMJoint: 양방향 LSTM 2층 Encoder → 공유 표현 z(128) → 탐지 Head / 분류 Head |
| Encoder | BiLSTM, hidden 64, 2층. 마지막 층 정방향·역방향 최종 hidden을 이어 붙여 z(128) |
| 탐지 Head | Linear(128→32) → ReLU → Linear(32→1) → sigmoid |
| 분류 Head | Linear(128→32) → ReLU → Linear(32→5) |
| 파라미터 수 | 143,622개 (Encoder 135,168 / 탐지 4,161 / 분류 4,293) |
| 학습 손실 | 1.0 × 탐지 BCE + 0.4 × 분류 CE (분류는 공격 샘플만) |

### 2.4 성능 (시험 데이터)

시험 데이터는 정상 17,616개 + 공격 17,616개(유형별 약 3,500개) 24시간 구간입니다. 학습·검증에 쓰지 않은 기간에서 만들었습니다.

**공격 탐지**

| 지표 | 판정 기준 0.391 (배포 값) | 판정 기준 0.5 |
|---|---|---|
| F1 | 0.825 | 0.826 |
| Precision | 0.873 | 0.886 |
| Recall | 0.782 | 0.774 |
| Accuracy | 0.834 | 0.837 |
| AUC-ROC | 0.895 | |
| AUC-PR | 0.921 | |

**유형별 탐지율 (Recall, 기준 0.391)**

| Scale Down | Ramp | Pulse Plateau | Replay | Instant Spike |
|---|---|---|---|---|
| 0.748 | 0.717 | 0.834 | 0.697 | 0.913 |

**공격 유형 분류** (공격 샘플 대상): Accuracy 0.659, macro-F1 0.668

| 유형 | Precision | Recall |
|---|---|---|
| Scale Down | 0.644 | 0.528 |
| Ramp | 0.502 | 0.688 |
| Pulse Plateau | 0.843 | 0.657 |
| Replay | 0.501 | 0.591 |
| Instant Spike | 0.970 | 0.833 |

- Instant Spike와 Pulse Plateau는 잘 구분합니다.
- Scale Down과 Ramp는 서로 많이 헷갈립니다. 둘 다 "값이 줄어드는" 공격이기 때문입니다.
- Replay는 값 자체가 실제 정상 데이터라서 탐지·분류 모두 가장 어렵습니다.

### 2.5 실행 환경 (에지 단말 배포판)

| 항목 | 규격 |
|---|---|
| 대상 단말 | SMGW 보드 (TI AM43xx, ARM Cortex-A9). 일반 Linux/Windows PC도 가능 |
| 구현 언어 | C (C99, gnu99). 외부 라이브러리 없음, 수학 라이브러리(`libm`)만 사용 |
| 빌드 도구 | gcc, make (보드: `make ARM=1`로 NEON 최적화) |
| 실행 파일 크기 | 약 0.6 MB (가중치 내장) |
| 추가 메모리 | 100 KB 미만 |
| 판정 시간 | 1회 약 0.14초 (Cortex-A9) |
| 정확도 검증 | C 결과와 PyTorch 결과 비교 (시험 구간 300개): 확률 최대 오차 0.000006, 판정·유형 불일치 0건 |

---

## 3. 작동 방법

### 3.1 처리 흐름 (판정 1회)

1. CSV에서 15분 간격 4채널 값을 읽습니다. 숫자가 아닌 줄(헤더 등)은 건너뜁니다.
2. (`--cumulative`일 때) 직전 값과의 차이로 구간 사용량을 만듭니다. 음수는 0으로 둡니다.
3. 마지막 96시점(24시간)을 잘라냅니다. `--all`이면 15분씩 밀면서 모든 구간을 처리합니다.
4. 채널별로 정규화합니다: `x = (x − 평균) / 표준편차`
5. 양방향 LSTM 2층으로 24시간 패턴을 128차원 표현 z로 요약합니다.
6. 탐지 Head가 공격 확률을 계산하고, 0.391과 비교해 공격 여부를 정합니다.
7. 공격이면 분류 Head 점수가 가장 큰 유형을 출력합니다.

### 3.2 모델 학습 방법 (PC / GPU 서버)

| 단계 | 내용 | 명령 |
|---|---|---|
| ① 데이터 준비 | 계량기 21대의 LP 원본(xls)을 15분 리샘플링, 결측 선형 보간, 6시간 이상 공백은 구간 분리. 24시간 Window(stride 1)로 자르고 기간 기준 7:1.5:1.5로 학습/검증/시험 분할 | `python scripts/prepare_data.py` |
| ② 공격 데이터 생성 | 정상 Window마다 공격 Window를 하나씩 만들어 정상:공격 1:1 (고정 seed) | `python scripts/prepare_downstream_data.py` |
| ③ 사전학습 | 정상 데이터만으로 LSTM Autoencoder 학습 (재구성 MSE, 100 epoch) | `python scripts/pretrain_lstm.py` |
| ④ 탐지·분류 학습 | 사전학습 Encoder에 두 Head를 붙여 함께 학습 (30 epoch, 검증 AUC-ROC 최고 시점 저장) | `python scripts/train_downstream_lstm_joint.py --fold all_type` |
| ⑤ 평가 | 검증 데이터로 판정 기준(F1 최대) 결정 후 시험 데이터 평가 | `python scripts/evaluate_downstream_lstm_joint.py --fold all_type` |

학습 Window 수: 정상 82,097개 + 공격 82,097개. 검증: 정상 17,586개 + 공격 17,586개.

### 3.3 단말(SMGW) 설치 및 실행

**① PC에서 단말로 파일 복사** (`deploy` 브랜치 폴더에서)

```bash
ssh -p 52022 root@<보드IP> "mkdir -p /home/root/lstm_joint"
scp -P 52022 -r c examples Makefile root@<보드IP>:/home/root/lstm_joint/
```

단말 SSH가 예전 방식만 지원하면 `-o HostKeyAlgorithms=+ssh-rsa`를 붙입니다.

**② 단말에서 빌드** (약 20초)

```bash
cd /home/root/lstm_joint
make ARM=1
```

**③ 실행**

```bash
./lstm_joint examples/sample_normal.csv     # 샘플 확인
./lstm_joint data.csv                       # 가장 최근 24시간 1회 판정
./lstm_joint --all data.csv > result.txt    # 15분씩 밀며 전 구간 판정
./lstm_joint --cumulative data.csv          # 입력이 적산값일 때
cat data.csv | ./lstm_joint                 # 표준입력
```

| 옵션 | 설명 |
|---|---|
| `--all` | 모든 24시간 구간 판정 (1,000줄이면 905개 결과) |
| `--cumulative` | 적산값 → 구간 사용량 변환 후 판정 |
| `--no-header` | 헤더 줄 생략 (다른 프로그램이 결과를 읽을 때) |
| `--bench N` | N회 반복 평균 판정 시간 측정 |

PC(Windows)에서도 같은 방식으로 실행합니다: `mingw32-make` 후 `.\lstm_joint.exe examples\sample_normal.csv`.

---

## 4. 모델 업데이트 방법

재학습으로 **가중치만 바뀌면 C 코드는 고치지 않습니다.** 가중치를 담은 헤더 파일 `c/model_weights.h` 하나만 다시 만들어 단말에 반영합니다.

```
① 재학습 (3.2절)
        ▼
② model/ 폴더 교체: model.pt, scaler.json, threshold.json, class_names.json
        ▼
③ python tools/export_c.py          → c/model_weights.h 생성
        ▼
④ PC에서 빌드 후 검증
   mingw32-make
   python tools/verify_c.py --npy <main>/data/processed/downstream/all_type/test/X.npy -n 300
   → PASS 확인 (C 결과 = PyTorch 결과)
        ▼
⑤ 단말에 c/model_weights.h 복사 → make ARM=1
```

| 바뀐 내용 | C 코드 수정 |
|---|---|
| 가중치 (재학습) | 불필요 |
| hidden 크기, 층 수, 클래스 수 | 불필요 (헤더 재생성으로 자동 반영, Head hidden ≤ 64) |
| 판정 기준값, 정규화 값 | 불필요 (헤더에 포함) |
| 모델 종류 자체 (예: Transformer) | 필요 |

---

## 5. 사용 시 유의사항 및 한계

- **입력 형태가 학습 때와 같아야 합니다.**
  - 15분 간격이 빠짐없이 들어와야 합니다. 프로그램은 빠진 시점을 채우지 않으므로, 결측은 앞뒤 값으로 선형 보간해서 넣어야 합니다. 그렇지 않으면 정상 데이터도 공격으로 오탐할 수 있습니다.
  - 단위·스케일이 학습 데이터(수전 LP 전력량)와 같아야 합니다.
  - 적산값이면 `--cumulative`를 붙여야 합니다.
- **성능 수치의 범위**
  - 위 성능은 실제 정상 데이터에 규칙 기반으로 주입한 5종 공격에 대한 결과입니다. 실제 공격은 패턴이 다를 수 있습니다.
  - 시험 데이터는 정상:공격 1:1입니다. 실제 운영에서는 공격이 훨씬 드물어서 Precision이 이보다 낮아집니다.
  - 학습한 5종 공격(all_type) 기준 결과입니다. 학습하지 않은 공격 유형에 대한 일반화(Unseen-Attack 평가)는 별도 실험 대상입니다.
- **판정 단위**: 24시간 구간 단위로 판정합니다. 공격이 구간 안의 어느 시점인지는 알려주지 않습니다.

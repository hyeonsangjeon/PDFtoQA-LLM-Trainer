[English](README.md) | **한국어**

# PDFtoQA-LLM-Trainer

**민감한 사내 PDF 문서를 외부 API로 내보내지 않고, 로컬 환경에서 중복 제거·근거 검증을 거쳐 LoRA 파인튜닝용 QA 데이터셋으로 만드는 에어갭(Air-Gapped) 로컬 퍼스트 파이프라인입니다.**

[![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0F766E)](LICENSE)
[![Air-Gapped Local-First](https://img.shields.io/badge/mode-air--gapped%20local--first-1E293B)](#에어갭-로컬-llm-프리셋과-루프백-ssrf-가드)
[![CI](https://github.com/hyeonsangjeon/PDFtoQA-LLM-Trainer/actions/workflows/ci.yml/badge.svg)](https://github.com/hyeonsangjeon/PDFtoQA-LLM-Trainer/actions/workflows/ci.yml)

---

`PDFtoQA-LLM-Trainer`는 사내 매뉴얼·정책서·기술 문서를 읽어 **Unsloth QLoRA**(NVIDIA CUDA) 또는 **`mlx-lm` LoRA**(Apple Silicon)에 바로 투입할 수 있는 Alpaca·ChatML `messages` JSONL 데이터셋을 만듭니다. 모든 로컬 추론 프리셋은 엄격한 루프백 SSRF 가드로 외부 통신을 차단하며, 생성된 QA 쌍은 학습 세트에 들어가기 전에 한영(EN/KO) 중복 제거, 수치 정합성 검사, 거절 응답 필터링, 원문 근거 검증을 통과합니다.

![PDFtoQA 오프라인 터미널 데모](assets/images/demo.gif)

## 아키텍처

![PDFtoQA-LLM-Trainer 아키텍처](assets/images/architecture.svg)

<details>
<summary>Mermaid 파이프라인 흐름도 (펼치기)</summary>

```mermaid
flowchart LR
    PDF["비공개 PDF<br/>(pypdf / 선택적 unstructured)"] --> CHUNK["결정적 청킹<br/>SHA-256 + 페이지 메타데이터"]
    CHUNK --> GEN["QA 생성<br/>루프백 SSRF 가드<br/>ollama · mlx · vllm · mock<br/>(선택: bedrock · openai-compat)"]
    GEN --> FILTER["한영 정제 필터<br/>완전/유사 중복 제거 · 수치 검증<br/>거절 제거 · 원문 근거 검증"]
    FILTER --> FMT["청크 그룹 SFT 내보내기<br/>Alpaca & ChatML messages JSONL"]
    FMT --> LORA["LoRA 파인튜닝<br/>Unsloth (CUDA) · mlx-lm (Apple Silicon)"]
    LORA --> SERVE["후속 양자화·서빙 단계<br/>hyeonsangjeon/tune-shrink-serve<br/>TorchAO INT4 + vLLM"]
```

</details>

---

## 1분 오프라인 퀵스타트 (API 키 없음, GPU 불필요)

[`uv`](https://docs.astral.sh/uv/)와 Python `>=3.11,<3.13` 환경이 필요합니다(`.python-version`에 `3.12` 고정).

```bash
# 1. 기본 + 개발 + 평가 의존성 설치
make install

# 2. 합성 MIT 샘플 핸드북(4페이지, 4청크)으로 전체 오프라인 데모 실행
make demo

# 3. 정제 전/후 결정적 오프라인 평가 및 차트 PNG 재현
make eval

# 4. 단위 테스트 및 저장소 보안·PII 위생 게이트 실행
make test
make audit-hygiene
```

위 네 명령은 네트워크를 전혀 쓰지 않고 CPU만으로 동작합니다. 입력 문서로는 `scripts/generate_sample_pdf.py`가 생성한 MIT 라이선스 합성 샘플 `examples/sample_airgap_handbook.pdf`를 사용합니다.

### 검증 범위 명시: 오프라인 CI vs. 실장비 GPU/MLX 학습

| 구분 | `make demo` / `make eval` / CI가 **검증하는 항목** | **실행하지 않는 항목** |
| --- | --- | --- |
| **실행 환경** | CPU 전용, API 키 없음, 외부 네트워크 차단(`--preset mock`). | 실제 GPU/MLX LoRA 가중치 학습, CUDA 커널 컴파일, 클라우드 API 호출. |
| **측정 대상** | `pypdf` 결정적 청킹, 루프백 SSRF 차단, 한영 중복·수치·거절·근거 필터 품질, 청크 그룹 Alpaca/ChatML 변환, `eval/results/offline_eval_summary.json` 재현성. | 파인튜닝 후 모델의 다운스트림 정확도, 손실 곡선, 추론 처리량·지연 시간. |
| **실제 GPU LoRA 상태** | `offline_eval_summary.json`에 `live_gpu_lora_training: "not_executed_in_offline_ci"`로 명시. | 실제 LoRA 정확도는 본인 CUDA GPU(`fine_tuning/03_train_unsloth_model.ipynb`), Apple Silicon(`mlx_lm.lora`), 또는 `pdftoqa eval --mode live`로 직접 측정해야 합니다. |

---

## 에어갭 로컬 LLM 프리셋과 루프백 SSRF 가드

`uv run --python 3.12 pdftoqa presets` 명령으로 등록된 프리셋 목록을 확인할 수 있습니다.

| 프리셋 | 기본 엔드포인트 | 기본 모델 | 네트워크 범위 |
| --- | --- | --- | --- |
| `ollama` | `http://127.0.0.1:11434/v1` | `qwen2.5:7b-instruct` | 로컬 루프백 전용 |
| `mlx` | `http://127.0.0.1:8080/v1` | `mlx-community/Qwen2.5-7B-Instruct-4bit` | 로컬 루프백 전용 |
| `vllm` | `http://127.0.0.1:8000/v1` | `Qwen/Qwen2.5-7B-Instruct` | 로컬 루프백 전용 |
| `mock` | *(오프라인, HTTP 없음)* | `deterministic-offline-mock-v1` | 네트워크 미사용 |
| `bedrock` *(선택)* | AWS Bedrock `converse` API | `anthropic.claude-3-5-sonnet-20241022-v2:0` | 명시 옵트인 (`--allow-remote` + `cloud-aws`) |
| `openai-compat` *(선택)* | 사용자 지정 `--base-url` | `gpt-4o-mini` | 명시 옵트인 (`--allow-remote` + `--base-url`) |

### 로컬 실행 예시 (Ollama · Apple Silicon MLX · vLLM)

**1. 로컬 루프백 추론 서버 실행 (하나 선택):**

```bash
# 방법 A: Ollama (Linux / macOS / Windows)
ollama pull qwen2.5:7b-instruct
ollama serve

# 방법 B: Apple Silicon MLX (M1~M4 통합 메모리, 완전 오프라인)
mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit --host 127.0.0.1 --port 8080

# 방법 C: 로컬 vLLM OpenAI 호환 서버 (CUDA GPU)
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000
```

**2. 추출 → 중복·근거 필터 → 청크 그룹 SFT 포맷 변환:**

```bash
# 1단계: PDF 청킹 및 로컬 QA 후보 생성 (mlx·vllm 사용 시 --preset만 교체)
uv run --python 3.12 pdftoqa extract \
  --pdf path/to/handbook.pdf \
  --chunks-out work/chunks.json \
  --output work/raw_qa.jsonl \
  --preset ollama \
  --model qwen2.5:7b-instruct \
  --domain "Internal Operations" \
  --num-questions 4

# 2단계: 중복 제거 + 원문 근거·수치 정합성 검증
uv run --python 3.12 pdftoqa filter \
  --input work/raw_qa.jsonl \
  --chunks work/chunks.json \
  --output work/verified_qa.jsonl \
  --rejected-out work/rejected_qa.jsonl \
  --stats-out work/curation_stats.json \
  --dedup-threshold 0.78 \
  --min-grounding 0.45

# 3단계: chunk_id 기준 train/eval 분할 및 Alpaca 내보내기 (문단 누수 방지)
uv run --python 3.12 pdftoqa format \
  --input work/verified_qa.jsonl \
  --output work/train_alpaca.jsonl \
  --eval-output work/eval_alpaca.jsonl \
  --format alpaca \
  --eval-ratio 0.2

# mlx-lm, TRL, tune-shrink-serve 연계용 ChatML messages 포맷 내보내기
uv run --python 3.12 pdftoqa format \
  --input work/verified_qa.jsonl \
  --output work/train_messages.jsonl \
  --eval-output work/eval_messages.jsonl \
  --format messages \
  --eval-ratio 0.2
```

스캔 PDF나 복잡한 다단 표가 포함된 문서는 선택적 파서(`uv sync --extra unstructured`)를 설치한 뒤 `--parser unstructured` 옵션을 지정하세요.

### 엄격한 루프백 SSRF 가드 (`src/pdftoqa/presets.py`)

민감 문서를 다룰 때 의도치 않은 외부 전송을 막기 위해, `validate_endpoint_url()`이 모든 요청 직전에 네 가지 규칙을 검사합니다.

1. **로컬 프리셋 루프백 고정:** `ollama`, `mlx`, `vllm`은 `http`/`https` 스킴의 `127.0.0.1`, `::1`, `localhost`만 허용합니다. `localhost`는 DNS 조회 결과가 전부 루프백 IP인지까지 확인해 `/etc/hosts` 변조나 DNS 리바인딩을 막습니다.
2. **클라우드 메타데이터·링크-로컬 무조건 차단:** `169.254.0.0/16`, `fe80::/10`, `0.0.0.0`, `::`, `metadata.google.internal` 및 IPv4-mapped IPv6 우회 주소는 **`--allow-remote`를 넘겨도 예외 없이 차단**합니다.
3. **URL 내 자격 증명·비-HTTP 스킴 금지:** `user:pass@host`, `file://`, `gopher://`, IPv6 존 식별자(`%`)를 모두 거부합니다.
4. **원격 어댑터 명시 옵트인:** `bedrock`과 `openai-compat`은 `--allow-remote` 플래그가 없으면 실행되지 않습니다.

---

## QA 중복 제거 및 원문 근거 검증 (`make eval`)

합성 QA 원시 출력에는 청크 경계 중복, 원문에 없는 숫자·임계치 환각, `"not mentioned"`·`"제시되어 있지 않습니다"` 같은 무응답 거절, 근거 없는 추론이 섞이기 쉽습니다. `src/pdftoqa/filters.py`는 한국어 조사 제거·한글 2-gram 슁글·문자 3-gram 및 토큰 자카드 중복 탐지(`--dedup-threshold 0.78`), 정수·소수·백분율·IPv4/CIDR·과학적 표기법 수치 검증, 한영 거절 패턴 제거, 근거 점수 기준(`--min-grounding 0.45`)을 본문 내용만으로 판정합니다.

![오프라인 정제 전/후 비교 차트](assets/images/eval_before_after.png)

### 검증된 오프라인 정제 지표 (`eval/results/offline_eval_summary.json`)

`examples/sample_airgap_handbook.pdf`(`4`페이지, `4`청크)에 `make eval`을 실행한 결정적 결과입니다. 원시 후보 `36`건 중 `20`건을 걸러내고(완전 중복 `4`, 유사 중복 `4`, 수치 환각 `4`, 거절 응답 `4`, 근거 부족 환각 `4`) `16`건을 통과시켰습니다.

| 지표 | 정제 전 원시 (`36`건) | 정제 후 검증 (`16`건) |
| --- | ---: | ---: |
| **근거 통과율 (Grounding Pass Rate)** | `66.7%` | **`100.0%`** |
| **수치 정합성 (Numeric Fidelity)** | `88.9%` | **`100.0%`** |
| **고유 비율 (Unique / Non-Duplicate)** | `72.2%` | **`100.0%`** |
| **정상 응답 비율 (Clean / Non-Refusal)** | `88.9%` | **`100.0%`** |
| **평균 근거 점수 (Mean Grounding Score)** | `0.79` (`0.793`) | **`1.00`** (`1.0`) |
| **실제 GPU LoRA 학습** | — | `not_executed_in_offline_ci` |

> **주의:** 위 수치는 통제된 실패 유형을 정제 필터가 얼마나 정확히 제거하는지 검증하는 **결정적 오프라인 정제 지표**이며, 실제 GPU/MLX LoRA 모델의 추론 정확도 벤치마크가 아닙니다.

### 실장비 로컬 모델 평가 (`--mode live`)

본인 CUDA GPU나 Apple Silicon Mac에서 LoRA 학습을 마친 뒤에는, 청크 그룹으로 분리해 둔 평가 파일(`eval_alpaca.jsonl` 또는 `eval_messages.jsonl`)로 베이스 모델과 파인튜닝 모델의 토큰 F1 및 수치 정확도를 직접 비교할 수 있습니다.

```bash
uv run --python 3.12 pdftoqa eval \
  --mode live \
  --eval-file work/eval_alpaca.jsonl \
  --preset ollama \
  --model my-domain-lora \
  --output-dir work/live_eval
```

---

## LoRA 파인튜닝 및 후속 연계 (`tune-shrink-serve`)

### 파인튜닝 노트북 (`fine_tuning/`)

- [`fine_tuning/01_setup_environment.ipynb`](fine_tuning/01_setup_environment.ipynb) — **NVIDIA CUDA(Unsloth QLoRA)** 및 **Apple Silicon(`mlx-lm` LoRA)** 환경 점검·설치 안내.
- [`fine_tuning/02_prepare_training_data.ipynb`](fine_tuning/02_prepare_training_data.ipynb) — 검증 QA JSONL(`examples/qa_pairs_verified.jsonl`)을 **Alpaca**(`examples/train_data.jsonl`)와 **ChatML `messages`**(`examples/train_messages.jsonl`) 포맷으로 변환.
- [`fine_tuning/03_train_unsloth_model.ipynb`](fine_tuning/03_train_unsloth_model.ipynb) — CUDA GPU에서 Unsloth `FastLanguageModel`과 TRL `SFTTrainer`로 4비트 QLoRA(`r=16`, `lora_alpha=32`) 파인튜닝 수행.

CUDA 없는 Apple Silicon Mac에서는 ChatML 출력 파일로 `mlx-lm` 로컬 LoRA 학습을 바로 실행할 수 있습니다.

```bash
pip install mlx-lm
python -m mlx_lm.lora \
  --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --train \
  --data work \
  --iters 100 \
  --adapter-path adapters/domain-lora
```

### 후속 양자화·서빙 저장소 연계: `hyeonsangjeon/tune-shrink-serve`

`PDFtoQA-LLM-Trainer`는 사내 도메인 LLM 구축 파이프라인의 **상류(Upstream) 데이터 정제 단계**를 담당합니다.

1. **상류 (`PDFtoQA-LLM-Trainer` — 본 저장소):** 비공개 PDF 에어갭 수집 → 중복 제거·근거 검증 QA JSONL(`alpaca` / ChatML `messages`) → 청크 그룹 분할 → LoRA 파인튜닝.
2. **하류 ([`hyeonsangjeon/tune-shrink-serve`](https://github.com/hyeonsangjeon/tune-shrink-serve)):** 정제된 ChatML 데이터셋이나 학습된 LoRA 체크포인트를 이어받아 **Unsloth LoRA → TorchAO INT4(PTQ/QAT) 양자화 → vLLM 서빙 및 처리량·비용 벤치마킹**까지 연결합니다(PyTorch Day Korea 2026).

`pdftoqa format --format messages --eval-output work/eval_messages.jsonl`로 생성한 데이터셋이나 병합된 LoRA 어댑터를 `tune-shrink-serve`의 입력으로 그대로 넘기면 됩니다.

---

## 선택적 클라우드 어댑터 및 Docker

기본 경로는 `uv`와 로컬 루프백 프리셋이며, 클라우드 어댑터와 Docker는 필요할 때만 선택적으로 사용합니다.

### 선택적 AWS Bedrock 어댑터

지연 임포트되는 `boto3` extras를 설치한 뒤 `--allow-remote`로 명시 옵트인합니다. 정적 액세스 키 대신 IAM 역할이나 표준 AWS 자격 증명 체인을 사용하세요.

```bash
uv sync --python 3.12 --extra cloud-aws
uv run --python 3.12 pdftoqa extract \
  --pdf path/to/approved_doc.pdf \
  --output work/raw_qa.jsonl \
  --chunks-out work/chunks.json \
  --preset bedrock \
  --aws-region us-east-1 \
  --allow-remote
```

### 비루트(Non-Root) Docker 컨테이너 및 선택적 SageMaker 배치

저장소 루트에서 CPU 퍼스트 `python:3.12-slim` 비루트 이미지를 빌드할 수 있습니다.

```bash
# 기본 경량 로컬 CLI 이미지 빌드
docker build -f pdf_qa_extraction/Dockerfile -t pdftoqa-local .

# 네트워크를 완전히 차단한 상태로 오프라인 데모 실행
docker run --rm --network none -v "$(pwd)/work:/app/work" pdftoqa-local \
  demo --pdf /app/examples/sample_airgap_handbook.pdf --output-dir /app/work
```

선택적 OCR(`--build-arg EXTRA=unstructured`), AWS Bedrock/SageMaker(`--build-arg EXTRA=cloud-aws`), 하위 호환 래퍼(`processing_local.py`, `processing.py`), SageMaker Processing 배치 노트북(`pdf_qa_extraction/sagemaker_processingjob_pdf_qa_extraction.ipynb`) 사용법은 [`pdf_qa_extraction/README.md`](pdf_qa_extraction/README.md)에 정리되어 있습니다.

---

## 이식형 에이전트 스킬 (`SKILL.md`)

[`SKILL.md`](SKILL.md)는 에어갭 정제 워크플로를 코딩 에이전트가 재사용할 수 있도록 정리한 플레이북(`pdftoqa-airgap-dataset`)입니다. 의도치 않은 외부 전송 차단, 오프라인 정제 지표와 실제 GPU LoRA 지표의 엄격한 분리, 파인튜닝 전 PII 제거, 청크 그룹 분할 원칙을 단계별 명령과 함께 제공합니다.

---

## 저장소 구조

```text
.
├── src/pdftoqa/                  # 핵심 패키지 (cli, presets, pdf_ingest, llm_client, filters, formatter, eval_pipeline)
├── tests/                        # Pytest 테스트 스위트 (SSRF 가드, 중복·근거 필터, 파이프라인·평가, 위생 감사)
├── examples/                     # 합성 MIT 샘플 PDF(4페이지) 및 데모 산출물 JSON/JSONL
├── eval/results/                 # 재현 가능한 offline_eval_summary.json 및 verified_qa_pairs.jsonl
├── fine_tuning/                  # 01_setup_environment, 02_prepare_training_data, 03_train_unsloth_model 노트북
├── pdf_qa_extraction/            # 비루트 Dockerfile, processing_local.py, processing.py, 선택적 SageMaker 노트북
├── scripts/                      # generate_sample_pdf.py, audit_repo_hygiene.py
├── assets/images/                # architecture.svg, demo.gif, eval_before_after.png
├── .github/workflows/ci.yml      # Ruff 린트, pytest, 위생 게이트, 결정적 오프라인 평가 CI
├── Makefile                      # install, sample-pdf, demo, eval, test, lint, audit-hygiene, clean
├── SKILL.md                      # 이식형 에이전트 플레이북
├── SECURITY.md                   # 보안 모델, 루프백 SSRF 가드, 취약점 제보 절차
├── CONTRIBUTING.md               # 로컬 개발 환경 및 PR 검증 체크리스트
└── LICENSE                       # MIT 라이선스
```

---

## 보안·개인정보 및 라이선스

- **보안 및 SSRF 가드:** 루프백 검증 상세 규칙과 비공개 취약점 제보 절차는 [`SECURITY.md`](SECURITY.md)를 참고하세요.
- **PII 위생 관리:** LoRA 어댑터는 학습 데이터에 섞인 희귀한 이름·식별자·자격 증명을 암기할 수 있습니다. 파인튜닝 전에 원문 PDF의 개인정보를 비식별화하고, 샘플 산출물을 커밋하기 전 `make audit-hygiene`를 실행하세요.
- **기여 가이드:** 로컬 점검 항목과 PR 체크리스트는 [`CONTRIBUTING.md`](CONTRIBUTING.md)에서 확인할 수 있습니다.
- **라이선스:** [MIT License](LICENSE)로 배포됩니다.

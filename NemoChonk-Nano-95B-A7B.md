# NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) on Basalt RTX 3060×2 (`sm_86`)

이 문서는 **NVIDIA RTX 3060 12GB × 2 (`sm_86`, Ampere, P2P)** 환경에서 `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`mistral5` 아키텍처, MXFP4 MoE + MXFP8 Dense + Pixtral Vision + MTP Depth-3) 모델을 포팅하고, **프리필 최대 9.8배(85 → 839 tok/s)·128K 디코드 인덱서 40배 가속·AVX-512 VNNI·한자/가나 필터·핫 전문가 프로파일**까지 적용해 `basalt`로 구동한 전체 내역과 실측 벤치마크를 정리한 가이드입니다.

- **대상 브랜치**: `sm86-mistral5-nano` (기반: `sm86-rtx3060` `bca7373ef`)
- **원본 체크포인트**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (BF16/MXFP8/MXFP4, 무손실 `.basalt` 팩 `55.15 GiB`)

---

## 1. 테스트 환경 및 메모리 배치

| 항목 | 사양 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3060 12GB × 2 (`sm_86`, 28 SM × 2, 총 24 GB VRAM, `GPU_MODE=peer`, P2P 활성화) |
| **CPU / RAM** | Intel Core i9-10920X (12 물리 코어, `AVX-512F/DQ/BW/VL/VNNI + BMI2`, **VBMI 미지원**) / 182 GiB RAM |
| **CUDA / Driver** | CUDA 13.0.88 / Driver 615.71.09 |
| **모델 팩** | `NemoChonk-Nano-95B-A7B-Preview.basalt` (`55.147 GiB`, 8 섹션, 무손실 비트 일치 변환) |
| **컨텍스트 / KV** | `MAX_LEN=262144` (256K), `KV_CACHE=fp8`, `PARALLEL=1` (단일 슬롯) |
| **Draft / Vision** | `SPEC=AUTO` (`DRAFT_TOKENS=3`, MTP Depth-3), `VISION=ON` (`--vision dynamic`, Pixtral 3.11 GiB RAM 스테이징) |
| **필터 / 프로파일** | `HANJA_FILTER=ON` (`HANJA_PENALTY=5.0`, `[/THINK]` 이후 답변 한정), `mistral5-29x512.prof` |

### 기동 시 메모리 배치 (로드 시간 `20.8s`, SSD 스필 `0%`)

| 장치 | 사용량 | 배치 내역 |
| :--- | :--- | :--- |
| **GPU 0 (`cuda0`)** | `10,383 / 12,288 MiB` | Dense/어텐션/MTP 가중치 `4.3 GiB` + 256K FP8 KV/워크스페이스 + **40 핫 전문가/레이어** |
| **GPU 1 (`cuda1`, peer)** | `11,421 / 12,288 MiB` | **121 피어 전문가/레이어** (`3,509`개 전문가, `10.9 GiB`) — GPU 0↔1 P2P 직접 연산/전송 |
| **시스템 RAM** | `36.8 GiB` | **351 콜드 전문가/레이어** + 임베딩 `1.50 GiB` + Pixtral Vision `3.11 GiB` (Pinned RAM, SSD 스필 `0%`) |

> **참고**: `mistral5`에는 PLE/n-gram 테이블이 없으므로 `PLE_IO` 옵션은 적용되지 않습니다. 모든 RAM 전문가·임베딩·비전 가중치가 시스템 RAM에 상주하며, `--vision dynamic`은 HyperQwen의 `VISION_OFFLOAD=1`과 동일하게 비전 가중치(`3.11 GiB`)를 RAM에 두고 이미지 입력 시에만 GPU 0으로 스트리밍합니다.

---

## 2. 적용된 코드 및 최적화 내역 (커밋별 상세)

`sm86-mistral5-nano` 브랜치에 적용된 9개의 핵심 커밋입니다. 모든 연산 최적화는 수치 패리티 테스트를 통과한 무손실·비트 일치 구현입니다.

### 2.1 Mistral 5 Nano 포팅 · `sm_86` 호환 · Cascade Lake AVX-512 VNNI (`54d88b257`)
- **Upstream PR #3023 (Mistral 5 Nano) + PR #3031 (멀티 GPU peer 전문가)**를 `sm86-rtx3060` 기반에 포팅했습니다.
- **`src/models/mistral5/kernels/sdsa.cu`**: `sm_100+` 전용 FP8 `mma_e4m3` 대신 `sm_86`용 FP16 Tensor Core 폴백 경로를 추가했습니다.
- **`serve/engine/modelfile.py`**: Pixtral 비전 가중치가 별도 `mmproj` 섹션이 아닌 `gguf` 내부에 포함된 `mistral5` 구조를 인식하도록 `gguf_kv["mistral5.vision.block_count"]` 검사를 보강해 `--vision dynamic` 기동 오류를 해결했습니다.
- **`src/program/tokenizer/unicode_flags.hpp`**: `pretok_cased.cpp`에 필요한 `is_ascii_letter` / `is_ascii_digit` 헬퍼를 추가했습니다.
- **`cmake/cpu_prefill_libs.cmake`, `src/kernels/cpu/native_expert.cpp`, `src/kernels/cpu/mxfp4_avx512.cpp`**: VBMI를 지원하지 않는 Cascade Lake-X (`i9-10920X`)에서도 **512-bit AVX-512 VNNI** 경로가 활성화되도록 분기를 추가했습니다(`objdump` 검증 결과 VBMI 명령어 `0`개, ggml 기준 비트 완전 일치).

### 2.2 기본 Alias 및 단일 슬롯 Docker 설정 (`21c10f6ef`, `956e221a7`)
- `.env-nemochonk95b.example` 추가 및 기본 모델 alias를 `nemochonk-nano-95b-a7b`로 설정했습니다.
- `docker-compose.yml`에서 단일 슬롯 아키텍처(`mistral5`, `glm`)에 미지원 플래그인 `--max-running`을 생략하도록 수정했습니다.

### 2.3 12GB GPU 장문 프롬프트 OOM 해결 (`d132d3552`)
- **증상**: 6K+ 프롬프트 입력 시 `mistral5: no room on the card for the prompt path (2878 MiB short after 0 lends)` 오류와 함께 엔진이 종료되었습니다. `tier->lend(ask)`가 현재 GPU 0에 매핑된 전문가 용량(`3.61 GiB`)을 초과 요청하면서 `0 lends`로 실패했기 때문입니다.
- **수정 (`src/models/mistral5/prompt.hpp`, `prompt.cpp`)**:
  - `tier->lend_all()` 경로를 추가해 GPU 0 캐시 전문가를 전부 임시 반환한 뒤 워크스페이스를 확보하도록 변경했습니다.
  - VRAM이 부족한 12GB 카드에서는 이중 버퍼 대신 **단일 버퍼 스테이징**으로 자동 폴백(`-1.67 GiB` VRAM 절감)해 6K~256K 프롬프트가 OOM 없이 안정적으로 동작합니다.

### 2.4 한자·일본어 가나 소프트 필터 (`3799db9d3`)
- **`include/basalt/model/flag_table.inc`**: `--hanja-mask`, `--hanja-penalty` 등 4개 플래그를 모든 모델 공통(`common=true, mask=0x0`)으로 승격했습니다.
- **`serve/server.py`, `core::HeadDraws`, `mistral5::Session`, `SessionRuntime`**:
  - Mistral 5 Nano 토크나이저에서 **2글자 이상 한자 및 전체 히라가나·가타카나 `11,524`개 토큰**을 추출해 마스크를 생성합니다.
  - 사고 과정(`[THINK]`)은 건드리지 않고 **`[/THINK]` (token id `35`) 이후 최종 답변 영역에만 `-5.0` 로짓 페널티**를 적용해 추론 품질 저하와 속도 저하 없이 한자·일본어 혼입을 제거합니다.

### 2.5 1단계: `sm_86` 프리필 6배 가속 (`8615c0880`)
- **원인**: 기존 `PromptPath`가 `sm_86`에서 FP8/FP4 텐서코어가 없는 소프트웨어 에뮬레이션 `moe_mxfp8` 커널(MXFP4 `1.6 TOP/s`, MXFP8 `2.5 TOP/s`)로 실행되어 프리필이 `85~137 tok/s`에 머물렀습니다.
- **수정 (`src/models/mistral5/prompt.cpp`, `src/models/mistral5/kernels/ops.cu`)**:
  - **MoE 전문가 GEMM (`PromptPath::experts`)**: 네이티브 **`mmq` `GGML_TYPE_MXFP4` INT8 Tensor Core** 커널로 교체했습니다.
  - **Dense MXFP8 GEMM (`PromptPath::mx8`)**: `mxfp8_to_bf16` 변환 커널 + **`cuBLAS` BF16 Tensor Core**로 교체했습니다.
  - **청크 확대**: 512-row 단위로 `tier->lend_all()`을 선행해 GPU 0 여유 공간에 맞춰 최대 **`3,584`-row** 광폭 청크를 사용하도록 확장했습니다.

### 2.6 2단계: GPU 1 Peer 병렬 프리필 — 최대 `839 tok/s` (`a6bd40d40`)
- **핵심 아이디어**: GPU 1(`cuda1`)에 이미 상주 중인 **121개 피어 전문가**를 GPU 0으로 PCIe 복사하는 대신, **GPU 1에서 자체 `mmq_mxfp4`로 병렬 연산**한 뒤 결과만 P2P로 합산합니다.
- **수정 (`src/models/mistral5/kernels/ops.cu`, `prompt.hpp`, `prompt.cpp`)**:
  - `split_peer_ids` + `scatter_rows_f32` 커널 추가, `moe_sort`의 음수 ID 제외 기능을 활용해 GPU 0과 GPU 1의 라우팅을 무복사로 분할합니다.
  - GPU 0 스테이징에서 121개 피어 전문가를 제외(`512 → 391`개 RAM 전문가)하여 **PCIe 복사량 `-24%`, VRAM `-404 MiB`**를 절감하고 청크 크기를 **`4,096~4,608`-row**까지 확대했습니다.

### 2.7 128K 장문 컨텍스트 `sdsa.cu` `idx_scores` 40배 가속 (`9270a5882`)
- **원인**: 118K+ 장문 컨텍스트 디코드 시 `sdsa.cu`의 `idx_scores_kernel`이 16×16 타일 중 1~4행만 채운 채 8개 워프 중 7개가 유휴 상태였고, Q 행렬의 E4M3→FP16 변환을 매 `j=0..15` 루프마다 반복해 윈도우당 `~61 ms`를 소모했습니다(실측 `17.3~22 t/s`로 급락).
- **수정 (`src/models/mistral5/kernels/sdsa.cu`, `kernels_parity.cpp`)**:
  - `rows <= 4` 디코드·MTP 전용 **8-warp 병렬 `idx_scores_decode_kernel`** 추가(유휴 워프 `0`, Q 블록 1회 선변환, 비트 완전 일치).
  - 프리필 `idx_scores_kernel`에서도 Q의 E4M3→FP16 변환을 `j=0..15` 루프 밖으로 호이스팅해 프리필 인덱서도 **2.46배** 가속했습니다.

### 2.8 캘리브레이션 핫 전문가 프로파일 (`d5310ba32`)
- 커뮤니티 캘리브레이션(`ncls-p/NemoChonk-Nano-95B-A7B-Preview-Q8_0-BF16-MXFP4-Basalt`)의 28레이어 프로파일(`mistral5-28x512.prof`)을 업스트림 29레이어(레이어 28 MTP `0..511` 추가) 포맷에 맞게 확장해 **`data/profiles/mistral5-29x512.prof`** (`59,412` bytes)로 번들링했습니다.
- `docker-compose.yml`에서 `/data/.cache/basalt/mistral5-29x512.prof`가 존재하면 자동으로 `expert-profile`에 연결되도록 반영했습니다.

---

## 3. 패리티 검증 및 실측 벤치마크 결과

### 3.1 CUDA / CPU 수치 패리티 테스트 (RTX 3060 `sm_86`)

| 테스트 바이너리 | 결과 | 비고 |
| :--- | :--- | :--- |
| `mistral5_kernels_parity` | **PASS** | `idx_scores decode rows=1..4: bit-exact ok (0 diff)` 포함 전 항목 통과 |
| `mistral5_vision_test` | **PASS** | 3종 해상도(`61×37`, `900×300`, `2000×1000`) 통과 |
| `moe_mxfp8_test` | **PASS** | `max_rel = 7.451e-08` |
| `native_expert_parity --gateless` | **PASS** | `0 failures`, CPU AVX-512 VNNI ↔ ggml 비트 일치, GPU vs CPU `6.49e-08` |
| `row_norm_parity` | **PASS** | `worst 0 ULP` |

### 3.2 프리필 단계별 성능 향상 (`temp=0.0`, NIAH 100% 정확)

| 최적화 단계 | 청크 크기 | 6.5K 프롬프트 | 10.3K 프롬프트 | 청크 피크 | 배수 (초기 대비) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 초기 상태 (이중 버퍼 `moe_mxfp8`) | 512 | `85.3 tok/s` (`~76s`) | `~85 tok/s` (`15K: 176.0s`) | `~86 tok/s` | `1.0×` |
| 단일 버퍼 스테이징 (`d132d3552`) | 1,664 | `137.1 tok/s` (`47.4s`) | — | `~140 tok/s` | `1.6×` |
| 1단계 (`mmq_mxfp4` + `cuBLAS` BF16) | 1,664 | `308.3 tok/s` (`21.1s`) | — | `~315 tok/s` | `3.6×` |
| 1단계 광폭 청크 (`8615c0880`) | 3,584 | `535.5 tok/s` (`12.1s`) | `578.9 tok/s` (`17.8s`) | `605 tok/s` | `6.8×` |
| **2단계 GPU 1 Peer 병렬 (`a6bd40d40`)** | **4,096~4,608** | **`670.0 tok/s` (`9.7s`)** | **`699.4 tok/s` (`14.7s`)** | **`839 tok/s`** | **`7.9× ~ 9.8×`** |

### 3.3 128K 장문 컨텍스트 `sdsa.cu` `idx_scores` 마이크로벤치마크 (`sm_86`)

| 워크로드 | 기존 | 최적화 (`9270a5882`) | 배수 | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| **Decode** (`4 rows × 131,072 keys`, 부스트) | `~6,000 us` | **`146 us`** | **~41×** | 부하 시 `11,985 → 607 us` (`19.7×`) |
| **MTP** (`1 row × 131,072 keys`, 부스트) | `~4,300 us` | **`121 us`** | **~35×** | 부하 시 `8,614 → 585 us` (`14.7×`) |
| **Prefill** (`2,048 rows × 16,384 keys`) | `43,513 us` | **`17,680 us`** | **2.46×** | Q E4M3→FP16 호이스팅 |
| **128K 윈도우당 인덱서 합계 (8 SDSA + 3 MTP)** | `~61 ms/win` | **`1.53 ms/win`** | **~40×** | **`~59 ms/win` 절감** (실사용 `17–22 → ~27–35 t/s` 회복) |

### 3.4 디코드 성능 (AVX-512 VNNI 및 `mistral5-29x512.prof` A/B, `temp=0.0`, `reasoning_effort=low`)

| 비교 항목 | 기준 (Before) | 적용 후 (After) | 변화 |
| :--- | :---: | :---: | :---: |
| **CPU 전문가 커널 (AVX2 → AVX-512 VNNI)** | 한국어 `27.2 t/s` / Python `33.3 t/s` (`75.1 ms/win`) | 한국어 **`27.8 t/s`** / Python **`33.9 t/s`** (`70.8 ms/win`) | 윈도우 지연 **`-5.7%`** |
| **핫 전문가 프로파일 — 콜드 1턴 적중률** | `hit 53.4%` (`peer 32.3%`) | **`hit 62.7%`** (`peer 39.9%`) | **`+9.3%p`** (`peer +7.6%p`) |
| **핫 전문가 프로파일 — 한국어 256 tok** | `27.6 t/s`, `ttft 1.0s`, `hit 68.2%` | **`28.8 t/s`**, **`ttft 0.7s`**, **`hit 70.3%`** | **`+4.3%`**, TTFT `-0.3s` |
| **핫 전문가 프로파일 — Python 512 tok** | `33.3 t/s` | **`33.1 ~ 33.6 t/s`** | 동등 이상 유지 |
| **한자·가나 소프트 필터 (`-5.0`, 답변 한정)** | 간헐적 한자/가나 혼입 | **`HANJA_FOUND: []`, `KANA_FOUND: []`** (`temp 0.3 / 0.8`) | 속도 저하 **`0%`** |

---

## 4. 모델 변환 · Docker 빌드 · 실행 방법

### 4.1 원본 체크포인트 → `.basalt` 팩 무손실 변환
원본 HuggingFace 체크포인트(`/mnt2/models/NemoChonk-Nano-95B-A7B-Preview`)를 `basalt` 네이티브 팩으로 변환합니다(소요 시간 약 `209초`, 출력 크기 `55.15 GiB`).

```bash
docker run --rm \
  -v /mnt2/models:/mnt2/models:ro \
  -v /mnt2/basalt/models:/mnt2/basalt/models \
  --entrypoint /opt/basalt/.venv/bin/python3 basalt:sm86 \
  /opt/basalt/tools/convert/convert.py \
  --checkpoint /mnt2/models/NemoChonk-Nano-95B-A7B-Preview \
  --out /mnt2/basalt/models/NemoChonk-Nano-95B-A7B-Preview.basalt
```

> **주의 (커뮤니티 팩 호환성)**: `ncls-p/NemoChonk-Nano-95B-A7B-Preview-Q8_0-BF16-MXFP4-Basalt`의 `.basalt` 파일은 Q8_0 dense + 외부 `.basalt.vision` 사이드카 포맷을 사용하므로 업스트림 `mistral5` 엔진과 직접 호환되지 않습니다. 공식 원본 체크포인트를 위 명령으로 변환해 사용하세요.

### 4.2 Docker 이미지 빌드
```bash
docker build \
  --build-arg CUDA_ARCH=86 \
  --build-arg BASALT_MODELS=all \
  -t basalt:sm86-m5n \
  -t basalt:sm86 .
```

### 4.3 핫 전문가 프로파일 배치 및 `.env-nemochonk95b` 설정
```bash
# 번들 프로파일을 런타임 캐시 디렉터리에 복사
mkdir -p /mnt2/basalt/cache
cp data/profiles/mistral5-29x512.prof /mnt2/basalt/cache/mistral5-29x512.prof

# 환경 파일 생성 후 API_KEY 설정
cp .env-nemochonk95b.example .env-nemochonk95b
chmod 600 .env-nemochonk95b
```

`.env-nemochonk95b` 예시:
```dotenv
MODEL=NemoChonk-Nano-95B-A7B-Preview
MODEL_ALIAS=nemochonk-nano-95b-a7b
API_KEY=your-api-key-here
GPUS=0,1
GPU_MODE=peer
GPU_SHARE=
MAX_LEN=262144
PARALLEL=1
KV_RESIDENT=0
KV_CACHE=fp8
SPEC=AUTO
DRAFT_TOKENS=3
DRAFTER=
VISION=ON
HANJA_FILTER=ON
HANJA_PENALTY=5.0
REFUSAL=OFF
FORCE_CALL_ON_REOPEN=ON
CACHE_EVICTION=value
```

### 4.4 컨테이너 기동 및 로그 확인
```bash
docker compose --env-file .env-nemochonk95b up -d
docker compose --env-file .env-nemochonk95b logs -f
```

정상 기동 시 로그에 `expert-profile=/data/.cache/basalt/mistral5-29x512.prof`, `kv=fp8 ctx=262144`, `cuda0=4.3GiB cuda1=10.9GiB`, `images=on`이 출력됩니다.

---

## 5. LiteLLM · OpenCode 연동 및 튜닝 가이드

### 5.1 LiteLLM `config.yaml` 예시
`mistral5` 서버(`serve/service_core.py`)는 요청 단위 사고 예산을 **`reasoning_budget_tokens`**(1순위), `thinking_budget_tokens`, `reasoning_budget`, 또는 Anthropic `thinking.budget_tokens` 필드로 인식합니다. (**주의**: `thinking_token_budget` 키는 무시됩니다.)

```yaml
  - model_name: nemochonk-nano-95b-a7b
    model_info:
      supports_vision: True
      supports_reasoning: True
      reasoning_effort_levels: ["none", "low", "high", "max"]
    litellm_params:
      model: openai/nemochonk-nano-95b-a7b
      api_base: http://<SERVER_IP>:8080/v1
      api_key: your-api-key-here
      extra_body:
        reasoning_effort: high          # none / low / high(기본) / max (medium->high, xhigh->max)
        reasoning_budget_tokens: 8192   # 선택: 사고 토큰 상한 직접 지정 (생략 시 effort 비율 자동 적용)
```

- **OpenCode / 클라이언트별 조절**: OpenCode에서 모델 변형(Variant) 또는 `extra_body`로 `reasoning_effort` (`low` / `high` / `max`)와 `reasoning_budget_tokens`를 작업 유형(빠른 수정 vs 아키텍처 설계)에 따라 다르게 전달할 수 있습니다.

### 5.2 추가 메모리·속도 튜닝 팁
- **텍스트·코딩 전용(`VISION=OFF`)**: 이미지 입력이 필요 없다면 `.env-nemochonk95b`에서 `VISION=OFF`로 설정하면 GPU 0 VRAM **`0.85 GiB`**와 시스템 RAM **`3.11 GiB`**를 추가로 확보해 GPU 0 상주 핫 전문가 수를 더 늘릴 수 있습니다.
- **컨텍스트 축소(`MAX_LEN=131072`)**: 256K 대신 128K로 제한하면 FP8 KV 캐시 예약량이 절반으로 줄어 GPU 0 전문가 캐시 공간이 더 넓어집니다.

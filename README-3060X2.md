# Basalt for 2× NVIDIA RTX 3060 12GB (`sm_86`, Ampere)

이 저장소는 [giocom/basalt](https://github.com/giocom/basalt)를 **NVIDIA GeForce RTX 3060 12GB × 2 (`sm_86`, Ampere)** 환경에서 빌드·구동·튜닝하기 위해 포팅한 작업물입니다.

---

## 1. 검증 환경

| 항목 | 사양 |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3060 12GB × 2 (`sm_86`, 각 28 SM, 99 KiB opt-in shared memory, 총 24 GiB VRAM) |
| **CPU** | Intel Core i9-10920X (Cascade Lake, AVX-512 F/DQ/BW/VL/VNNI 지원, AVX-512 VBMI 미지원) |
| **RAM** | 182 GiB (기존 125 GiB에서 증설) |
| **CUDA / Driver** | CUDA 13.0.88 / Driver 615.71.09 |
| **OS / Container** | Ubuntu + Docker (`nvidia-container-toolkit`, `CUDA 13.0.3` 베이스 이미지) |
| **업스트림 베이스 버전** | [`jesdga95/basalt`](https://github.com/jesdga95/basalt) **`v0.8.0`** (`bb70ebecd`) |

---

## 2. 지금까지 진행한 주요 작업 내역 (커밋별 상세)

### 2.1 Ampere (`sm_86`) 컴파일 및 커널 포팅 (`18ff62cb`)
원본 Basalt는 Hopper(`sm_90`) / Blackwell(`sm_100` / `sm_120`) 전용 PTX·TMA·Cluster·FP4/FP8 Tensor Core 명령을 전제로 작성되어 있어, `sm_86`에서 빌드·실행할 수 있도록 아래 항목을 포팅했습니다.

- **빌드 타깃 (`cmake/target_arch.cmake`)**: `CMAKE_CUDA_ARCHITECTURES=86` 지원 및 `< sm_90`에서 `BASALT_CUDA_ARCH_A=86-real` 설정.
- **MMQ 활성화 (`src/prefill/mmq/mmq_common.cuh`)**: `__CUDA_ARCH__ == 860` 허용.
- **PTX 소프트웨어 폴백 (`include/basalt/kernels/narrow_bf16.cuh`, `src/kernels/cuda/expert_tile.cuh`, `src/kernels/cuda/window_gemm.cuh`)**:
  - `sm_100+` 전용 `cvt.rn.f16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2` 및 `sm_90+` 전용 `mul.rn.bf16x2`의 `sm_86` 소프트웨어 구현 추가.
- **Hopper+ L2 프리페치 가드**: `cp.async.bulk.prefetch.L2.global` 명령을 `__CUDA_ARCH__ >= 900`로 가드 (`hy4flash`, `inkling2`, `qwen4exp`).
- **Cluster-free `sm_86` 경로**: `src/kernels/cuda/dense_ops.cu`, `src/kernels/cuda/gdn_window.cu`, `src/models/inkling2/kernels/attn.cu`, `src/models/deepseek41/kernels/attn_index.cu`.
- **TMA 전용 커널 가드**: `hc_fused.cu`, `mid_chain.cu`, `attn_chain_kernel.cuh`.
- **Ampere Tensor Core 프리필 GEMM 구현**:
  - `src/prefill/fp8_gemm.cu`, `src/prefill/q8_gemm.cu`, `src/prefill/fp4_dense.cu`, `src/prefill/moe_mxfp8.cu`, `src/prefill/moe_fp4.cu`에 `m16n8k16`(FP16) / `m16n8k32`(INT8) Ampere Tensor Core 경로 추가.
- **Qwen3.8-FN 프리필 MMQ 우선 선택 (`src/models/qwen4exp/prefill/experts.hpp`)**:
  - `BASALT_CUDA_CC < 100`에서 소프트웨어 에뮬레이션 `moe_fp4`(~2.4 TFLOP/s) 대신 네이티브 INT8 Tensor Core `MMQ`(~17.4 TFLOP/s) 사용.

### 2.2 CUDA Graph 캡처 및 `sm_90+` 호스트 디스패처 정리 (`67134a7c`)
- **오류 해결**: CUDA Graph 캡처 중 `gdn_window: scratch alloc failed` 및 런타임 `verify: layer 0 never rang (unspecified launch failure)`.
- `src/kernels/cuda/gdn_window.cu`의 동적 `cudaMalloc`을 정적 `__device__` 버퍼 + `cudaGetSymbolAddress`로 교체해 CUDA Graph 캡처 안전성 확보.
- `dense_tc.cu`, `dec_moe_host.cuh`, `iq_kernels.cu`에서 `sm_90+` 전용 `__trap()` 커널을 호출하는 호스트 디스패처를 `BASALT_CUDA_CC < 90`에서 비활성화.

### 2.3 Docker 컨테이너화 및 `.env` 기반 멀티 모델 구성 (`912c5cb1`, `docker-compose.yml`, `basalt_config.json`)
- `Dockerfile` 기본값을 `CUDA_TAG=13.0.3`, `CUDA_ARCH=86`으로 설정.
- `docker-compose.yml` 엔트리포인트에서 `.env` 변수(`API_KEY`, `MODEL`, `MODEL_ALIAS`, `GPU_MODE`, `GPU_SHARE`, `MAX_LEN`, `PARALLEL`, `KV_RESIDENT`, `KV_CACHE`, `SPEC`, `DRAFT_TOKENS`, `VISION`)를 읽어 `/tmp/basalt_config.json`을 동적 생성하고 `basalt serve` 실행.
- 모델 아키텍처에 따라 불필요한 엔진 옵션(예: Inkling-2-Mini에서의 `kv-resident`/`resident-experts` 등)을 자동 정리.
- `VISION=ON` 시 GPU 동적 로딩(`"vision": "dynamic"`) 적용.

### 2.4 긴 프롬프트 `!!!!` 반복 출력 버그 수정 (`06915513`)
- **원인**: `qwen4exp`의 `layout.cpp`에서 `fp4_every_layer()`/`fp4_pack()`이 `T >= 1024`용 MMQ 버퍼 크기를 1023 토큰으로 축소했으나, 실제 `sm_86` 프리필(`experts.hpp`)은 `T >= 1024`에서 MMQ를 실행해 버퍼가 덮어쓰여짐.
- **수정**: `BASALT_CUDA_CC < 100` 조건을 `layout.cpp`에도 일치시켜 MMQ 버퍼가 정상 할당되도록 수정.

### 2.5 Layer 19 검증 타임아웃(SM-pinning 데드락) 수정 (`56730eb4`)
- **원인**: 28 SM 규모의 RTX 3060에서 `verify_kernels.cu`의 `gdn_commit_lazy_kernel`이 L2 prefetch를 위해 `cpu_seen`을 스핀 대기하면서 모든 SM을 점유해 후속 `dec_moe_combine_kernel`이 스케줄링되지 못함. 또한 `dec_moe_combine_kernel` 내부에서도 블록 간 `cpu_seen` 스핀 대기가 발생.
- **수정**:
  - `< sm_90`에서 `gdn_commit_lazy_kernel`의 L2 prefetch 스핀 대기 생략.
  - `dec_moe_combine_kernel`의 모든 블록이 `*cpu_done >= ring`을 직접 대기하도록 변경해 블록 간 데드락 원천 제거.

### 2.6 CPU 전문가 AVX-512 VNNI 활성화 (`90504ef2`)
- **원인**: Cascade Lake(i9-10920X)는 `AVX-512 VNNI`를 지원하지만 `AVX-512 VBMI`가 없어 기존 코드가 `AVX-2`로 폴백됨.
- **수정**: `CMakeLists.txt`, `expert_layout.hpp/.cpp`, `native_expert.cpp`에 `cpu_avx512_vnni_ok()` 및 `-mavx512vbmi` 없는 `_isa_avx512_vnni_flags`를 추가해 `nvfp4_avx512.cpp`를 Cascade Lake에서도 네이티브 AVX-512 VNNI로 실행.

### 2.7 Inkling-2-Mini 긴 프롬프트 60초 워치독 타임아웃 해결 & 18배 프리필 가속 (`59c60ce5`, `15bbfa4a`, `d3b5fd61`)
- **원인 1 (프리필 지연)**: `Inkling-2-Mini`의 20/24 레이어(루프 방문 40/44회)가 NVFP4 전문가인데, `src/models/inkling2/prompt.cpp`의 `fp4_shape()`가 `sm_86`에서도 `true`를 반환해 소프트웨어 에뮬레이션 `moe_fp4.cu`(~68 tok/s)를 타면서 `pp=8280` 요청이 60초 워치독 타임아웃에 걸림.
  - **수정 (`59c60ce5`)**: `BASALT_CUDA_CC < 100`에서 `fp4_shape()`가 `false`를 반환하도록 변경해 네이티브 INT8 Tensor Core `mmq_nvfp4` 사용. 나머지 4개 MXFP8 레이어용 `src/prefill/moe_mxfp8.cu`도 4×4 루프 밖으로 E4M3 디코딩/스케일 셔플을 호이스팅.
- **원인 2 (`gpu-mode=peer` + MMQ 출력 깨짐)**:
  - `src/models/inkling2/model.hpp`, `model.cpp`: `peer_stride(l)`이 256B 정렬만 수행해 `sizeof(block_nvfp4)=36`으로 나누어떨어지지 않아(`% 36 != 0`) MMQ의 `expert_bytes / 36` 계산 시 GPU 1의 모든 전문가 가중치가 어긋남 → `lcm(256, 36) = 2304` 정렬로 수정 (`15bbfa4a`).
  - `src/models/inkling2/prompt.cpp`: `Lane::mmq`가 GPU 0 컨텍스트에서 생성되던 문제를 `init_lane()` 내부에서 각 GPU(`cudaSetDevice` 이후)에 생성하도록 수정 (`15bbfa4a`, `d3b5fd61`).

### 2.8 LiteLLM / OpenAI 클라이언트 호환성 개선 (`3b091061`)
- `serve/service.py`의 `/v1/models` 응답(`Service.model_entry()`)에 최상위 필드 `"max_model_len"`과 `"context_length"`를 추가(기존 `"meta": {"n_ctx": ...}` 유지)하여 LiteLLM(`hosted_vllm/` 등) 및 OpenWebUI가 컨텍스트 길이를 자동 인식할 수 있도록 개선.

---

## 3. 단위 테스트 및 모델별 벤치마크 결과

### 3.1 CUDA / 패리티 테스트 (RTX 3060 `sm_86`)
`basalt-device`, `fp8_gemm_test`, `moe_mxfp8_test`, `q8_gemm_test`, `fp4_dense_tma_test`, `dense_ops_parity`, `prefill_mmq_nvfp4_test`, `qsa_scores_parity`, `qsa_topk_parity --selftest`, `qsa_prompt_attn_parity`, `qsa_dec_attn_parity`, `qsa_two_pass_parity` — **모두 PASS**.

### 3.2 모델별 실측 성능 (2× RTX 3060 12GB, Docker)

| 모델 | 설정 | 프리필 속도 | 디코드 속도 | 비고 |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.8-FN-NVFP4-DQ8** (124 GiB) | `peer`, `int8`, `ctx=266144`, `par=2`, `kv-res=32768`, `MTP(7)`, `VISION=ON` | **904.8 tok/s** (`pp=6275`) | **37.5 ~ 39.7 tok/s** | 정상 동작 검증 완료 |
| **Inkling-2-Mini-NVFP4-MX8** (19 GiB) | `peer`, `fp8`, `ctx=131072`, `par=2`, `DSpark(7)`, `VISION=ON` | **1,225 ~ 1,246 tok/s** (`pp=3546`, `pp=10842`) | **46.2 ~ 57.5 tok/s** | 수정 전 ~68 tok/s 대비 **~18배 향상**, 정상 출력 검증 완료 |
| **Qwen3.8-27B-QUASAR-NVFP4** (20 GiB) | `split (48,52)`, `int8`, `ctx=131072`, `par=1`, `kv-res=4096`, `DFlash(7)`, `VISION=ON` | 로딩 9.0s (`cuda0=7.6G`, `cuda1=8.4G`) | **11.8 tok/s** (`acc=57%`) | ⚠️ **WIP**: 기동/속도 확인됨, `sm_86` dense 경로 출력 품질 점검 진행 중 |

---

## 4. Docker 실행 방법

### 4.1 이미지 빌드
```bash
docker compose build
```

### 4.2 `.env` 설정 예시 (모델별)

> ⚠️ `.env*` 파일에는 `API_KEY`가 포함되므로 Git에 커밋하지 마세요(`.gitignore`에 제외됨).

#### Qwen3.8-Flash-Next (`.env.qwen3.8-flash-next`)
```env
API_KEY=your-secret-api-key
MODEL=Qwen3.8-FN-NVFP4-DQ8
MODEL_ALIAS=qwen3.8-flash-next
GPU_MODE=peer
GPU_SHARE=
MAX_LEN=266144
PARALLEL=2
KV_RESIDENT=32768
KV_CACHE=int8
SPEC=MTP
DRAFT_TOKENS=7
VISION=ON
```

#### Inkling-2-Mini (`.env.inkling-2-mini`)
```env
API_KEY=your-secret-api-key
MODEL=Inkling-2-Mini-NVFP4-MX8
MODEL_ALIAS=inkling-2-mini
GPU_MODE=peer
GPU_SHARE=
MAX_LEN=131072
PARALLEL=2
KV_RESIDENT=0
KV_CACHE=fp8
SPEC=DSpark
DRAFT_TOKENS=7
VISION=ON
```

#### Qwen3.8-27B Dense (`.env.qwen3.8-27b`, WIP)
```env
API_KEY=your-secret-api-key
MODEL=Qwen3.8-27B-QUASAR-NVFP4
MODEL_ALIAS=qwen3.8-27b
GPU_MODE=split
GPU_SHARE=48,52
MAX_LEN=131072
PARALLEL=1
KV_RESIDENT=4096
KV_CACHE=int8
SPEC=DFlash
DRAFT_TOKENS=7
VISION=ON
```

### 4.3 컨테이너 기동
```bash
# 기본 .env 사용
docker compose up -d

# 특정 모델 프로파일 사용
docker compose --env-file .env.qwen3.8-flash-next up -d --force-recreate
docker compose --env-file .env.inkling-2-mini up -d --force-recreate
```

---

## 5. 추가 최적화 및 운영 튜닝 내역 (`5bd35a2d` 이후)

### 5.1 동영상 입력(FFmpeg 6) 지원 (`5bd35a2d`)
- `Dockerfile` 런타임 스테이지에 `libavformat60 libavcodec60 libavutil58 libswscale7`을 추가해 `video on` 활성화.
- `/v1/models`의 `architecture.input_modalities`에 `["text", "image", "video"]`가 모두 노출됨.

### 5.2 VM vCPU 확장 (8 → 12 vCPU) 효과 (`Qwen3.8-FN-NVFP4-DQ8`)
- i9-10920X 물리 12코어에 맞춰 VM을 12 vCPU로 확장하자 Basalt CPU 워커 풀이 `7 → 11`로 자동 확장되며 디코드 속도가 **+20~27% 상승**:
  - 일반 한국어 대화: `37.4~39.7 tok/s` → **`47.7 tok/s`**
  - 코드 생성(`temp=0`): **`52.4 tok/s`** (`acc=94%`, `dl=3.3`)

### 5.3 한국어 `mtp/draft_vocab` `n_base` 보강 및 1~3단계 A/B 벤치마크
- **원인 발견**: 원본 `Qwen3.8-FN-NVFP4-DQ8.basalt`의 `mtp/draft_vocab`(106,299 토큰) 중 매 스텝 기본 탐색하는 `n_base`(40,525)에는 한글 토큰이 **36개**뿐이었고, 나머지 **6,771개** 한글 토큰은 프롬프트에 등장할 때만 활성화되는 tail에 빠져 있었음.
- **패치 (`tools/patch_ko_draft_vocab.py`)**: 전체 6,807개 한글 토큰을 `n_base`(47,296)로 승격(바이트 크기·총 토큰 수 동일, 헤더 SHA-256 자동 갱신 및 원본 백업 지원).
- **1~3단계 A/B 실측 비교 (12 vCPU + 2× RTX 3060)**:

| 단계 | 테스트 항목 | 한국어 1 | 한국어 2 | 코드 (`temp=0`) | 결론 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **기준** | 패치 전 (`DRAFT_TOKENS=7`) | 44.5 t/s | 46.1 t/s | - | Baseline |
| **1단계** | **한국어 `draft_vocab` (`n_base=47,296`)** | **48.5 t/s** | **47.7 t/s** | **52.4 t/s** | ✅ **채택 (+6.2%)** |
| **2단계** | `DRAFT_TOKENS=3` / `4` / `5` | 47.5 / 49.4 / 47.8 | 46.2 / 46.6 / 45.2 | 44.9 / 47.8 / 48.5 | ❌ `7` 유지 (평균 49.5 최고) |
| **3단계** | `ple-io=ram` + `pcie-frac=0.20/0.45` / `prefill=4096` | 48.6 ~ 49.1 | 44.6 ~ 46.2 | 47.6 ~ 50.9 | ❌ `direct` + `auto(0.34)` 유지 (로딩 +71s, RAM +50.7G 대비 이득 없음) |

#### 메모리 / NVMe 동작 방식 (`Qwen3.8-FN-NVFP4-DQ8`, 124 GiB)
- **모델 본체·전문가 가중치 (69.7 GiB)**: 기동 시 **전부 RAM(61.7 GiB) + VRAM(GPU 0/1)**에 상주하며, 추론 중 가중치 때문에 NVMe를 읽지 않습니다.
- **PLE n-gram 테이블 (50.7 GiB)**: 기본값인 `ple-io=direct`로 NVMe에 두고 내부 **RAM 캐시(약 100만 행)**에 없는 경우에만 4 KiB 단위로 NVMe에서 읽습니다. 실측상 NVMe + 100만 행 캐시만으로 속도 병목이 없으며, `ple-io=ram`은 로딩 +71초·RAM +50.7 GiB 소모 대비 속도 이득이 없어 기본값(`direct`)을 유지합니다.
- *(NVMe 읽기를 완전히 없애고 싶다면 `basalt_config.json`의 `engine`에 `"ple-io": "ram"`을 추가하면 됩니다.)*

---

## 6. 새 서버 원클릭 설치 및 한국어 패치 스크립트

### 6.1 새 서버 한방 설치 (`setup-3060x2.sh`)
```bash
git clone https://github.com/giocom/basalt-3060X2.git
cd basalt-3060X2

# 모델 폴더 지정 후 한 번에 환경파일 생성 + 한국어 draft_vocab 패치 + 이미지 빌드 + 기동
MODELS_DIR=/mnt2/basalt/models ./setup-3060x2.sh qwen3.8-flash-next

# 다른 모델 프로파일로 기동 (이미지가 이미 있으면 SKIP_BUILD=1)
SKIP_BUILD=1 ./setup-3060x2.sh inkling-2-mini
```

### 6.2 한국어 `draft_vocab` 단독 점검 / 패치 / 복구 (`tools/patch_ko_draft_vocab.py`)
```bash
# 1) 현재 커버리지 확인 (읽기 전용)
python3 tools/patch_ko_draft_vocab.py /mnt2/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt --check

# 2) 한글 전체 n_base 승격 패치 (컨테이너 중지 후 실행, 자동 백업)
sudo python3 tools/patch_ko_draft_vocab.py /mnt2/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt --apply

# 3) 원본 복구 필요 시
sudo python3 tools/patch_ko_draft_vocab.py /mnt2/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt --restore
```

---

## 7. 최근 추가된 기능 및 업스트림 반영 (`v0.7.1` 기준)

### 7.1 Basalt `v0.7.1` 업스트림 반영 및 `sm_86` 호환 가드 (`61ae8b3f`, `01063912`, `cc484813c`)
- `jesdga95/basalt` `v0.7.0` ~ `v0.7.1` 최신 변경사항 반영:
  - Qwen4-35B-A3B DFlash2 최적화, 프리필 성능 개선(`Qwen3.8-FN` 6.9K 프롬프트 기준 `892 ~ 1,039 tok/s`), KV/대화 캐시 관리 개선, 프리필 MoE 라우팅 버퍼 앨리어싱 수정(`97c10413`) 등.
- 신규 Hopper/Blackwell(`sm_89+`/`sm_90+`/`sm_100+`) 전용 TMA·FP8·mbarrier 커널 7개 파일에 `sm_86` 컴파일 가드 추가:
  - `src/kernels/cuda/gdn_prompt.cu` (`mbarrier.test_wait.parity` Ampere 분기)
  - `include/basalt/kernels/fp8_tma/fp8_gemm.cuh`, `src/prefill/i8_gemm.cu`, `src/prefill/moe_fp4.cu`
  - `src/models/qwen4exp/kernels/hc_fp8_mix.cu`, `src/models/qwen4exp/kernels/hc_fused.cu`, `src/models/qwen4exp/prefill/kernels_body.inc`

### 7.2 Cascade Lake-X (VBMI 미지원 CPU) AVX-512 VNNI 패치 (`5427e4f9`)
- **원인**: i9-10920X처럼 `AVX-512 VNNI`는 지원하지만 `AVX-512 VBMI`가 없는 CPU에서 `NVFP4`는 `cpu_avx512_vnni_ok()`로 AVX-512 VNNI를 쓰는 반면, `Q4_K`/`Q5_1`/`Q5_K`/`Q8_0` CPU 커널(`ggml_cpu_dispatch.cpp`, `kq_avx2.cpp`)은 VBMI를 요구해 `AVX-2`로 강등됨.
- **수정**: `CMakeLists.txt`, `ggml_cpu_dispatch.cpp`, `kq_avx2.cpp`, `native_expert.cpp`에서 VBMI 없이 `AVX-512 VNNI`(`_mm256_dpbusd_epi32`)를 사용하도록 패치 (`kq_cpu_rows_test` bit-exact 0 diffs 검증 완료).
- **효과**: `Qwen3.8-FN-UD-Q4_K_XL` 디코드 속도 `33.3 ~ 40.3 tok/s` → **`42.4 ~ 46.0 tok/s` (+15~25%)**.

### 7.3 한자·일본어 가나 소프트 필터 (`HANJA_FILTER`, `HANJA_PENALTY`)
- `</think>` 이후 **최종 답변 구간에서만** 2글자 이상 연속 한자(CJK) 및 일본어 가나(히라가나·가타카나) 토큰의 GPU logit에서 페널티를 감산(`src/kernels/cuda/sampler.cu`)해 한국어 답변에 중문/일문이 섞이는 현상을 억제합니다. (`<think>` 내부 사고 과정에는 적용되지 않음)
- 완전 차단(`-inf`)이 아닌 소프트 페널티(기본 `-5.0`, 확률 약 $1/148$)이므로 사용자가 명시적으로 한자/일본어를 요청하면 여전히 출력 가능합니다.
- 기동 로그에 `hanja=ON(-5.0)` 또는 `hanja=OFF`로 표시됩니다.

### 7.4 거부 방향 투영 Control Vector (`REFUSAL`, `REFUSAL_SCALE`, `REFUSAL_VECTOR`) (`fcafd3942`, `b6de82d7f`, `3c2046039`)
- 모델 가중치를 재변환하지 않고 추론 시 지정 레이어의 residual stream에서 거부 방향 성분만 직교 투영 제거($h' = h - s(h\cdot v)v$, `cvec-mode=project`)합니다.
- 리포지토리 `data/control-vectors/`에 두 모델용 `.gguf` 벡터가 기본 번들되어 있으며, `docker-compose.yml`에서 모델에 따라 자동 선택됩니다:

| 대상 모델 | 번들 파일 (`data/control-vectors/`) | 자동 적용 레이어 범위 | 기본 `REFUSAL_SCALE` |
| :--- | :--- | :---: | :---: |
| **Qwen3.8-Flash-Next** | `Qwen3.8-Flash-Next-experimental-speed-projection.gguf` (473 KB) | `[4, 44]` | `1.0` |
| **Qwen4-35B-A3B** | `Qwen4-35B-A3B-refusal-projection.unit.gguf` (145 KB) | `[12, 29]` | `1.0` |

- `.env`에 `REFUSAL=ON`만 추가하면 자동 적용되며, 기동 로그에 `refusal=ON(project,scale=1.0,4..44)` 또는 `refusal=ON(project,scale=1.0,12..29)` / `refusal=OFF`로 표시됩니다.

### 7.5 `Qwen4-35B-A3B` (DFlash2) 한국어 `draft_vocab` 패치
- `v0.7.0+`부터 DFlash2도 `mtp/draft_vocab`의 `n_base`를 기본 후보군으로 스코어링(`ef1803b2c`)하므로, `Qwen4-35B-A3B-NVFP4.basalt`에도 동일한 한글 승격 패치를 적용하면 한국어 속도가 크게 개선됩니다:
  ```bash
  sudo python3 tools/patch_ko_draft_vocab.py /mnt2/basalt/models/Qwen4-35B-A3B-NVFP4.basalt --apply \
    --backup-dir /mnt2/basalt/models/draft_vocab_backup_qwen4_nvfp4
  ```
- **실측 효과 (`qwen4-nvfp4-p1`, `n_base` 40,282 → 47,053, 한글 +6,771개)**:
  - 한국어 수락률(`acc`): `31~40%` → **`54%`**, 한국어 디코드: `51.1~57.2 tok/s` → **`69.2~76.9 tok/s` (+30~35%)** (코드/영어 구간은 `90~111+ tok/s`).

### 7.6 `.env` 추가 환경변수 요약

| 환경변수 | 기본값 | 설명 |
| :--- | :---: | :--- |
| `DRAFTER` | `auto` | 드래프터 지정 (`mtp`, `dflash2`, 비우면 자동) |
| `PLE_IO` | `direct` | n-gram PLE 테이블 읽기 모드 (`direct`: NVMe+캐시, `ram`: RAM 상주) |
| `HANJA_FILTER` | `OFF` | `ON` 시 `</think>` 이후 2글자 이상 한자·일본어 가나 소프트 페널티 활성화 |
| `HANJA_PENALTY` | `5.0` | `HANJA_FILTER=ON` 시 감산할 logit 페널티 크기 |
| `REFUSAL` | `OFF` | `ON` 시 모델별 거부 방향 투영 Control Vector 자동 적용 (`Qwen3.8-FN`, `Qwen4-35B-A3B`) |
| `REFUSAL_SCALE` | `1.0` | Control Vector 투영 강도 ($1.0$ = 100% 직교 제거) |
| `REFUSAL_VECTOR` | *(자동)* | 커스텀 `.gguf` 벡터 파일명/경로 지정 시 기본 번들 파일 대신 사용 |

---

## 한방 설치 & 모델 패치 스크립트 (`setup.sh`)

다른 서버에 `basalt-3060X2` 환경을 한 번에 구축하거나, 개별 패치(`mtp`, `draft_vocab`, `mlfix`, `refusal`)만 골라서 적용할 수 있습니다. 필요한 모델·어댑터·원본 텐서는 자동으로 다운로드되며, 이미 패치된 항목은 SHA-256으로 감지해 건너뜁니다(멱등성 보장).

```bash
git clone https://github.com/giocom/basalt-3060X2.git /mnt2/basalt
cd /mnt2/basalt

# 1) 전체 한방 설치 (Docker 빌드 + 모델 자동 다운로드 + MTP-v2 + 한글 draft_vocab + MLfix v3.1 + Refusal 확인 + .env 생성)
./setup.sh           # 또는 ./setup.sh all

# 2) 원하는 항목만 개별/조합 적용
./setup.sh mtp                       # Qwen4 공식 신규 MTP-v2 (e45bb952) 패치
./setup.sh draft_vocab               # 한글 토큰 n_base 승격 패치
./setup.sh mlfix                     # MLfix v3.1 (lm_head LoRA 병합 — Q8_0 / head_i8 자동 판별)
./setup.sh refusal                   # Control Vector 확인/다운로드 및 .env REFUSAL=ON 적용
./setup.sh mtp draft_vocab mlfix     # 여러 항목 조합 실행

# 3) 주요 옵션
./setup.sh --check                                         # 수정 없이 패치 상태만 점검
./setup.sh mlfix --model /mnt2/basalt/models/MY.basalt     # 특정 모델 파일만 지정
./setup.sh all --nvfp4-format new                          # v0.7.1 신형 32GiB 팩으로 다운로드 (기본값 old = 43GiB ~90-100 t/s)
./setup.sh all --models-dir /data/models --hf-token hf_xxx # 경로 및 HF 토큰 지정
```

---

## RTX 3060 (`sm_86`) 업스트림 머지 체크리스트 (`!!!!!!` 방지)

업스트림(`jesdga95/basalt`)은 Blackwell(`sm_120`)을 기준으로 개발되므로, 신규 버전 머지 시 커널 본문에만 `#if __CUDA_ARCH__ >= 900` (또는 `>= 1000`)을 넣고 호출부 가드를 생략한 TMA/INT8/FP8 커널이 추가될 수 있습니다. CUDA 13.x 드라이버에서는 `cuTensorMapEncodeTiled`가 CPU에서 통과한 뒤 `sm_86`에서 빈 커널(`ret;`)이 실행되어 출력이 전부 토큰 0(`!!!!!!`)으로 깨집니다.

### 유지 중인 `sm_86` 호환 가드 목록
| 파일 | 가드 내용 |
| --- | --- |
| `src/kernels/cuda/fp4_cvt.cuh`, `src/kernels/cuda/expert_tile.cuh` | `sm_86` 레지스터 전용 `PRMT` LUT (`e2m1x8_f16x2`) + 분기 없는 E4M3/UE4M3 변환 (`STACK: 16~32 → 0`, 레지스터 12~17개 절감) |
| `src/models/qwen4exp/kernels/dense_tc.cu` | `sm_86`에서 순수 `cp.async` + INT8 Tensor Core(`mma.m16n8k32`, `split1`/`split2`) 경로 활성화 (`one`/`tile`/`pair`/`wide`/`dense_sk` 등 `sm_90+` 전용 경로만 가드) |
| `src/models/qwen4exp/kernels/hc_fused.cu` | `dev_info()`에 `major >= 9` (TMA) 조건 추가 |
| `src/prefill/i8_gemm.cu` | `BASALT_CUDA_CC < 90`에서 `tokens > 8` 프리필 시 `__dp4a` `gemv_segmented` 8토큰 타일링 폴백 |
| `src/models/qwen4exp/prefill/gemm.cu`, `projection.cpp` | `Q8_0 → prefill::q8` (TMA) 경로를 `#if BASALT_CUDA_CC >= 90`으로 가드 (`sm_86`은 기존 FP16 cuBLAS 유지) |
| `src/models/qwen4exp/decode/verify/hc8.cpp`, `mtp/load.cpp`, `qfn_run.cpp`, `prompt_split.cpp` | `BASALT_CUDA_CC < 100`에서 v0.7.1 `hc_fp8`를 로드 시 8비트 `hc8_adopt`로 변환해 기존 `hc8_gr.cu` / `hc_bf16` 경로 사용 |
| `src/kernels/cuda/expert_tile.cuh`, `src/kernels/cuda/moe_tile.cu` | `sm_86`에서 NVFP4 디코드 시 TMA(`expert_tma.cuh`, `sm_90+`) 대신 `cp.async` 16-bit Tensor Core 타일(`layout_gate_up_by_pairs` / `layout_down_by_pairs`) 폴백 |
| `src/models/deepseek41/kernels/attn_index.cu` | Blackwell 전용 MXFP4 `mma16864_mxfp4` / `pack_e2m1x8`에 `__CUDA_ARCH__ >= 1000` 가드 추가 |

### 새 업스트림 머지 후 필수 1줄 점검
```bash
# 신규 커밋에 sm_90+/sm_100+ 전용 커널이나 TMA가 추가됐는지 확인
git diff HEAD~1..HEAD -- 'src/**/*.cu' 'src/**/*.cuh' | grep -E "__CUDA_ARCH__ >= (900|1000|1200)|cuTensorMapEncodeTiled"
```
위 검색에 새 커널이 잡히면 호출부에 `BASALT_CUDA_CC >= 90` (또는 `>= 100`) 폴백 가드를 추가한 뒤 반드시 실제 추론 테스트로 `!!!!!!` 여부를 확인하세요.

---

## 최신 업데이트 & `sm_86` 성능 최적화 벤치마크 (`v0.7.3`, 2026-12-12)

- **업스트림 기준 버전**: [`jesdga95/basalt`](https://github.com/jesdga95/basalt) **`v0.7.3`** (`v0.7.3-12-g56240e428`, 머지 `bee86e185`)
- **최적화 커밋**: `e41e27812` (`perf(sm_86): PRMT register LUT for NVFP4/UE4M3 and enable dense_tc INT8 Tensor Core`)

### 1. 적용한 `sm_86` 커널 최적화
1. **NVFP4 / E4M3 디양자화 `PRMT` 레지스터 LUT & 분기 제거 (`src/kernels/cuda/fp4_cvt.cuh`, `src/kernels/cuda/expert_tile.cuh`)**
   - 기존 `sm_86` 폴백의 `constexpr uint16_t kMag[8]` 배열이 로컬 스택 메모리로 스필되어(`STACK: 16~32`, `ld.local.u16` 8회/워드) L1 대역폭과 레지스터를 낭비하던 문제 해결.
   - E2M1 8개 크기의 FP16 상위 바이트(`0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46`)를 32비트 레지스터 2개에 담아 `__byte_perm` (`PRMT`)으로 직접 변환하고, `ue4m3_f16x2` / `e4m3x4_f16x2`의 `__nv_cvt_fp8_to_halfraw` 분기(`bra` 6회)를 분기 없는 비트 연산으로 교체.
   - **컴파일 결과**: `moe_tile.cu.o` 전 NVFP4 커널 **`STACK: 16~32 → 0`**, 레지스터 **12~17개 절감** (`REG 93~117 → 79~105`), 65,536 전 조합 비트 100% 일치.
2. **Dense 프로젝션 INT8 Tensor Core 활성화 (`src/models/qwen4exp/kernels/dense_tc.cu`)**
   - 기존에는 `#if BASALT_CUDA_CC < 90`으로 전체가 꺼져 모든 `Q6_K`/`Q8_0` Dense 프로젝션이 스칼라 `native_mmvq`로 폴백되던 상태.
   - TMA(`cp.async.bulk`/`mbarrier`)를 쓰지 않는 순수 `sm_80+` 커널(`split1`/`split2`: `cp.async` + `mma.sync.aligned.m16n8k32.s32.s8.s8.s32`, RTX 3060 기준 102 TOPS)만 `sm_86`에서 활성화하고, `sm_90+` 전용 경로(`one`/`tile`/`pair`/`wide`/`dense_sk`)는 가드 유지.
   - **결과**: `fallback: dense_tc projection on native_mmvq` 경고 100% 해소, `REG: 64~80`, `STACK: 0`.
3. **검토 후 미채택 (원복)한 실험**
   - Peer 모드에서 CUDA0(Main GPU)의 NVFP4 전문가도 `expert_tile.cuh`로 전환 테스트했으나, 이미 CUDA0(`dec_moe_vram`)가 CUDA1(Peer)보다 먼저 끝나 대기하는 구조라 GPU 시간 차이가 `-0.04 ms`(오차 범위)에 그쳐 원복.
   - Prefill 경로는 이미 `mmq_nvfp4`가 INT8 Tensor Core(`m16n8k16.s32.s8.s8.s32`, 102 TOPS)로 동작 중이므로 FP16→FP32 HMMA(25.6 TFLOPS) 방식은 미적용.

### 2. 모델별 실측 벤치마크 비교
- **네이티브 CLI 조건**: 동시요청 1, 512토큰 고정 프롬프트, `--gpu all --gpu-mode peer --ple-io direct --drafter mtp --spec 4 --max-new 128` (전 모델 생성 토큰 일치 및 한국어 출력 정상 검증 완료)

| 모델 / 옵션 | 지표 | 원본 (`v0.7.3` 기본) | 1차 (`PRMT`+`UE4M3`) | **2차 (+ `dense_tc` INT8 TC)** | 총 변화 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B-NVFP4-V1**<br>(`--kv int8`, 기본) | **GPU 시간 (`wait for rings`)** | 19.83 ms | 17.92 ms (-9.6%) | **15.93 ms** | **-19.7% (-3.90 ms)** |
| | **Decode (`tg128`)** | 90.36 tok/s | 96.22 tok/s (+6.5%) | **101.55 tok/s** (피크 101.95) | **+12.4% (+11.2 tok/s)** |
| | **Prefill (`pp511`)** | 844.36 tok/s | 845.18 tok/s | **870.08 tok/s** | +3.0% |
| **Qwen4-35B-A3B-NVFP4-V1**<br>(`--kv nvfp4`) | **GPU 시간 (`wait for rings`)** | 18.28 ms | 16.28 ms (-10.9%) | **14.49 ms** | **-20.7% (-3.79 ms)** |
| **Qwen3.8-FN-NVFP4-DQ8**<br>(`--kv int8`) | **Decode (`tg128`)** | 30.53 tok/s | 31.52 tok/s (+3.2%) | **31.96 tok/s** (피크 32.21) | **+4.7% (+1.4 tok/s)** |
| | **Prefill (`pp511`)** | 307.32 tok/s | 315.91 tok/s | **320.88 tok/s** | +4.4% |

- **Docker 라이브 API 검증 (`Qwen4-35B-A3B-UD-Q8_K_XL`, `--kv int8`, `ctx=524288`, `ple-io=ram`)**:
  - 첫 cold 요청 Decode: `54.6 tok/s` (`v0.7.3` 기본) → **`59.0 tok/s` (중간 `live` 피크 `85.2 tok/s`, +8.1%)**

### 3. KV 캐시 선택 요약 (`--kv int8` vs `--kv nvfp4`)
- **`--kv int8` (품질 우선 · 기본 권장)**: FP16 대비 KLD `+0.001` 수준으로 사실상 무손실. 짧은~중간 컨텍스트에서 권장.
- **`--kv nvfp4` (성능 · 장문 VRAM 여유 우선)**: FWHT-256 Hadamard 회전 적용 4비트 KV. 토큰당 KV 용량 **-41%** (`11.8 → 7.0 KB/토큰`), `int8` 대비 Top-1 `-0.23%p` / KLD `+0.006`. 긴 컨텍스트(32K~256K+)나 VRAM이 빡빡한 모델(`Qwen3.8-FN`, `Qwen4-Q8`)에서 GPU 상주 전문가 비중을 유지하는 데 유리.

---

## `sm_86` 커널 퓨전 추가 이식 (`hc_read_ada` / `hc_fused_ada` / `mid_chain_ada`, 2026-12-14)

- **참조 출처**: [`migk153/BasaltFit-Ampere`](https://github.com/migk153/BasaltFit-Ampere) (MIT License, `Basalt-RTX40` 기반 `sm_86`/`sm_89` 커널) 중 `v0.7.3`에 없는 TMA-free 퓨전 커널 3종을 선별 이식.
- **이식 내역**:
  1. **`hc_read_ada.cu`**: Verify 경로의 Hyper-Connection 읽기 3개 커널(`hc8_norm`/`down`/`up`)을 1개 persistent 커널로 퓨전 (`2048`/`2560` 양쪽 모델 대응, `n_tok > 8` 배치 시 `hc8_gr_read_multi` 8토큰 타일링으로 안전 폴백).
  2. **`hc_fused_ada.cu`**: `Qwen3.8-FN` MTP 드래프터의 HC 읽기 + 라우터 + `q8_1` 양자화를 1개 커널로 퓨전.
  3. **`mid_chain_ada.cu` + `gdn_unfused.cuh`**: GDN Recurrence 중간 체인(`q8_1` + `dense_tc` + `ab` + `conv_l2` + `step_norm` + `out`)을 `sm_86`용 1개 persistent 커널로 퓨전 (`mid_chain: device not covered` 경고 해소).
  4. `src/models/qwen4exp/kernels/hc8_gr.cu` (`34f39534d`): `parallel >= 2` (`n_tok > 8`) 시 `MT=8` 단위 자동 타일링 버그 수정 포함.

### 실측 비교 (`--reproducible`, `--gpu all --gpu-mode peer --kv int8 --ple-io direct --drafter mtp --spec 4`)
| 모델 | 지표 | 이식 전 (OFF) | 이식 후 (ON) | 변화 | 비트 일치 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B-NVFP4-V1**<br>(한국어 LRU 코딩 192토큰) | **GPU 시간 (`wait for rings`)** | 13.76 ms/round | **12.86 ms/round** | **-6.6% (-0.91 ms)** | 정상 한국어 코드 |
| | **Decode (`tg192`, 비고정 일반)** | 72.16 tok/s | **78.08 tok/s** | **+8.2%** | — |
| **Qwen3.8-FN-NVFP4-DQ8**<br>(한국어 LRU 코딩 128토큰) | **GPU 시간 (`wait for rings`)** | 22.68 ms/round | **21.51 ms/round** | **-5.2% (-1.17 ms)** | **100% BITWISE MATCH** |
| | **MTP 드래프팅 (`hc_fused_ada`)** | 1.98 ms/round | **1.87 ms/round** | **-5.2%** | — |
| | **Decode (`tg128`)** | 31.41 tok/s | **32.37 tok/s** | **+3.1%** | — |

---

## RTX 3060 12GB 1장 (Single GPU) 실행 지원 및 V2 실측 (2026-12-14)

- `docker-compose.yml`에 `GPUS` 환경변수(기본값 `0,1`) 및 단일 GPU 자동 분기(`GPU_MODE=single` 또는 단일 GPU 지정 시 `gpu-mode` / `gpu-share` / `peer-reserve-mib` 자동 제외)를 추가했습니다.
- **단일 GPU 실행 예시**:
  ```bash
  cp .env-3060x1.example .env-3060x1
  # .env-3060x1에 API_KEY 입력 후
  docker compose --env-file .env-3060x1 up -d
  ```

### 실측 (`serve` 모드, `kv=int8`, `ple-io=direct`, `temperature=0`, `max_tokens=256`, `Qwen4-35B-A3B-NVFP4-V2` + 한글 `draft_vocab` + `MLfix v3.1`)
| 모델 / 구성 | GPU | 영어 파이썬 코딩 | 한국어 파이썬 코딩 | 한국어 일반 대화 | VRAM (GPU 0 / GPU 1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B-NVFP4-V2** (`auto dMTP/DFlash2`, `ctx=131K`) | **1× 3060** | **122.3 t/s** (`acc=75%`) | **122.3 t/s** (`acc=71%`) | **112.5 t/s** (`acc=67%`) | `11.2 GiB` / `1 MiB` |
| **Qwen4-35B-A3B-NVFP4-V2** (`auto dMTP/DFlash2`, `ctx=32K`, 패치 전) | **2× 3060 `peer`** | **145.9 t/s** (`acc=73%`) | 110.5 t/s (`acc=61%`) | 108.9 t/s (`acc=66%`) | 100% VRAM hit |
| **Qwen3.8-FN-NVFP4-DQ8** (`MTP`, `ctx=65K`) | **2× 3060 `peer`** | — | **54.3 t/s** (`acc=78%`) | **49.5 t/s** (`acc=70%`) | `9.8` / `10.7 GiB` |

### 단일 GPU(1× 3060) `MAX_LEN` · `PARALLEL` 튜닝 가이드
- `KV_RESIDENT=0` 설정 시 **`elastic KV`** 로 동작해 짧은 대화에서는 `~0.1 GiB`만 사용하고 나머지 VRAM을 전문가 캐시에 양보하며, 대화가 길어질 때만 탄력적으로 KV를 확장합니다.
- **슬롯 1개 기준 `MAX_LEN`별 최대 KV VRAM 점유 (`Qwen4-35B-A3B`)**:
  | `MAX_LEN` | `KV_CACHE=int8` (품질 우선) | `KV_CACHE=nvfp4` (장문·공간 우선) | 1× 3060 12GB 권장 |
  | :--- | :---: | :---: | :--- |
  | `131072` (128K) | 최대 `~1.5 GiB` | 최대 `~0.9 GiB` | 기본 권장 (속도·여유 최적) |
  | `262144` (256K) | 최대 `~3.0 GiB` | 최대 `~1.8 GiB` | 가능 (`int8`/`nvfp4` 모두 OK, 단문 속도 저하 없음) |
  | `524288` (512K) | 최대 `~6.0 GiB` | 최대 `~3.5 GiB` | `KV_CACHE=nvfp4` 또는 `KV_RESIDENT=32768` 병행 시 가능 |
- **동시요청 (`PARALLEL`)**: 1장에서도 `PARALLEL=2` 이상 정상 기동 가능하나, (1) 최대 KV 상한이 `PARALLEL` 배수로 증가하고, (2) RAM 상주 전문가(53%)에 대한 CPU 미스가 동시 발생해 요청당 속도가 낮아집니다.
- **용도별 추천 조합 (1× 3060)**:
  - **개인 코딩 / 에이전트 1세션 (최고 속도)**: `MAX_LEN=131072`(또는 `262144`), `PARALLEL=1`, `KV_CACHE=int8`
  - **초장문 컨텍스트 (256K~512K)**: `MAX_LEN=524288`, `PARALLEL=1`, `KV_CACHE=nvfp4` (또는 `KV_RESIDENT=32768`)
  - **동시요청 2개 병행**: `MAX_LEN=131072`, `PARALLEL=2`, `KV_CACHE=nvfp4` *(동시요청 속도 유지가 중요하면 2× 3060 `peer` 모드 권장)*

---

## `DeepSeek-V4.1-Flash` STQ-Trellis (`PAIR1`) 구동 및 `AVX-512 VNNI` 가속 (2026-12-15)

- **배경**: `i9-10920X` (Cascade Lake-X)는 `AVX-512F/BW/VL/DQ/VNNI`를 모두 지원하지만 `VBMI`만 없어, 기존 `cpu_avx512_ok()` 체크에서 `stq_pair_avx512.cpp`·`exl3_avx512.cpp`까지 `AVX2`로 폴백되고 있었습니다.
- **최적화**: 두 파일 모두 실제 `VBMI` 명령어가 0개임을 `objdump`로 검증한 뒤, `CMakeLists.txt`에서 `_isa_avx512_vnni_flags`(비-VBMI)로 빌드하고 `exl3_cpu.cpp`를 `cpu_avx512_vnni_ok()`로 분기해 512-bit `vpdpwssd` (336개 ZMM 명령어)를 활성화했습니다.
- **실행 예시** (2× RTX 3060 12GB `split` + 180 GB RAM, 0% SSD 스필):
  ```bash
  cp .env-deepseek41.example .env-deepseek41
  # .env-deepseek41에 API_KEY 입력 후
  docker compose --env-file .env-deepseek41 up -d
  ```

### 실측 비교 (`DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt`, `2× 3060 split`, `--kv fp8 --vision dynamic --draft-experts 32`, `temperature=0`, `max_tokens=256`)
| 워크로드 | 기존 (`AVX2`) | **`AVX-512 VNNI` (`vpdpwssd`)** | 변화 |
| :--- | :---: | :---: | :---: |
| **영어 파이썬 LRU 코딩** | `18.6 t/s` (`pp=3.5s`) | **`20.5 t/s`** (`pp=3.1s`) | **+10.2%** (prefill -11.4%) |
| **한국어 파이썬 LRU 코딩** | `19.2 t/s` (`pp=3.5s`) | **`21.4 t/s`** (`pp=3.0s`) | **+11.5%** (prefill -14.3%) |
| **한국어 일반 대화** | `17.1 t/s` (`pp=3.3s`) | **`18.5 t/s`** (`pp=3.1s`) | **+8.2%** |

### 치명적 버그 수정: `sm_86` DeepSeek-V4.1 `KV_CACHE=fp8` DSA 인덱서 복구 (2026-12-15)
- **원인**: `src/models/deepseek41/kernels/attn_index.cu`에서 `CacheFormat::Fp8` 경로가 Blackwell(`sm_100+`) 전용 `mma16864_mxfp4` 텐서코어 커널(`idx_score_l2_tc_kernel` / `launch_idx_score_tc` / `run_level2_tc`)을 호출하고 있었으며, `sm_86`에서는 해당 PTX가 no-op으로 빠져 **모든 토큰의 DSA 인덱서 점수가 `0.0`**이 되는 버그가 있었습니다. 이로 인해 컨텍스트가 ~2,048토큰을 넘으면(예: 툴 스키마 포함 장문 프롬프트나 긴 `<think>`) 모델이 프롬프트를 잊고 환각/루프에 빠졌습니다.
- **수정**: `idx_score_kernel<bool kFp4p>` 템플릿을 추가해 `BASALT_CUDA_CC < 100` 환경의 `CacheFormat::Fp8`에서 `rows::fp4p_values<8>`로 E2M1 + UE8M0 인덱서 키를 정확히 복원·내적하도록 수정했습니다 (`Level1`/`Level2`/`Full` 및 배치 프리필 모두 적용).
- **검증**: RTX 3060(`sm_86`)에서 DeepSeek-V4.1 공식 패리티 테스트 **14종 전수 통과** (`ds41_attn_index_parity` FP8 `overlap 1.0000 / far-misses 0`, `ds41_prefill_index_parity` `0 / 24,576` 불일치, `ds41_attn_mqa_parity`, `ds41_prefill_attn_parity`, `ds41_cache_rows_parity`, `ds41_dspark_parity`, `stq_pair1_parity` AVX-512 VNNI bit-exact 등).

---

## `GLM-5.3-Flash-Uncensored-NVFP4` 구동 + 비전(`--vision dynamic`) & `EXL3` 지원 (2026-12-15)

- **패치 통합**: `genevera/basalt` (`glm5next-vision-exl3`)의 3개 커밋(`c74ba7217`, `2f9704c5a`, `729a6322b`)을 반영해 `glm5next` 아키텍처의 **CUDA 비전 인코더(`vision.cu`)**, **EXL3 전문가**, **NVFP4 peer GPU 프리필 스케일**을 모두 `sm_86`에 통합했습니다.
- **12GB RTX 3060 전용 수정 (`src/core/expert_tier.cpp`)**: `GLM-5.3-Flash NVFP4` (`170.6 GiB`, `top_k=8`)는 Dense 5.2 GiB + 버퍼 1.6 GiB를 제외하면 12GB 메인 카드에 레이어당 8개 미만(`~6~7개`)의 복사 슬롯만 들어가 기존 `per_layer_ < top_k` 하한에서 기동이 거부되던 문제를, 자동 사이징 시 `per_layer_ >= 1`을 허용하고 오버플로는 피어 GPU·CPU가 처리하도록 개선했습니다.
- **실행 예시** (2× RTX 3060 12GB `peer` + 180 GB RAM, 0% SSD 스필, 비전 ON):
  ```bash
  cp .env-glm53.example .env-glm53
  # .env-glm53에 API_KEY 입력 후
  docker compose --env-file .env-glm53 up -d
  ```

---

## `DeepSeek-V4.1-Flash-1214-UD-IQ1_M` 구동 (`.basalt v3` + `sm_86` BF16/MXFP8 DSpark 지원, 2026-12-16)

- **패치 내역** (`fda47fb52`):
  - **`.basalt` 포맷 v3 리더 백포트**: `upstream/main` (`a51126722`, multi-part `.basalt v3`)을 C++ 엔진(`src/core/model_file.cpp`)과 Python 서버(`tools/model_file.py`)에 통합해 `1214` 릴리즈 포맷을 지원합니다.
  - **`sm_86` BF16/MXFP8 DSpark 드래프터 커널 추가**: `1214` 릴리즈의 DSpark 드래프터(`fc.weight`, BF16/MXFP8) 디코드를 위해 `src/kernels/cuda/mx_mma.cuh`·`native_mmvq_mx.cu` (`__CUDA_ARCH__ >= 800` 호환)를 통합했습니다.
  - **2× RTX 3060 12GB 최적 모드**: `peer` 모드는 Dense(6.4 GiB)+DSpark(2.4 GiB)가 GPU 0(12GB)을 가득 채워 KV 풀 공간이 부족하므로, **`split` 모드** (`layers 0..19` GPU 0 + `20..39 + head` GPU 1)가 최적입니다.
- **실행 예시** (2× RTX 3060 12GB `split` + 160 GB+ RAM, 0% SSD 스필, 비전 ON):
  ```bash
  cp .env-deepseek41-1214.example .env-deepseek41-1214
  # .env-deepseek41-1214에 API_KEY 입력 후
  docker compose --env-file .env-deepseek41-1214 up -d
  ```

### 실측 비교 (`1214-UD-IQ1_M` vs `1017-STQ-FullLoopCoda`, `2× 3060 split`, `--kv fp8 --vision dynamic --draft-experts 32`, `temperature=0`)
| 항목 | `1017-STQ-FullLoopCoda` (`2.14 bpw`) | **`1214-UD-IQ1_M` (`~1.75 bpw`)** | 비고 |
| :--- | :---: | :---: | :--- |
| **디스크 / 로드 크기** | `278.7 GiB` / `145.6 GiB` (`57.0s`) | **`242.1 GiB` / `131.9 GiB` (`53.2s`)** | RAM **-12.9 GiB**, SSD 스필 `0%` |
| **VRAM / RAM 배치** | `cuda0 6.1G` / `cuda1 3.5G` / `RAM 136.0G` | **`cuda0 5.5G` / `cuda1 3.3G` / `RAM 123.1G`** | VRAM 캐시 히트율 `57~81%` |
| **영어 파이썬 LRU (`tg=256`)** | `20.5 t/s` (`pp=3.1s`) | **`22.5 t/s`** (`pp=2.1s`, `acc=87%`, `dl=3.1`) | 디코드 **+9.8%**, 프리필 **-32%** |
| **한국어 파이썬 LRU (`tg=256`)** | `21.4 t/s` (`pp=3.0s`) | **`18.7 t/s`** (`pp=2.2s`, `acc=37%`, `dl=1.8`) | 프리필 **-27%** (`hit=75.9%`) |
| **한국어 일반 대화 (`tg=256`)** | `18.5 t/s` (`pp=3.1s`) | **`19.1 t/s`** (`pp=2.0s`, `acc=51%`, `dl=1.4`) | 디코드 **+3.2%**, 프리필 **-35%** (`hit=81.1%`) |
| **장문 니들 (7.8K~8.6K tok)** | `pp=341 t/s`, `tg=17.7 t/s` | **`pp=637 t/s`**, **`tg=22.2 t/s`** (`acc=92%`, `dl=3.1`) | 프리필 **+86.8%**, JSON 니들 100% 정확 |
| **비전 (`64×64` 빨간 PNG)** | 지원 (`dynamic`) | **통과 (`빨간색입니다.`, `1.29s`, `17.7 t/s`)** | `vision_mode=dynamic` 정상 |
| **BF16 대비 공식 정밀도** | `KLD 0.1518` / `Top-1 88.56%` | `KLD 0.2779` / `Top-1 83.88%` | `1214` 최신 체크포인트 + 초경량 1.75bpw |

---

## PR #1 통합: `sm_86` INT8 TC `i8_gemm` + FP4 프리필 최적화 + `dense_tc_pair` (`@0pavel1`, 2026-12-16)

- **주요 변경** ([PR #1](https://github.com/giocom/basalt-3060X2/pull/1)):
  - `src/prefill/i8_gemm.cu`: `sm_80..sm_89` 스칼라 `__dp4a` 폴백을 `cp.async` + `ldmatrix.x4` + `mma.sync.aligned.m16n8k32.s8` INT8 Tensor Core GEMM으로 교체 (`611.8 ms`, 150+ 케이스 `0 differ`).
  - `src/prefill/moe_fp4.cu`: 레지스터 `PRMT` E2M1 LUT, 4명령 비트정확 `UE4M3→FP16`, `mma_fp4_tile` 외적 호이스팅, `kStages=2` (2-CTA/SM) 적용 — 기존 코드와 **비트 해시 100% 동일**(`H 98c79c69ecbdd54f`, `layer b30346a1a537f9bd`), `18.7~19.5 TFLOP/s` 달성.
  - `src/models/qwen4exp/kernels/dense_tc.cu`, `dense_sk_q8.cu`: `sm_80..sm_89` `cp.async` 기반 `dense_tc_pair` 및 wide-window `dense_sk`/`dense_sk_q8` 활성화 (`dense_tc_parity --pair-only` 47/47 PASS).
  - `tools/patch_ru_draft_vocab.py`: 키릴 문자(러시아어) 18,580토큰 `mtp/draft_vocab` 패치 도구 추가.

### 실측 비교 (`Qwen4-35B-A3B-NVFP4-V2.basalt`, `2× RTX 3060 12GB peer`, `--kv int8 --max-context 131072`, `basalt-bench -p 16384 -t conv,struct,prose --seed 7 -r 2`)
| 항목 | 적용 전 (`sm86-rtx3060`) | **PR #1 적용 후** | 변화 |
| :--- | :---: | :---: | :---: |
| **`pp16384` (16,676 tok)** | `880 t/s` | **`3,308 ± 456 t/s`** (warm **`3,631 t/s`**) | **3.76× 가속 (+276%, warm 4.13×)** |
| **`tg conv`** | `115 t/s` | **`116 ± 7 t/s`** (`acc 68.6%`, `dl 2.39`) | +0.9% |
| **`tg struct`** | `234 t/s` | **`230 ± 2 t/s`** (`acc 94.5%`, `dl 6.85`) | 동등 |
| **`tg prose`** | `94 t/s` | **`95 ± 2 t/s`** (`acc 60.8%`, `dl 1.69`) | +1.1% |

---

## `DeepSeek-V4.1-Flash` `sm_86` + `i9-10920X` 3단계 최적화 (2026-12-16)

1. **CPU `IQ1_M` / i-quant 512-bit `AVX-512` 해제 (`src/kernels/cpu/iq_avx512.cpp`, `native_expert.cpp`, `expert_layout.cpp`, `CMakeLists.txt`)**:
   - `iq_avx512.cpp` 내 유일한 VBMI 명령어(`scales4_u8`의 `_mm512_permutexvar_epi8`)를 AVX-512BW `_mm512_shuffle_epi8`로 교체(`objdump` 기준 VBMI 0개, ZMM 9,966개, `vpdpbusd`/`vpdpwssd` 1,245개).
   - `iq_avx512_test`: 전수 비트 일치 PASS (`IQ1_M nt=6` **2.94×**, `Q8_K` 양자화 **5.86×**).
2. **DSA 인덱서 `sm_86` FP16 Tensor Core 가속 (`src/models/deepseek41/kernels/attn_index.cu`)**:
   - `CacheFormat::Fp8` 인덱서(`idx_score_tc_kernel`, `idx_score_l2_tc_kernel`)에 `PRMT` E2M1→FP16 + `mma.sync.aligned.m16n8k16.f32.f16` + UE8M0 FP32 스케일 결합 + `sm_86` 스필 방지 `__launch_bounds__`를 구현.
   - `ds41_attn_index_parity` & `ds41_prefill_index_parity` 전수 PASS (`0 / 24,576` 불일치, `overlap 1.0000`).
   - 98K 컨텍스트(`n=98304`, `T=6`) 기준: `Level2` **4.29×** (`880 → 205 us`), `Full` **2.64×** (`1,164 → 441 us`), `Level1` **2.47×** (`1,193 → 484 us`), `indexer_select_batch T=1024` `-1.39 ms/레이어`.
3. **DSpark / Shared FFN `MXFP8` `gate+up` 페어 퓨전 + `DRAFT_EXPERTS` 실측 (`dspark.cpp`, `ops_kernels.cpp`)**:
   - `dspark/gguf`의 `MXFP8`(`type 46`) `sh_gate`/`sh_up`을 `native_mxfp8_mmvq_pair` 단일 커널로 통합 (`ds41_dspark_parity` PASSED).
   - `DRAFT_EXPERTS=64`는 12GB GPU 0의 탄력적 KV 풀 공간을 소진(`0 MiB free`)하므로 **`DRAFT_EXPERTS=32`**가 최적임을 실측 확정.

### 종합 실측 비교 (`DeepSeek-V4.1-Flash-1214-UD-IQ1_M`, `2× RTX 3060 split`, `DRAFT_EXPERTS=32`, `temperature=0`)
| 워크로드 | 최적화 전 | **1~3단계 적용 후** | 변화 |
| :--- | :---: | :---: | :---: |
| **영어 파이썬 LRU (`tg=256`)** | `22.5 t/s` (`14.33s`) | **`25.4 t/s`** (`13.04s`, `dl=3.3`) | **+12.9%** |
| **한국어 파이썬 LRU (`tg=256`)** | `18.7 t/s` (`16.03s`) | **`24.0 t/s`** (`12.95s`, `dl=2.7`) | **+28.3%** |
| **한국어 일반 대화 (`tg=256`)** | `19.1 t/s` (`15.57s`) | **`19.6 t/s`** (`15.15s`, `hit=80.7%`) | **+2.6%** |
| **장문 7.8K 니들 (`tg=108`)** | `22.2 t/s` (`pp=637 t/s`) | **`22.7~24.0 t/s`** (`pp=636 t/s`, JSON 100%) | **+2.3~8.1%** (98K DSA 2.5~4.3×↑) |

---

## `DeepSeek-V4.1-Flash` 추가 최적화: `INT8 TC` DSA 인덱서 + 무손실 `BF16` 라우터 압축 (2026-12-16)

1. **DSA 인덱서 `FP16 TC → INT8 Tensor Core` 업그레이드 (`src/models/deepseek41/kernels/attn_index.cu`)**:
   - E2M1 값(`×2 → [-12, +12]` 정확한 `int8`)을 `PRMT + LOP3` 4명령으로 디코드해 **`mma.sync.aligned.m16n8k32.s8`** (RTX 3060 102 TOPS, `K=32`당 MMA 2회→1회, 레지스터 절반)로 연산하고 `0.25f * sa * sb`를 결합해 100% 비트 일치 가속.
   - `ds41_attn_index_parity` & `ds41_prefill_index_parity` 전수 PASS (`0 / 24,576` 불일치):
     - 98K(`n=98304`, `T=6`): `Level2` `880 → 205.3 (FP16) → 197.8 us` (**4.45×**), `Full` `1,164 → 440.5 → 409.2 us` (**2.85×**), `Level1` `1,193 → 483.8 → 452.5 us` (**2.64×**).
     - `indexer_select_batch Level1 T=1024`: `8,180 → 6,790 → 6,586 us` (**-1.59 ms/레이어**).
2. **무손실 라우터 `F32 → BF16` 압축 (`model.hpp`, `model.cpp`, `session.cpp`, `prefill.cpp`, `router_parity.cpp`)**:
   - 로드 시 40개 `ffn_gate_inp.weight` 행렬의 하위 16비트가 모두 0(원본 BF16)인지 전수 검사해 무손실인 경우 `Conv::Bf16High`로 BF16(`type 30`) 저장, 기존 `type 30` 라우터의 불필요한 F32 확장도 제거(**VRAM `150 MiB` 절약 = RTX 3060 카드당 `75 MiB` 확보**).
   - `session.cpp`/`prefill.cpp`에서 `router_bf16` / `bf16_rows_dot` 디스패치 (`ds41_router_parity` **bitwise identical** PASS):
     - `router T=1`: `28.87 → 18.77 us` (**1.54×**), `T=4`: `35.28 → 23.93 us` (**1.47×**), `T=6`: `40.92 → 30.71 us` (**1.33×**), 프리필 `T=1024`: `866.05 → 606.99 us` (**1.43×**).

---

## `DeepSeek-V4.1-Flash-1214-OpenUncensored-UD-IQ2_XXS` 구동 및 실측 (2026-12-16)

- **모델**: `jamessmhong/DeepSeek-V4.1-Flash-1214-OpenUncensored-Basalt` (`288.86 GiB`, Unsloth `UD-IQ2_XXS` + `Q5_K` Engram + `Q8_0` DSpark + `BF16` Vision + `62`개 OpenUncensored `Q8_0` 잔차 프로젝션).
- **엔진/컴포즈 개선**:
  - 로드 시 **`routers: 40/40 stored as lossless BF16 (saved 150.0 MiB VRAM)`** 자동 적용.
  - `docker-compose.yml`: DeepSeek-V4.1은 프리필 청크+마진을 내부 예약하므로 Qwen4용 `--vram-reserve-mib 700`을 제거(모델 기본값 `0 MiB`)해 12GB GPU 0의 탄력적 KV 풀 고갈을 방지하고 GPU 전문가 슬롯을 추가 확보 (`GPU 0: 18→22개`, `GPU 1: 29→32개`).
- **실행 예시** (`2× RTX 3060 12GB split` + `182 GiB RAM`, 0% SSD 스필):
  ```bash
  cp .env-deepseek41-1214-iq2.example .env-deepseek41-1214-iq2
  # .env-deepseek41-1214-iq2에 API_KEY 입력 후
  docker compose --env-file .env-deepseek41-1214-iq2 up -d
  ```

### 실측 비교 (`1214-OpenUncensored-UD-IQ2_XXS` vs `1214-UD-IQ1_M`, `2× 3060 split`, `--kv fp8 --vision dynamic --draft-experts 32`, `temperature=0`)
| 항목 | `1214-UD-IQ1_M` (`242.1 GiB`) | **`1214-OpenUncensored-UD-IQ2_XXS` (`288.9 GiB`)** | 비고 |
| :--- | :---: | :---: | :--- |
| **로드 크기 / 시간** | `131.9 GiB` (`52.7s`, RAM `123.1G`) | **`155.6 GiB` (`63.2s`, RAM `146.1G`)** | 둘 다 **0% SSD 스필**, BF16 라우터 `150 MiB` 절약 |
| **영어 파이썬 LRU (`tg=256`)** | `25.4 t/s` (`dl=3.3`) | **`22.9 t/s`** (`dl=3.4`, `hit=57.4%`) | `typing` 포함 깔끔한 구현 |
| **한국어 파이썬 LRU (`tg=256`)** | `24.0 t/s` (`dl=2.7`) | **`21.4 t/s`** (`dl=2.7`, `hit=62.6%`) | 한국어 주석·구조 정상 |
| **한국어 일반 대화 (`tg=256`)** | `19.6 t/s` (`hit=80.7%`) | **`19.2 t/s`** (`hit=78.2%`) | 거의 동등 |
| **장문 7.8K 니들 (`pp=7,808`)** | `pp=636 t/s`, `tg=22.7~24.0 t/s` | **`pp=605 t/s`**, **`tg=21.0 t/s`** (`dl=3.1`) | JSON 니들 100% 정확 추출 |
| **비전 (`64×64` 빨간 PNG)** | `17.7 t/s` (`1.29s`) | **`20.6 t/s`** (`1.43s`, `#FF0000` 빨간색 인식) | `vision_mode=dynamic` 정상 |

---

## `jesdga95/basalt v0.8.0` 업스트림 업그레이드 및 검증 (2026-12-16)

- **업스트림 베이스 업그레이드**: `v0.7.3` → 공식 **`v0.8.0`** (`bb70ebecd`)으로 업그레이드하면서 기존 `sm_86` / Cascade Lake-X 최적화(PR #1 `i8_gemm`+`moe_fp4`+`dense_tc_pair`, `hc_fused_ada`/`hc_read_ada`/`mid_chain_ada`, DeepSeek-V4.1 `sm_86` INT8 TC DSA 인덱서, 무손실 BF16 라우터, non-VBMI AVX-512 `IQ1_M`/`STQ`/`EXL3`, GLM-5.3 비전/12GB 티어, `uv` 기반 Dockerfile)를 전부 이식했습니다.
- **`v0.8.0` 주요 신규 기능**: 분할 팩(`.basalt` v3) 정식 지원, DeepSeek-V4.1 레이어별 가중 GPU 엑스퍼트 배치·비축출 단일 미스 패치(#2422)·PeerShare 프리필(#2746), `--kv-pool full|N`, `--gpu-plan`, `--max-loaded-models N`, OpenAPI 3.1(`/openapi.json`, `/docs`), 웹 콘솔 한국어 UI(#2515) 및 Stats 탭, `basalt doctor` / `basalt config check`.
- **패리티 테스트 (6/6 PASS)**: `iq_avx512_test`, `ds41_attn_index_parity`, `ds41_prefill_index_parity`, `ds41_router_parity`, `ds41_dspark_parity`, `dense_tc_parity` 전수 비트 일치 통과.

### `v0.8.0` 실측 벤치마크 (`basalt:sm86`, `2× RTX 3060 12GB`)
| 모델 / 구성 | 항목 | `v0.7.3` 풀 최적화 | **`v0.8.0` 풀 최적화** | 비고 |
| :--- | :--- | :---: | :---: | :--- |
| **`DeepSeek-V4.1-Flash-1214-UD-IQ1_M`** (`2× 3060 split`, `kv=fp8`, `draft-experts=32`, `temp=0`) | 로딩 시간 | `60.4s` | **`53.9s ~ 54.3s`** | 0% SSD 스필, GPU0 `27~38` / GPU1 `34~47` 레이어 가중 배치 |
| ″ | 영문 코딩 LRU (`tg=256`) | `24.7 t/s` (`pp 2.2s`) | **`25.1 t/s`** (`pp 1.8s`, `acc 92%`) | 실사용 장문 생성 `28.6~29.3 t/s` 관측 |
| ″ | 한국어 코딩 LRU (`tg=256`) | `24.0 t/s` (`pp 2.1s`) | **`23.1 t/s`** (`pp 1.8s`) | TTFT `-0.3s` 단축 |
| ″ | 한국어 일반 대화 (`tg=256`) | `19.2 t/s` (`hit 79.5%`) | **`19.1 t/s`** (`hit 81.8%`) | 캐시 히트율 `+2.3%p` |
| ″ | 7.6K 장문 니들 (`pp=7,615`) | `pp 628 t/s` (`12.5s`) | **`pp 670 t/s` (`11.4s`)** | 프리필 **+6.7%**, JSON 정확 추출 |
| ″ | 비전 (`64×64` 빨강 PNG) | `19.4 t/s` (`hit 66.8%`) | **`22.5 t/s`** (`hit 74.8%`) | **+16.0%** |
| **`Qwen4-35B-A3B-NVFP4-V2`** (단일 RTX 3060 `.env-3060x1`, `kv=int8`, `ple-io=ram`) | 로딩 / 단문 디코드 | `20.9s` / `~90 t/s` | **`18.2s` / `103.5 t/s`** | `acc=73%`, `dl=3.6`, `ttft=0.3s` |
| ″ | 30.4K 장문 프리필 (`pp=30,387`) | — | **`3,536 t/s`** (`8.6s`) | PR #1 `sm_86` `i8_gemm`+`moe_fp4` 가속 정상 |

### PR #2 (`@0pavel1`) `sm_86` 디코드 최적화 반영 및 실측 (2026-12-17)
- **내용**:
  1. `expert_tile.cuh` / `moe_tile.cu`: NVFP4 `CHUNK=256` (`16B cp.async.cg`) 및 `LSmallGu` 2-CTA 점유율(`ROWS=128, NS=2`, `45 KB SMEM`, `217 → 331 GB/s`).
  2. `verify.hpp` / `execution.cpp` / `lifecycle.cpp`: `ple_early` NVMe `gather_batch` 백그라운드 I/O 스레드 중첩 + 에러 경로(`release_from`, `commit_early`) 명시적 `ple_async_join` 보강.
  3. `nvfp4_avx2_rows.inc`: AVX-2 YMM 스필 제거 및 `kAbsFp4` LUT 적용.
- **패리티 검증**: `moe_ffn_parity` (`ok`), `peer_tile_parity` (`all ok`), `nvfp4_cpu_rows_test` (`22/22 + native PASS`).
- **실측 비교 (`Qwen4-35B-A3B-NVFP4-V2`, 단일 RTX 3060, `--kv int8 --ple-io ram --max-context 16384 --seed 42`)**:
  - `tg conv`: `105.9 → 111.4 t/s` (**+5.2%**)
  - `tg struct` (7,230 tok): `218.6 → 225.7 t/s` (**+3.2%**)
  - `tg prose` (1,200 tok): `91.4 → 92.8 t/s` (**+1.5%**)
  - `pp4096`: `3,264 → 3,269 t/s`

### DeepSeek-V4.1 CPU AVX-512 (`vpgatherdq` + 멀티행 `NT=1`) 무손실 가속 (2026-12-17)
- **배경 (`perf` 실측)**: 2× RTX 3060 `split` + i9-10920X 환경에서 `expert_tier_lookup`이 공유 토큰 수(`nt >= 2`)가 많은 미스를 PCIe로 우선 전송하면서, CPU 오프로드 활성 연산의 **98% 이상이 단일 토큰(`NT == 1`)**으로 집중됨. 기존 `iq_avx512.cpp`의 8회 스칼라 테이블 로드(GPR 스필·Port-5 셔플 병목)와 `down_proj` `nt == 1`의 `ggml` AVX2 폴백(`16.3%`) 때문에 67.3 GB/s DDR4 환경에서 실효 `12~24 GB/s`에 머무르던 문제를 해소.
- **변경 파일**:
  1. `src/kernels/cpu/iq_avx512.cpp`:
     - `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S` 그리드 조회를 스칼라 `_mm512_set_epi64` → **하드웨어 `_mm512_i32gather_epi64`(`vpgatherdq`)**로 전환(비-VBMI 순수 AVX-512BW + VNNI).
     - `vpshufb` 1-명령 스케일 브로드캐스트, `IQ2_XS` 무-`pext`/`pdep` 부호 추출, `IQ1_S` 전 토큰 `vpdpbusd` 통합.
     - **`NT == 1` 전용 멀티행(`R=2`/`R=4`) 커널(`iq1s_nt1_multi`, `iq2_nt1_multi`)** 추가: 활성화 블록(`qs`, `bsums`, `d`)을 2~4개 출력 행이 공유.
  2. `src/kernels/cpu/native_expert.cpp`:
     - `down_proj` 및 `gu_proj`의 `nt == 1` 경로에서 `IQ2_XXS`, `IQ2_XS`, `IQ2_S`가 `ggml` AVX2 폴백 대신 새 AVX-512 멀티행 커널을 타도록 활성화.
- **패리티 및 마이크로벤치마크 (`i9-10920X`, 11스레드, 100% 비트 일치)**:
  - `./build/iq_avx512_test`: **PASS** (고정 해시 5종 동일, `exact AVX-512 IQ gu/down rows & Q8_K quant_h: bit-exact ok`).
  - 커널별 중앙값 가속(`bit_diff=0/256`): `IQ1_S` **1.62~1.66×**, `IQ2_XXS` **1.25~1.31×**, `IQ2_XS` **1.42~2.07×**, `IQ2_S` **1.67~1.70×**.
- **실기 A/B 비교 (`DeepSeek-V4.1-Flash-1214-UD-IQ1_M`, `2× RTX 3060 split`, `--kv fp8 --max-context 262144 --draft-experts 32 --ple-io direct`, `512 tok`)**:
  - **Greedy (`temperature=0`)**: Verify **`168.52 → 137.79 ms/window` (-18.2%, 1.22×)**, 전체 **`21.70 → 29.52 t/s` (+36.0%)**, VRAM 적중률 `55.4/45.1% → 60.1/48.6%`, PCIe 버스 복사 `14.0/20.9% → 10.0/15.1%`.
  - **Sampled (`seed=42`, `temp=1.0`)**: Verify **`168.16 → 147.27 ms/window` (-12.4%, 1.14×)**, 전체 **`26.22 → 28.28 t/s`** (동일 수락률 기준 ~29.7 t/s).
  - **런타임 설정 검증**: `--draft-experts 32` + GPU 0 기본 배치 + `kAdmitMargin=2`가 `--draft-experts 64`(`157~160 ms`), `--diag-drafter-gpu 1`(`145.7 ms`), `kAdmitMargin=4`(`144.1 ms`) 대비 가장 낮은 verify 지연과 최고 VRAM 적중률을 기록해 기본값 유지 확정.

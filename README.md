# Qwen4 on two GX10s · KStep C16

두 대의 ASUS GX10을 텐서 병렬로 묶어 Qwen4-35B-A3B를 `dgx-local`이라는 이름으로 서빙하는 실험 레시피입니다. 한국어·영어·Python·TypeScript 혼합 요청에 맞춰 DFlash2의 검증 길이와 도구 호출 처리를 조정했습니다.

**Two NVIDIA GB10 nodes, one OpenAI-compatible endpoint.** This release contains the local builder, edit plans, gateway, configuration and anonymized measurements for KStep S52.0.KShort with g4.R.CFMAP. Bring your own licensed runtime and weights. Start with [setup](#setup) and [source credits](THIRD_PARTY.md).

| 항목 | 운영 기준 |
|---|---|
| 하드웨어 | ASUS GX10 2대, 각 NVIDIA GB10 1개, 전용 RoCE 연결, TP=2 |
| 모델 | RadixArk NVFP4 기반 + Alssndr0 `weights-1` 혼합 정밀도 가중치 |
| 추측 디코딩 | karwin7664 KO DFlash2 B16, LangFix v4, KCross, 7세션 S52, KShort |
| 런타임 | myllmbox v1.4 vLLM, Humming W13 대기 순서 수정, Krepair, QSA 512행 정렬 |
| 컨텍스트 | 요청당 입력과 생성 합계 최대 262,144토큰. 메모리 사용률 0.80에서 KV 자동 할당 |
| 프리픽스 캐시 | 두 랭크 모두 기본 활성화. 일치 단위 64토큰, KV 블록 1,344토큰 |
| 기본 출력 | 131,072토큰. 명시한 짧은 상한 유지. 일반·도구 요청 각 5,400초 |
| 동시성 | 엔진에서 동시에 처리할 시퀀스 최대 16개. 초과 요청은 대기할 수 있음 |
| 접속 | 0번 노드의 `http://127.0.0.1:8000/v1`, 모델 `dgx-local` |

## 반복 생성 복구

[도구 422 사유별 복구, 조회 재호출 및 C8·C16 실측](docs/recovery.md). 일반 요청과 도구 요청에 재시도를 최대 두 번 적용합니다. 실패한 응답이 노출되지 않도록 검증 후 전달하므로 첫 표시가 늦어질 수 있습니다.

## 256K 경계 수정

이전 구성에서는 누적 260,731토큰에서 8토큰을 검증할 때 GPU 워커의 196칸 테이블에 197번째 블록을 추가하려다 엔진이 종료됐습니다. 이제 스케줄러와 워커가 모델 길이와 블록 크기로 같은 행 폭을 계산합니다. 262,144토큰을 1,344토큰 단위로 나눈 196칸에 응답 재사용용 상태 2칸을 더해 **198칸**을 확보합니다. 추론 토큰을 포함한 입력과 생성의 합계 상한은 그대로 262,144토큰입니다.

기존 설치를 갱신하려면 유휴 시점에 두 랭크를 중지하고 각 노드에서 기존 `prepared` 디렉터리를 별도로 보관하세요. 두 노드에서 같은 커밋으로 [준비와 검사](#setup)를 다시 실행한 후 기동하세요. 가중치는 그대로 사용할 수 있습니다.

## 측정 범위

[256K 경계 검증 기록](BENCHMARKS.md#gdn-경계-검증)은 198칸 수정본으로 요청을 한 건씩 보낸 결과입니다. 아래 속도·도구 벤치는 이 수정 전의 기록입니다.

프리픽스 캐시를 켠 장문 대화 실측에서 새 턴을 추가한 C16의 첫 토큰 대기 시간 중앙값은 9.34초에서 1.36초로 줄었습니다. 짧은 입력의 혼합 C16에서는 적중이 없었습니다. [캐시 비교와 적용 범위](BENCHMARKS.md#프리픽스-캐시-비교)를 확인하세요.

캐시 활성화 전 128K 출력 설정에서 35,290토큰을 한 번에 생성했고 C16 혼합 요청 16건 모두 `stop`으로 끝났습니다. TypeScript 한 건에 반복 경보가 있었습니다. [장문 및 C16 재검증](BENCHMARKS.md#128k-출력-한도-변경-후-재검증)에서 조건과 한계를 확인하세요.

초기 8K 출력 벤치의 혼합 C8 네 묶음에서 **32/32건이 정상 종료하고 요청부터 종료까지 각각 55 tok/s를 넘었습니다.** 최저 56.02, 평균 63.56 tok/s였습니다. C16 평균은 50.11, 최저는 35.08 tok/s입니다. 109문항 모의 도구 평가 네 번의 원점수는 218점 만점에 218·217·218·218점입니다. [측정 조건, 실패 사례와 CSV](BENCHMARKS.md)를 함께 확인하세요.

> [!WARNING]
> C32 별도 시험에서 두 번째 노드에 CUDA 메모리 접근 오류와 Xid 31이 발생했습니다. 이 릴리스는 C16으로 제한합니다. 256K 길이의 요청 16개를 한꺼번에 채우는 시험은 수행하지 않았습니다. C16은 동시 처리 상한이며 개별 속도를 보장하지 않습니다.

## Setup

### 1. 두 노드에서 준비

Linux aarch64, Python 3.10 이상, Git, curl, NVIDIA 드라이버와 NVIDIA Container Toolkit을 갖춘 Docker, RoCE 장치가 필요합니다. 로그인 사용자는 일반 사용자로 Docker를 실행할 수 있어야 합니다. 모델과 보조 파일만 각 노드에 약 66.2 GB가 필요합니다. 이미지, 빌드, 캐시 용량은 별도입니다.

```bash
git clone https://github.com/plainOldCode/qwen4-gx10-kstep.git
cd qwen4-gx10-kstep
python3 -B -m unittest discover -s tests
python3 -B verify_results.py
```

위 두 검사는 네트워크와 GPU를 사용하지 않습니다. 원저자의 [이용 조건과 출처](THIRD_PARTY.md), [고정 버전](config/engine.json), [다운로드 목록](config/weights.json)을 먼저 검토하세요. 런타임은 `--trust-remote-code`를 사용합니다. 신뢰하는 입력만 사용하고 전용 데이터 디렉터리에 다른 소스나 가중치를 섞지 마세요.

```bash
export KSTEP_DATA="$HOME/kstep-data"
docker pull myllmbox/qwen4-35b-a3b-vllm:v1.4
docker image inspect myllmbox/qwen4-35b-a3b-vllm:v1.4 --format '{{.Id}}'
python3 -B kstep.py fetch
python3 -B kstep.py prepare
python3 -B verify_gdn.py
python3 -B kstep.py preflight
```

- 새 터미널에서도 같은 `KSTEP_DATA`를 지정하세요. 생략하면 저장소 아래 `.local`을 사용합니다.
- `fetch`는 Alssndr0의 고정 커밋과 외부 파일을 받아 SHA-256을 검사합니다. 이미 있는 파일도 확인합니다. LangFix v4 파일은 원본 경로의 내용이 바뀌면 검사가 실패합니다.
- `prepare`는 로컬 Docker **이미지 구성 ID**를 확인합니다. 레지스트리 매니페스트 다이제스트와 다릅니다. 태그가 바뀌어 해당 ID가 없으면 호환되는 이미지 사본이 필요합니다. 검사 값을 임의로 바꾸지 마세요.
- 원본 파일은 읽기 전용으로 마운트합니다. 빌드 컨테이너는 네트워크와 GPU를 사용하지 않습니다. [조립 계획](overlay/manifest.json)에 따라 파일 45개를 만들고, QSA 라이브러리 두 개와 어휘·문자 분류표를 생성합니다. 기존 `prepared`를 덮어쓰지 않습니다. 입력 변경 시 기존 결과를 별도 보관한 뒤 재빌드하세요.
- `verify_gdn.py`는 준비한 엔진을 GPU와 네트워크가 없는 컨테이너에서 불러옵니다. 260,731토큰부터 262,144토큰까지 블록 추가 경로를 검사합니다. 마지막 `PASS`와 종료 코드 0을 확인하세요.
- `preflight`는 게이트웨이 모의 테스트입니다. GPU 통신이나 모델 생성을 검증하려면 아래 두 랭크가 모두 기동해야 합니다.

### 2. 각 호스트의 통신 장치 지정

`ip -br address`, `rdma link`, `ls /dev/infiniband`, `show_gids` 등으로 사설 인터페이스와 RoCE GID를 확인합니다. 다음은 예시입니다. 두 노드에서 `KSTEP_MASTER`만 같은 0번 노드 주소로 두고 나머지는 장비에 맞게 설정하세요.

```bash
export KSTEP_MASTER=10.20.30.1
export KSTEP_IP=10.20.30.1   # rank 1 예시 10.20.30.2
export KSTEP_IFACE=fabric0
export KSTEP_HCA=mlx5_0:1,mlx5_1:1
export KSTEP_GID_INDEX=3
export KSTEP_RDMA=uverbs0,uverbs1,rdma_cm
export KSTEP_CPUS=5-9,15-19
```

런타임은 호스트 네트워크를 사용합니다. 두 장비 사이에 신뢰할 수 있는 전용 망을 두고 분산 통신 포트와 백엔드를 외부에 노출하지 마세요. 마스터 포트는 29999이며 분산 작업이 추가 포트를 사용할 수 있습니다. [vLLM 보안 안내](https://docs.vllm.ai/en/latest/usage/security/)도 확인하세요. 실행기는 방화벽, Tailscale, 인증 설정 또는 기존 서비스를 변경하지 않습니다.

### 3. 순서 확인 후 기동

두 장비 모두 GPU와 메모리가 비어 있고 필요한 포트가 사용 가능한지 확인합니다. `plan`은 캐시 경로를 준비하고 실행할 명령을 출력합니다. 출력에는 장비의 사설 설정이 들어갑니다. `serve`는 각 장비에서 거의 동시에 시작하고 터미널을 유지하세요.

```bash
# Host 0
python3 -B kstep.py plan --rank 0
python3 -B kstep.py serve --rank 0
```

```bash
# Host 1
python3 -B kstep.py plan --rank 1
python3 -B kstep.py serve --rank 1
```

0번 노드에서 백엔드가 준비되면 별도 터미널로 게이트웨이를 시작합니다. 첫 기동에서는 커널 컴파일과 그래프 캡처에 시간이 걸립니다.

```bash
curl -fsS http://127.0.0.1:18059/v1/models
python3 -B kstep.py api
```

### 4. 요청 확인

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dgx-local","messages":[{"role":"user","content":"가을 하늘을 한 문장으로 묘사해 주세요."}],"temperature":0,"seed":42,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"high"},"vllm_xargs":{"gx_ko":1}}'
```

게이트웨이는 로컬 전용이며 사용자 인증을 제공하지 않습니다. 원격 접속은 접근 제어와 TLS를 적용한 사설 프록시를 통해 구성하세요. 중지할 때는 새 요청을 막고 활성 요청이 끝나면 0번에서 `docker stop kstep-c16-api`, 이후 각 노드에서 해당 `kstep-c16-r0` 또는 `kstep-c16-r1`을 중지하세요. 자동 재시작은 설정하지 않습니다.

### 5. 프리픽스 캐시 확인

0번 노드에서 게이트웨이가 준비된 뒤 실행하세요. 이 검사는 로컬 게이트웨이에 약 12K 입력을 두 번 보내며 각 응답을 48토큰으로 제한합니다.

```bash
python3 -B verify_prefix_cache.py
```

검사기는 컨텍스트, 동시성, 기본 출력, 일반·도구 시간 제한을 확인한 뒤 두 번째 응답의 `usage.prompt_tokens_details.cached_tokens`가 0보다 큰지 확인합니다. `elapsed_s`는 전체 응답 시간입니다. 캐시에 같은 입력이 이미 있으면 첫 번째 요청도 적중할 수 있습니다. 부하가 높을 때는 캐시가 밀려날 수 있으므로 유휴 상태에서 비교하세요.

기존 설치를 업데이트할 때는 두 노드 모두 같은 리비전을 사용하세요. 활성 요청이 끝난 뒤 게이트웨이와 두 랭크를 중지하고 [기동 순서](#3-순서-확인-후-기동)에 따라 두 엔진과 게이트웨이를 다시 시작합니다. 이번 변경은 엔진 실행 옵션에 적용됩니다. 이전 128K 출력판과 동일한 입력 파일 및 빌드 결과가 검증을 통과하면 그대로 사용할 수 있습니다.

대화 기록과 시스템 지침을 유지하고 새 내용을 뒤에 붙이면 이전 토큰을 재사용하기 좋습니다. 캐시는 256K 컨텍스트를 늘리지 않습니다. 입력 구성이 자주 바뀌거나 짧은 경우에는 적중이 없을 수 있습니다.

## Hermes 연동

[로컬 전용 설정](examples/hermes-local.yaml)은 본문과 요약을 모두 같은 KStep에 보냅니다. [Luna 연동 설정](examples/hermes-luna.yaml)은 본문은 로컬에서 처리하고 요약 대상 대화와 도구 기록을 외부 GPT-6 Luna로 전송합니다. 두 예시 모두 압축 기준은 200,000토큰이고 본문 요청의 출력 한도는 32,768토큰입니다. 서버 기본값은 유지합니다.

[새 프로필 설정과 주의사항](docs/HERMES.md) · [17턴 자동 압축과 장문 C8·C16 비교](BENCHMARKS.md#hermes-200k)

## 출력 한도와 시간 제한

세션당 전체 컨텍스트는 262,144토큰입니다. 기본 출력 한도는 131,072토큰이며 추론 토큰도 포함합니다. 실제 생성 가능한 길이는 입력에 따라 더 짧아질 수 있습니다. 128K 전체를 출력하려면 시스템 지침, 대화, 도구 정의, 이미지 등 입력을 모두 합쳐 128K 이내로 유지하세요.

| 클라이언트 요청 | 게이트웨이 처리 |
|---|---|
| 출력 한도 생략 또는 null | 131,072토큰을 적용합니다. |
| Chat Completions | `max_tokens` 또는 `max_completion_tokens`를 받습니다. |
| Responses, Completions | 각각 `max_output_tokens`, `max_tokens`를 엔진에 전달합니다. |
| 여러 한도 동시 지정 | 양의 정수 중 가장 작은 값을 사용합니다. 0, 음수, 불리언, 비정수, 전체 컨텍스트 초과 값은 거절합니다. |

`/health`의 `default_output_tokens`, `request_timeout_seconds`, `tool_timeout_seconds`로 설정을 확인할 수 있습니다. POST 응답의 `X-DGX-Output-Limit`는 게이트웨이가 보낸 상한입니다. 실제 생성량과 중단 사유는 `usage`와 `finish_reason`에서 확인하세요.

일반 요청은 최대 90분, 도구 요청은 검증과 재시도를 포함해 최대 90분입니다. 도구 응답은 검사 후 전달하므로 첫 데이터가 늦을 수 있습니다. 클라이언트와 중간 프록시의 요청 및 유휴 시간 제한도 확인하세요. 90분 안에 128K를 생성하려면 요청 시작부터 평균 약 24.3 tok/s가 필요합니다.

출력 한도를 지정하는 클라이언트는 해당 요청의 한도를 우선합니다. 예를 들어 짧은 답을 원하면 `"max_tokens": 64`를 보냅니다. SDK가 `extra_body.max_tokens`로 같은 이름의 최상위 값을 덮어쓰는 경우에는 요청별 `extra_body` 값을 수정하거나 `max_completion_tokens`로 짧은 한도를 함께 전달하세요.

기존 동일 엔진을 사용하는 설치에서 업데이트할 때는 유휴 상태에서 API 게이트웨이만 다시 시작합니다. [기본값](config/request-parameters.json), [검증 코드](adapter/limits.py), 게이트웨이와 도구 처리 코드를 같은 커밋으로 맞추세요.

## 요청별 정책

[역할별 JSON](config/request-parameters.json)을 `/v1/chat/completions` 요청에 명시하면 역할별 설정을 맞출 수 있습니다. 원래 벤치는 `max_tokens=8192`를 별도로 지정합니다. 일반 요청은 직전 사용자 문장에서 언어와 코드를 추정합니다. 응답 헤더 `X-DGX-Route`로 선택 결과를 확인하세요.

| 종류 | 적용 내용 |
|---|---|
| 한국어 본문 | `vllm_xargs.gx_ko=1` |
| Python, TypeScript | high에서 `thinking_token_budget` 2,048 또는 1,280과 `vllm_xargs.gx_compact_budget=1` |
| 함수 도구 | T 지침과 R 병합, CFMAP 검사. 도구가 있는 요청에는 [기본 지침](config/system.txt)과 [추가 지침](config/tool-selected.txt)이 포함됩니다. |
| Responses, Completions | 엔진의 기본 경로를 사용합니다. 채팅 전용 정책은 적용되지 않습니다. |

도구 경로는 함수 호출을 제안하고 형식을 검사합니다. 실제 실행, 수신자·권한 확인, 중복 방지, 변경 후 상태 조회는 클라이언트에서도 처리하세요. 모의 평가 만점이 실제 운영의 안전을 보장하지 않습니다.

## 검증 범위와 저작권

운영 두 노드에서는 16개 요청 동시 처리와 API 경로를 확인했습니다. 별도 빌드로 엔진 파일 45개, 게이트웨이, 어휘와 문자 분류표를 대조했습니다. QSA 두 라이브러리는 실행 코드와 GPU 코드가 일치했으나 심볼 문자열 차이가 있어 파일 해시는 달랐습니다. 새 장비에 공개판만 내려받아 처음부터 두 노드를 기동하는 전 과정은 아직 검증하지 않았습니다.

직접 작성한 코드와 문서는 [Apache-2.0](LICENSE)으로 제공합니다. 타사 자료에는 개별 원저작자의 조건이 적용됩니다. [NOTICE](NOTICE)와 [출처 및 라이선스](THIRD_PARTY.md)를 함께 확인하세요. 이미지, 모델 가중치, 빌드한 바이너리와 운영 로그는 포함하지 않습니다.

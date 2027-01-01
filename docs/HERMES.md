# Hermes에서 KStep 장문 대화 사용하기

두 예시 모두 본문과 세션 제목은 `dgx-local`로 보냅니다. 대화가 길어지면 Hermes가 오래된 구간을 요약합니다. **요약할 대화와 도구 결과를 외부에 보낼 수 있는지**에 따라 아래에서 하나를 고르세요.

| 구성 | 요약 모델 | 선택 기준 |
|---|---|---|
| [B · 로컬 전용 YAML](../examples/hermes-local.yaml) | 같은 KStep의 `dgx-local` | 본문과 요약을 모두 로컬에서 처리합니다. 요약도 GX10의 처리 용량을 사용합니다. |
| [D · Luna 연동 YAML](../examples/hermes-luna.yaml) | `openai-codex`의 `gpt-6-luna` | 외부 요약이 허용되고 해당 모델을 사용할 수 있을 때 선택합니다. 요약 요청에 `reasoning_effort: none`을 지정합니다. |

> [!IMPORTANT]
> D에서는 이전 메시지, 코드, 파일 내용, 도구 호출과 결과가 요약 입력에 포함될 수 있습니다. 추론을 꺼도 입력과 출력 사용량이 발생합니다. 외부 전송이 허용되지 않는 자료에는 B를 사용하세요. B의 범위는 위 모델 호출입니다. 별도 플러그인, 검색 도구, 기존 프로필의 외부 서비스까지 차단하는 네트워크 정책은 아닙니다.

## 새 프로필에 적용

[서버 확인 절차](../README.md#4-요청-확인)로 `dgx-local`이 준비됐는지 확인합니다. 아래 명령은 Hermes가 설치되어 있고 기본 프로필 경로를 쓰는 환경에서, 이 저장소의 루트에서 실행합니다. **아직 쓰지 않는 프로필 이름**을 선택하세요.

```bash
# 하나만 선택합니다. Luna 연동은 mode=luna 로 변경합니다.
mode=local
profile="kstep-$mode"
directory="$HOME/.hermes/profiles/$profile"
if [ -e "$directory" ] || [ -L "$directory" ]; then
    printf '%s\n' '이미 있는 프로필은 변경하지 않았습니다.'
else
    hermes profile create "$profile" &&
        install -m 600 "examples/hermes-$mode.yaml" "$directory/config.yaml"
fi
```

1. 예시의 `127.0.0.1:8000`은 0번 노드에서 실행하거나 같은 주소로 터널을 연결한 경우입니다. 다른 컴퓨터에서는 `model.base_url`과 `providers.kstep.api`를 모두 같은 접근 제어된 사설 엔드포인트로 바꾸고 `/v1`을 유지하세요. [게이트웨이 접속 안내](../README.md#4-요청-확인)를 참고하세요.
2. D를 선택했다면 해당 프로필에서 OpenAI Codex 인증과 모델 사용 권한을 확인합니다. 필요할 때만 `hermes -p kstep-luna auth add openai-codex`를 실행하세요. 인증 정보는 예시나 저장소에 넣지 않습니다.
3. `hermes -p "$profile" chat`으로 새 세션을 엽니다. 서버 설정과 가중치는 바뀌지 않으므로 엔진을 다시 시작할 필요가 없습니다.

기존 프로필에 적용할 때는 먼저 해당 프로필의 `config.yaml`을 백업하세요. 본문이 이미 KStep에 연결돼 있다면 `compression`과 `auxiliary.compression`을 예시와 비교해 필요한 키만 병합합니다. B의 `custom:kstep`은 해당 프로필의 실제 로컬 공급자 이름에 맞추세요. 이전 요약용 `base_url`이나 공급자 전용 `extra_body`, 외부 대체 경로가 남아 있는지 확인하세요. 로컬 전용 구성에서는 제목 생성 경로와 `fallback_providers`도 확인합니다. 되돌리려면 백업을 복원하고 새 세션을 엽니다.

## 20만 토큰 기준의 의미

| 항목 | 설정과 동작 |
|---|---|
| 본문 | `dgx-local`, `high`, 입력과 생성 합계 262,144토큰 |
| 본문 출력 | 예시는 `providers.kstep.extra_body.max_tokens`에 32,768을 명시합니다. 서버 기본값 131,072는 유지됩니다. |
| 자동 압축 | `threshold: 0.85`와 `threshold_tokens: 200000` 중 먼저 도달하는 제한을 적용합니다. 이 조합에서 확인한 유효 기준은 200,000입니다. |
| 사전 요약 | `prepare_ahead: true`일 때 176,000토큰부터 준비할 수 있습니다. 실제 시작은 턴 종료나 도구 실행 묶음의 경계에 따라 달라집니다. |
| 요약 호출 | 두 예시 모두 제한 시간 600초입니다. B는 요약 출력을 8,192토큰으로 제한하고 thinking을 끕니다. D는 Codex Responses에 `effort=none`을 보냅니다. B의 출력 제한은 D에 그대로 전달되지 않습니다. |

입력 20만 토큰이면 전체 컨텍스트에서 산술적으로 62,144토큰이 남습니다. 128K 전체를 생성할 여유는 없습니다. 예시의 본문 출력 한도에는 추론 토큰도 들어갑니다. 요청마다 더 짧은 출력을 지정하려면 [출력 한도 우선순위](../README.md#출력-한도와-시간-제한)를 확인하세요.

## 새 세션에서 확인할 것

- 실제 업무 자료를 넣기 전에 합성 기록을 사용하세요. 초반에 작업 번호, 처리할 수량, 승인 상태를 기록하고 여러 턴에 걸쳐 길이를 늘립니다.
- 수동 `/compress` 없이 기준을 넘긴 뒤 다음 턴을 보냅니다. 요약을 준비 중이고 다음 요청이 컨텍스트에 들어가면 압축 적용이 뒤로 밀릴 수 있습니다. 요약이 끝난 뒤의 턴도 확인하세요.
- 본문 요청의 입력 토큰 감소, 준비한 요약의 채택 여부, 대체 요약 사용 여부를 확인합니다. 이어서 작업 번호와 잔여 수량, 승인 상태를 다시 묻습니다. 원문이 유지돼 정답을 맞힌 경우는 압축 성공으로 세지 않습니다.
- D에서는 실제 응답 모델과 `effort=none`, 추론 토큰 0을 함께 확인하세요. 입력·출력 전문과 인증 헤더를 로그에 남길 필요는 없습니다.

[17턴 자동 압축 결과와 C8·C16 비교](../BENCHMARKS.md#hermes-200k)를 참고하세요. 단일 세션 자동 압축은 D에서 확인했고, B와 D의 동시 비교는 같은 업무 기록을 재생해 측정했습니다. 공개 YAML 두 개는 별도 프로필에 불러와 모의 요청으로 본문과 요약 경로를 확인했습니다. 실측에는 같은 모델과 압축 기준을 쓰는 기존 환경을 사용했습니다.

## 기준 구현과 출처

테스트에 사용한 [NousResearch Hermes Agent 리비전](https://github.com/NousResearch/hermes-agent/tree/d8778557d325ba4ad5c7da02ec9717c7e7b72e66)의 [압축 기준 계산](https://github.com/NousResearch/hermes-agent/blob/d8778557d325ba4ad5c7da02ec9717c7e7b72e66/agent/context_compressor.py#L760-L778), [사전 준비와 대기](https://github.com/NousResearch/hermes-agent/blob/d8778557d325ba4ad5c7da02ec9717c7e7b72e66/agent/compaction/prepared_compaction.py), [보조 모델 요청 변환](https://github.com/NousResearch/hermes-agent/blob/d8778557d325ba4ad5c7da02ec9717c7e7b72e66/agent/auxiliary_client.py#L1316-L1344)을 기준으로 작성했습니다. 다른 버전에서는 실제 요청과 적용 기준을 다시 확인하세요.

이 저장소는 Hermes 코드, 모델 파일, 계정 정보 또는 실행 로그를 배포하지 않습니다. [프로젝트 라이선스](../LICENSE), [NOTICE](../NOTICE), [기존 출처와 이용 조건](../THIRD_PARTY.md)을 참고하세요.

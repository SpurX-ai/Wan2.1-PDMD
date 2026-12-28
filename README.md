# SpurX PDMD · Wan2.1 T2V 1.3B

SpurX / Countdn AI의 Wan2.1 T2V 1.3B 증류 연구 코드. [최종 Student 가중치](https://huggingface.co/SpurX-ai/Wan2.1-T2V-1.3B-PDMD-4step)로 4-step 영상을 생성하거나 자체 프롬프트로 학습할 수 있다.

**Contributors** · [Chase](https://github.com/yongchae7535) · [Charlie](https://github.com/Charlie-dn) · [WJJEON](https://github.com/WJJEON93)

**관련 링크** · [회사 홈페이지](https://www.countdn.ai/) · [MeeAww 서비스](https://www.meeaww.ai/) · [GitHub](https://github.com/SpurX-ai) · [Hugging Face](https://huggingface.co/SpurX-ai)

## 실행 환경

Linux, Python 3.10 이상, CUDA 12.8 호환 GPU 1장, Git, uv, ffmpeg가 필요하다. FlashAttention 빌드에는 CUDA Toolkit과 C++ 컴파일러가 필요하다. 첫 실행 시 `./run.sh`가 LightX2V와 [PyTorch](requirements.txt), [Wan 의존성](requirements/wan.txt)을 준비하고 베이스 모델을 Hugging Face에서 받는다.

## 4-step 추론

기본 Student와 Wan 베이스는 로그인 없이 다운로드할 수 있다.

```bash
git clone https://github.com/SpurX-ai/Wan2.1-PDMD.git
cd Wan2.1-PDMD
./run.sh infer wan --prompt "A blue cube rotates." --output outputs/wan.mp4
```

첫 실행 때 [models.json](models.json)에 고정한 Wan 베이스와 최종 Student 전체 가중치(약 5.3 GiB)를 내려받는다. Student 파일의 SHA-256을 확인하고 이후 실행에서는 캐시를 사용한다. 기본 출력은 832×480, 81프레임, 16 fps다.

자체 체크포인트는 `--weights 경로/model_state.pt`로 지정한다. 베이스 모델을 이미 받았다면 `--base`로 해당 디렉터리를 지정할 수 있다.

Hugging Face 다운로드가 멈추면 명령 앞에 `HF_HUB_DISABLE_XET=1`을 붙여 HTTP로 받을 수 있다.

## 샘플과 학습

[예제](samples/t2v.jsonl)는 직접 작성한 [CC0](samples/LICENSE) 프롬프트다. 직접 만든 JSONL에는 한 줄에 하나씩 `prompt`와 `split`을 넣고, train과 val을 각각 한 줄 이상 포함한다.

```bash
# 모델 로딩 없이 샘플과 설정 확인
./run.sh train wan --data-check
./run.sh train wan --smoke --check

# 예제로 Student와 fake 모델을 한 사이클 학습
CUDA_VISIBLE_DEVICES=0 ./run.sh train wan --smoke

# 기본 프롬프트 또는 자체 데이터로 학습
./run.sh train wan --output runs/wan
./run.sh train wan --manifest samples/t2v.jsonl --output runs/wan-custom
./run.sh train wan --hf-dataset ORG/DATASET --dataset-file train.jsonl --dataset-revision COMMIT --output runs/wan-hf
```

[기본 설정](training/configs/wan.json)은 VidProM 프롬프트 1,024개를 후보로 사용하고 Student와 fake를 각각 100회 업데이트한다. 학습량은 `recipe.training.max_train_iters`로 조정한다. 설정을 바꾸려면 사본을 만들어 `--config`로 지정한다. 기존 출력 폴더를 지정하면 체크포인트에서 재개한다. 배포한 Student는 첫 100회 이후 프롬프트 후보를 42,000개로 늘려 871회 더 학습했다. 기본 설정으로는 첫 100회만 실행한다.

## 라이선스와 출처

이 저장소의 코드와 수정된 Wan Student 가중치에는 [Apache-2.0](LICENSE)을 적용한다. 예제 프롬프트는 [CC0](samples/LICENSE)이며 외부 모델, 라이브러리, 학습 데이터에는 각각의 사용 조건이 적용된다.

SpurX는 PDMD 논문과 [NVIDIA rCM](https://github.com/NVlabs/rcm/tree/ed3cb14dd936f92cdc9f9381af7369991509b41f)의 학습 방법을 참고해 Wan용 손실 함수와 샘플링 과정을 LightX2V에 맞게 구현했다. rCM은 [Apache-2.0](https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/LICENSE.txt)으로 배포된다. Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

[Wan2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) · [Wan 라이선스](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/blob/main/LICENSE.txt) · [LightX2V](https://github.com/ModelTC/LightX2V/tree/3c13435237034184dcf9875ba81bca90be2550ea) · [LightX2V 라이선스](https://github.com/ModelTC/LightX2V/blob/3c13435237034184dcf9875ba81bca90be2550ea/LICENSE) · [학습 프롬프트](https://huggingface.co/gdhe17/Self-Forcing/blob/2f8b779212da279d212c22a509b66ad6552f350e/vidprom_filtered_extended.txt) · [PDMD 저자 구현](https://github.com/ZeamoxWang/pdmd)

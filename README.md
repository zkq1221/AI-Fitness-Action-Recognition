# AI-Based Fitness Action Recognition System

[GitHub 저장소](https://github.com/zkq1221/AI-Fitness-Action-Recognition)

MediaPipe의 3차원 관절 좌표로 점핑 잭, 스쿼트, 런지를 구분한다. E07은 18편으로 학습한 MLP다. 직접 촬영한 영상은 학습이나 모델 선택에 사용하지 않았다.

## 평가 결과

|평가 대상|결과|해석|
|---|---|---|
|E07 검증|5/6 (83.33%)|매크로 F1 82.22%. 점핑 잭 한 편을 런지로 분류했다.|
|UCF101 누적 테스트|3/3 (100%)|스쿼트와 런지를 먼저 평가하고 점핑 잭 g09를 추가했다.|
|직접 촬영 영상 중 분류한 영상|1/2 (50%)|두 편을 분류했고 한 편은 품질 기준에 미달했다.|
|직접 촬영 영상 전체|1/3 (33.33%)|세 번의 시도 중 한 번 정확하게 인식했다.|

|영상|시간(초)|실제 동작|예측 동작|신뢰도|유효 프레임|
|---|---|---|---|---:|---:|
|IMG_0959|3.00–11.50|Jumping Jack|Jumping Jack|62.55%|255/255 (100%)|
|IMG_0960|2.00–10.50|Squat|Lunge|63.92%|255/255 (100%)|
|IMG_0961|1.70–9.50|Lunge|품질 미달|해당 없음|182/234 (77.78%)|

세 영상 모두 자세 검출률은 100%였다. 한쪽의 어깨, 팔꿈치, 손목, 엉덩이, 무릎, 발목이 모두 화면 안에 있고 가시성이 0.5 이상이어야 유효하다. 자세 검출률 95%와 유효 프레임 비율 80%를 모두 충족해야 분류한다. 런지에서 52프레임이 유효하지 않아 예측값이 없다. 스쿼트는 모든 프레임이 유효했지만 런지로 오분류했다.

30 fps 원본의 시작 시각은 포함하고 종료 시각은 제외했다. 영상마다 BlazePose Heavy 추적기를 초기화했다. 연속 유효 구간을 25 Hz로 변환하고 30프레임씩 15프레임 간격으로 나눴다. 영상별로 13개 구간의 소프트맥스 점수를 평균했다. 최고 점수는 보정된 정답 확률이 아니다.

## 설치와 기록 확인

Python 3.12.16, PyTorch 2.8.0 CPU, MediaPipe 0.10.21, NumPy 1.26.4 환경에서 작업했다. 아래 PowerShell 명령은 저장소 루트에서 실행한다. 첫 명령은 표준 라이브러리만으로 가중치 해시와 기존 결과를 확인한다.

```powershell
python scripts/show_results.py
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

## 데이터와 재현 범위

[UCF101](https://www.crcv.ucf.edu/research/data-sets/ucf101/)에서 선택한 세 동작과 직접 촬영한 세 편을 사용했다. 공식 UCF101 벤치마크와 평가 방식이 다르다. 원본 그룹을 기준으로 학습과 검증, 테스트를 분리했다. 동일인이 여러 그룹에 등장할 가능성은 있다.

공개용 자료에는 라벨(data/label.json), 분할 목록, 평가 수치, 구간별 점수, 학습 기록과 모델 가중치가 있다. 공개를 허락한 직접 촬영 영상의 관절 좌표 3개는 poses/에 포함했다. 원본 영상, 시연 영상, UCF101의 관절 좌표 및 학습 배열은 제외했다. 현재 자료만으로 저장된 결과를 확인할 수 있다. 원래 학습과 영상 시연을 재현하려면 아래 자료를 별도로 확보해야 한다.

1. **좌표 추출**. 사용 권한이 있는 UCF101 원본을 준비한다. data/course_v4/development_manifest.json의 각 레코드에 있는 keypoints_path에 해당 NPZ를 복원한다. 직접 추출하는 경우 아래 예시에서 실제 경로를 지정한다. 재추출한 파일은 기존 파일과 해시가 다를 수 있다.
2. **데이터 구성 및 학습**. 별도 복사본에서만 아래 순서로 실행한다. 보관한 E07을 덮어쓰지 않는다. 제출 자료는 기존 가중치로 작성했다.

```powershell
python scripts/p1_extract.py --video INPUT.avi --output OUTPUT.npz
python scripts/rebuild_v4.py --run E07_expanded --output data/reproduction/E07.npz
python scripts/p3_train.py --dataset data/reproduction/E07.npz --output results/reproduction
```

3. **동작 시연**. 영상 없이 결과를 살펴보려면 python scripts/show_results.py를 실행한다. 최종 시연은 총 70.8초다. 직접 촬영한 원본과 관절 추적 화면을 정상 속도 및 0.5배속으로 54.8초간 보여 준다. UCF101 비교 장면은 동작별 3초씩 총 9초이며 마지막 7초는 결과 요약이다. 화면의 예측은 영상 전체에 대한 판정이다. 아래 명령은 기존 UCF101 시연용이다. 기존 비교 영상을 재현하려면 results/course_v4/final_test_update/demo_manifest.json의 video_relative_to_workspace에 맞춰 저장소 상위 폴더에 원본을 준비하고, 저장소 내부 keypoints_path에 해당 좌표를 복원한다. 별도 작업 폴더에서 다음 명령으로 기존 예측을 표시한다.

```powershell
New-Item -ItemType Directory -Path cache/demo
Copy-Item results/course_v4/final_test_update/demo_manifest.json,results/course_v4/final_test_update/demo_only_predictions.json cache/demo/
python scripts/demo_v4.py --workspace .. --results cache/demo --test-manifest data/course_v4/final_test_update/manifest.json --output cache/demo/ucf.mp4
```

4. **직접 촬영 영상 확인**. 설치 후 `python evaluate.py`를 실행하면 poses/에 포함된 세 NPZ로 기존 E07의 예측과 품질 미달 기록을 검증한다. 원본을 사용하는 경우 poses/가 없는 별도 복사본에서 python evaluate.py "PRIVATE_VIDEO_FOLDER"로 실행한다. 원본 및 좌표 해시가 기록과 다른 경우 검증을 중단한다. 얼굴이 포함된 시연은 E-class에서만 제공한다.

## 실험 기록

초기 E01–E05는 검증 3편 중 2편을 맞혔다. E06–E08은 같은 6편을 검증에 사용했다. E06은 3편을 맞혔고 스쿼트 학습 영상 3편을 추가한 E07은 5편을 맞혔다. 동작 특징을 추가한 E08도 5편을 맞혀 입력이 단순한 E07을 선택했다. UCF101 테스트 후보 중 g13은 검출률 0%, g23은 발이 잘려 제외했다. 이전에 분석한 시연 영상은 신규 테스트로 집계하지 않았다.

- results/historical_experiment_comparison.json 및 results/course_v4/experiment_comparison.json에 실험별 진단, 변경, 결과와 해석을 기록했다.
- results/course_v4/selection.json에 선택 근거와 모델 해시가 있다. E07_expanded/best_mlp.pth가 최종 가중치다.
- results/course_v4/final_test_update/combined_test_predictions.json과 self_test.json에 두 평가를 별도로 보관한다. 표본은 각각 동작별 한 편으로 제한된다.

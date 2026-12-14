# Metal Defect Inspector (v1, CPU-only)

포스코 온디바이스 AI 교육 중 만든 금속 표면 결함 검사의 첫 파일럿입니다 (2026.07, 개인).
YOLOv8n을 강판 결함 공개 데이터(NEU-DET)로 학습하고, 다른 데이터(GC10-DET)에서 성능이 얼마나 떨어지는지까지 확인하도록 설계했습니다.
이 README는 검증 기준이 **이번 버전에서 실제로 어떻게 됐는지**를 정직하게 기록합니다.

## 범위 (이번 버전에서 확정된 것)

- **검출 방식**: 탐지 (bounding box + class + confidence), YOLOv8n
- **하드웨어**: CPU-only. GPU/Jetson은 있지만 이번 버전 범위 밖 — 관련 수치는
  추정하지 않고 "미검증"으로 남김
- **데이터셋**: NEU-DET(주력, 1,800장 실사진 전체) + GC10-DET(도메인 갭 검증용,
  104장 샘플)

## 실행 순서

```bash
pip install -r requirements.txt

# 1. 학습 (CPU, 40 epoch, 320px — 수 시간 소요)
python src/train.py --epochs 40 --imgsz 320 --batch 16

# 2. ONNX 내보내기 + INT8 양자화
python src/export.py

# 3. 검증 하니스
python -m pytest tests/test_gates.py -v

# 4. 단일 이미지 추론 데모 (배포 스모크 테스트)
python src/infer.py --image data/neu_det/images/val/scratches_1.jpg

# 5. 도메인 갭 체크 (NEU-DET -> GC10-DET)
python src/domain_gap_eval.py
```

## 데이터셋 출처 (실제로 받은 것)

| 데이터셋 | 실제 출처 | 규모 | 비고 |
|---|---|---|---|
| NEU-DET | [Marfbin/NEU-DET-with-yolov8](https://github.com/Marfbin/NEU-DET-with-yolov8) 미러 (원본: Song et al. 2013) | 1,800장 전체 (train 1,620 / val 180), 이미 YOLO 포맷 | 공식 사이트(faculty.neu.edu.cn)는 이 환경에서 접속 불가 — GitHub 미러로 대체 |
| GC10-DET | [gg123654/GC10-NET](https://github.com/gg123654/GC10-NET) 미러 (원본: Lv et al. 2020) | **104장 샘플** (7클래스 층화추출, 클래스당 ~15장) | 공식 배포처(바이두 넷디스크) 접근 불가. 전체 ~800MB는 이 네트워크에서 반복적으로 중간 끊김 — 전체 다운로드 실패, 샘플만 확보 |

라이선스는 `data/licenses/`에 정리했습니다. **중요**: 이 미러의 GC10-DET은
7클래스(crescent_gap, oil_spot, punching, silk_spot, waist_fold, water_spot,
weld_line)로, 당초 계획했던 NEU-DET과의 공유 클래스("inclusion")가 이 버전에는
없습니다. 그래서 도메인 갭 체크는 클래스 일치 비교가 아니라 **클래스 무관
(class-agnostic) 위치 검출 재현율**로 대체했습니다 — 자세한 내용은
`src/domain_gap_eval.py` 상단 docstring 참고.

## 검증 하니스 상태

`tests/test_gates.py` 실행 결과를 그대로 옮긴 것입니다 — 통과/실패/N/A를
꾸미지 않고 보고합니다. **아래 표는 학습이 끝난 뒤 실제 pytest 출력으로
갱신하세요** (현재는 스캐폴딩 시점 기준 예상 상태).

| 게이트 | 상태 | 비고 |
|---|---|---|
| accuracy_per_class | 실측 (학습 완료 후 갱신) | recall(scratches)≥0.85, precision≥0.92, F1≥0.88 |
| inference_latency | **일부만 실측** | 이 CPU 기준 ms/image는 실측. Jetson Nano(≤150ms)/Ryzen Embedded(≤50ms)는 하드웨어 없어 미검증 |
| model_size | 실측 (export 이후) | FP32 ≤250MB / INT8(onnxruntime 동적 양자화) ≤80MB — YOLOv8n 기준 여유 있게 통과 예상 |
| synthetic_to_real_gap | **제한적으로 실측** | class-agnostic 위치 검출 재현율 하락폭만 측정 (클래스 taxonomy 불일치로 진짜 per-class 비교 불가) |
| annotation_efficiency | **N/A** | 기존 NEU-DET 라벨을 그대로 사용 — active learning/self-training 미구현 (L3 로드맵) |
| labeling_consistency | **N/A** | 다중 라벨러 재작업 없음 — Cohen's kappa 계산 불가 |
| deployment_smoke_test | 실측 | 이 CPU에서 end-to-end 지연·메모리 |

## 과장하지 않기 위한 점검 항목

| 플래그 | 이번 버전 상태 |
|---|---|
| `network_bottleneck_exaggerated` | 해당 없음 — 네트워크 지연 주장 안 함, CPU 로컬 추론만 측정 |
| `claimed_real_deployment` | 실배포 주장 안 함 — "CPU 개발 머신에서의 파일럿"으로 명시 |
| `license_mismatch` | `data/licenses/`에 각 데이터셋 라이선스·비상용 조건 명시 |
| `necessity_overstated` | 온디바이스 필연성 주장 안 함 — 이번 버전은 CPU-only, Jetson은 로드맵 |
| `no_posco_data` | 그대로 유지 — POSCO 데이터 접근 없음, 사용 안 함 |
| `no_customer_interview` | 그대로 유지 — 미실시 |
| `domain_shift_not_addressed` | 부분 대응 — GC10-DET 샘플로 class-agnostic 재현율 하락 측정 (제한적) |
| `untested_gates` | 대응 — `tests/test_gates.py`가 실제 pass/fail/N-A를 보고 |

## 의도적으로 하지 않은 것 (로드맵)

- TensorRT INT8 (GPU 없음 — onnxruntime CPU 양자화로 대체)
- Jetson Nano/Ryzen Embedded 실측 (하드웨어 없음)
- Active learning/self-training 기반 annotation-light 파이프라인
- POSCO 실데이터, 고객 인터뷰
- GC10-DET 전체 데이터셋(현재 104장 샘플만) — 네트워크 문제로 미완료

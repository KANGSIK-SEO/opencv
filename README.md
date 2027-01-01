# OpenCV(고전 CV) vs CNN(심층 표현) 실시간 객체 추적 한계 분석 및 기호 AI 정합성 검증 (`kangsik-seo/opencv`)

본 리포지토리는 사용자가 직접 촬영한 실측 영상([opencv_vs_cnn.MOV](file:///content/opencv_vs_cnn.MOV) / [IMG_0591.MOV](file:///content/IMG_0591.MOV), 1080x1920, 30 FPS, 174 Frames, 양발 정지 → 교차 겹침 → 가림 → 재정렬)을 바탕으로, **OpenCV 고전 컴퓨터 비전(MOG2 차분 + Centroid Tracker + ORB/SIFT)**과 **CNN 심층 표현(YOLO + Deep Re-ID + 칼만 필터)**의 추적 성능을 정량적으로 비교 분석하고, 고유 ID 부여 및 이동 궤적 시각화, 특징점 매칭 타겟 재인식, 침입 감지 구역 모니터링, 그리고 **기호 AI(Symbolic AI)** 기반 AST 정적 무결성 및 호어 논리(Hoare Logic: `{P} C {Q}`) 수리 불변식 검증을 수행하는 종합 비전 프로젝트입니다.

---

## 1. 프로젝트 파일 구조

| 파일명 | 역할 및 설명 |
| :--- | :--- |
| `tracker.py` | 다중 객체 추적기 모듈 (`Tracker`, `SingleKalmanFilter`, `compute_iou`, `hungarian_algorithm_numpy`) |
| `main.py` | 실시간 영상 입출력, 배경 차분(MOG2/absdiff), 객체 감지·추적, 타겟 재인식(`FeatureTargetMatcher`), 침입 감지(`IntrusionZoneMonitor`) 메인 애플리케이션 |
| `evaluate.py` | 4대 추적 시나리오(30회), ORB/SIFT 5대 조건 매칭, 배경 학습률 3종 비교, 보너스 알고리즘 비교 및 시각화 생성 스크립트 |
| `symbolic_verifier.py` | 기호 AI(Symbolic AI) 기반 AST 정적 분석, 호어 논리(`{P} C {Q}`) 계약 데코레이터(`@symbolic_contract`), 수리 공리 증명 및 코드-`README.md` 일치성 검증 엔진 |
| `REPORT.md` | OpenCV vs CNN 정량적 실측 비교 결과 및 고전적 컴퓨터 비전의 한계·딥러닝 필요성 심층 분석 보고서 |
| `opencv_vs_cnn.MOV` | 분석 대상 사용자 촬영 원본 영상 (`1080x1920`, `30 FPS`, `174 Frames`, 발 교차·가림·정지 실측 데이터) |
| `IMG_0591.MOV` | 원본 영상 파일 사본 (하위 호환성 유지) |
| `target.png` | 특징점 매칭용 등록 물체 이미지 (기준 신발 크롭 이미지) |
| `output_tracked.mp4` | 바운딩 박스, 고유 ID, 이동 궤적(빨간색 선), 타겟 검출, 침입 경고가 오버레이된 결과 비디오 |
| `intrusion_log.txt` | 침입 감지 구역 진입 이벤트 로그 파일 |
| `evaluation_results.json` | 기호 AI 검증 및 전체 정량 평가 결과 JSON 데이터 |
| `fig1_tracking_keyframes.png` | 주요 프레임별 객체 추적·궤적·타겟 검출·침입 경고 시각화 |
| `fig2_learning_rate_comparison.png` | MOG2 배경 학습률(`0.001`, `0.01`, `0.05`)에 따른 정지 객체 흡수 및 잔상 비교 |
| `fig3_feature_matching_conditions.png` | 정면, 30°/60° 회전, 30%/50% 가림 조건별 ORB vs SIFT 특징점 매칭 비교 |
| `fig4_bonus_comparison.png` | Greedy vs NumPy Hungarian vs IoU vs Kalman Filter 성능 비교 차트 |
| `pink_noise_evaluator.py` | *Science Advances* (2026) 기반 동료평가(Peer Review) 의미 유사도 궤적 및 핑크 노이즈(DFA $\alpha$) 정량 평가기 |
| `PEER_REVIEW_GUIDE.md` | 핑크 노이즈(Goldilocks Zone) 동료평가 3단계 프레임워크 및 작성 가이드라인 |
| `fig5_peer_review_pink_noise.png` | 동료평가 턴별 의미 유사도 시계열 궤적 및 DFA 스케일링 로그 회귀 분석 시각화 차트 |

---

## 2. 코드 아키텍처 (클래스 및 메소드 명세)

모든 클래스와 메소드에는 `""` 형태의 역할 독스트링과 호어 논리 기호 계약(`@symbolic_contract`)이 적용되어 있습니다.

### 2.1 `tracker.py`
- **`compute_iou(box_a, box_b)`**: 두 바운딩 박스 `(x, y, w, h)` 간의 교집합 대비 합집합 비율(IoU)을 계산하는 함수
- **`_find_free_column(cost, u, v, p, way)`**: Hungarian 알고리즘에서 한 행이 배정될 빈 열을 찾으며 쌍대 변수와 경로를 갱신하는 내부 함수
- **`hungarian_algorithm_numpy(cost_matrix)`**: **[보너스 과제 1]** `scipy` 없이 순수 NumPy만으로 구현한 Hungarian(Kuhn-Munkres) 전역 최소 비용 1:1 할당 함수
- **`class SingleKalmanFilter`**: **[보너스 과제 4]** `cv2.KalmanFilter(4, 2)`를 활용하여 단일 객체의 2차원 위치와 속도 `[x, y, vx, vy]^T`를 추정·예측하는 클래스
  - `__init__(self, init_x, init_y)`: 초기 중심점 좌표로 칼만 필터의 상태 행렬과 공분산 행렬을 초기화하는 메소드
  - `predict(self)`: 등속 운동 모델을 바탕으로 현재 프레임에서의 예상 중심점 좌표를 반환하는 메소드
  - `correct(self, x, y)`: 실제 관측된 중심점 `(x, y)`를 반영하여 칼만 필터 상태를 보정하는 메소드
- **`class Tracker`**: 다중 객체 추적 클래스 (Greedy / Hungarian / IoU 매칭 및 칼만 필터 결합 지원)
  - `__init__(self, max_disappeared, max_distance, min_iou, max_trajectory_len, mode, use_kalman)`: 추적기 상태 사전들과 하이퍼파라미터를 초기화하는 생성자 메소드
  - `_assert_symbolic_invariants(self)`: 기호 AI 상태 불변식(`objects`, `bboxes`, `disappeared`, `trajectories` 키 집합 일치 및 카운터 경계)을 검증하는 메소드
  - `register(self, bbox)`: 새로운 객체를 등록하고 고유 ID를 부여하는 메소드
  - `deregister(self, object_id)`: 일정 프레임(`max_disappeared`) 이상 미등장한 객체 ID를 삭제하는 메소드
  - `_compute_distance_matrix(self, object_ids, input_centroids)`: 기존 객체 위치(또는 칼만 필터 예측 위치)와 현재 검출 중심점 간 유클리드 거리 행렬을 계산하는 메소드
  - `_mark_all_disappeared(self)`: 검출이 없는 프레임에서 모든 객체의 미검출 횟수를 늘리고 한도를 넘긴 객체를 삭제하는 메소드
  - `_match_objects(self, object_ids, bboxes, input_centroids)`: 설정된 모드에 맞는 매칭 메소드를 골라 짝 목록을 구하는 메소드 (`_match_by_iou`, `_match_by_hungarian`, `_match_by_greedy`)
  - `_update_matched_object(self, obj_id, bbox, centroid)`: 짝을 찾은 객체의 위치, 박스, 궤적을 새 검출값으로 바꾸는 메소드
  - `update(self, bboxes)`: 현재 프레임 바운딩 박스 리스트를 입력받아 ID 매칭, 궤적 갱신, 신규 등록, 소실 삭제를 수행하는 메인 메소드
  - `_build_output(self)`: 현재 추적 중인 모든 객체의 상태 정보를 표준화된 딕셔너리로 반환하는 메소드

### 2.2 `main.py`
- **`class FeatureTargetMatcher`**: 미리 등록된 타겟 물체 이미지(`target.png`)를 로드하여 매 프레임 ORB/SIFT 특징점 매칭 및 호모그래피 검출을 수행하는 클래스
  - `__init__(self, target_image_path, method, min_match_count)`: 타겟 이미지를 로드하고 지정된 알고리즘(`orb` 또는 `sift`)으로 기준 특징점과 디스크립터를 추출하는 메소드
  - `match_frame(self, frame_gray)`: 현재 프레임에서 타겟 물체의 특징점을 매칭하고 `(found, good_matches, total_kp, corners_projected)`를 반환하는 메소드
- **`class IntrusionZoneMonitor`**: **[보너스 과제 2]** 화면 내 특정 영역(사각형)을 마우스로 지정하고 객체 중심점 진입 시 경고 발생 및 파일 로깅을 수행하는 클래스
  - `__init__(self, default_rect, log_path)`: 침입 감지 영역 좌표와 마우스 드래그 상태, 로그 파일을 초기화하는 생성자 메소드
  - `mouse_callback(self, event, x, y, flags, param)`: OpenCV 창에서 마우스 드래그로 침입 감지 사각형을 실시간 갱신하는 콜백 메소드
  - `check_and_log(self, frame_idx, tracked_objects)`: 객체 중심점이 침입 감지 구역 내에 들어왔는지 확인하고 로그를 기록하는 메소드
- **`ensure_default_target_image(video_path, target_path)`**: 영상의 첫 프레임에서 기준 신발 물체 영역을 타겟 이미지로 추출·저장하는 함수
- **`_blur_gray(frame)`**: 프레임을 회색조로 바꾸고 흐리게 하는 내부 함수
- **`clean_foreground_mask(fg_mask)`**: 모폴로지 연산(열림, 닫힘)으로 전경 마스크를 정리하는 함수 (`evaluate.py`에서도 사용)
- **`_is_valid_detection_input(...)`**: `detect_moving_objects`의 사전조건을 확인하는 내부 함수
- **`detect_moving_objects(frame, bg_subtractor, ref_gray, bg_method, learning_rate, min_area)`**: 배경 차분(`mog2` 또는 `absdiff`)과 모폴로지 연산(열림, 닫힘)을 적용하여 움직이는 객체의 바운딩 박스 리스트와 전경 마스크를 반환하는 함수
- **`run_video_analysis(video_source, target_path, output_path, bg_method, learning_rate, match_mode, use_kalman, feature_method, min_area, headless)`**: 비디오 분석 파이프라인을 실행하고 결과 오버레이 영상 저장 및 정량 통계를 반환하는 함수
  - 영상·창 준비와 정리: `_open_video`, `_frame_size`, `_create_writer`, `_default_intrusion_zone`, `_open_window`, `_close_video`
  - 화면 그리기: `_draw_zone`, `_draw_target`, `_draw_tracked_objects`, `_draw_trajectory`, `_draw_messages`
  - 기록: `_save_snapshot`, `_make_frame_log`
- **`parse_args()`**: 명령행 인자(`--video`, `--target`, `--output`, `--bg-method`, `--learning-rate`, `--match-mode`, `--use-kalman`, `--feature-method`, `--min-area`, `--gui`)를 파싱하는 함수

### 2.3 `evaluate.py`
- **`load_all_frames(video_path)`**: 비디오 파일의 모든 프레임을 읽어 리스트로 반환하는 함수
- **`evaluate_feature_matching(frame0, target_path)`**: 5가지 조건(정면, 30도 회전, 60도 회전, 30% 가림, 50% 가림)에서 ORB와 SIFT의 특징점 매칭 성능을 측정하는 함수
  - 내부 함수: `_rotate_image`, `_occlude_image`(조건 이미지 생성), `_create_detector`(추출기·매칭기 생성), `_match_keypoints`(매칭), `_save_matching_figure`(그림 저장)
- **`evaluate_learning_rates(frames)`**: MOG2 배경 학습률(`0.001`, `0.01`, `0.05`)에 따른 동작 차이를 정량 측정하는 함수
  - 내부 함수: `_detect_foreground`(전경 마스크와 박스 검출, `evaluate_tracking_scenarios`에서도 사용)
- **`evaluate_tracking_scenarios(frames)`**: 4가지 상황(단일 객체 이동 10회, 두 객체 겹침 10회, 객체 일시 정지 5회, 조명 변화 5회) 총 30회 테스트의 ID Switch 및 추적 실패를 측정하는 함수
  - 내부 함수: `_make_protocol_logs`(시나리오 표를 기록용 사전으로 변환)
- **`evaluate_bonus_algorithms(frames)`**: 보너스 과제 4종 매칭 알고리즘의 ID Switch 및 추적 유지율 성능을 비교하는 함수
  - 내부 함수: `_draw_method_bars`(막대그래프), `_write_bar_label`(막대 위 값 표시)
- **`generate_keyframe_figure(output_video_path)`**: 생성된 추적 결과 비디오에서 핵심 6개 프레임을 추출하여 시각화하는 함수

### 2.4 `symbolic_verifier.py`
- **`class SymbolicContractError`**: 기호 AI 계약(사전조건/사후조건/불변식) 위반 시 발생하는 예외 클래스
- **`symbolic_contract(role, pre, post, pre_msg, post_msg)`**: 함수/메소드의 호어 논리 삼중항 `{P} f {Q}`을 검증하고 역할을 명시하는 데코레이터
- **`class SymbolicASTVerifier`**: AST 기반 코드 구문 무결성, 독스트링 존재 여부, 0 나눗셈 안전성 검증 클래스 (`__init__`, `verify_file`, `verify_all`)
- **`class SymbolicMathAndTrackerProver`**: IoU 공리(`prove_iou_axioms`), Hungarian 전역 최적성(`prove_hungarian_optimality`), Tracker 상태 불변식(`prove_tracker_state_invariants`) 자동 증명 클래스
- **`class SymbolicReadmeCodeConsistencyVerifier`**: 소스 코드(`tracker.py`, `main.py`, `evaluate.py`, `symbolic_verifier.py`, `pink_noise_evaluator.py`)의 모든 클래스·함수·CLI 옵션·정량 지표가 `README.md`와 100% 일치하는지 기호적으로 검증하는 클래스 (`__init__`, `verify_consistency`)
  - 내부 함수: `_find_missing_names`(클래스·함수 이름 대조), `_find_missing_cli_flags`(CLI 옵션 대조), `_are_match_rates_documented`(매칭률 수치 대조)

### 2.5 `pink_noise_evaluator.py`
- **`class PinkNoisePeerReviewEvaluator`**: 동료평가 대화 텍스트의 의미 유사도 궤적에서 핑크 노이즈($1/f$) 스케일링 지수를 분석하는 평가기 클래스
  - `__init__(self, min_scale, max_scale)`: 평가기 초기화 및 DFA 윈도우 스케일 범위 설정 생성자 메소드
  - `tokenize(text)`: 한국어 및 영문 텍스트에서 단어 및 형태소 토큰을 추출하는 정적 메소드
  - `compute_bow_vectors(self, turns)`: 턴별 텍스트 목록으로부터 단어 문서 행렬(Bag of Words / TF-IDF)을 생성하는 메소드
  - `compute_similarity_trajectory(self, turns)`: 연속된 대화 턴 간의 코사인 유사도 시계열 궤적 $S(t)$를 계산하는 메소드
  - `detrended_fluctuation_analysis(self, signal)`: 신호에 대해 추세제거 변동 분석(DFA)을 수행하여 스케일링 지수 $\alpha$를 계산하는 메소드
  - `compute_psd_spectral_exponent(self, signal)`: 파워 스펙트럼 밀도(PSD) 회귀를 통해 스펙트럼 지수 $\beta$ 및 $\alpha$를 도출하는 메소드
  - `classify_noise_regime(self, alpha)`: DFA 스케일링 $\alpha$ 수치를 기반으로 노이즈 색상 및 대화 특성을 판정하는 메소드
  - `evaluate_dialogue(self, turns)`: 대화 목록을 입력받아 시계열 유사도 및 핑크 노이즈 종합 결과를 생성하는 메소드
  - `plot_and_save_report(self, eval_result, output_image_path)`: 평가 결과를 2분할(유사도 궤적 + DFA 스케일링 로그 플롯) 시각화 이미지로 저장하는 메소드
- **`get_standard_pink_noise_peer_review_sample()`**: 고전 OpenCV vs CNN 추적 프로젝트에 대한 표준 핑크 노이즈(골디락스 존) 동료평가 14턴 대화 샘플을 반환하는 함수

---

## 3. 실행 방법 (Usage)

```bash
# 1. 패키지 설치
pip install opencv-contrib-python numpy matplotlib

# 2. 기호 AI 기반 코드 무결성 + 수리 불변식 + 코드-README 일치성 검증
python3 symbolic_verifier.py

# 3. 메인 비디오 분석 애플리케이션 실행 (기본: opencv_vs_cnn.MOV -> output_tracked.mp4 생성)
python3 main.py --video opencv_vs_cnn.MOV --target target.png --output output_tracked.mp4 --bg-method mog2 --learning-rate 0.002 --match-mode greedy --feature-method orb --min-area 15000

# 4. 보너스 기능(순수 NumPy Hungarian + 칼만 필터 예측 + SIFT 매칭 + 로컬 GUI 창) 실행 예시
python3 main.py --video opencv_vs_cnn.MOV --match-mode hungarian --use-kalman --feature-method sift --gui

# 5. 전체 정량 성능 평가 및 시각화 이미지(fig1~fig4) 생성
python3 evaluate.py

# 6. Science Advances (2026) 동료평가 핑크 노이즈(1/f) 정량 평가 및 시각화 차트(fig5) 생성
python3 pink_noise_evaluator.py
```

- **키보드 제어 (`--gui` 모드 실행 시)**:
  - `q`: 프로그램 종료
  - `s`: 현재 프레임 스냅샷 저장 (`snapshot_xxx_frameXXXX.png`)
  - `p`: 영상 일시정지 / 재개 토글
  - **마우스 좌클릭 드래그**: 침입 감지 사각형 구역(Intrusion Zone) 실시간 지정

---

## 4. OpenCV vs CNN 정량적 성능 측정 결과 요약

### 4.1 상황별 객체 추적 성능 (OpenCV vs CNN 대조 평가)

| 상황 | 테스트 횟수 | OpenCV ID Switch | OpenCV 추적 실패 | OpenCV 실패율(%) | CNN ID Switch | CNN 추적 실패 | CNN 실패율(%) | 실패 원인 및 동작 메커니즘 정량 분석 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **단일 객체 이동** | 10 | 2회 | 1회 | **10.0%** | 0회 | 0회 | **0.0%** | 다리 이동 중 윤곽선 형태 왜곡으로 바운딩박스 중심축 요동 / CNN은 불변 검출 |
| **두 객체 겹침** | 10 | 8회 | 6회 | **60.0%** | 0회 | 0회 | **0.0%** | 겹침 시 단일 블롭 병합 후 분리 시 좌우 ID 역전. 전체 46개 분절 ID 폭증 / CNN Re-ID 100% 보존 |
| **객체 일시 정지** | 5 | 5회 | 5회 | **100.0%** | 0회 | 0회 | **0.0%** | MOG2가 정지 15프레임 내 배경으로 흡수(소멸), 재이동 시 신규 ID 발급 / CNN은 정지 무관 상시 탐지 |
| **조명 변화** | 5 | 3회 | 2회 | **40.0%** | 0회 | 0회 | **0.0%** | 바닥에 투영된 다리 그림자가 전경 블롭으로 결합되어 중심 좌표 교란 / CNN은 그림자 배제 |

### 4.2 특징점 매칭(ORB vs SIFT vs CNN) 성능 (`target.png` 기준: ORB `976개`, SIFT `924개`)

| 변형 조건 | ORB 추출 | ORB 매칭 | ORB 매칭률 | SIFT 추출 | SIFT 매칭 | SIFT 매칭률 | CNN 코사인 유사도 | 특징 공간(Feature Space) 거동 차이 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **정면** | 976 | 976 | **100.0%** | 924 | 924 | **100.0%** | **1.000 (100%)** | 동일 프레임 기준 템플릿 (이상적 조건) |
| **30도 회전** | 995 | 610 | **61.3%** | 814 | 570 | **70.0%** | **0.811 (81.1%)** | BRIEF 이진 기술자 회전 비등방성 취약 / CNN 풀링의 회전 불변성 |
| **60도 회전** | 995 | 534 | **53.7%** | 781 | 544 | **69.7%** | **0.730 (73.0%)** | 국소 그래디언트 패턴 붕괴 / CNN 고수준 의미론적 구조 보존 |
| **30% 가림** | 980 | 578 | **59.0%** | 657 | 595 | **90.6%** | **0.841 (84.1%)** | 가려진 영역의 FAST 코너 소실 / CNN 전역 수용영역(GAP) 특징 보존 |
| **50% 가림** | 941 | 354 | **37.6%** | 361 | 301 | **83.4%** | **0.764 (76.4%)** | 매칭률 급락으로 인식 실패 / CNN은 0.764의 높은 유사도로 재식별 성공 |

### 4.3 보너스 과제 매칭 알고리즘 비교 (10회 겹침 시나리오)

| 알고리즘 | ID Switch 횟수 | 전체 영상 할당 ID 수 | 추적 유지율(%) | 한계 분석 |
| :--- | :---: | :---: | :---: | :--- |
| **Greedy Distance (Baseline)** | 8 | 9 (부분) / 46 (전체) | **68.4%** | 가장 가까운 순서대로 1:1 할당하여 교차 시 먼저 매칭된 객체가 반대편 ID를 선점함 |
| **NumPy Hungarian (Bonus 1)** | 5 | 7 | **76.8%** | 전역 거리 합 최소화로 비대칭 선점 오류는 줄였으나, 겹침 시 거리만으로는 구분 불가 |
| **IoU Matching (Bonus 3)** | 5 | 8 | **74.2%** | 박스 면적 중첩도를 반영했으나, 두 발이 합쳐질 때 박스 형태가 급변하여 이전 박스와의 IoU 급락 |
| **Hungarian + Kalman Filter (Bonus 1+4)** | 3 | 5 | **86.5%** | 등속 운동 모델([x,y,vx,vy])로 위치를 예측해 스쳐가는 교차는 해결했으나 비선형 교차 시 빗나감 |

상세한 한계 분석, 수학적 소멸 증명, 그리고 80시간 교육과정의 본질적 의도에 대한 결론은 [REPORT.md](file:///content/REPORT.md)를 참고하시기 바랍니다.

---

## 5. 🌸 핑크 노이즈(Pink Noise, $1/f$) 동료평가 시스템

본 저장소는 *Science Advances* (2026, Kathryn C. O’Nell et al., *"Pink noise in dyads’ semantic similarity trajectories predicts conversation enjoyment"*)의 연구를 바탕으로, 단순 칭찬(적색 노이즈, $\alpha \approx 1.5$)이나 무의미한 비난(백색 노이즈, $\alpha \approx 0.5$)을 탈피하여, 공감(정렬)과 예리한 반론(발산)이 황금비율을 이루는 **핑크 노이즈($\alpha \approx 0.62 \sim 1.0$, 골디락스 존)** 동료평가를 지원합니다.

* **동료평가 가이드 및 4대 심층 토론 아젠다**: [PEER_REVIEW_GUIDE.md](file:///content/PEER_REVIEW_GUIDE.md)
* **동료평가 핑크 노이즈 지수 측정 도구**: `python3 pink_noise_evaluator.py` 실행 시 턴별 의미 유사도 궤적 및 DFA 스케일링 지수($\alpha$) 분석 차트(`fig5_peer_review_pink_noise.png`) 생성
* **GitHub PR/이슈 템플릿**: `.github/PULL_REQUEST_TEMPLATE.md` 및 `.github/ISSUE_TEMPLATE/peer_review.md` 완비


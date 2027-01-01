"""main.py - OpenCV(고전 CV) 영상 움직임 감지·추적·재인식 애플리케이션.

OpenCV(고전 CV) vs CNN(심층 표현) 비교를 위한 실시간 영상 분석에
기호 AI 계약 검증을 적용했다.

분석 대상 영상: opencv_vs_cnn.MOV (또는 IMG_0591.MOV, 174 Frames,
양발 정지 → 교차 겹침 → 가림 → 재정렬 실측 데이터)
구현 기능:
1. 영상 입출력 및 제어: cv2.VideoCapture, 실시간 FPS 계산/표시,
   키보드 제어 (q: 종료, s: 스냅샷, p: 일시정지)
2. 배경 차분: MOG2 (createBackgroundSubtractorMOG2) 및 absdiff 차영상
   지원, 학습률(learning rate) 설정, 모폴로지(열림/닫힘)
3. 객체 감지: 윤곽선(Contour) 추출, 면적 필터링, 바운딩 박스 및 중심점 계산
4. 다중 객체 추적: tracker.py의 Tracker 클래스 연동
   (Greedy / Hungarian / IoU / Kalman Filter), ID 및 이동 궤적 시각화
5. 특정 물체 재인식: ORB / SIFT 특징점 매칭 기반 타겟 물체 검출 시
   "[TARGET DETECTED] (Target Found)" 표시
6. 보너스 과제 (침입 감지 구역): 마우스 드래그 구역 지정 및 중심점 진입 시
   경고 표시 + 로그 파일(intrusion_log.txt) 기록
7. 기호 AI (Symbolic AI): @symbolic_contract 기반 사전/사후 조건 검증으로
   잘못된 이미지/좌표/임계값 입력 오류를 원천 차단
"""

import argparse
import os
import time
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

from symbolic_verifier import SymbolicContractError, symbolic_contract
from tracker import Tracker

BASE_DIR = (
    "/content"
    if os.path.exists("/content/opencv_vs_cnn.MOV")
    or os.path.exists("/content/IMG_0591.MOV")
    else os.path.dirname(os.path.abspath(__file__))
)
DEFAULT_VIDEO = (
    os.path.join(BASE_DIR, "opencv_vs_cnn.MOV")
    if os.path.exists(os.path.join(BASE_DIR, "opencv_vs_cnn.MOV"))
    else os.path.join(BASE_DIR, "IMG_0591.MOV")
)
DEFAULT_TARGET = os.path.join(BASE_DIR, "target.png")
DEFAULT_OUTPUT = os.path.join(BASE_DIR, "output_tracked.mp4")
DEFAULT_LOG = os.path.join(BASE_DIR, "intrusion_log.txt")

WINDOW_NAME = "OpenCV Real-Time Object Tracking & Re-ID"

# 화면 표시에 쓰는 글꼴과 색 (OpenCV의 색 순서는 B, G, R)
FONT = cv2.FONT_HERSHEY_SIMPLEX
RED = (0, 0, 255)
GREEN = (0, 255, 0)
SKY_BLUE = (255, 255, 0)
YELLOW = (0, 255, 255)
BLACK = (0, 0, 0)


class FeatureTargetMatcher:
    """등록된 타겟 이미지를 프레임에서 ORB/SIFT로 찾는 클래스."""

    def __init__(
        self,
        target_image_path: str,
        method: str = "orb",
        min_match_count: int = 18,
    ):
        """타겟 이미지를 읽고 기준 특징점과 디스크립터를 추출한다.

        method는 "orb" 또는 "sift"이며, 그에 맞는 추출기와 매칭기를 준비한다.
        """
        self.method = method.lower().strip()
        self.min_match_count = int(min_match_count)

        # 기호 AI 사전 검증: 타겟 이미지 존재 및 유효성 확인
        self.target_img = cv2.imread(target_image_path, cv2.IMREAD_COLOR)
        if self.target_img is None or self.target_img.size == 0:
            raise FileNotFoundError(
                "타겟 이미지를 찾을 수 없거나 손상되었습니다: "
                f"{target_image_path}"
            )

        self.target_gray = cv2.cvtColor(self.target_img, cv2.COLOR_BGR2GRAY)
        self.h, self.w = self.target_gray.shape[:2]

        # SIFT 또는 ORB 특징점 추출기 및 거리 측정 방식(L2 노름 vs 해밍 거리)
        # 설정
        if self.method == "sift":
            self.detector = cv2.SIFT_create(nfeatures=800)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            self.ratio_thresh = 0.72
        elif self.method == "orb":
            self.detector = cv2.ORB_create(nfeatures=1000)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            self.ratio_thresh = 0.75
        else:
            raise SymbolicContractError(
                f"지원하지 않는 특징점 알고리즘입니다: {self.method}"
            )

        # 타겟 물체의 특징점(Keypoints)과 디스크립터(Descriptors) 사전 계산
        self.kp_target, self.des_target = self.detector.detectAndCompute(
            self.target_gray, None
        )

    @symbolic_contract(
        role=(
            "현재 그레이스케일 프레임에서 타겟 물체의 특징점을 매칭하여 검출 "
            "여부와 투영 좌표를 반환하는 메소드"
        ),
        pre=lambda self, frame_gray: (
            isinstance(frame_gray, np.ndarray)
            and frame_gray.ndim == 2
            and frame_gray.size > 0
        ),
        post=lambda res: (
            isinstance(res, tuple)
            and len(res) == 4
            and isinstance(res[0], bool)
            and res[1] >= 0
            and res[2] >= 0
        ),
    )
    def match_frame(
        self, frame_gray: np.ndarray
    ) -> Tuple[bool, int, int, Optional[np.ndarray]]:
        """회색조 프레임에서 타겟 물체를 찾는다.

        Lowe's Ratio Test와 RANSAC 호모그래피로 등장 여부를 판별하고
        (발견 여부, 매칭 수, 타겟 특징점 수, 외곽선 좌표)를 반환한다.
        """
        if self.des_target is None or len(self.kp_target) == 0:
            return False, 0, 0, None

        # 현재 프레임에서 특징점 및 디스크립터 추출
        kp_frame, des_frame = self.detector.detectAndCompute(frame_gray, None)
        if des_frame is None or len(kp_frame) < 4:
            return False, 0, len(self.kp_target), None

        # k-NN (k=2) 매칭 후 Lowe's Ratio Test로 모호한 매칭 제거
        raw_matches = self.matcher.knnMatch(self.des_target, des_frame, k=2)
        good_matches = []
        for m_n in raw_matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < self.ratio_thresh * n.distance:
                    good_matches.append(m)

        found = len(good_matches) >= self.min_match_count
        corners_projected = None

        # 충분한 매칭점이 확보된 경우 RANSAC 기반 호모그래피(Homography) 행렬을
        # 추정하여 기하학적 일관성 검증
        if found:
            src_pts = np.float32(
                [self.kp_target[m.queryIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)
            dst_pts = np.float32(
                [kp_frame[m.trainIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)
            homography, mask = cv2.findHomography(
                src_pts, dst_pts, cv2.RANSAC, 5.0
            )
            if homography is not None:
                inliers = int(mask.ravel().sum()) if mask is not None else 0
                if inliers >= max(10, self.min_match_count // 2):
                    pts = np.float32(
                        [
                            [0, 0],
                            [0, self.h - 1],
                            [self.w - 1, self.h - 1],
                            [self.w - 1, 0],
                        ]
                    ).reshape(-1, 1, 2)
                    corners_projected = np.int32(
                        cv2.perspectiveTransform(pts, homography)
                    )
                else:
                    found = False
            else:
                found = False

        return found, len(good_matches), len(self.kp_target), corners_projected


class IntrusionZoneMonitor:
    """[보너스 과제 2] 사각형 침입 감지 구역을 감시하는 클래스.

    추적 객체의 중심점이 들어오면 로그 파일에 기록한다.
    """

    def __init__(
        self,
        default_rect: Tuple[int, int, int, int] = (930, 180, 1740, 840),
        log_path: str = "/content/intrusion_log.txt",
    ):
        """구역 좌표와 드래그 상태를 정하고 로그 파일을 새로 만든다."""
        self.rect: Tuple[int, int, int, int] = default_rect
        self.drawing: bool = False
        self.start_pt: Tuple[int, int] = (0, 0)
        self.log_path = log_path
        self.logged_events: List[str] = []

        # 로그 파일 초기화 및 컬럼 헤더 기록
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("=== Intrusion Detection Log ===\n")
            f.write(
                "Timestamp | Frame | Object_ID | Centroid(x,y) | "
                "Zone(x1,y1,x2,y2)\n"
            )

    def mouse_callback(
        self, event: int, x: int, y: int, flags: int, param: object
    ) -> None:
        """마우스 드래그로 침입 감지 사각형(rect)을 바꾼다."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            x1, y1 = min(self.start_pt[0], x), min(self.start_pt[1], y)
            x2, y2 = max(self.start_pt[0], x), max(self.start_pt[1], y)
            self.rect = (x1, y1, x2, y2)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            x1, y1 = min(self.start_pt[0], x), min(self.start_pt[1], y)
            x2, y2 = max(self.start_pt[0], x), max(self.start_pt[1], y)
            if (x2 - x1) > 20 and (y2 - y1) > 20:
                self.rect = (x1, y1, x2, y2)

    @symbolic_contract(
        role=(
            "추적 중인 객체들의 중심점이 침입 감지 구역 내부에 진입했는지 "
            "판별하고 로그 파일에 기록하는 메소드"
        ),
        pre=lambda self, frame_idx, tracked_objects: (
            frame_idx >= 0 and isinstance(tracked_objects, dict)
        ),
        post=lambda res: isinstance(res, list),
    )
    def check_and_log(
        self, frame_idx: int, tracked_objects: dict
    ) -> List[int]:
        """구역 안에 들어온 객체를 로그에 남기고 ID 목록을 반환한다."""
        x1, y1, x2, y2 = self.rect
        intruding_ids: List[int] = []
        for obj_id, info in tracked_objects.items():
            cx, cy = info["centroid"]
            # 현재 프레임에서 실제로 검출(disappeared == 0)된 객체의 중심점이
            # 구역 내부에 있는지 확인
            if x1 <= cx <= x2 and y1 <= cy <= y2 and info["disappeared"] == 0:
                intruding_ids.append(obj_id)
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                entry = (
                    f"{ts} | Frame {frame_idx:04d} | ID:{obj_id} | "
                    f"({cx}, {cy}) | ({x1},{y1},{x2},{y2})"
                )
                self.logged_events.append(entry)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(entry + "\n")
        return intruding_ids


@symbolic_contract(
    role=(
        "타겟 이미지 파일이 없을 경우 원본 영상의 첫 프레임에서 특정 "
        "물체(신발/오브젝트) 영역을 크롭하여 생성하는 함수"
    ),
    pre=lambda video_path, target_path=DEFAULT_TARGET: (
        isinstance(video_path, str) and len(video_path) > 0
    ),
    post=lambda res: isinstance(res, str) and os.path.exists(res),
)
def ensure_default_target_image(
    video_path: str, target_path: str = DEFAULT_TARGET
) -> str:
    """타겟 이미지가 없으면 영상의 첫 프레임에서 잘라 저장한다.

    이미 있으면 그대로 두고, 두 경우 모두 이미지 경로를 반환한다.
    """
    if os.path.exists(target_path):
        return target_path

    cap = cv2.VideoCapture(video_path)
    ret, frame0 = cap.read()
    cap.release()
    if not ret or frame0 is None:
        raise RuntimeError(
            f"비디오에서 첫 프레임을 읽을 수 없습니다: {video_path}"
        )

    # opencv_vs_cnn.MOV 신발 물체 영역 추출 (y: 150~820, x: 100~460)
    h, w = frame0.shape[:2]
    y1, y2 = int(h * 0.08), int(h * 0.43)
    x1, x2 = int(w * 0.09), int(w * 0.43)
    crop = frame0[y1:y2, x1:x2]
    cv2.imwrite(target_path, crop)
    return target_path


def _blur_gray(frame: np.ndarray) -> np.ndarray:
    """컬러 프레임을 회색조로 바꾸고 노이즈를 줄이려고 흐리게 한다."""
    return cv2.GaussianBlur(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (11, 11), 0
    )


def clean_foreground_mask(fg_mask: np.ndarray) -> np.ndarray:
    """전경 마스크의 작은 점을 지우고 끊어진 부위를 이어 붙인다.

    열림(MORPH_OPEN)으로 미세 노이즈를 제거한 뒤, 닫힘(MORPH_CLOSE)으로
    떨어진 부위를 한 덩어리로 결합한다.
    """
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    opened = cv2.morphologyEx(
        fg_mask, cv2.MORPH_OPEN, open_kernel, iterations=1
    )
    return cv2.morphologyEx(
        opened, cv2.MORPH_CLOSE, close_kernel, iterations=2
    )


def _is_valid_detection_input(
    frame: np.ndarray,
    bg_subtractor: Optional[cv2.BackgroundSubtractor],
    ref_gray: Optional[np.ndarray],
    bg_method: str = "mog2",
    learning_rate: float = 0.002,
    min_area: float = 15000.0,
) -> bool:
    """움직임 검출 함수의 사전조건(컬러 프레임, 양수 면적)을 확인한다."""
    return isinstance(frame, np.ndarray) and frame.ndim == 3 and min_area > 0


@symbolic_contract(
    role=(
        "배경 차분(MOG2 또는 absdiff)과 모폴로지 연산, 윤곽선 면적 필터링을 "
        "통해 움직이는 객체의 바운딩 박스를 검출하는 함수"
    ),
    pre=_is_valid_detection_input,
    post=lambda res: (
        isinstance(res, tuple)
        and len(res) == 2
        and isinstance(res[0], list)
        and isinstance(res[1], np.ndarray)
    ),
)
def detect_moving_objects(
    frame: np.ndarray,
    bg_subtractor: Optional[cv2.BackgroundSubtractor],
    ref_gray: Optional[np.ndarray],
    bg_method: str = "mog2",
    learning_rate: float = 0.002,
    min_area: float = 15000.0,
) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    """배경 차분으로 움직이는 객체를 찾는다.

    min_area 이상인 객체의 바운딩 박스 목록(왼쪽부터)과 전경 마스크를
    반환한다.
    """
    if bg_method == "absdiff":
        # 직접 차영상(absdiff) 방식: 기준 배경 프레임과 현재 프레임 간의 절대
        # 밝기 차이 계산
        gray = _blur_gray(frame)
        diff = cv2.absdiff(ref_gray, gray)
        _, fg_mask = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
    else:
        # MOG2 가우시안 혼합 배경 모델링 방식: 그림자(127)를 제외하고 순수
        # 전경(255)만 이진화
        raw_mask = bg_subtractor.apply(frame, learningRate=learning_rate)
        _, fg_mask = cv2.threshold(raw_mask, 200, 255, cv2.THRESH_BINARY)

    fg_mask = clean_foreground_mask(fg_mask)

    # 외곽 윤곽선(Contour) 추출 및 최소 면적(min_area) 필터링
    contours, _ = cv2.findContours(
        fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    bboxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        bboxes.append((x, y, w, h))

    # 좌측에서 우측 순서로 정렬하여 일관성 유지
    bboxes.sort(key=lambda b: b[0])
    return bboxes, fg_mask


def _open_video(video_source: str) -> cv2.VideoCapture:
    """비디오 파일이나 웹캠('0')을 열고, 열 수 없으면 오류를 낸다."""
    cap = cv2.VideoCapture(0 if video_source == "0" else video_source)
    if not cap.isOpened():
        raise RuntimeError(f"비디오 소스를 열 수 없습니다: {video_source}")
    return cap


def _frame_size(cap: cv2.VideoCapture) -> Tuple[int, int]:
    """영상의 (너비, 높이)를 구한다."""
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return width, height


def _create_writer(
    output_path: Optional[str], cap: cv2.VideoCapture
) -> Optional[cv2.VideoWriter]:
    """입력과 같은 크기와 FPS로 저장할 객체를 만든다.

    저장 경로가 없으면 None을 반환한다.
    """
    if not output_path:
        return None
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(output_path, fourcc, src_fps, _frame_size(cap))


def _default_intrusion_zone(
    width: int, height: int
) -> Tuple[int, int, int, int]:
    """영상 방향(세로/가로)에 맞는 기본 침입 감지 구역을 정한다."""
    if width < height:
        return (
            int(width * 0.1),
            int(height * 0.2),
            int(width * 0.9),
            int(height * 0.85),
        )
    return (930, 180, 1740, 840)


def _open_window(headless: bool, monitor: IntrusionZoneMonitor) -> None:
    """화면을 쓰는 경우 창을 열고 마우스로 구역을 지정하게 한다."""
    if headless:
        return
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, monitor.mouse_callback)


def _close_video(
    cap: cv2.VideoCapture, writer: Optional[cv2.VideoWriter], headless: bool
) -> None:
    """열어 둔 입력 영상, 결과 영상, 창을 닫는다."""
    cap.release()
    if writer is not None:
        writer.release()
    if not headless:
        cv2.destroyAllWindows()


def _draw_zone(
    display: np.ndarray,
    rect: Tuple[int, int, int, int],
    intruding_ids: List[int],
) -> None:
    """침입 감지 구역을 그리고, 침입이 있으면 빨간색으로 표시한다."""
    x1, y1, x2, y2 = rect
    color = RED if intruding_ids else (255, 200, 0)
    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        display,
        "Intrusion Zone (Bonus)",
        (x1 + 8, y1 + 28),
        FONT,
        0.75,
        color,
        2,
    )


def _draw_target(
    display: np.ndarray, target_result: tuple, feature_method: str
) -> None:
    """특정 물체를 찾은 경우 외곽선과 매칭 수를 표시한다."""
    found, good_matches, total_kp, polygon = target_result
    if not found:
        return
    if polygon is not None:
        cv2.polylines(display, [polygon], True, SKY_BLUE, 3, cv2.LINE_AA)
    cv2.putText(
        display,
        f"[TARGET DETECTED] Target Found ({feature_method.upper()}: "
        f"{good_matches}/{total_kp})",
        (30, display.shape[0] - 45),
        FONT,
        0.95,
        YELLOW,
        3,
    )


def _draw_trajectory(
    display: np.ndarray, trajectory: List[Tuple[int, int]]
) -> None:
    """객체의 이동 경로를 최근일수록 굵은 빨간색 선으로 잇는다."""
    for k in range(1, len(trajectory)):
        if trajectory[k - 1] is None or trajectory[k] is None:
            continue
        thickness = max(2, int(np.sqrt(k / float(len(trajectory))) * 5))
        cv2.line(
            display,
            trajectory[k - 1],
            trajectory[k],
            RED,
            thickness,
            cv2.LINE_AA,
        )


def _draw_tracked_objects(
    display: np.ndarray, tracked: dict, use_kalman: bool
) -> None:
    """현재 검출된 객체의 박스, ID, 중심점, 예측 위치, 궤적을 그린다."""
    for obj_id, info in tracked.items():
        if info["disappeared"] > 0:
            continue
        x, y, w, h = info["bbox"]
        cv2.rectangle(display, (x, y), (x + w, y + h), GREEN, 3)
        cv2.rectangle(display, (x, max(0, y - 36)), (x + 110, y), GREEN, -1)
        cv2.putText(
            display,
            f"ID:{obj_id}",
            (x + 8, max(26, y - 8)),
            FONT,
            0.85,
            BLACK,
            2,
        )
        cv2.circle(display, info["centroid"], 7, RED, -1)
        if use_kalman and "predicted" in info:
            cv2.circle(display, info["predicted"], 6, SKY_BLUE, 2)
        _draw_trajectory(display, info["trajectory"])


def _draw_messages(
    display: np.ndarray, intruding_ids: List[int], status_text: str
) -> None:
    """침입 경고(있을 때만), 상태 문구, 조작 안내를 화면에 표시한다."""
    height, width = display.shape[:2]
    if intruding_ids:
        cv2.putText(
            display,
            f"WARNING: INTRUSION DETECTED (ID: {intruding_ids})",
            (width // 2 - 280, 55),
            FONT,
            1.0,
            RED,
            3,
        )
    cv2.putText(display, status_text, (30, 48), FONT, 0.95, (50, 255, 50), 2)
    cv2.putText(
        display,
        "Press 'q' to quit, 's' to save snapshot, 'p' to pause",
        (30, height - 12),
        FONT,
        0.65,
        (220, 220, 220),
        2,
    )


def _save_snapshot(
    display: np.ndarray, snapshot_count: int, frame_idx: int
) -> None:
    """현재 화면을 /content 폴더에 PNG 파일로 저장한다."""
    snap_name = (
        f"/content/snapshot_{snapshot_count:03d}_frame{frame_idx:04d}.png"
    )
    cv2.imwrite(snap_name, display)


def _make_frame_log(
    frame_idx: int,
    bboxes: list,
    tracked: dict,
    target_result: tuple,
    intruding_ids: List[int],
) -> dict:
    """한 프레임의 분석 결과를 사전 하나로 정리한다."""
    visible = {
        oid: info for oid, info in tracked.items() if info["disappeared"] == 0
    }
    return {
        "frame": frame_idx,
        "num_detections": len(bboxes),
        "active_ids": list(visible),
        "all_ids": list(tracked.keys()),
        "centroids": {oid: info["centroid"] for oid, info in visible.items()},
        "target_found": target_result[0],
        "good_matches": target_result[1],
        "intruding_ids": intruding_ids,
    }


@symbolic_contract(
    role=(
        "비디오 스트림을 프레임 단위로 읽어 객체 감지, 다중 객체 추적, 특징점 "
        "재인식, 침입 감지를 통합 실행하는 메인 파이프라인 함수"
    ),
    post=lambda res: isinstance(res, dict) and res.get("total_frames", 0) > 0,
)
def run_video_analysis(
    video_source: str = DEFAULT_VIDEO,
    target_path: str = DEFAULT_TARGET,
    output_path: Optional[str] = DEFAULT_OUTPUT,
    bg_method: str = "mog2",
    learning_rate: float = 0.002,
    match_mode: str = "greedy",
    use_kalman: bool = False,
    feature_method: str = "orb",
    min_area: float = 15000.0,
    headless: bool = True,
) -> dict:
    """비디오 분석 파이프라인을 실행하고 정량 통계를 반환한다.

    output_path가 있으면 분석 결과를 그린 영상도 저장한다.
    """
    target_path = ensure_default_target_image(video_source, target_path)

    cap = _open_video(video_source)
    writer = _create_writer(output_path, cap)

    # 배경 차분기, 다중 객체 추적기, 특징점 매칭기, 침입 감지 모니터 객체 생성
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=300, varThreshold=36, detectShadows=True
    )
    tracker = Tracker(
        max_disappeared=12,
        max_distance=260.0,
        min_iou=0.05,
        max_trajectory_len=90,
        mode=match_mode,
        use_kalman=use_kalman,
    )
    target_matcher = FeatureTargetMatcher(
        target_image_path=target_path,
        method=feature_method,
        min_match_count=18,
    )
    intrusion_monitor = IntrusionZoneMonitor(
        default_rect=_default_intrusion_zone(*_frame_size(cap)),
        log_path=DEFAULT_LOG,
    )
    _open_window(headless, intrusion_monitor)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ref_gray = None
    frame_idx = 0
    paused = False
    snapshot_count = 0
    fps_history: List[float] = []
    frame_logs: List[dict] = []

    while True:
        t_start = time.perf_counter()
        if not paused:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if ref_gray is None:
                ref_gray = _blur_gray(frame)

            # 1단계: 배경 차분 및 움직이는 객체 바운딩 박스 검출
            bboxes, _ = detect_moving_objects(
                frame=frame,
                bg_subtractor=bg_subtractor,
                ref_gray=ref_gray,
                bg_method=bg_method,
                learning_rate=learning_rate,
                min_area=min_area,
            )
            # 2단계: 다중 객체 추적기(Tracker)로 ID 부여 및 이동 궤적 업데이트
            tracked = tracker.update(bboxes)
            # 3단계: 특징점 매칭(ORB/SIFT)으로 등록된 특정 물체 재인식
            target_result = target_matcher.match_frame(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            )
            # 4단계: 침입 감지 구역 진입 여부 확인 및 로그 기록
            intruding_ids = intrusion_monitor.check_and_log(frame_idx, tracked)

            # 5단계: 분석 결과를 화면 위에 그리기
            display = frame.copy()
            _draw_zone(display, intrusion_monitor.rect, intruding_ids)
            _draw_target(display, target_result, feature_method)
            _draw_tracked_objects(display, tracked, use_kalman)

            current_fps = 1.0 / max(1e-6, time.perf_counter() - t_start)
            fps_history.append(current_fps)
            _draw_messages(
                display,
                intruding_ids,
                f"FPS: {current_fps:.1f} | Frame: {frame_idx}/{total_frames}"
                f" | Mode: {match_mode.upper()}",
            )

            if writer is not None:
                writer.write(display)
            frame_logs.append(
                _make_frame_log(
                    frame_idx, bboxes, tracked, target_result, intruding_ids
                )
            )
            frame_idx += 1

        # 키보드 제어 이벤트 처리 (q: 종료, s: 스냅샷 저장, p: 일시정지 토글)
        if not headless:
            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1 if not paused else 30) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                _save_snapshot(display, snapshot_count, frame_idx)
                snapshot_count += 1
            elif key == ord("p"):
                paused = not paused

    _close_video(cap, writer, headless)

    return {
        "total_frames": frame_idx,
        "avg_fps": float(np.mean(fps_history)) if fps_history else 0.0,
        "total_unique_ids": tracker.next_object_id - 1,
        "target_detected_frames": sum(
            1 for log in frame_logs if log["target_found"]
        ),
        "intrusion_frames": sum(
            1 for log in frame_logs if log["intruding_ids"]
        ),
        "frame_logs": frame_logs,
    }


def parse_args() -> argparse.Namespace:
    """애플리케이션 실행을 위한 명령행 인자를 파싱한다."""
    parser = argparse.ArgumentParser(
        description=(
            "OpenCV Real-Time Object Tracking & Feature Re-ID Application"
        )
    )
    parser.add_argument(
        "--video",
        type=str,
        default=DEFAULT_VIDEO,
        help="입력 비디오 파일 경로 또는 '0'(웹캠)",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=DEFAULT_TARGET,
        help="재인식할 타겟 물체 이미지 경로",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help="분석 결과 오버레이 비디오 저장 경로",
    )
    parser.add_argument(
        "--bg-method",
        type=str,
        default="mog2",
        choices=["mog2", "absdiff"],
        help="배경 차분 알고리즘 선택 (mog2 또는 absdiff)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.002,
        help="MOG2 배경 학습률 (예: 0.001, 0.01, 0.05)",
    )
    parser.add_argument(
        "--match-mode",
        type=str,
        default="greedy",
        choices=["greedy", "hungarian", "iou"],
        help="객체 매칭 알고리즘 선택 (greedy, hungarian, iou)",
    )
    parser.add_argument(
        "--use-kalman",
        action="store_true",
        help="Kalman Filter 위치 예측 활성화 여부",
    )
    parser.add_argument(
        "--feature-method",
        type=str,
        default="orb",
        choices=["orb", "sift"],
        help="특징점 추출 알고리즘 선택 (orb 또는 sift)",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=15000.0,
        help="윤곽선 최소 면적 임계값",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="GUI 창(cv2.imshow) 출력 활성화 (로컬 데스크톱 환경용)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = run_video_analysis(
        video_source=args.video,
        target_path=args.target,
        output_path=args.output,
        bg_method=args.bg_method,
        learning_rate=args.learning_rate,
        match_mode=args.match_mode,
        use_kalman=args.use_kalman,
        feature_method=args.feature_method,
        min_area=args.min_area,
        headless=not args.gui,
    )
    print("=== Video Analysis Summary ===")
    print(f"Processed Frames      : {summary['total_frames']}")
    print(f"Average FPS           : {summary['avg_fps']:.2f}")
    print(f"Total Assigned IDs    : {summary['total_unique_ids']}")
    print(
        f"Target Detected Frames: {summary['target_detected_frames']}"
        f"/{summary['total_frames']}"
    )
    print(
        f"Intrusion Alert Frames: {summary['intrusion_frames']}"
        f"/{summary['total_frames']}"
    )

"""tracker.py - 고전적 컴퓨터 비전 기반 다중 객체 추적기.

Multi-Object Tracker에 기호 AI(Symbolic AI) 계약 검증을 적용했다.

구현 기능 요약:
1. 필수 요구사항:
   - 이전 프레임과 현재 프레임 객체 중심점 간
     유클리드 거리(Euclidean Distance) 계산
   - 가장 가까운 객체끼리 동일 ID로 매칭 (Greedy Distance Matching)
   - 일정 프레임(max_disappeared) 이상 등장하지 않는 객체 ID 자동 삭제
   - 새로 등장한 객체에 새로운 고유 ID 부여
   - 각 객체의 이동 경로(Trajectory) 저장 및 관리
2. 보너스 과제:
   - [보너스 1] scipy 없이 순수 NumPy만으로 구현한 Hungarian Algorithm
     (Munkres 최적 할당 알고리즘)
   - [보너스 3] 중심점 거리 대신 바운딩 박스
     IoU(Intersection over Union) 기반 매칭
   - [보너스 4] cv2.KalmanFilter를 활용한 객체 다음 위치 예측 및
     예측값 기반 매칭
3. 기호 AI (Symbolic AI) 적용:
   - 호어 논리(Hoare Logic: {Precondition} Method {Postcondition}) 기반
     @symbolic_contract 데코레이터와 클래스 불변식
     (_assert_symbolic_invariants)을 통해 행렬 차원, 거리 비음수성,
     단사(1:1) 매칭, 사전 키 집합 일치성 오류를 원천 차단한다.
"""

from collections import OrderedDict, deque
from typing import Dict, List, Tuple

import cv2
import numpy as np

from symbolic_verifier import SymbolicContractError, symbolic_contract


@symbolic_contract(
    role=(
        "두 바운딩 박스(x, y, w, h) 간의 교집합 대비 합집합 비율(IoU)을 "
        "계산하는 함수"
    ),
    pre=lambda box_a, box_b: (
        len(box_a) == 4
        and len(box_b) == 4
        and box_a[2] >= 0
        and box_a[3] >= 0
        and box_b[2] >= 0
        and box_b[3] >= 0
    ),
    post=lambda res: isinstance(res, float) and (0.0 <= res <= 1.0 + 1e-9),
    pre_msg=(
        "바운딩 박스는 (x, y, w, h) 4원소 튜플이어야 하며 너비(w)와 높이(h)는 "
        "0 이상이어야 합니다."
    ),
    post_msg="IoU 결과값은 반드시 [0.0, 1.0] 범위의 실수여야 합니다.",
)
def compute_iou(
    box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]
) -> float:
    """두 바운딩 박스 (x, y, w, h)의 IoU를 0~1 사이 실수로 계산한다."""
    # 교집합 사각형의 좌상단(x1, y1) 및 우하단(x2, y2) 좌표 계산
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[0] + box_a[2], box_b[0] + box_b[2])
    y2 = min(box_a[1] + box_a[3], box_b[1] + box_b[3])

    # 교집합 영역의 너비와 높이 계산 (겹치지 않으면 0)
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = float(inter_w * inter_h)

    # 교집합 면적이 0 이하이면 나눗셈 없이 즉시 0.0 반환 (0 나눗셈 방지)
    if inter_area <= 0.0:
        return 0.0

    # 각 박스의 면적과 합집합 면적 계산
    area_a = float(box_a[2] * box_a[3])
    area_b = float(box_b[2] * box_b[3])
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0

    return float(np.clip(inter_area / union_area, 0.0, 1.0))


def _find_free_column(
    cost: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    p: np.ndarray,
    way: np.ndarray,
) -> int:
    """p[0]에 넣어 둔 행에서 출발해 아직 비어 있는 열 번호를 찾는다.

    찾는 동안 쌍대 변수 u, v와 경로 배열 way를 직접 갱신한다.
    """
    n_cols = cost.shape[1]
    j0 = 0
    minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
    used = np.zeros(n_cols + 1, dtype=bool)

    while True:
        used[j0] = True
        i0 = p[j0]
        delta = np.inf
        j1 = 0
        # 아직 방문하지 않은 열 j에 대해 여유값(Slack) 갱신
        for j in range(1, n_cols + 1):
            if not used[j]:
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
        # 쌍대 변수(Potential) 업데이트
        for j in range(n_cols + 1):
            if used[j]:
                u[p[j]] += delta
                v[j] -= delta
            else:
                minv[j] -= delta
        j0 = j1
        if p[j0] == 0:
            return j0


@symbolic_contract(
    role=(
        "scipy 없이 순수 NumPy만을 사용하여 비용 행렬의 전역 최적 1:1 할당 "
        "쌍을 구하는 Hungarian 알고리즘 함수"
    ),
    pre=lambda cost_matrix: (
        isinstance(cost_matrix, np.ndarray)
        and cost_matrix.ndim == 2
        and np.all(np.isfinite(cost_matrix))
    ),
    post=lambda res: (
        isinstance(res, list)
        and len({r for r, _ in res}) == len(res)
        and len({c for _, c in res}) == len(res)
    ),
    pre_msg=(
        "비용 행렬(cost_matrix)은 유한한 실수로 구성된 2차원 NumPy 배열이어야 "
        "합니다."
    ),
    post_msg=(
        "할당 결과는 행과 열 인덱스가 각각 중복되지 않는 단사(1:1) 매칭 "
        "리스트여야 합니다."
    ),
)
def hungarian_algorithm_numpy(
    cost_matrix: np.ndarray,
) -> List[Tuple[int, int]]:
    """[보너스 과제 1] 전체 비용이 가장 작은 1:1 매칭을 구한다.

    scipy 없이 순수 NumPy만으로 구현한 Hungarian Algorithm으로,
    (행, 열) 번호 쌍을 행 순서로 정렬해 반환한다.
    """
    # 빈 행렬이 입력된 경우 빈 매칭 리스트 반환
    if cost_matrix.size == 0:
        return []

    n_rows, n_cols = cost_matrix.shape
    transposed = False

    # 알고리즘은 행의 개수 <= 열의 개수(n_rows <= n_cols)를 가정하므로, 행이 더
    # 많으면 전치(Transpose) 수행
    if n_rows > n_cols:
        cost = cost_matrix.T.copy().astype(np.float64)
        n_rows, n_cols = cost.shape
        transposed = True
    else:
        cost = cost_matrix.copy().astype(np.float64)

    # 쌍대 변수(Dual potentials) u, v 및 매칭 경로 배열 p, way 초기화 (1-based
    # 인덱싱 사용)
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    # 각 행 i에 대해 최단 증가 경로(Augmenting Path) 탐색
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = _find_free_column(cost, u, v, p, way)
        # 역추적(Backtracking)을 통해 매칭 경로 반전
        while j0 != 0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    # 1-based 인덱스를 0-based (row, col) 쌍으로 변환
    assignments: List[Tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r = int(p[j] - 1)
            c = int(j - 1)
            if transposed:
                assignments.append((c, r))
            else:
                assignments.append((r, c))

    assignments.sort(key=lambda pair: pair[0])
    return assignments


class SingleKalmanFilter:
    """[보너스 과제 4] 객체 하나의 위치와 속도를 추정하는 칼만 필터.

    cv2.KalmanFilter를 활용하여 다음 프레임 위치를 예측하고 보정한다.
    """

    def __init__(self, init_x: float, init_y: float):
        """초기 중심점 좌표로 상태 행렬과 공분산 행렬을 초기화한다."""
        # 4차원 상태 벡터 [x, y, vx, vy]^T 및 2차원 관측 벡터 [x, y]^T 설정
        self.kf = cv2.KalmanFilter(4, 2)

        # 상태 전이 행렬 F (등속 직선 운동 모델)
        # x_t = x_{t-1} + vx, y_t = y_{t-1} + vy
        self.kf.transitionMatrix = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

        # 관측 행렬 H (상태 벡터에서 위치 x, y만 관측함)
        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=np.float32,
        )

        # 프로세스 노이즈 공분산(Q), 관측 노이즈 공분산(R), 사후 오차 공분산(P)
        # 설정
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.kf.statePost = np.array(
            [[init_x], [init_y], [0.0], [0.0]], dtype=np.float32
        )

    @symbolic_contract(
        role=(
            "칼만 필터의 상태 전이 모델을 통해 현재 프레임의 예상 중심점 (px, "
            "py)를 예측하는 메소드"
        ),
        post=lambda res: (
            isinstance(res, tuple)
            and len(res) == 2
            and all(isinstance(v, int) for v in res)
        ),
    )
    def predict(
        self,
    ) -> Tuple[int, int]:
        """등속 운동 모델로 현재 프레임의 예상 중심점을 구한다."""
        pred = self.kf.predict()
        return int(round(float(pred[0, 0]))), int(round(float(pred[1, 0])))

    @symbolic_contract(
        role=(
            "실제 검출된 중심점 좌표(x, y)를 관측값으로 입력받아 칼만 필터 "
            "상태를 보정(Update)하는 메소드"
        ),
        post=lambda res: (
            isinstance(res, tuple)
            and len(res) == 2
            and all(isinstance(v, int) for v in res)
        ),
    )
    def correct(self, x: float, y: float) -> Tuple[int, int]:
        """실제 관측된 중심점 (x, y)로 필터 상태를 보정한다.

        보정된 중심점 좌표를 정수로 반환한다.
        """
        measurement = np.array(
            [[np.float32(x)], [np.float32(y)]], dtype=np.float32
        )
        est = self.kf.correct(measurement)
        return int(round(float(est[0, 0]))), int(round(float(est[1, 0])))


class Tracker:
    """다중 객체 추적 클래스 (Multi-Object Tracker).

    - 객체 ID 등록(register)과 미등장 객체 삭제(deregister)
    - 거리/IoU/Hungarian/Kalman 기반 매칭(update)
    - 이동 궤적(trajectories) 저장
    - 기호 AI 상태 불변식 검증(_assert_symbolic_invariants)
    """

    def __init__(
        self,
        max_disappeared: int = 15,
        max_distance: float = 220.0,
        min_iou: float = 0.05,
        max_trajectory_len: int = 90,
        mode: str = "greedy",
        use_kalman: bool = False,
    ):
        """추적 상태를 담을 사전들과 하이퍼파라미터를 초기화한다."""
        # 다음에 새로 등장할 객체에 부여할 고유 ID 번호 (1부터 시작)
        self.next_object_id: int = 1

        # ID별 현재 중심점 (cx, cy), 바운딩 박스 (x, y, w, h), 미검출 프레임
        # 수, 이동 궤적(deque) 저장소
        self.objects: "OrderedDict[int, Tuple[int, int]]" = OrderedDict()
        self.bboxes: "OrderedDict[int, Tuple[int, int, int, int]]" = (
            OrderedDict()
        )
        self.disappeared: "OrderedDict[int, int]" = OrderedDict()
        self.trajectories: "OrderedDict[int, deque]" = OrderedDict()

        # 칼만 필터 활성화 시 ID별 칼만 필터 인스턴스 및 예측 좌표 저장소
        self.kalman_filters: Dict[int, SingleKalmanFilter] = {}
        self.predicted_centers: Dict[int, Tuple[int, int]] = {}

        # 하이퍼파라미터 설정
        self.max_disappeared = int(max_disappeared)
        self.max_distance = float(max_distance)
        self.min_iou = float(min_iou)
        self.max_trajectory_len = int(max_trajectory_len)
        self.mode = mode.lower().strip()
        self.use_kalman = bool(use_kalman)

        # 기호 AI 사전 검증: 허용된 매칭 모드인지 확인
        if self.mode not in ("greedy", "hungarian", "iou"):
            raise SymbolicContractError(
                f"지원하지 않는 매칭 모드입니다: {self.mode}"
            )

    def _assert_symbolic_invariants(
        self,
    ) -> None:
        """[기호 AI 불변식 검증] 내부 상태가 어긋나면 오류를 낸다.

        사전들의 키 집합이 같은지, 미검출 횟수가 허용 범위 안인지,
        궤적이 비어 있지 않은지 확인한다.
        """
        keys_obj = set(self.objects.keys())
        keys_box = set(self.bboxes.keys())
        keys_dis = set(self.disappeared.keys())
        keys_trj = set(self.trajectories.keys())

        # 불변식 1: 4개 핵심 상태 사전의 ID 키 집합은 언제나 완벽히 동일해야 함
        if not (keys_obj == keys_box == keys_dis == keys_trj):
            raise SymbolicContractError(
                "Tracker 내부 상태 사전(objects, bboxes, disappeared, "
                "trajectories)의 키 집합이 일치하지 않습니다."
            )

        # 불변식 2: 모든 활성 ID의 미검출 프레임 수는 0 이상 max_disappeared
        # 이하여야 하며, 궤적은 최소 1개 이상의 좌표를 가져야 함
        for oid, d_cnt in self.disappeared.items():
            if not (0 <= d_cnt <= self.max_disappeared):
                raise SymbolicContractError(
                    f"ID {oid}의 disappeared 카운터({d_cnt})가 허용 범위 [0, "
                    f"{self.max_disappeared}]를 벗어났습니다."
                )
            if len(self.trajectories[oid]) == 0:
                raise SymbolicContractError(
                    f"ID {oid}의 이동 궤적(trajectory)이 비어 있습니다."
                )

    @symbolic_contract(
        role=(
            "새로 감지된 바운딩 박스에 새로운 고유 ID를 부여하고 상태 사전에 "
            "등록하는 메소드"
        ),
        pre=lambda self, bbox: len(bbox) == 4 and bbox[2] > 0 and bbox[3] > 0,
        post=lambda res: isinstance(res, int) and res >= 1,
    )
    def register(self, bbox: Tuple[int, int, int, int]) -> int:
        """새로운 객체를 등록하고 고유 ID를 부여한다."""
        x, y, w, h = bbox
        cx = int(round(x + w / 2.0))
        cy = int(round(y + h / 2.0))

        obj_id = self.next_object_id
        self.objects[obj_id] = (cx, cy)
        self.bboxes[obj_id] = bbox
        self.disappeared[obj_id] = 0
        self.trajectories[obj_id] = deque(maxlen=self.max_trajectory_len)
        self.trajectories[obj_id].append((cx, cy))

        # 칼만 필터 사용 시 새 객체 전용 칼만 필터 생성
        if self.use_kalman:
            self.kalman_filters[obj_id] = SingleKalmanFilter(cx, cy)
            self.predicted_centers[obj_id] = (cx, cy)

        self.next_object_id += 1
        self._assert_symbolic_invariants()
        return obj_id

    @symbolic_contract(
        role=(
            "일정 프레임 이상 미검출된 객체의 ID와 관련 상태 데이터를 모든 "
            "사전에서 완전히 삭제하는 메소드"
        ),
        pre=lambda self, object_id: object_id in self.objects,
    )
    def deregister(self, object_id: int) -> None:
        """객체 ID를 모든 상태 사전에서 삭제한다."""
        del self.objects[object_id]
        del self.bboxes[object_id]
        del self.disappeared[object_id]
        del self.trajectories[object_id]
        self.kalman_filters.pop(object_id, None)
        self.predicted_centers.pop(object_id, None)
        self._assert_symbolic_invariants()

    @symbolic_contract(
        role=(
            "기존 추적 객체들의 중심점(또는 칼만 예측 위치)과 현재 프레임 "
            "검출 중심점들 간의 유클리드 거리 행렬을 계산하는 메소드"
        ),
        pre=lambda self, object_ids, input_centroids: (
            len(object_ids) > 0
            and input_centroids.ndim == 2
            and input_centroids.shape[1] == 2
        ),
        post=lambda res: (
            isinstance(res, np.ndarray)
            and res.ndim == 2
            and np.all(res >= 0.0)
        ),
    )
    def _compute_distance_matrix(
        self,
        object_ids: List[int],
        input_centroids: np.ndarray,
    ) -> np.ndarray:
        """기존 객체와 현재 검출 중심점 간 유클리드 거리 행렬을 구한다.

        칼만 필터를 쓰면 기존 객체의 예측 위치를 기준으로 계산한다.
        """
        ref_centroids = []
        for obj_id in object_ids:
            if self.use_kalman and obj_id in self.kalman_filters:
                pred_pt = self.kalman_filters[obj_id].predict()
                self.predicted_centers[obj_id] = pred_pt
                ref_centroids.append(pred_pt)
            else:
                ref_centroids.append(self.objects[obj_id])

        # 브로드캐스팅을 이용해 (N, 1, 2) - (1, M, 2) -> (N, M) 유클리드 노름
        # 계산
        ref_arr = np.array(ref_centroids, dtype=np.float64)
        diff = ref_arr[:, np.newaxis, :] - input_centroids[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)
        return dist_matrix

    def _mark_all_disappeared(self) -> None:
        """검출이 없는 프레임에서 모든 객체의 미검출 횟수를 1 늘린다.

        허용 횟수를 넘긴 객체는 삭제하고, 칼만 필터를 쓰면 위치도 예측한다.
        """
        for object_id in list(self.disappeared.keys()):
            self.disappeared[object_id] += 1
            if self.use_kalman and object_id in self.kalman_filters:
                pred_pt = self.kalman_filters[object_id].predict()
                self.predicted_centers[object_id] = pred_pt
            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)

    def _match_by_iou(
        self,
        object_ids: List[int],
        bboxes: List[Tuple[int, int, int, int]],
        dist_matrix: np.ndarray,
    ) -> List[Tuple[int, int]]:
        """[보너스 3] IoU가 높은 순서로 (기존 객체, 검출 박스)를 짝짓는다."""
        iou_matrix = np.zeros((len(object_ids), len(bboxes)), dtype=np.float64)
        for r, obj_id in enumerate(object_ids):
            for c, cur_box in enumerate(bboxes):
                iou_matrix[r, c] = compute_iou(self.bboxes[obj_id], cur_box)

        # 빠른 이동으로 IoU가 낮을 때는 거리 임계값을 보조로 활용
        max_backup_distance = self.max_distance * 0.75
        used_rows = set()
        used_cols = set()
        matched_pairs: List[Tuple[int, int]] = []
        for idx in np.argsort(-iou_matrix, axis=None):
            r = int(idx // len(bboxes))
            c = int(idx % len(bboxes))
            if r in used_rows or c in used_cols:
                continue
            if (
                iou_matrix[r, c] >= self.min_iou
                or dist_matrix[r, c] <= max_backup_distance
            ):
                used_rows.add(r)
                used_cols.add(c)
                matched_pairs.append((r, c))
        return matched_pairs

    def _match_by_hungarian(
        self, dist_matrix: np.ndarray
    ) -> List[Tuple[int, int]]:
        """[보너스 1] 거리 합이 가장 작은 짝 중 최대 거리 이내만 고른다."""
        return [
            (r, c)
            for r, c in hungarian_algorithm_numpy(dist_matrix)
            if dist_matrix[r, c] <= self.max_distance
        ]

    def _match_by_greedy(
        self, dist_matrix: np.ndarray
    ) -> List[Tuple[int, int]]:
        """[필수] 가장 가까운 검출이 있는 객체부터 차례로 짝짓는다."""
        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()
        matched_pairs: List[Tuple[int, int]] = []
        for r, c in zip(rows, cols):
            r_int, c_int = int(r), int(c)
            if r_int in used_rows or c_int in used_cols:
                continue
            if dist_matrix[r_int, c_int] > self.max_distance:
                continue
            used_rows.add(r_int)
            used_cols.add(c_int)
            matched_pairs.append((r_int, c_int))
        return matched_pairs

    def _match_objects(
        self,
        object_ids: List[int],
        bboxes: List[Tuple[int, int, int, int]],
        input_centroids: np.ndarray,
    ) -> List[Tuple[int, int]]:
        """설정된 모드(iou, hungarian, greedy)로 짝 목록을 구한다."""
        dist_matrix = self._compute_distance_matrix(
            object_ids, input_centroids
        )
        if self.mode == "iou":
            return self._match_by_iou(object_ids, bboxes, dist_matrix)
        if self.mode == "hungarian":
            return self._match_by_hungarian(dist_matrix)
        return self._match_by_greedy(dist_matrix)

    def _update_matched_object(
        self,
        obj_id: int,
        bbox: Tuple[int, int, int, int],
        centroid: np.ndarray,
    ) -> None:
        """짝을 찾은 객체의 위치, 박스, 궤적을 새 검출값으로 바꾼다."""
        cx, cy = int(round(centroid[0])), int(round(centroid[1]))
        if self.use_kalman and obj_id in self.kalman_filters:
            self.kalman_filters[obj_id].correct(cx, cy)
        self.objects[obj_id] = (cx, cy)
        self.bboxes[obj_id] = bbox
        self.disappeared[obj_id] = 0
        self.trajectories[obj_id].append((cx, cy))

    @symbolic_contract(
        role=(
            "현재 프레임의 검출 바운딩 박스 리스트를 입력받아 ID 매칭, 궤적 "
            "갱신, 신규 등록, 소실 삭제를 수행하는 메인 추적 메소드"
        ),
        pre=lambda self, bboxes: (
            isinstance(bboxes, list)
            and all(len(b) == 4 and b[2] > 0 and b[3] > 0 for b in bboxes)
        ),
        post=lambda res: isinstance(res, dict),
    )
    def update(
        self, bboxes: List[Tuple[int, int, int, int]]
    ) -> Dict[int, Dict[str, object]]:
        """현재 프레임의 검출 박스로 ID 매칭과 추적 상태를 갱신한다."""
        # 1. 현재 프레임에 감지된 객체가 하나도 없는 경우
        if len(bboxes) == 0:
            self._mark_all_disappeared()
            self._assert_symbolic_invariants()
            return self._build_output()

        # 2. 현재 프레임 검출 박스들의 중심점 (cx, cy) 배열 계산
        input_centroids = np.zeros((len(bboxes), 2), dtype=np.float64)
        for i, (x, y, w, h) in enumerate(bboxes):
            input_centroids[i] = (x + w / 2.0, y + h / 2.0)

        # 3. 현재 추적 중인 객체가 하나도 없는 경우: 모든 검출 박스를 신규 ID로
        #    등록
        if len(self.objects) == 0:
            for bbox in bboxes:
                self.register(bbox)
            self._assert_symbolic_invariants()
            return self._build_output()

        # 4. 기존 추적 객체들과 현재 프레임 검출 객체들 간의 매칭 수행
        object_ids = list(self.objects.keys())
        matched_pairs = self._match_objects(
            object_ids, bboxes, input_centroids
        )

        # 5. 매칭에 성공한 기존 객체의 위치, 바운딩 박스, 칼만 필터 상태, 이동
        #    궤적 업데이트
        for r, c in matched_pairs:
            self._update_matched_object(
                object_ids[r], bboxes[c], input_centroids[c]
            )

        # 6. 이번 프레임에서 매칭되지 못한 기존 객체들의 미검출 카운터 증가 및
        #    임계값 초과 시 삭제
        used_rows = {r for r, _ in matched_pairs}
        for r in set(range(len(object_ids))) - used_rows:
            obj_id = object_ids[r]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self.deregister(obj_id)

        # 7. 기존 객체와 매칭되지 않은 새로운 검출 박스들에 새 고유 ID 부여
        used_cols = {c for _, c in matched_pairs}
        for c in sorted(set(range(len(bboxes))) - used_cols):
            self.register(bboxes[c])

        # 8. 기호 AI 불변식 최종 점검 후 결과 반환
        self._assert_symbolic_invariants()
        return self._build_output()

    def _build_output(
        self,
    ) -> Dict[int, Dict[str, object]]:
        """추적 중인 모든 객체의 상태를 ID별 사전으로 정리한다."""
        result: Dict[int, Dict[str, object]] = {}
        for obj_id in self.objects:
            result[obj_id] = {
                "centroid": self.objects[obj_id],
                "bbox": self.bboxes[obj_id],
                "disappeared": self.disappeared[obj_id],
                "trajectory": list(self.trajectories[obj_id]),
                "predicted": self.predicted_centers.get(
                    obj_id, self.objects[obj_id]
                ),
            }
        return result

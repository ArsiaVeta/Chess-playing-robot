import cv2
import numpy as np


_TRACKING_SIZE = 320
_CELL = _TRACKING_SIZE // 8
_MIN_MATCHES = 12
_MIN_SHIFT = 1.6
_MAX_SHIFT = 7.5
_TRACKING_OPTIONS = {
    "winSize": (17, 17),
    "maxLevel": 2,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
}
_CORNERS = np.float32([[[0, 0], [_TRACKING_SIZE, 0], [_TRACKING_SIZE, _TRACKING_SIZE], [0, _TRACKING_SIZE]]])


class BoardAligner:
    def __init__(self, reference: np.ndarray) -> None:
        self._shape = reference.shape
        self._reference = _sample(reference)
        mask = np.zeros(self._reference.shape, dtype=np.uint8)
        for row in range(1, 8):
            for col in range(1, 8):
                cv2.circle(mask, (col * _CELL, row * _CELL), 7, 255, -1)

        self._points = cv2.goodFeaturesToTrack(self._reference, 98, 0.03, 10, mask=mask)

    def correction(self, board: np.ndarray) -> np.ndarray | None:
        if board.shape != self._shape:
            raise ValueError("Размер кадра не совпадает с размером эталона выравнивания")
        if self._points is None or len(self._points) < _MIN_MATCHES:
            return None

        current = _sample(board)
        tracked, found, _ = cv2.calcOpticalFlowPyrLK(
            self._reference, current, self._points, None, **_TRACKING_OPTIONS
        )
        if tracked is None or found is None:
            return None
        complete = found.ravel().astype(bool) & np.isfinite(tracked).all(axis=(1, 2))
        source = tracked[complete]
        reference = self._points[complete]
        if len(source) < _MIN_MATCHES:
            return None

        returned, matched, _ = cv2.calcOpticalFlowPyrLK(
            current, self._reference, source, None, **_TRACKING_OPTIONS
        )
        if returned is None or matched is None:
            return None
        distance = np.linalg.norm(returned[:, 0] - reference[:, 0], axis=1)
        reliable = matched.ravel().astype(bool) & (distance <= 1.1)
        source, reference = source[reliable], reference[reliable]
        if len(source) < _MIN_MATCHES:
            return None

        transform, inliers = cv2.estimateAffinePartial2D(
            source, reference, method=cv2.RANSAC, ransacReprojThreshold=1.1
        )
        if transform is None or inliers is None:
            return None
        agreed = reference[inliers.ravel().astype(bool), 0]
        if len(agreed) < max(_MIN_MATCHES, 0.65 * len(reference)):
            return None
        if np.any(np.ptp(agreed, axis=0) < _TRACKING_SIZE * 0.4):
            return None
        quadrants = (agreed >= _TRACKING_SIZE / 2).astype(int)
        if len(np.unique(quadrants[:, 0] + 2 * quadrants[:, 1])) < 3:
            return None

        corners = cv2.transform(_CORNERS, transform)
        movement = float(np.max(np.linalg.norm(corners - _CORNERS, axis=2)))
        if not _MIN_SHIFT <= movement <= _MAX_SHIFT:
            return None

        transform[:, 2] *= board.shape[0] / _TRACKING_SIZE
        return transform

    def align(self, board: np.ndarray) -> np.ndarray:
        transform = self.correction(board)
        if transform is None:
            return board
        return cv2.warpAffine(board, transform, board.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)


def _sample(board: np.ndarray) -> np.ndarray:
    small = cv2.resize(board, (_TRACKING_SIZE, _TRACKING_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

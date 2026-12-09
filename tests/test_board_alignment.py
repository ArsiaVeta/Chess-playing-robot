import cv2
import numpy as np

from src.vision.board_alignment import BoardAligner


def empty_board():
    y, x = np.ogrid[:320, :320]
    cells = np.where((y // 40 + x // 40) % 2, 65, 195).astype(np.uint8)
    return np.repeat(cells[:, :, None], 3, axis=2)


def test_alignment_corrects_small_shift_with_brightness_change_and_a_piece():
    reference = empty_board()
    board = np.clip(reference.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    cv2.circle(board, (180, 180), 12, (15, 15, 15), -1)
    moved = cv2.warpAffine(
        board, np.float32([[1, 0, 3], [0, 1, -2]]), (320, 320), borderMode=cv2.BORDER_REPLICATE
    )

    aligner = BoardAligner(reference)
    transform = aligner.correction(moved)
    assert transform is not None
    np.testing.assert_allclose(transform[:, 2], [-3, 2], atol=0.25)
    result = aligner.align(moved)
    assert result[180, 180, 0] == 15
    region = np.s_[10:-10, 10:-10]
    assert cv2.absdiff(result[region], board[region]).mean() < 1


def test_alignment_ignores_large_shift_and_missing_grid():
    reference = empty_board()
    moved = cv2.warpAffine(
        reference, np.float32([[1, 0, 11], [0, 1, 0]]), (320, 320), borderMode=cv2.BORDER_REPLICATE
    )
    aligner = BoardAligner(reference)
    assert aligner.align(moved) is moved
    overlay = np.full_like(reference, 130)
    assert aligner.align(overlay) is overlay

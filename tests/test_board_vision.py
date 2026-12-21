from collections import deque
from dataclasses import replace
from threading import Event
from time import monotonic

import cv2
import numpy as np
import pytest

from src.common.squares import square_to_image_rc
from src.vision.board_vision import BoardVision
from src.vision.camera import FrameSource, VideoSource
from src.vision.live_frames import LiveCameraFrames


class ReplaySource(FrameSource):
    def __init__(self):
        super().__init__()
        self.frames = deque()

    def push(self, *boards):
        for board in boards:
            self.frames.extend([board] * 3)

    def _read_image(self):
        return self.frames.popleft() if self.frames else None


def make_board(*occupied):
    board = np.full((320, 320, 3), 145, dtype=np.uint8)
    for square in occupied:
        row, col = square_to_image_rc(square)
        cv2.circle(board, (col * 40 + 20, row * 40 + 20), 11, (240, 240, 240), -1)
    return board


@pytest.fixture
def sequence():
    source = ReplaySource()
    corners = np.float32([(0, 320), (320, 320), (320, 0), (0, 0)])
    with BoardVision(source, corners, (320, 320), make_board()) as vision:
        yield source, vision


def test_initial_and_motion_reset(sequence):
    source, vision = sequence
    with pytest.raises(RuntimeError, match="подтвердить"):
        vision.get_observation(timeout=1)
    source.frames.extend([make_board("e2"), make_board("e2")])
    source.push(make_board("e4"))
    observation = vision.get_initial_observation(timeout=1)
    assert observation.stable
    assert observation.frame_id == 4
    assert observation.occupied_squares == {"e4"}
    assert observation.changed_squares == set()


def test_confirm_exact_older_frame_and_keep_it_after_bad_confirmation(sequence):
    source, vision = sequence
    source.push(make_board("e2"))
    vision.confirm_observation(vision.get_initial_observation(timeout=1))

    source.push(make_board("e4"), make_board("d4"))
    earlier = vision.get_observation(timeout=1)
    later = vision.get_observation(timeout=1)
    assert earlier.changed_squares == {"e2", "e4"}
    assert later.changed_squares == {"e2", "d4"}
    vision.confirm_observation(earlier)
    with pytest.raises(ValueError, match="устарело"):
        vision.confirm_observation(replace(later))
    with pytest.raises(ValueError, match="устарело"):
        vision.confirm_observation(later)

    source.push(make_board("e4"))
    assert vision.get_observation(timeout=1).changed_squares == set()


def test_stationary_obstruction_times_out_then_retries(sequence):
    source, vision = sequence
    base = make_board("e2")
    source.push(base)
    vision.confirm_observation(vision.get_initial_observation(timeout=1))
    blocked = base.copy()
    cv2.rectangle(blocked, (90, 90), (200, 190), (35, 40, 65), -1)
    source.push(blocked, blocked)
    with pytest.raises(TimeoutError):
        vision.get_observation(timeout=1)

    source.push(make_board("e4"))
    after = vision.get_observation(timeout=1)
    assert after.frame_id == 11
    assert after.changed_squares == {"e2", "e4"}


def test_live_camera_rejects_previous_and_in_progress_reads(monkeypatch):
    running = [Event() for _ in range(3)]
    release = [Event() for _ in running]

    class GatedCamera(FrameSource):
        def _read_image(self):
            index = min(self._next_id, 2)
            running[index].set()
            if not release[index].wait(2):
                raise OSError("Camera stub blocked")
            return make_board()

    monkeypatch.setattr("src.vision.live_frames.CameraSource", lambda index: GatedCamera())
    source = LiveCameraFrames()
    try:
        assert running[0].wait(1)
        release[0].set()
        assert running[1].wait(1)
        requested = monotonic()
        with pytest.raises(TimeoutError):
            source.read_fresh(requested, deadline=monotonic() + 0.02)

        release[1].set()
        assert running[2].wait(1)
        release[2].set()
        frame = source.read_fresh(requested, deadline=monotonic() + 1)
        assert frame.frame_id >= 2
    finally:
        for gate in release:
            gate.set()
        source.close()
    with pytest.raises(OSError, match="закрыт"):
        source.latest()



def test_video_consensus_uses_recorded_frame_clock():
    class ReplayVideo(VideoSource):
        def __init__(self):
            FrameSource.__init__(self)
            self.frames_per_second = 20
            self.frames = iter([make_board("e2")] * 16)

        def _read_image(self):
            return next(self.frames, None)

        def close(self):
            FrameSource.close(self)

    source = ReplayVideo()
    corners = np.float32([(0, 320), (320, 320), (320, 0), (0, 0)])
    with BoardVision(source, corners, (320, 320), make_board()) as vision:
        observation = vision.get_initial_observation(timeout=1)
        assert observation.frame_id == 12
        assert observation.occupied_squares == {"e2"}



def test_weak_unchanged_cell_keeps_reference_without_hiding_real_move():
    source = ReplaySource()
    corners = np.float32([(0, 320), (320, 320), (320, 0), (0, 0)])
    before = make_board("e2")
    after = make_board("e4")
    cv2.circle(before, (20, 60), 11, (161, 161, 161), -1)
    cv2.circle(after, (20, 60), 11, (152, 152, 152), -1)

    with BoardVision(
        source, corners, (320, 320), make_board(), occupancy_threshold=9.5,
        transition_threshold=12, keep_unchanged_below=0.75,
    ) as vision:
        source.push(before)
        initial = vision.get_initial_observation(timeout=1)
        assert initial.occupied_squares == {"a7", "e2"}
        vision.confirm_observation(initial)
        source.push(after)
        observation = vision.get_observation(timeout=1)
        assert observation.occupied_squares == {"a7", "e4"}
        assert observation.changed_squares == {"e2", "e4"}
        assert observation.confidence["a7"] == 0.5


def test_comparison_scores_follow_confirmed_frame(sequence):
    source, vision = sequence
    source.push(make_board("e2"))
    initial = vision.get_initial_observation(timeout=1)
    with pytest.raises(ValueError, match="нет сравнения"):
        vision.comparison_scores(initial)
    vision.confirm_observation(initial)

    source.push(make_board("e4"), make_board("d4"))
    first = vision.get_observation(timeout=1)
    later = vision.get_observation(timeout=1)
    scores = vision.comparison_scores(first)
    assert {square for square, score in scores.items() if score >= 8} == {"e2", "e4"}
    scores["e2"] = 0
    assert vision.comparison_scores(first)["e2"] >= 8
    with pytest.raises(ValueError, match="нет сравнения"):
        vision.comparison_scores(replace(later))

    vision.confirm_observation(first)
    with pytest.raises(ValueError, match="нет сравнения"):
        vision.comparison_scores(later)

    source.push(make_board("d4"))
    after = vision.get_observation(timeout=1)
    assert {
        square for square, score in vision.comparison_scores(after).items() if score >= 8
    } == {"e4", "d4"}


def test_initial_position_selects_occupancy_zone_for_later_frames():
    def shifted_piece(square):
        image = make_board()
        row, col = square_to_image_rc(square)
        cv2.circle(image, (col * 40 + 33, row * 40 + 20), 11, (240, 240, 240), -1)
        return image

    source = ReplaySource()
    corners = np.float32([(0, 320), (320, 320), (320, 0), (0, 0)])
    with BoardVision(
        source, corners, (320, 320), make_board(), calibrate_occupancy_from=frozenset({"e2"}),
    ) as vision:
        source.push(make_board())
        with pytest.raises(TimeoutError):
            vision.get_initial_observation(timeout=1)

        source.push(shifted_piece("e2"))
        initial = vision.get_initial_observation(timeout=1)
        assert initial.occupied_squares == {"e2"}
        vision.confirm_observation(initial)

        source.push(shifted_piece("e4"))
        after = vision.get_observation(timeout=1)
        assert after.occupied_squares == {"e4"}
        assert after.changed_squares == {"e2", "e4"}

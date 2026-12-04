from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.vision.camera import CameraSource, Frame, ImageFolderSource, VideoSource
from src.vision.capture import save_snapshot


def test_snapshot_round_trip_and_folder_order(tmp_path):
    folder = tmp_path / "снимки"
    image = np.full((16, 16, 3), 75, dtype=np.uint8)
    later = save_snapshot(Frame(image, 0, 1700000001.0), folder)
    first = save_snapshot(Frame(image + 50, 1, 1700000000.0), folder)
    (folder / "notes.txt").write_text("notes", encoding="utf-8")
    (folder / "directory.png").mkdir()

    assert first.name < later.name
    with ImageFolderSource(folder) as source:
        a = source.read()
        b = source.read()
        assert a.frame_id == 0 and b.frame_id == 1
        assert a.timestamp > 0 and b.timestamp > 0
        np.testing.assert_array_equal(a.image, image + 50)
        np.testing.assert_array_equal(b.image, image)
        assert source.read() is None
        assert source.read() is None

    with pytest.raises(RuntimeError, match="закрыт"):
        source.read()


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_corrupt_image_is_reported(tmp_path, data):
    (tmp_path / "broken.png").write_bytes(data)
    with ImageFolderSource(tmp_path) as source:
        with pytest.raises(OSError, match="broken.png"):
            source.read()


def test_folder_with_no_images_is_reported(tmp_path):
    (tmp_path / "notes.txt").touch()
    with pytest.raises(FileNotFoundError, match="нет снимков"):
        ImageFolderSource(tmp_path)


def test_camera_releases_device_on_read_failure(monkeypatch):
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    capture = Mock()
    capture.isOpened.return_value = True
    capture.read.side_effect = [(True, image), (False, None)]
    factory = Mock(return_value=capture)
    monkeypatch.setattr(cv2, "VideoCapture", factory)

    with pytest.raises(OSError, match="кадр с камеры"):
        with CameraSource(2) as source:
            assert source.read().image is image
            source.read()

    source.close()
    factory.assert_called_once_with(2)
    capture.release.assert_called_once_with()


def test_camera_releases_device_if_open_fails(monkeypatch):
    capture = Mock()
    capture.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=capture))

    with pytest.raises(OSError, match="номером 3"):
        CameraSource(3)
    capture.release.assert_called_once_with()


def test_video_reads_frames_until_end(tmp_path):
    path = tmp_path / "two_frames.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    try:
        if not writer.isOpened():
            pytest.skip("OpenCV не поддерживает запись MJPG в этом окружении")
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
        writer.write(np.full((32, 32, 3), 255, dtype=np.uint8))
    finally:
        writer.release()

    with VideoSource(path) as source:
        first = source.read()
        second = source.read()
        assert first.frame_id == 0 and second.frame_id == 1
        assert first.image.mean() < 5
        assert second.image.mean() > 250
        assert source.read() is None

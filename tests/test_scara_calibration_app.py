from dataclasses import replace
import json
from pathlib import Path
from threading import Event
from time import monotonic

import chess
import pytest
import cv2
import numpy as np

pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from src.robot.scara_calibration_app import CalibrationWindow, JOG_STEPS, list_ports
from src.robot.scara_config import BoardCalibration, PieceHeights, Point, ScaraConfig
from src.robot.scara_emulator import EmulatedSerial
from src.robot.serial_transport import SerialTransport
from src.robot.workbench_controls import ArmSettings
from src.robot.workbench_settings import WorkbenchSettings


def wait_for(predicate):
    deadline = monotonic() + 2
    while not predicate() and monotonic() < deadline:
        QTest.qWait(20)
    assert predicate()


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(list_ports, "comports", lambda: [])
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)

    def fake_open(config, **kwargs):
        transport = SerialTransport(EmulatedSerial(config), timeout=config.timeout, trace=kwargs.get("trace"))
        transport.probe()
        return transport

    monkeypatch.setattr(SerialTransport, "open", fake_open)
    app = QApplication.instance() or QApplication([])
    window = CalibrationWindow(ScaraConfig())
    window.port.setCurrentText("/dev/cu.test")
    window.show()
    app.processEvents()
    yield window
    window.close()
    wait_for(lambda: not window.isVisible())


def connect_and_confirm(window):
    window.connect_button.click()
    wait_for(lambda: window.arm is not None)
    window.reference_button.click()
    wait_for(lambda: window.arm.ready)
    wait_for(lambda: window.pending is None)


def test_window_teaches_calculates_and_saves_without_terminal(window, tmp_path, monkeypatch):
    assert not window.moves[0].isEnabled()
    connect_and_confirm(window)

    def jog(button, distance):
        window.step.setValue(distance)
        window.moves[button].click()
        wait_for(lambda: window.pending is None)

    jog(0, 191.5)
    window.speed.setValue(20)
    jog(3, 280)
    commands = window.arm.transport.connection.commands
    assert "G1 X122.500 Y0.000 Z0.000 F50.000" in commands
    assert "G1 X122.500 Y280.000 Z0.000 F20.000" in commands
    jog(4, 1)
    window.mark_buttons["a1"].click()
    jog(0, 245)
    window.mark_buttons["h1"].click()
    jog(1, 245)
    jog(2, 245)
    window.mark_buttons["a8"].click()
    assert window.xyz.text() == "X=122.500 Y=35.000 Z=-1.000"
    window.check_button.click()
    assert window.table.rowCount() == 64
    assert "2016/2016" in window.routes.toPlainText()
    output = tmp_path / "board.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(output), "JSON"))
    window.save_button.click()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["source"] == "usb"
    assert report["cells"]["e4"] == {"x": -17.5, "y": 175, "z": -1}


def test_step_slider_and_quick_jogs_use_their_own_distances(window):
    assert not window.step_slider.isEnabled()
    assert not any(button.isEnabled() for button in window.quick_moves.values())
    connect_and_confirm(window)
    window.step.setValue(2.345)
    assert window.step.value() == 2.345
    window.step_slider.setValue(JOG_STEPS.index(10))
    assert window.step.value() == 10
    assert window.arm.position == window.config.reference

    window.speed.setValue(15)
    for button in (
        window.moves[0],
        window.quick_moves["x", -1, 0.5],
        window.quick_moves["y", 1, 5],
        window.quick_moves["z", -1, 25],
        window.quick_moves["z", 1, 25],
    ):
        button.click()
        wait_for(lambda: window.pending is None)

    commands = window.arm.transport.connection.commands
    assert [command for command in commands if command.startswith("G1 ")] == [
        "G1 X304.000 Y0.000 Z0.000 F15.000",
        "G1 X303.500 Y0.000 Z0.000 F15.000",
        "G1 X303.500 Y5.000 Z0.000 F15.000",
        "G1 X303.500 Y5.000 Z-25.000 F15.000",
        "G1 X303.500 Y5.000 Z0.000 F15.000",
    ]
    assert window.step.value() == 10


def test_manual_jog_can_select_the_elbow_branch_at_reference(window):
    connect_and_confirm(window)
    window.jog_branch.setCurrentIndex(window.jog_branch.findData(1))
    window.quick_moves["x", -1, 0.5].click()
    wait_for(lambda: window.pending is None)
    peer = window.arm.transport.connection
    assert window.arm.branch == peer.branch == 1
    assert window.joint_position.text().startswith("B1")

    window.quick_moves["y", 1, 5].click()
    wait_for(lambda: window.pending is None)
    assert window.arm.branch == peer.branch == 1
    assert window.arm.position.y == 5

    window.jog_branch.setCurrentIndex(window.jog_branch.findData(-1))
    command_count = len(peer.commands)
    window.quick_moves["x", -1, 0.5].click()
    wait_for(lambda: window.pending is None)
    assert "референс" in window.status.text()
    assert len(peer.commands) == command_count

    window.park.click()
    wait_for(lambda: window.pending is None)
    window.quick_moves["x", -1, 0.5].click()
    wait_for(lambda: window.pending is None)
    assert window.arm.branch == peer.branch == -1
    assert window.joint_position.text().startswith("B-1")


def test_usb_gripper_controls_work_before_reference(window, monkeypatch):
    peer = EmulatedSerial(window.config)
    transport = SerialTransport(peer)
    transport.probe()
    monkeypatch.setattr(SerialTransport, "open", lambda config, **kwargs: transport)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    window.port.setCurrentText("/dev/cu.test")
    window.connect_button.click()
    wait_for(lambda: window.arm is not None)
    assert not window.moves[0].isEnabled()
    for button, expected in zip(window.gripper_buttons, (95, 65)):
        assert button.isEnabled()
        button.click()
        wait_for(lambda: window.pending is None)
        assert peer.servo_angle == expected
        assert window.status.text() == "Arduino подтвердила команду захвата."
    assert "G92" not in peer.commands and "M17" not in peer.commands
    assert not peer.enabled


def test_edited_link_lengths_reach_arduino_when_reference_is_confirmed(window, monkeypatch):
    peer = EmulatedSerial(window.config)
    transport = SerialTransport(peer)
    transport.probe()
    monkeypatch.setattr(SerialTransport, "open", lambda config, **kwargs: transport)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)

    window.sections.setCurrentWidget(window.settings_page)
    window.settings.fields["link1"].setValue(151)
    window.settings.fields["link2"].setValue(164)
    window.settings.apply.click()
    window.port.setCurrentText("/dev/cu.test")
    window.connect_button.click()
    wait_for(lambda: window.arm is not None)
    assert "X=315.000" in window.status.text()
    assert not peer.enabled and not any(line.startswith("M669") for line in peer.commands)
    window.reference_button.click()
    wait_for(lambda: window.pending is None)
    assert "M669 X151.000 Y164.000" in peer.commands
    assert window.xyz.text() == "X=315.000 Y=0.000 Z=0.000"
    assert peer.config.link1 == 151 and peer.config.link2 == 164 and peer.enabled


def test_usb_stop_interrupts_pending_move_and_requires_a_new_reference(window, monkeypatch):
    move_received = Event()

    class SlowMove(EmulatedSerial):
        def write(self, data):
            written = super().write(data)
            if data.startswith(b"G1 "):
                self._response.clear()
                move_received.set()
            return written

    peer = SlowMove(window.config)
    transport = SerialTransport(peer, timeout=10)
    monkeypatch.setattr(SerialTransport, "open", lambda config, **kwargs: transport)
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    window.port.setCurrentText("/dev/cu.test")
    window.connect_button.click()
    wait_for(lambda: window.pending is None)
    assert "G92" not in peer.commands and "M17" not in peer.commands
    assert not window.moves[0].isEnabled()

    window.reference_button.click()
    wait_for(lambda: window.pending is None)
    window.speed.setValue(15.5)
    window.moves[0].click()
    wait_for(move_received.is_set)
    assert "G1 X313.000 Y0.000 Z0.000 F15.500" in peer.commands
    assert not window.speed.isEnabled()
    assert not window.step_slider.isEnabled()
    assert not any(button.isEnabled() for button in window.quick_moves.values())
    assert not window.mark_buttons["a1"].isEnabled()
    assert window.stop_button.isEnabled()
    window.stop_button.click()
    wait_for(lambda: window.arm is None)
    assert peer.closed and not peer.enabled and not peer.reference_known
    assert not window.moves[0].isEnabled()


def test_absolute_map_navigation_and_serial_monitor(window, tmp_path, monkeypatch):
    board_map = tmp_path / "scara-board.json"
    board_map.write_text(json.dumps({"version": 1, "anchors": {
        "a1": {"x": 122.5, "y": 280, "z": -5},
        "h1": {"x": -122.5, "y": 280, "z": -5},
        "a8": {"x": 122.5, "y": 35, "z": -5},
    }}), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(board_map), "JSON"))
    window.load_button.click()
    assert window.table.rowCount() == 64
    connect_and_confirm(window)
    for axis, value in (("x", 160), ("y", 80), ("z", -7)):
        window.absolute[axis].setValue(value)
    window.send_xyz.click()
    wait_for(lambda: window.pending is None)
    peer = window.arm.transport.connection
    assert "G1 X160.000 Y80.000 Z0.000 F50.000 B1" in peer.commands
    assert "G1 X160.000 Y80.000 Z-7.000 F50.000" in peer.commands
    window.table.selectRow(0)
    window.keep_cell_z.click()
    assert "Z -5" in window.goto_button.text()
    window.goto_button.click()
    wait_for(lambda: window.pending is None)
    moves = [line for line in peer.commands if line.startswith("G1")]
    assert moves[-3:] == [
        "G1 X160.000 Y80.000 Z0.000 F50.000",
        "G1 X122.500 Y280.000 Z0.000 F50.000",
        "G1 X122.500 Y280.000 Z-5.000 F50.000",
    ]
    window.serial_input.setText("G1 Z-6 F7")
    window.serial_send.click()
    wait_for(lambda: window.pending is None)
    assert window.xyz.text() == "X=122.500 Y=280.000 Z=-6.000"
    wait_for(lambda: "RX  DONE M400" in window.serial_log.toPlainText())
    assert "TX  G1 X122.500 Y280.000 Z-6.000 F7.000" in window.serial_log.toPlainText()
    window.serial_input.setText("M3 T72")
    window.serial_send.click()
    wait_for(lambda: window.pending is None)
    assert peer.servo_angle == 72


@pytest.mark.parametrize("capture", (False, True))
def test_trial_checks_then_executes_a_calibrated_transfer_over_usb(window, monkeypatch, capture):
    window.config = replace(window.config, slots={"Снятые": (220, 30)}, piece_heights={
        "p": PieceHeights(height=35, grip_z=-75, release_z=-73),
        "n": PieceHeights(height=45, grip_z=-69, release_z=-67),
    })
    calibration = BoardCalibration(Point(270.5, -115, 0), Point(271, 115, 0), Point(39.5, -118, 0))
    window._show_report(calibration)
    if capture:
        window.trial_occupant.setCurrentIndex(window.trial_occupant.findData("n"))
    assert not window.trial_run.isEnabled()
    connect_and_confirm(window)
    assert window.trial_run.isEnabled()
    peer = window.arm.transport.connection
    before = len(peer.commands)
    window.speed.setValue(12.5)
    window.trial_check.click()
    step_count = window.trial_steps.rowCount()
    assert step_count and len(peer.commands) == before

    with monkeypatch.context() as cancelled:
        cancelled.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Cancel)
        window.trial_run.click()
    assert len(peer.commands) == before

    window.trial_run.click()
    wait_for(lambda: window.pending is None)
    commands = peer.commands[before:]
    from_cell = calibration.square(chess.E2).rounded()
    to_cell = calibration.square(chess.E4).rounded()
    grip = f"G1 X{from_cell.x:.3f} Y{from_cell.y:.3f} Z-75.000 F12.500"
    drop = f"G1 X{to_cell.x:.3f} Y{to_cell.y:.3f} Z-73.000 F12.500"
    assert commands.index(grip) < commands.index(drop)
    assert [command for command in commands if command in ("M3", "M5")] == ["M5", "M3", "M5"] * (1 + capture)
    if capture:
        assert commands.index("G1 X220.000 Y30.000 Z-67.000 F12.500") < commands.index(grip)
    assert peer.position == window.arm.config.reference
    assert window.arm.pieces == {} and window.arm.captured == {}
    assert window.trial_steps.rowCount() == step_count
    assert all(window.trial_steps.item(row, 3).text() == "Подтверждён" for row in range(step_count))


def test_legacy_emulator_map_is_rejected_for_usb_trials(window, tmp_path):
    path = tmp_path / "scara-board.json"
    path.write_text(json.dumps({"version": 1, "source": "emulator", "anchors": {
        "a1": {"x": 122.5, "y": 280, "z": -5},
        "h1": {"x": -122.5, "y": 280, "z": -5},
        "a8": {"x": 122.5, "y": 35, "z": -5},
    }}), encoding="utf-8")
    connect_and_confirm(window)
    window._read_map(path)
    assert not window.trial_run.isEnabled()
    assert window.calibration is None
    assert "карта, записанная на реальной руке" in window.status.text()


def test_invalid_transfer_does_not_remove_the_piece_at_the_destination(window):
    window.config = replace(window.config, slots={"Снятые": (220, 30)})
    calibration = BoardCalibration(Point(325, -115, 0), Point(271, 115, 0), Point(39.5, -118, 0))
    window._show_report(calibration)
    window.trial_source.setCurrentText("a1")
    window.trial_occupant.setCurrentIndex(window.trial_occupant.findData("n"))
    connect_and_confirm(window)
    peer = window.arm.transport.connection
    before = len(peer.commands)
    window.trial_run.click()
    assert window.pending is None
    assert "Пробный ход отклонён" in window.status.text()
    assert len(peer.commands) == before


def test_positive_z_raises_and_live_heights_take_effect_without_referencing_again(window, tmp_path, monkeypatch):
    window.profile_path = tmp_path / "workbench.local"
    window._show_report(BoardCalibration(Point(270.5, -115, 0), Point(271, 115, 0), Point(39.5, -118, 0)))
    connect_and_confirm(window)
    window.quick_moves["z", -1, 25].click()
    wait_for(lambda: window.pending is None)
    arm = window.arm
    peer = arm.transport.connection
    assert arm.position.z == -25
    before = len(peer.commands)

    window.sections.setCurrentWidget(window.settings_page)
    height = window.settings.heights
    assert height.current_z == -25
    for field, value in (("min_z", -85), ("travel_z", -25), ("grip_z", -60), ("release_z", -58)):
        height.fields[field].setValue(value)
    height.pieces.item(0, 0).setText("30")
    window.settings.apply.click()
    assert window.arm is arm and peer.reference_known and peer.enabled
    assert len(peer.commands) == before
    assert window.z_direction.text() == "Z+ вверх · Z− вниз"
    assert arm.config.lower_z == -85 and arm.config.upper_z == 0
    assert WorkbenchSettings.load(tmp_path, window.profile_path).arm == window.config
    window.trial_run.click()
    wait_for(lambda: window.pending is None)
    assert arm.position == arm.config.reference
    grip = peer.commands.index("G1 X237.786 Y16.000 Z-60.000 F50.000", before)
    lift = peer.commands.index("G1 X237.786 Y16.000 Z-25.000 F50.000", grip)
    drop = peer.commands.index("G1 X171.786 Y15.143 Z-58.000 F50.000", lift)
    assert grip < lift < drop
    assert "M18" not in peer.commands[before:] and "G92" not in peer.commands[before:]


def test_joint_and_post_settings_survive_reopening_the_profile(window, tmp_path):
    settings = ArmSettings(window.config, window)
    lower, upper = settings.joint_fields["shoulder_limits"]
    lower.setText("-52,5")
    upper.setText("50")
    settings._add_post(("Ось", 0, 0, 22), "second")
    settings.config = settings.values()
    assert settings.config.shoulder_limits == (-52.5, 50)
    assert settings.config.posts == {"Ось": (0, 0, 22, "second")}
    path = tmp_path / "workbench.local"
    WorkbenchSettings(arm=settings.config).save(path)
    reopened = ArmSettings(WorkbenchSettings.load(tmp_path, path).arm, window)
    assert reopened.joint_fields["shoulder_limits"][0].text() == "-52.5"
    assert reopened.posts.cellWidget(0, 4).currentData() == "second"


def test_screen_game_through_application(window):
    window.game_panel.start.click()
    wait_for(lambda: window.pending is None)
    assert window.game is not None
    window.game_panel.move.setText("e2e4")
    window.game_panel.turn.click()
    wait_for(lambda: window.pending is None)
    assert len(window.game.game.history) == 2
    assert "e2e4" in window.game_panel.log.toPlainText()
    window.game_panel.finish.click()
    wait_for(lambda: window.pending is None)
    assert window.game is None


def test_screen_board_legal_moves_flip_undo_and_save_result(window, tmp_path, monkeypatch):
    panel = window.game_panel
    window.sections.setCurrentWidget(panel)
    panel.start.click()
    wait_for(lambda: window.pending is None)
    panel.flip.click()
    assert panel.board.flipped

    def pick(square):
        point = panel.board.rect_for(square).center().toPoint()
        QTest.mouseClick(panel.board, Qt.MouseButton.LeftButton, pos=point)

    pick(chess.E2)
    assert panel.board.legal == {chess.E3, chess.E4}
    pick(chess.E5)
    assert panel.board.selected == chess.E2 and window.pending is None
    pick(chess.E4)
    wait_for(lambda: window.pending is None)
    assert len(window.game.game.history) == 2 and panel.board.flipped
    assert panel.board.pieces[chess.E4] == chess.Piece(chess.PAWN, chess.WHITE)
    assert "1. e4" in panel.log.toPlainText()
    panel.undo.click()
    assert window.game.game.board.fen() == chess.STARTING_FEN
    assert not panel.pgn.isEnabled()
    panel.move.setText("Nf3")
    panel.turn.click()
    wait_for(lambda: window.pending is None)
    panel.resign.click()
    assert not panel.undo.isEnabled() and not panel.move.isEnabled()
    assert panel.game_record.headers["Result"] == "0-1"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "партия"), ""))
    panel.pgn.click()
    with (tmp_path / "партия.pgn").open(encoding="utf-8") as file:
        record = chess.pgn.read_game(file)
    assert record.headers["Result"] == "0-1"
    assert tuple(record.mainline_moves()) == window.game.game.history


def test_screen_game_recovers_without_replaying_human_move_when_engine_fails(window, monkeypatch):
    panel = window.game_panel
    panel.start.click()
    wait_for(lambda: window.pending is None)

    def fail(board):
        raise RuntimeError("Engine failed")

    monkeypatch.setattr(window.game.engine, "choose_move", fail)
    panel.move.setText("e2e4")
    panel.turn.click()
    wait_for(lambda: window.pending is None)
    assert "e2e4" in panel.log.toPlainText() and panel.board.pieces[chess.E4].color
    assert not panel.move.isEnabled() and panel.undo.isEnabled()
    monkeypatch.setattr(window.game.engine, "choose_move", lambda b: b.parse_san("e5"))
    panel.turn.click()
    wait_for(lambda: window.pending is None)
    assert [m.uci() for m in window.game.game.history] == ["e2e4", "e7e5"]
    assert panel.move.isEnabled()


def test_finished_fen_is_reported_without_requesting_an_engine_move(window):
    panel = window.game_panel
    panel.fen.setText("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    panel.start.click()
    wait_for(lambda: window.pending is None)
    assert "Мат" in panel.title.text()
    assert panel.board.check == chess.H8 and not panel.turn.isEnabled()
    assert panel.pgn.isEnabled()


def test_camera_panel_calibrates_from_photo_and_restores_its_profile(window, tmp_path, monkeypatch):
    photo = tmp_path / "original.png"
    cv2.imwrite(str(photo), np.full((300, 400, 3), 140, dtype=np.uint8))
    window.profile_path = tmp_path / "settings.local"
    window.camera.directory = tmp_path
    window.sections.setCurrentWidget(window.camera)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(photo), "PNG"))
    window.camera._open_photo()
    QApplication.processEvents()
    canvas = window.camera.original
    box = canvas.image_rect()
    for x, y in ((40, 260), (360, 260), (360, 40), (40, 40)):
        position = QPoint(round(box.x() + x * box.width() / 400), round(box.y() + y * box.height() / 300))
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=position)
    assert not window.camera.warped.image.isNull()
    window.camera.save.click()
    profile = WorkbenchSettings.load(tmp_path, window.profile_path)
    assert profile.camera.calibrated_index == 0
    assert profile.camera.corners == window.camera.settings.corners
    assert cv2.imread(profile.camera.empty_photo).shape == (300, 400, 3)
    sample = tmp_path / "piece.png"
    occupied = cv2.imread(str(photo))
    cv2.circle(occupied, (60, 245), 10, (240, 240, 240), -1)
    cv2.imwrite(str(sample), occupied)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(sample), "PNG"))
    window.camera.verify_button.click()
    assert "Занятых клеток: 1." in window.camera.status.text()
    assert "Отличий от FEN" in window.camera.status.text()
    window.camera._inspect_square(50, 750)
    assert "a1" in window.camera.info.text() and "занята" in window.camera.info.text()
    window.camera.grid.click()
    assert window.camera._occupancy is None


def test_camera_automatic_orientation_precise_edit_and_stale_profile_guard(window, tmp_path):
    photo = tmp_path / "кадр.png"
    tiles = np.indices((8, 8)).sum(axis=0) % 2
    image = np.kron(224 - 202 * tiles, np.ones((60, 60))).astype(np.uint8)
    photo.write_bytes(cv2.imencode(".png", np.pad(image, 60, constant_values=160))[1].tobytes())
    window.profile_path = tmp_path / "settings.local"
    panel = window.camera
    panel.directory = tmp_path
    window.sections.setCurrentWidget(panel)
    panel._load_photo(photo)
    panel.detect.click()
    wait_for(lambda: panel._analysis is None)
    assert len(panel.points) == 4 and panel.dirty
    assert not panel.save.isEnabled() and not panel.verify_button.isEnabled()
    # a1 on this photo is in the upper left.
    panel._add_corner(60, 60)
    assert panel.points[0] == pytest.approx((60, 60), abs=1.5)
    assert panel.save.isEnabled()
    panel.save.click()
    panel.ensure_ready()
    assert not panel.dirty and panel.settings.calibrated_index == 0
    saved = panel.points.copy()
    first = panel.settings.corners
    QTest.keyClick(panel.original, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert panel.points[0][0] == pytest.approx(saved[0][0] + 5)
    assert panel.dirty
    window.game_panel.mode.setCurrentIndex(window.game_panel.mode.findData("camera"))
    window.game_panel.start.click()
    assert "сохраните правки" in window.status.text() and window.pending is None
    panel.undo.click()
    assert panel.points == saved and not panel.dirty
    panel.rotate.click()
    assert panel.points == saved[1:] + saved[:1]
    panel.mirror.click()
    assert panel.points[1] == saved[0]
    panel.restore.click()
    panel.ensure_ready()
    assert np.allclose(panel.points, saved)
    panel.index.setValue(2)
    assert not panel.points and panel.photo is None
    assert not panel.save.isEnabled() and panel.settings.calibrated_index == 0
    with pytest.raises(ValueError, match="камеры"):
        panel.ensure_ready()
    panel.index.setValue(0)
    panel.ensure_ready()
    assert panel.settings.corners == first
    Path(first).write_text("{}")
    with pytest.raises(ValueError, match="изменились"):
        panel.ensure_ready()


def test_camera_job_rejects_broken_file_without_erasing_draft(window, tmp_path, monkeypatch):
    broken = tmp_path / "пусто.jpg"
    broken.touch()
    photo = tmp_path / "original.png"
    photo.write_bytes(cv2.imencode(".png", np.full((300, 400, 3), 140, dtype=np.uint8))[1].tobytes())
    panel = window.camera
    panel._load_photo(photo)
    panel._add_corner(10, 290)
    panel.detect.click()
    wait_for(lambda: panel._analysis is None)
    assert panel.points == [(10, 290)] and panel.dirty
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(broken), ""))
    panel._open_photo()
    assert "прочитать" in panel.status.text() and panel.points == [(10, 290)]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel)
    panel.index.setValue(1)
    assert panel.index.value() == panel.settings.index == 0
    assert panel.points == [(10, 290)]
    assert not window.close() and window.isVisible()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Ok)


def test_vision_options_are_applied_to_the_game_and_roundtrip(window, tmp_path):
    from src.vision.camera_panel import VisionOptions
    dialog = VisionOptions(window.camera.settings, window.camera)
    dialog.offset[0].setValue(-0.15)
    dialog.keep.setValue(0.82)
    dialog.flags["align_frames"].setChecked(True)
    dialog.accept()
    assert dialog.settings.options["offset"] == (-0.15, 0)
    assert dialog.settings.options["keep_unchanged_below"] == 0.82
    assert dialog.settings.options["align_frames"]
    profile = tmp_path / "camera.local"
    WorkbenchSettings(camera=dialog.settings).save(profile)
    assert WorkbenchSettings.load(tmp_path, profile).camera == dialog.settings


def test_map_click_previews_both_joint_route_and_residual_without_motion(window):
    window._show_report(BoardCalibration(Point(270.5, -115, 0), Point(271, 115, 0), Point(39.5, -118, 0)))
    connect_and_confirm(window)
    peer = window.arm.transport.connection
    before = len(peer.commands)
    view = window.board_map
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=view.rect_for(chess.H8).center().toPoint())
    assert window.table.currentRow() == chess.H8
    assert "B1" in window.cell_detail.text() and "-1.0°" in window.cell_detail.text()
    window.compare_cell.click()
    assert "ΔX" in window.status.text() and "h8" in window.status.text()
    window.cell_to_xyz.click()
    assert window.absolute["x"].value() == 40
    assert window.absolute["y"].value() == 112
    assert window.absolute["z"].value() == window.config.travel_z
    assert len(peer.commands) == before
    window.goto_button.click()
    wait_for(lambda: window.pending is None)
    assert window.arm.position == Point(40, 112, 0)
    assert not window.goto_button.isEnabled()


def test_trial_picker_selects_cells_and_never_issues_commands(window):
    connect_and_confirm(window)
    window.sections.setCurrentIndex(1)
    view = window.trial_board
    peer = window.arm.transport.connection
    before = len(peer.commands)
    for square in (chess.B1, chess.C3):
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=view.rect_for(square).center().toPoint())
    assert (view.selected, view.target) == (chess.B1, chess.C3)
    window.swap_trial.click()
    assert (view.selected, view.target) == (chess.C3, chess.B1)
    assert len(peer.commands) == before


def test_joint_view_compares_both_solutions_and_selects_cells_without_usb(window):
    window.config = replace(window.config, shoulder_limits=(-90, 90))
    window._show_report(BoardCalibration(Point(270.5, -115, 0), Point(271, 115, 0), Point(39.5, -118, 0)))
    connect_and_confirm(window)
    window.tabs.setCurrentWidget(window.map_page)
    peer = window.arm.transport.connection
    before = len(peer.commands)
    window._pick_cell(chess.H8)
    window.compare_branches.click()
    view = window.joint_view
    QApplication.processEvents()
    assert view.isVisible() and view.selector.currentText() == "h8"
    (negative, left, _), (positive, right, _) = view.columns
    assert "закрыт" in negative.text() and "предел" in left.pose.error
    assert "выбрана" in positive.text() and not right.pose.error
    assert left.pose.joint[0] < 0 < right.pose.joint[0]
    QTest.mouseClick(right, Qt.MouseButton.LeftButton, pos=right.cells[chess.C3].boundingRect().center().toPoint())
    assert view.selector.currentText() == window._selected_cell() == "c3"
    view.selector.setCurrentText("e2")
    assert left.square == right.square == chess.E2
    assert len(peer.commands) == before


def test_last_measurement_can_be_undone_without_erasing_file(window, tmp_path):
    window.profile_path = tmp_path / "workbench.local"
    path = tmp_path / "arm.json"
    original = json.dumps({"version": 1, "anchors": {
        "a1": {"x": 270.5, "y": -115, "z": 0}, "h1": {"x": 271, "y": 115, "z": 0},
        "a8": {"x": 39.5, "y": -118, "z": 0}}})
    path.write_text(original)
    window._read_map(path)
    connect_and_confirm(window)
    window.mark_buttons["a8"].click()
    assert not window.map_path and window.report["anchors"]["a8"]["x"] == 314
    window.undo_mark.click()
    assert window.map_path == str(path)
    assert window.report["cells"]["h8"]["x"] == 40
    window.new_map.click()
    assert not window.anchors and window.table.rowCount() == 0
    window.speed.setValue(52)
    window.speed.editingFinished.emit()
    saved = WorkbenchSettings.load(tmp_path, window.profile_path)
    assert saved.map_path == str(path) and saved.jog_speed == 52
    window.undo_mark.click()
    assert window.calibration and path.read_text() == original


def test_serial_history_validation_timeout_and_idle_disconnect(window):
    connect_and_confirm(window)
    window.sections.setCurrentIndex(4)
    peer = window.arm.transport.connection
    before = len(peer.commands)
    for line in ("G4 T80", "G1 F10", "M106 T1", "G4 Tnan", "G1 X1 X2"):
        window.serial_input.setText(line)
        window.serial_send.click()
        wait_for(lambda: window.pending is None)
        assert not window.arm.faulted
    assert len(peer.commands) == before
    QTest.keyClick(window.serial_input, Qt.Key.Key_Up)
    assert window.serial_input.text() == "G1 X1 X2"
    assert len(peer.commands) == before
    window.serial_shortcuts[0].click()
    wait_for(lambda: window.pending is None)
    assert peer.commands[-2] == "M114"
    peer._response.extend(b"OFF\n")
    wait_for(lambda: window.arm is None)
    assert not window.moves[0].isEnabled() and peer.closed


def test_cancel_connect_does_not_wait_for_usb_timeout(window, monkeypatch):
    started = Event()

    def opening(config, *, cancel, **kwargs):
        started.set()
        if cancel.wait(2):
            raise OSError("cancelled")
        raise AssertionError("connection was not cancelled")

    monkeypatch.setattr(SerialTransport, "open", opening)
    window.connect_button.click()
    wait_for(started.is_set)
    assert window.stop_button.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_Escape)
    wait_for(lambda: window.pending is None)
    assert window.arm is None and window.connect_button.isEnabled()
    assert "отменено" in window.status.text()


def test_jog_and_game_speed_are_independent_and_survive_reopening(window, tmp_path):
    path = window.profile_path = tmp_path / "workbench.local"
    connect_and_confirm(window)
    window.speed_slider.setValue(35)
    window.step.setValue(0.75)
    window.settings_save.click()
    saved = WorkbenchSettings.load(tmp_path, path)
    assert (saved.jog_speed, saved.arm.speed, saved.step_mm) == (35, 50, 0.75)
    assert window.arm.config.speed == 50
    before = path.read_bytes()
    reopened = CalibrationWindow(saved.arm, profile=saved, profile_path=path)
    assert reopened.speed.value() == 35 and reopened.step.value() == 0.75
    reopened.close()
    assert path.read_bytes() == before


def test_rejected_servo_edit_is_rolled_back(window):
    window.angles["grip_angle"].setValue(85)
    window.angles["open_angle"].setValue(85)
    assert window.config.open_angle is None
    assert window.angles["open_angle"].value() == -1
    assert "отличаться" in window.status.text()


def test_autosave_does_not_overwrite_newer_file_from_another_window(window, tmp_path):
    window.profile_path = tmp_path / "workbench.local"
    assert window._save_profile()
    original = window.profile_path.read_bytes()
    other = WorkbenchSettings(jog_speed=30)
    other.save(window.profile_path)
    window.speed.setValue(40)
    assert not window._save_profile()
    assert "изменён" in window.status.text()
    assert window.profile_path.read_bytes() != original
    assert WorkbenchSettings.load(tmp_path, window.profile_path) == other


def test_restore_profile_without_restarting_and_block_while_connected(window, tmp_path, monkeypatch):
    window.profile_path = tmp_path / "workbench.local"
    window.camera.directory = tmp_path / "data"
    window.step.setValue(2)
    window.speed.setValue(37)
    window.angles["grip_angle"].setValue(80)
    window.game_panel.color.setCurrentIndex(1)
    window.settings_save.click()
    archive = tmp_path / "мой профиль.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(archive), ""))
    window.profile_menu.backup.trigger()
    assert archive.is_file()
    window.speed.setValue(65)
    window.step.setValue(5)
    window.angles["grip_angle"].setValue(82)
    window.game_panel.color.setCurrentIndex(0)
    window.settings_save.click()
    before = window.profile_path.read_bytes()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(archive), ""))
    with monkeypatch.context() as cancelled:
        cancelled.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel)
        window.profile_menu.load.trigger()
        assert window.profile_path.read_bytes() == before and not list(window.camera.directory.iterdir())
    window.profile_menu.load.trigger()
    assert window.speed.value() == 37 and window.step.value() == 2 and window.angles["grip_angle"].value() == 80
    assert window.game_panel.color.currentIndex() == 1 and window.game_panel.confirm_moves.isChecked()
    assert WorkbenchSettings.load(tmp_path, window.profile_path) == window.current_profile()
    window.profile_menu._available()
    window.profile_menu.previous.trigger()
    assert window.step.value() == 5 and window.angles["grip_angle"].value() == 82
    assert window.profile_path.read_bytes() == before
    connect_and_confirm(window)
    window.profile_menu._available()
    assert not window.profile_menu.previous.isEnabled() and not window.profile_menu.load.isEnabled()
    with pytest.raises(ValueError, match="отключите"):
        window.restore_profile(WorkbenchSettings())
    assert window.arm.ready


def test_teach_any_cells_before_map_edit_and_reopen(window, tmp_path, monkeypatch):
    window.profile_path = tmp_path / "workbench.local"
    connect_and_confirm(window)
    view = window.board_map
    peer = window.arm.transport.connection
    before = len(peer.commands)

    def select(name):
        pos = view.rect_for(chess.parse_square(name)).center().toPoint()
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pos)

    samples = {"b2": Point(60, 30, 0), "g2": Point(110, 30, 0),
               "b7": Point(60, 80, 0), "g7": Point(112, 80, 0)}
    for index, (name, point) in enumerate(samples.items()):
        select(name)
        window.arm.position = point
        window.mark_selected.click()
        assert window.check_button.isEnabled() == (index >= 2)
    assert window.anchors == samples
    assert window.report["cells"]["g7"]["x"] == 111.5
    assert window._selected_cell() == "g7"
    window.local_xy.click()
    assert window.report["cells"]["g7"]["x"] == 112
    select("g7")
    assert window.table.item(chess.G7, 4).text() == "0.50"
    window.remove_selected.click()
    assert "g7" not in window.anchors and window.calibration is not None
    assert window.report["cells"]["g7"]["x"] == 110
    window.undo_mark.click()
    assert window.calibration.local_xy and window.anchors == samples
    select("b2")
    window.mark_selected.click()
    assert len(window.anchors) == 4 and window.anchors["b2"] == samples["g7"]
    assert window.report is None and window.calibration is None
    assert not window.save_button.isEnabled() and not window.goto_button.isEnabled()
    window.undo_mark.click()
    path = tmp_path / "many.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(path), "JSON"))
    window.save_button.click()
    window.new_map.click()
    window._read_map(path)
    assert window.local_xy.isChecked() and window.anchors == samples
    assert window.report["cells"]["g7"]["x"] == 112
    assert len(peer.commands) == before


def test_auto_fit_stays_on_board_and_goto_keeps_confirmed_z(window):
    connect_and_confirm(window)
    peer = window.arm.transport.connection
    for name, point in (("a1", Point(270.5, -115, 3)), ("h1", Point(271, 115, 3)),
                        ("a8", Point(39.5, -118, 3))):
        window.arm.position = point
        window.mark_buttons[name].click()
    assert window.tabs.currentWidget() is window.map_page
    assert window.report["checks"]["issues"]
    assert window._selected_cell() == "a8"
    window.arm.position = window.arm.config.reference
    window.arm.jog(replace(window.arm.position, z=-7))
    window._pick_cell(chess.H8)
    assert window.keep_cell_z.isChecked()
    assert "Z -7" in window.goto_button.text()
    before = len(peer.commands)
    window.goto_button.click()
    wait_for(lambda: window.pending is None)
    assert window.arm.position == peer.position == Point(40, 112, -7)
    assert [cmd for cmd in peer.commands[before:] if cmd.startswith("G1")] == [
        "G1 X40.000 Y112.000 Z-7.000 F50.000 B1"]
    assert not window.goto_button.isEnabled()
    window.mark_selected.click()
    assert window.report["anchors"]["h8"]["z"] == -7
    assert window._selected_cell() == "h8"
    window.remove_selected.click()
    window._pick_cell(chess.A8)
    window.remove_selected.click()
    assert window.report is None and not window.goto_button.isEnabled()


@pytest.mark.parametrize("mouse", [False, True])
def test_manual_game_and_wait_position_without_camera(window, tmp_path, mouse):
    connect_and_confirm(window)
    window.profile_path = tmp_path / "workbench.local"
    window._show_report(BoardCalibration(Point(270.5, -115, 0), Point(271, 115, 0), Point(39.5, -118, 0)))
    window.arm.jog(Point(250, -90, -5))
    window.record_wait.click()
    saved = WorkbenchSettings.load(tmp_path, window.profile_path).arm
    assert saved.wait_xyz == (250, -90, -5)
    assert saved.wait_branch == window.arm.branch
    window.park.click()
    wait_for(lambda: window.pending is None)
    assert window.arm.position == saved.reference
    window.goto_wait.click()
    wait_for(lambda: window.pending is None)
    assert window.arm.position == Point(*saved.wait_xyz)

    panel = window.game_panel
    window.sections.setCurrentWidget(panel)
    panel.mode.setCurrentIndex(panel.mode.findData("manual_robot"))
    panel.auto.setChecked(True)
    panel.start.click()
    wait_for(lambda: window.pending is None)
    assert window.game.source is None
    assert panel.move.isEnabled() and not panel.live_auto.isVisible()
    assert not window.record_wait.isEnabled()
    window._automatic_turn()
    assert window.pending is None
    panel.move.setText("e5")
    panel.turn.click()
    wait_for(lambda: window.pending is None)
    assert not window.game.game.history and panel.move.isEnabled()
    if mouse:
        def pick(square):
            point = panel.board.rect_for(square).center().toPoint()
            QTest.mouseClick(panel.board, Qt.MouseButton.LeftButton, pos=point)

        panel.flip.click()
        pick(chess.E2)
        assert panel.board.legal == {chess.E3, chess.E4}
        pick(chess.E5)
        assert window.pending is None and not window.game.game.history
        pick(chess.E4)
    else:
        panel.move.setText("e4")
        panel.turn.click()
    wait_for(lambda: window.pending is None)
    assert window.game.game.board.peek().uci() == "e2e4"
    if mouse:
        pick(chess.E7)
        pick(chess.E5)
        assert window.pending is None
    assert window.game.controller.proposal, panel.log.toPlainText()
    assert not panel.move.isEnabled()
    panel.turn.click()
    wait_for(lambda: window.pending is None)
    assert len(window.game.game.history) == 2, panel.log.toPlainText()
    assert panel.move.isEnabled()
    assert window.arm.position == Point(*saved.wait_xyz)
    assert window.arm.branch == saved.wait_branch
    panel.finish.click()
    wait_for(lambda: window.pending is None)
    window.reset_wait.click()
    assert window.arm.config.wait_xyz is None
    assert WorkbenchSettings.load(tmp_path, window.profile_path).arm.wait_xyz is None


def test_optical_inputs_before_reference(window):
    assert not window.sensor_read.isEnabled()
    window.connect_button.click()
    wait_for(lambda: window.arm is not None)
    peer = window.arm.transport.connection
    peer.endstop_levels = (1, 0, 1)
    window.sensor_zero.click()
    wait_for(lambda: window.pending is None)
    assert window.sensor_empty == {"X": 1, "Y": 0, "Z": 1}
    peer.endstop_levels = (1, 1, 1)
    window.sensor_read.click()
    wait_for(lambda: window.pending is None)
    assert "изменился" in window.sensor_badges["Y"].text()
    assert "изменился" not in window.sensor_badges["X"].text()
    peer.endstop_levels = (1, 0, 1)
    window.serial_input.setText("M119")
    window.serial_send.click()
    wait_for(lambda: window.pending is None)
    assert "изменился" not in window.sensor_badges["Y"].text()
    assert not peer.enabled and not peer.reference_known
    assert peer.commands[-6:] == ["M119", "M400"] * 3


def test_shoulder_buttons_require_capability_and_confirmation(window, monkeypatch, tmp_path):
    window.connect_button.click()
    wait_for(lambda: window.arm is not None)
    assert not window.teach_shoulder.isEnabled()
    window.arm.transport.supports_shoulder_home = True
    window._refresh()
    assert window.teach_shoulder.isEnabled() and not window.home_shoulder.isEnabled()
    calls = []
    monkeypatch.setattr(window.arm, "initialize", lambda **kw: calls.append(kw) or (330, 390))
    window.teach_shoulder.click()
    assert not calls
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Yes)
    window.profile_path = tmp_path / "home.json"
    window.teach_shoulder.click()
    wait_for(lambda: window.pending is None)
    assert WorkbenchSettings.load(tmp_path, window.profile_path).shoulder_edges == (330, 390)
    window.home_shoulder.click()
    wait_for(lambda: window.pending is None)
    assert calls == [dict(reference_confirmed=True, shoulder_scan=True, edges=e, center=False) for e in (None, (330, 390))]


@pytest.mark.parametrize("old", [None, (340, 380)])
def test_flag_center_is_independent_of_training(window, monkeypatch, old):
    window.connect_button.click()
    wait_for(lambda: window.arm is not None)
    window.shoulder_edges = old
    window.arm.transport.supports_shoulder_home = True
    window._refresh()
    assert not window.center_shoulder.isEnabled()
    window.arm.transport.supports_shoulder_center = True
    window._refresh()
    calls = []
    monkeypatch.setattr(window.arm, "initialize", lambda **kw: calls.append(kw) or (330, 390))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Yes)
    window.center_shoulder.click()
    wait_for(lambda: window.pending is None)
    assert calls == [dict(reference_confirmed=True, shoulder_scan=True, edges=None, center=True)]
    assert window.shoulder_edges == old
    assert "+0.750°" in window.status.text()


def test_top_zero_migration_preserves_offsets():
    from src.robot.workbench_settings import top_zero

    old = ScaraConfig(z_positive_up=False, min_z=-69, max_z=0, travel_z=-66,
                      grip_z=-15, release_z=-17, wait_xyz=(314, 0, -69),
                      piece_heights={"k": PieceHeights(63, -50, -50)})
    new = top_zero(old)
    assert new.z_positive_up and (new.lower_z, new.upper_z) == (-69, 0)
    assert (new.travel_z, new.grip_z, new.release_z) == (-3, -54, -52)
    assert new.wait_xyz == (314, 0, 0)
    assert new.piece_heights["k"] == PieceHeights(63, -19, -19)
    assert top_zero(new) == new


def test_sensor_series_counts_transient_without_moving(window, monkeypatch):
    window.connect_button.click()
    wait_for(lambda: window.arm is not None)
    peer = window.arm.transport.connection
    execute = peer._execute
    before = len(peer.commands)

    def transient(command):
        if command == "M119":
            peer.endstop_levels = (int(len(peer.commands) - before == 15), 0, 0)
        return execute(command)

    monkeypatch.setattr(peer, "_execute", transient)
    window.sensor_series.click()
    wait_for(lambda: window.pending is None)
    assert peer.commands[before:] == ["M119", "M400"] * 50
    assert "X− 2" in window.sensor_hint.text()
    assert "Y− 0" in window.sensor_hint.text()
    assert window.sensor_levels == dict(X=0, Y=0, Z=0)


def test_home_popup_training_and_repeat_setting(window, monkeypatch, tmp_path):
    window.profile_path = tmp_path / "home.json"
    window.connect_button.click()
    wait_for(lambda: window.arm is not None)
    arm = window.arm
    arm.transport.supports_rehome = arm.transport.full_home = arm.transport.pair_home = True
    window._refresh()
    assert window.home_all.isVisible() and window.home_more.isVisible()
    assert not window.reference_button.isVisible() and not window.rehome.isVisible()
    window.home_more.click()
    assert window.teach_pair.isVisible() and window.reference_button.isVisible()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    calls = []
    monkeypatch.setattr(arm, "initialize", lambda **kw: calls.append(kw) or ((330, 390), (710, 750)))
    window.teach_pair.click()
    wait_for(lambda: window.pending is None)
    assert calls[0]["teach_pair"] and not window.home_dialog.isVisible()
    assert not window.settings.heights.rehome.isChecked()
    window.settings.heights.rehome.setChecked(True)
    window.settings.apply.click()
    profile = WorkbenchSettings.load(tmp_path, window.profile_path)
    assert profile.elbow_edges == (710, 750) and profile.shoulder_edges == (330, 390)
    assert profile.arm.rehome_after_move and arm.config.rehome_after_move
    arm.ready = True
    window._refresh()
    assert window.rehome.isVisible() and not window.home_all.isVisible()
    assert "без поиска" in window.rehome.text()
    window.tabs.setCurrentWidget(window.xyz_page)
    assert window.xyz_rehome.isVisible() and not window.xyz_rehome.isEnabled()
    arm.reference_axes = "ZXY"
    window._refresh()
    assert "Z → X → Y" in window.rehome.text()
    assert "X → Y" in window.wait_label.text() and "Z" not in window.wait_label.text()
    arm.reference_axes = "XY"
    window._refresh()
    assert not window.xyz_rehome.isEnabled()
    arm.transport.repeat_joints = True
    window._refresh()
    assert "X → Y" in window.rehome.text() and "Z" not in window.rehome.text()
    monkeypatch.setattr(arm, "rehome", lambda **kw: calls.append(kw))
    window.rehome.click()
    wait_for(lambda: window.pending is None)
    assert calls[-1] == {"speed": window.speed.value()}
    assert window.xyz_rehome.isEnabled() and "X → Y" in window.xyz_reference_hint.text()
    before = len(calls)
    window.xyz_rehome.click()
    wait_for(lambda: window.pending is None)
    assert calls[before:] == [{"speed": window.speed.value()}]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel)
    window.xyz_rehome.click()
    assert len(calls) == before + 1


def test_motor_buttons_before_training_and_on_board(window, monkeypatch):
    window.connect_button.click()
    wait_for(lambda: window.arm is not None)
    arm = window.arm
    assert not window.training_motors.isEnabled()
    arm.transport.motor_trim = True
    window._refresh()
    window.home_more.click()
    panel = window.training_motors
    assert panel.isVisible() and panel.amount.value() == 1
    calls = []

    def step(axis, count):
        calls.append((axis, count))
        arm.motor_steps[axis] += count
        arm.trim_origin = (arm.position, 0, -1)
        return dict(X=1, Y=1, Z=0)

    monkeypatch.setattr(arm, "trim_motor", step)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel)
    panel.buttons["X", -1].click()
    assert not calls
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    panel.buttons["X", -1].click()
    wait_for(lambda: window.pending is None)
    assert panel.counts["X"].text() == "-1" and "X− 1" in panel.hint.text()
    assert window.home_dialog.isVisible() and window.teach_pair.isEnabled() == arm.transport.supports_rehome
    window.home_dialog.reject()
    arm._reset_trim()
    arm.ready = True
    window._refresh()
    window.jog_modes.setCurrentWidget(window.board_motors)
    panel = window.board_motors
    assert panel.isVisible()
    panel.amount.setValue(4)
    panel.buttons["Y", 1].click()
    wait_for(lambda: window.pending is None)
    assert calls == [("X", -1), ("Y", 4)]
    assert panel.counts["Y"].text() == "+4"


def test_xyz_corrections_piece_record_and_undo(window, tmp_path):
    connect_and_confirm(window)
    window.mark_buttons["a1"].click()
    window.new_map.click()
    assert window.local_z.isChecked() and window.local_xy.isChecked()
    for name, point in (("h1", Point(120, 20, -20)), ("a1", Point(50, 20, -17)),
                        ("a8", Point(50, 90, -21))):
        window.arm.position = point
        window.mark_buttons[name].click()
    assert window.table.item(chess.A1, 5).text() == "+3.000"
    assert window.calibration.z_reference == "h1"
    window.arm.position = Point(50, 20, -51)
    window.record_pick.click()
    symbol = window.piece_type.currentData()
    assert window.config.piece_heights[symbol].grip_z == -54
    window.local_z.click()
    assert not window.calibration.local_z and window.calibration.local_xy
    window.undo_mark.click()
    assert window.local_z.isChecked() and window.calibration.z_reference == "h1"
    path = tmp_path / "xyz.json"
    path.write_text(json.dumps(window.report, sort_keys=True))
    window._read_map(path)
    assert window.local_z.isChecked()
    window.arm.position = Point(50, 20, -18)
    window.mark_buttons["a1"].click()
    assert window.calibration.z_offset(chess.A1) == 2


def test_goto_map_z_includes_local_correction_once_and_checks_limits(window):
    connect_and_confirm(window)
    arm = window.arm
    peer = arm.transport.connection
    anchors = {"a1": Point(270, -115, -12), "h1": Point(270, 115, -12),
               "a8": Point(40, -115, -12), "h8": Point(40, 115, -9.125)}
    window._show_report(BoardCalibration.fit(anchors, local_xy=True, local_z=True))
    window._pick_cell(chess.H8)
    arm.jog(Point(314, 0, -7))
    window._refresh()
    window.goto_button.click()
    wait_for(lambda: window.pending is None)
    assert peer.position == Point(40, 115, -7)
    before = len(peer.commands)
    window.keep_cell_z.click()
    assert window.goto_button.isEnabled() and "Z -9.125" in window.goto_button.text()
    window.goto_button.click()
    wait_for(lambda: window.pending is None)
    assert peer.position == arm.position == anchors["h8"]
    assert sum(cmd.startswith("G1") for cmd in peer.commands[before:]) == 1
    assert not window.goto_button.isEnabled()
    window._pick_cell(chess.D1)
    target = Point(**window.report["cells"]["d1"])
    window.goto_button.click()
    wait_for(lambda: window.pending is None)
    assert peer.position == target
    before = len(peer.commands)
    anchors["h8"] = Point(40, 115, 2)
    window._show_report(BoardCalibration.fit(anchors, local_xy=True, local_z=True))
    window._pick_cell(chess.H8)
    assert not window.goto_button.isEnabled()
    assert len(peer.commands) == before


def test_direct_map_xyz_uses_one_segment_and_excludes_keep_z(window):
    connect_and_confirm(window)
    arm = window.arm
    peer = arm.transport.connection
    anchors = {"a1": Point(270, -115, -12), "h1": Point(270, 115, -12),
               "a8": Point(40, -115, -12), "h8": Point(40, 115, -9.125)}
    window._show_report(BoardCalibration.fit(anchors, local_xy=True, local_z=True))
    arm.jog(Point(160, 80, -7))
    window._pick_cell(chess.H8)
    before = len(peer.commands)
    window.direct_xyz.click()
    assert not window.keep_cell_z.isChecked()
    assert "Z -9.125" in window.goto_button.text()
    assert len(peer.commands) == before
    window.goto_button.click()
    wait_for(lambda: window.pending is None)
    moves = [c for c in peer.commands[before:] if c.startswith("G1")]
    assert len(moves) == 1 and moves[0].startswith("G1 X40.000 Y115.000 Z-9.125 ")
    assert peer.position == anchors["h8"]
    assert not window.goto_button.isEnabled()
    window.keep_cell_z.click()
    assert not window.direct_xyz.isChecked()
    window.direct_xyz.click()
    window.direct_xyz.click()
    assert not window.keep_cell_z.isChecked() and not window.direct_xyz.isChecked()


def test_direct_map_xyz_blocks_inner_hole_without_detour(window):
    connect_and_confirm(window)
    peer = window.arm.transport.connection
    window._show_report(BoardCalibration(Point(-160, 0, -8), Point(-90, 0, -8), Point(-160, 70, -8)))
    window.arm.jog(Point(160, 0, -7))
    before = len(peer.commands)
    window._pick_cell(chess.A1)
    window.direct_xyz.click()
    assert "Путь недоступен" in window.cell_detail.text()
    assert not window.goto_button.isEnabled()
    window.goto_button.click()
    assert len(peer.commands) == before

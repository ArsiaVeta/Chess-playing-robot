from threading import Event

import pytest

from src.robot.scara_config import ScaraConfig
from src.robot.scara_emulator import EmulatedSerial
from src.robot.serial_transport import JointSearchError, ProtocolError, SerialTransport


@pytest.mark.parametrize("line", [
    b"OFF\n", b"ERR lost steps\n", b"rs\n", b"!!\n", b"started\n", b"DONE M400\r\n",
    b"POS UNKNOWN\n", b"CAP SCARA_BRANCH\n", b"\xff\n",
])
@pytest.mark.parametrize("poll", [True, False])
def test_unexpected_status_between_commands_stops_before_new_command(line, poll):
    peer = EmulatedSerial(ScaraConfig())
    transport = SerialTransport(peer)
    transport.probe()
    peer._response.extend(line)
    with pytest.raises(ProtocolError):
        if poll:
            transport.poll_idle()
        else:
            transport.command("G92")
    assert transport.faulted and peer.commands[-1] == "M18"
    assert "G92" not in peer.commands


def test_partial_idle_line_cannot_be_completed_by_next_exchange():
    peer = EmulatedSerial(ScaraConfig())
    transport = SerialTransport(peer)
    peer._response.extend(b"DONE M4")
    transport.poll_idle()
    with pytest.raises(ProtocolError, match="Unfinished"):
        transport.command("M17")
    assert "M17" not in peer.commands


@pytest.mark.parametrize("payload", [
    "M000400", "M115", "M3\x00", "G1\nM18", "M106; M107", "G1 Х1", "G1 " + "X" * 93,
])
def test_invalid_payload_not_written(payload):
    peer = EmulatedSerial(ScaraConfig())
    transport = SerialTransport(peer)
    with pytest.raises(ValueError):
        transport.command(payload)
    assert not peer.commands and not transport.faulted


@pytest.mark.parametrize("response", ["CAP SG90 65 bad", "CAP SG90 85 85", "CAP SCARA_GEOMETRY 1 nan"])
def test_corrupt_firmware_capabilities_do_not_pass_probe(response):
    class Faulty(EmulatedSerial):
        def _execute(self, command):
            return response + "\nDONE M115 SCARA-USB/1" if command == "M115" else super()._execute(command)

    transport = SerialTransport(Faulty(ScaraConfig()))
    with pytest.raises(ProtocolError):
        transport.probe()
    assert transport.faulted and not transport.probed


@pytest.mark.parametrize("position", [
    None, "POS UNKNOWN\nPOS UNKNOWN", "POS X1 Y2 Z3 B1", "POS X1 Y2 Z3 B1 SHOULDER 0 ELBOW 181",
    "POS XNaN Y2 Z3 B1 SHOULDER 0 ELBOW 0", "POS X1 Y2 Z3 B0 SHOULDER 0 ELBOW 0",
])
def test_position_requires_one_valid_report_before_barrier(position):
    class Faulty(EmulatedSerial):
        def _execute(self, command):
            return position if command == "M114" else super()._execute(command)

    transport = SerialTransport(Faulty(ScaraConfig()))
    with pytest.raises(ProtocolError, match="position"):
        transport.command("M114")
    assert transport.faulted


@pytest.mark.parametrize("suffix", ["", " N15", " N17", " N16 extra"])
def test_stale_completion_cannot_confirm_a_numbered_command(suffix):
    class OldAcknowledgement(EmulatedSerial):
        def _execute(self, command):
            if command == "M115":
                return "CAP SCARA_CRC16\n" + super()._execute(command)
            if command.startswith("@"):
                return None
            if command == "M400":
                return "DONE M400" + suffix
            return super()._execute(command)

    peer = OldAcknowledgement(ScaraConfig())
    transport = SerialTransport(peer)
    transport.probe()
    transport._sequence = 15
    with pytest.raises(ProtocolError, match="Unexpected completion"):
        transport.command("G92")
    assert peer.commands[1].startswith("@0010:G92*")
    assert transport.faulted and peer.commands[-1] == "M18"


def test_checked_connection_cannot_silently_downgrade_on_second_probe():
    class LostCapabilities(EmulatedSerial):
        def _execute(self, command):
            if command == "M115" and len(self.commands) == 1:
                return "CAP SCARA_CRC16\n" + super()._execute(command)
            return super()._execute(command)

    transport = SerialTransport(LostCapabilities(ScaraConfig()))
    transport.probe()
    with pytest.raises(ProtocolError, match="CRC"):
        transport.probe()
    assert transport.faulted and not transport.probed


def test_disabling_mid_command_is_not_a_completed_movement():
    class UnexpectedOff(EmulatedSerial):
        def _execute(self, command):
            return "OFF" if command == "G92" else super()._execute(command)

    transport = SerialTransport(UnexpectedOff(ScaraConfig()))
    with pytest.raises(ProtocolError, match="OFF"):
        transport.command("G92")
    assert transport.faulted


def test_open_can_be_cancelled_before_probe(monkeypatch):
    import serial

    peer = EmulatedSerial(ScaraConfig())
    monkeypatch.setattr(serial, "Serial", lambda *args, **kwargs: peer)
    cancel = Event()
    cancel.set()
    with pytest.raises(ProtocolError, match="cancelled"):
        SerialTransport.open(ScaraConfig(boot_delay=60), cancel=cancel)
    assert not peer.commands and peer.closed


@pytest.mark.parametrize("reply", ["", "ENDSTOP X0 Y2 Z0", "ENDSTOP X1 Y0 Z1\nENDSTOP X0 Y1 Z0"])
def test_endstop_report_must_be_unique_and_binary(reply):
    class Faulty(EmulatedSerial):
        def _execute(self, command):
            return reply if command == "M119" else super()._execute(command)

    transport = SerialTransport(Faulty(ScaraConfig()))
    transport.probe()
    with pytest.raises(ProtocolError):
        transport.command("M119")
    assert transport.faulted


def test_legacy_endstops_rejected_locally():
    class Legacy(EmulatedSerial):
        def _execute(self, command):
            return "DONE M115 SCARA-USB/1" if command == "M115" else super()._execute(command)

    peer = Legacy(ScaraConfig())
    transport = SerialTransport(peer)
    transport.probe()
    with pytest.raises(ValueError):
        transport.command("M119")
    assert not transport.faulted and peer.commands == ["M115"]


@pytest.mark.parametrize("failure", [
    "ERR Joint edge outside search range", "ERR Optical edge not repeatable",
    "ERR Optical edge too early", "ERR Optical edge missing on return",
    "ERR Check joint flag width or starting pose",
])
@pytest.mark.parametrize("scan, reports, joint", [
    ("M671", "", "Плечо"),
    ("M672", "", "Локоть"),
    ("M673", "ZHOME OK\n", "Локоть"),
    ("M673", "ZHOME OK\nEHOME 710 750\n", "Плечо"),
])
def test_joint_search_failure_identifies_active_axis(scan, reports, joint, failure):
    class SearchLimit(EmulatedSerial):
        def _execute(self, command):
            if command == scan:
                return reports + failure
            return super()._execute(command)

    peer = SearchLimit(ScaraConfig())
    transport = SerialTransport(peer)
    with pytest.raises(ProtocolError, match=joint):
        transport.command(scan)
    assert transport.faulted and peer.commands[-1] == "M18"


@pytest.mark.parametrize("edges, expected", [
    ("X707 Y669", "1448 микрошагов, при обучении 1376 (разница +72, допуск ±7)"),
    ("X830 Y618", "поправка нуля +138 микрошагов при допуске ±129"),
])
def test_repeat_elbow_mismatch_from_inward_edges(edges, expected):
    class Replay(EmulatedSerial):
        def _execute(self, command):
            if command.startswith("M675 "):
                return ("EEXIT 767\nETURN 807\nERETURN + 51\n"
                        "EEXIT -695\nETURN -735\nERETURN - 43\n"
                        "ERR Check joint flag width or starting pose")
            return super()._execute(command)

    peer = Replay(ScaraConfig())
    transport = SerialTransport(peer)
    transport.extended_elbow = True
    with pytest.raises(JointSearchError) as failure:
        transport.command(f"M675 T4 {edges} Z374 E323")
    assert expected in str(failure.value)
    assert transport.faulted and peer.commands[-1] == "M18"

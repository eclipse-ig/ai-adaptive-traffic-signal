"""Signal heads on an ESP32, driven over USB serial.

The Pi keeps every decision; the ESP32 (firmware in ../../esp32/traffic_signal)
only lights LEDs, rejects conflicting states on its own, and drops to flashing
amber if the Pi stops talking. Four heads, one per approach, and at most one of
them is ever green or amber: the controller serves north, east, south and west
in turn.

Protocol (one line each way, see the firmware header for the full list):

    Pi  -> ESP32   SET N=G E=R S=R W=R
    ESP32 -> Pi    OK | ERR <reason> | FAILSAFE ... | READY ...

The current SET is resent twice a second even when nothing changed. That is the
heartbeat, and it also re-syncs a board that rebooted mid-run.

pyserial is imported lazily, so nothing else in stage 1 needs it. On Raspberry
Pi OS: `sudo apt install python3-serial`.
"""

from __future__ import annotations

import time
from typing import Callable

from .demand import DemandSample
from .outputs import assert_safe
from .statemachine import APPROACHES, Colour, PhaseState

HEAD_KEYS = {"north": "N", "east": "E", "south": "S", "west": "W"}
_LETTER = {Colour.RED: "R", Colour.AMBER: "A", Colour.GREEN: "G"}

# USB-serial bridges found on ESP32 DevKits: Silicon Labs CP210x, WCH CH340/
# CH9102, FTDI, and the ESP32-S2/S3/C3 native USB.
_ESP32_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}


class Esp32Error(RuntimeError):
    """The ESP32 rejected a command, or could not be reached at startup."""


def find_port() -> str | None:
    """Best guess at the ESP32's serial port, or None."""
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    for port in ports:
        if port.vid in _ESP32_VIDS:
            return port.device
    for port in ports:
        if port.device.startswith(("/dev/ttyUSB", "/dev/ttyACM")):
            return port.device
    return None


def _open_pyserial(port: str, baud: int):
    try:
        import serial
    except ImportError as exc:
        raise Esp32Error(
            "pyserial is not installed. On Raspberry Pi OS:\n"
            "  sudo apt install -y python3-serial\n"
            "(a venv made with --system-site-packages picks it up too)") from exc

    conn = serial.Serial()
    conn.port = port
    conn.baudrate = baud
    conn.timeout = 0            # reads never block the control loop
    conn.write_timeout = 0.5
    # Most DevKits wire DTR/RTS to EN/IO0 for auto-reset. Holding both low
    # avoids most, though not all, resets when the port opens.
    conn.dtr = False
    conn.rts = False
    conn.open()
    return conn


class Esp32Link:
    """A line-oriented connection to the firmware. Non-blocking after connect."""

    def __init__(self, port: str | None = None, baud: int = 115200,
                 opener: Callable[[str, int], object] | None = None) -> None:
        self.requested_port = port
        self.port: str | None = None
        self.baud = baud
        self._opener = opener or _open_pyserial
        self._conn = None
        self._rx = b""

    @property
    def connected(self) -> bool:
        return self._conn is not None

    def connect(self, timeout: float = 4.0) -> str:
        """Open the port and wait for the firmware to answer. Returns its banner."""
        port = self.requested_port
        if port is None:
            try:
                port = find_port()
            except ImportError as exc:
                raise Esp32Error(
                    "pyserial is not installed. On Raspberry Pi OS:\n"
                    "  sudo apt install -y python3-serial") from exc
            if port is None:
                raise Esp32Error(
                    "no ESP32 serial port found. Plug it into the Pi by USB, check "
                    "`ls /dev/ttyUSB* /dev/ttyACM*`, or pass --esp32-port.")
        try:
            self._conn = self._opener(port, self.baud)
        except OSError as exc:
            # pyserial wraps EACCES in SerialException, so test the text too
            if isinstance(exc, PermissionError) or "ermission denied" in str(exc):
                raise Esp32Error(
                    f"permission denied on {port}. Add yourself to the dialout "
                    f"group, then log out and back in:\n"
                    f"  sudo usermod -aG dialout $USER") from exc
            raise Esp32Error(f"could not open {port}: {exc}") from exc
        self.port = port
        self._rx = b""

        # Opening the port may have reset the board, in which case it prints
        # READY after booting. If it did not reset, it answers PING instead.
        deadline = time.monotonic() + timeout
        next_ping = 0.0
        while time.monotonic() < deadline:
            if time.monotonic() >= next_ping:
                self.send("PING")
                next_ping = time.monotonic() + 0.5
            for reply in self.read_lines():
                if reply.startswith("READY") or reply == "PONG":
                    return reply
            time.sleep(0.02)
        self.close()
        raise Esp32Error(
            f"{port} opened but the ESP32 did not answer within {timeout:.0f}s. "
            f"Is the signal firmware flashed (esp32/traffic_signal), and is the "
            f"baud rate {self.baud}?")

    def send(self, text: str) -> None:
        if self._conn is None:
            raise Esp32Error("not connected")
        self._conn.write((text + "\n").encode("ascii"))

    def read_lines(self) -> list[str]:
        if self._conn is None:
            return []
        waiting = getattr(self._conn, "in_waiting", 0)
        if waiting:
            self._rx += self._conn.read(waiting)
        *complete, self._rx = self._rx.split(b"\n")
        return [raw.decode("ascii", "replace").strip() for raw in complete
                if raw.strip()]

    def close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


class SerialEsp32Output:
    """SignalOutput that lights four LED heads on an ESP32.

    Failure handling, in order of how much it matters:

    * Cannot reach the board at startup -> Esp32Error, the controller refuses
      to start rather than running with dark LEDs nobody notices.
    * Cable pulled mid-run -> the ESP32 falls back to flashing amber on its
      own within 2 s; here the error is reported once and the port is retried
      every couple of seconds, so plugging it back in resumes the signal.
    * The board answers ERR -> Esp32Error, which stops the controller: the Pi
      sent something the firmware considers unsafe, and that is a bug.
    """

    RESEND_EVERY = 0.5      # heartbeat; the firmware times out after 2.0 s
    RETRY_EVERY = 2.0

    def __init__(self, link: Esp32Link | None = None) -> None:
        self.link = link or Esp32Link()
        self._messages: list[str] = []
        self._last_line: str | None = None
        self._last_sent = float("-inf")
        self._next_retry = 0.0
        self.banner = self.link.connect()

    # -- mapping ----------------------------------------------------------
    @staticmethod
    def command_for(state: PhaseState) -> str:
        """PhaseState -> 'SET N=G E=R S=R W=R'. Each head shows its own approach."""
        return "SET " + " ".join(f"{HEAD_KEYS[a]}={_LETTER[state.aspects[a]]}"
                                 for a in APPROACHES)

    # -- SignalOutput -----------------------------------------------------
    def apply(self, state: PhaseState, demand: DemandSample, now: float) -> None:
        assert_safe(state)
        line = self.command_for(state)

        if not self.link.connected:
            if now < self._next_retry:
                return
            self._next_retry = now + self.RETRY_EVERY
            try:
                self.link.connect(timeout=2.0)
            except Esp32Error:
                return
            self._say(f"ESP32 reconnected on {self.link.port}")
            self._last_line = None

        self._drain()
        if line == self._last_line and now - self._last_sent < self.RESEND_EVERY:
            return
        try:
            self.link.send(line)
        except OSError as exc:
            self._lost(exc, now)
            return
        self._last_line = line
        self._last_sent = now

    def _drain(self) -> None:
        try:
            replies = self.link.read_lines()
        except OSError as exc:
            self._lost(exc, time.monotonic())
            return
        for reply in replies:
            if reply.startswith("ERR"):
                raise Esp32Error(f"ESP32 rejected {self._last_line!r}: {reply}")
            if reply.startswith("READY"):
                # The board rebooted; it is flashing amber until it hears from
                # us, so send the current state straight away.
                self._say("ESP32 restarted, re-sending the signal state")
                self._last_line = None
            elif reply.startswith(("FAILSAFE", "RECOVERING")):
                self._say(f"ESP32: {reply}")

    def _lost(self, exc: BaseException, now: float) -> None:
        self.link.close()
        self._next_retry = now + self.RETRY_EVERY
        self._say(f"lost the ESP32 ({exc}); its LEDs fall back to flashing "
                  f"amber, retrying every {self.RETRY_EVERY:.0f}s")

    def _say(self, text: str) -> None:
        self._messages.append(text)

    def status(self) -> dict:
        """For the web view: is the board connected, and where."""
        if self.link.connected:
            return {"esp32": "connected", "esp32_port": self.link.port}
        return {"esp32": "reconnecting", "esp32_port": self.link.port}

    def take_messages(self) -> list[str]:
        pending, self._messages = self._messages, []
        return pending

    def note(self, text: str) -> None:
        """Messages are the console's job."""

    def close(self) -> None:
        # Out of service is flashing amber, the same as the firmware's own
        # failsafe; sending it explicitly just skips the 2 s wait.
        if self.link.connected:
            try:
                self.link.send("FLASH")
            except Exception:
                pass
        self.link.close()

# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-dependency full-duplex WebSocket PCM audio bridge for robot edge SBCs.

Runs on stock Python 3.9+ (e.g. Radxa Cubie A7Z) with no third-party packages:
  - Streams continuous 20 ms 16 kHz mono S16_LE microphone frames to the host
  - Accepts epoch-tagged 24 kHz mono S16_LE speaker frames concurrently
  - Flushes ALSA playback in <30 ms on ``{"cmd": "stop", "epoch": N}`` for crisp
    full-duplex barge-in interruption
  - Idles with zero audio processes when no host client is connected
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import shutil
import socket
import struct
import subprocess
import threading
import time
from typing import Any, Protocol

try:
    from components.tools.voice.audio_server import discover_alsa_device
except ImportError:  # pragma: no cover - standalone execution on edge SBC

    def discover_alsa_device(kind: str) -> str | None:
        del kind
        return None


logger = logging.getLogger("voice.duplex_bridge")

_WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_OP_TEXT = 0x1
_OP_BINARY = 0x2
_OP_CLOSE = 0x8
_OP_PING = 0x9
_OP_PONG = 0xA


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _ws_handshake(sock: socket.socket) -> str:
    """Perform an RFC 6455 server handshake and return the request path."""
    raw = bytearray()
    while b"\r\n\r\n" not in raw:
        chunk = sock.recv(4096)
        if not chunk:
            raise EOFError("closed during handshake")
        raw.extend(chunk)
        if len(raw) > 16384:
            raise ValueError("HTTP header too large")
    head = bytes(raw).split(b"\r\n\r\n", 1)[0].decode("latin-1")
    lines = head.split("\r\n")
    parts = lines[0].split(" ")
    path = parts[1] if len(parts) >= 2 else "/"
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    key = headers.get("sec-websocket-key")
    if not key:
        sock.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
        raise ValueError("missing Sec-WebSocket-Key")
    accept = base64.b64encode(
        hashlib.sha1((key + _WS_MAGIC).encode("ascii")).digest()
    ).decode("ascii")
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    )
    sock.sendall(resp.encode("ascii"))
    return path


def _ws_encode_frame(opcode: int, payload: bytes) -> bytes:
    """Encode a single unmasked server-to-client WebSocket frame."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


def _ws_read_frame(sock: socket.socket) -> tuple[int, bytes]:
    """Read one RFC 6455 frame (handles client masking and fragmentation)."""
    chunks: list[bytes] = []
    first_op: int | None = None
    while True:
        b0, b1 = _recv_exact(sock, 2)
        fin = bool(b0 & 0x80)
        op = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        if length == 126:
            length = struct.unpack("!H", _recv_exact(sock, 2))[0]
        elif length == 127:
            length = struct.unpack("!Q", _recv_exact(sock, 8))[0]
        mask_key = _recv_exact(sock, 4) if masked else b""
        data = _recv_exact(sock, length) if length else b""
        if masked and data:
            data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
        if op >= 0x8:
            return op, data
        if first_op is None:
            first_op = op
        chunks.append(data)
        if fin:
            return first_op, b"".join(chunks)


class DuplexAudioIO(Protocol):
    """Hardware-agnostic full-duplex microphone/speaker interface."""

    mic_sample_rate: int
    spk_sample_rate: int

    def open_mic(self) -> None: ...
    def read_mic_frame(self, num_bytes: int) -> bytes: ...
    def close_mic(self) -> None: ...
    def write_spk(self, pcm_bytes: bytes) -> None: ...
    def flush_spk(self) -> None: ...
    def close_all(self) -> None: ...


class AlsaDuplexIO:
    """Low-latency ALSA full-duplex I/O using persistent ``arecord`` and ``aplay`` pipes."""

    def __init__(
        self,
        *,
        playback_device: str | None = None,
        capture_device: str | None = None,
        mic_sample_rate: int = 16000,
        spk_sample_rate: int = 24000,
        alsa_buffer_us: int = 40000,
    ) -> None:
        self.playback_device = self._resolve(playback_device, "playback")
        self.capture_device = self._resolve(capture_device, "capture")
        self.mic_sample_rate = int(mic_sample_rate)
        self.spk_sample_rate = int(spk_sample_rate)
        self._buffer_us = max(20000, int(alsa_buffer_us))
        self._mic_lock = threading.Lock()
        self._spk_lock = threading.Lock()
        self._mic_proc: subprocess.Popen[bytes] | None = None
        self._spk_proc: subprocess.Popen[bytes] | None = None

    @staticmethod
    def _resolve(configured: str | None, kind: str) -> str | None:
        if configured is not None and configured.strip().lower() not in ("", "auto"):
            return configured.strip()
        return discover_alsa_device(kind)

    @staticmethod
    def _require(binary: str) -> str:
        path = shutil.which(binary)
        if path is None:
            raise RuntimeError(f"{binary} not found on PATH; install alsa-utils")
        return path

    @staticmethod
    def _kill_proc(proc: subprocess.Popen[bytes] | None, *, fast: bool = False) -> None:
        if proc is None:
            return
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        if proc.poll() is None:
            try:
                if fast:
                    proc.kill()
                else:
                    proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass

    def open_mic(self) -> None:
        with self._mic_lock:
            if self._mic_proc is not None and self._mic_proc.poll() is None:
                return
            cmd = [
                self._require("arecord"),
                "-q",
                "-t",
                "raw",
                "-f",
                "S16_LE",
                "-r",
                str(self.mic_sample_rate),
                "-c",
                "1",
                f"--buffer-time={self._buffer_us}",
                f"--period-time={self._buffer_us // 4}",
            ]
            if self.capture_device:
                cmd.extend(["-D", self.capture_device])
            self._mic_proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

    def read_mic_frame(self, num_bytes: int) -> bytes:
        with self._mic_lock:
            proc = self._mic_proc
        if proc is None or proc.stdout is None:
            return b""
        buf = bytearray()
        while len(buf) < num_bytes:
            chunk = proc.stdout.read(num_bytes - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    def close_mic(self) -> None:
        with self._mic_lock:
            proc, self._mic_proc = self._mic_proc, None
        self._kill_proc(proc, fast=False)

    def _ensure_spk_locked(self) -> subprocess.Popen[bytes]:
        if self._spk_proc is not None and self._spk_proc.poll() is None:
            return self._spk_proc
        cmd = [
            self._require("aplay"),
            "-q",
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-r",
            str(self.spk_sample_rate),
            "-c",
            "1",
            f"--buffer-time={self._buffer_us}",
            f"--period-time={self._buffer_us // 4}",
        ]
        if self.playback_device:
            cmd.extend(["-D", self.playback_device])
        self._spk_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return self._spk_proc

    def write_spk(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        with self._spk_lock:
            proc = self._ensure_spk_locked()
            assert proc.stdin is not None
            try:
                proc.stdin.write(pcm_bytes)
                proc.stdin.flush()
            except BrokenPipeError:
                self._kill_proc(proc, fast=True)
                self._spk_proc = None
                proc = self._ensure_spk_locked()
                assert proc.stdin is not None
                proc.stdin.write(pcm_bytes)
                proc.stdin.flush()

    def flush_spk(self) -> None:
        """Immediately halt ALSA playback and discard queued audio (<30 ms)."""
        with self._spk_lock:
            proc, self._spk_proc = self._spk_proc, None
        self._kill_proc(proc, fast=True)

    def close_all(self) -> None:
        self.flush_spk()
        self.close_mic()


class DuplexAudioBridgeServer:
    """Single-session full-duplex WebSocket PCM bridge server.

    Protocol:
      - Server -> Client binary frame: raw 16 kHz mono S16_LE mic PCM (20 ms = 640 B)
      - Client -> Server binary frame: ``<I`` uint32 ``epoch`` + raw 24 kHz mono S16_LE speaker PCM
      - Client -> Server JSON text:
          - ``{"cmd": "stop", "epoch": N}`` -> flush speaker & reject frames with epoch < N
          - ``{"cmd": "ping", "ts": ...}`` -> replies ``{"event": "pong", "ts": ...}``
    """

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8082,
        audio_io: DuplexAudioIO,
        frame_ms: int = 20,
    ) -> None:
        self.audio_io = audio_io
        self.frame_ms = max(10, int(frame_ms))
        self._frame_bytes = (
            int(round(self.audio_io.mic_sample_rate * self.frame_ms / 1000.0)) * 2
        )
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(4)
        self._sock.settimeout(0.5)
        self.host, self.port = self._sock.getsockname()[:2]
        self._stop = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._client_lock = threading.Lock()
        self._active_client: socket.socket | None = None
        self._active_stop: threading.Event | None = None

    @property
    def ws_url(self) -> str:
        connect_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"ws://{connect_host}:{self.port}/audio/duplex"

    def start_background(self) -> None:
        if self._accept_thread is not None:
            return
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="duplex-bridge-accept", daemon=True
        )
        self._accept_thread.start()

    def serve_forever(self) -> None:
        self._accept_loop()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            logger.info("Duplex client connected from %s:%s", addr[0], addr[1])
            self._replace_client(conn)

    def _replace_client(self, conn: socket.socket) -> None:
        with self._client_lock:
            old_stop = self._active_stop
            old_sock = self._active_client
            if old_stop is not None:
                old_stop.set()
            if old_sock is not None:
                try:
                    old_sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    old_sock.close()
                except OSError:
                    pass
            session_stop = threading.Event()
            self._active_client = conn
            self._active_stop = session_stop
        threading.Thread(
            target=self._handle_client,
            args=(conn, session_stop),
            name="duplex-bridge-session",
            daemon=True,
        ).start()

    def _handle_client(
        self, conn: socket.socket, session_stop: threading.Event
    ) -> None:
        send_lock = threading.Lock()
        epoch_lock = threading.Lock()
        current_epoch = [0]

        def send_frame(opcode: int, payload: bytes) -> bool:
            frame = _ws_encode_frame(opcode, payload)
            with send_lock:
                try:
                    conn.sendall(frame)
                    return True
                except OSError:
                    return False

        def send_json(obj: dict[str, Any]) -> bool:
            return send_frame(_OP_TEXT, json.dumps(obj).encode("utf-8"))

        mic_thread: threading.Thread | None = None
        try:
            _ws_handshake(conn)
            self.audio_io.open_mic()
            send_json(
                {
                    "event": "ready",
                    "mic_sample_rate": self.audio_io.mic_sample_rate,
                    "spk_sample_rate": self.audio_io.spk_sample_rate,
                    "frame_ms": self.frame_ms,
                }
            )

            def mic_pump() -> None:
                while not session_stop.is_set() and not self._stop.is_set():
                    pcm = self.audio_io.read_mic_frame(self._frame_bytes)
                    if not pcm:
                        if not session_stop.is_set():
                            time.sleep(0.01)
                        continue
                    if not send_frame(_OP_BINARY, pcm):
                        session_stop.set()
                        break

            mic_thread = threading.Thread(
                target=mic_pump, name="duplex-mic-pump", daemon=True
            )
            mic_thread.start()

            while not session_stop.is_set() and not self._stop.is_set():
                op, payload = _ws_read_frame(conn)
                if op == _OP_CLOSE:
                    send_frame(_OP_CLOSE, b"")
                    break
                if op == _OP_PING:
                    send_frame(_OP_PONG, payload)
                    continue
                if op == _OP_BINARY:
                    if len(payload) <= 4:
                        continue
                    (frame_epoch,) = struct.unpack_from("<I", payload, 0)
                    with epoch_lock:
                        if frame_epoch < current_epoch[0]:
                            continue
                    self.audio_io.write_spk(payload[4:])
                elif op == _OP_TEXT:
                    try:
                        msg = json.loads(payload.decode("utf-8"))
                    except ValueError:
                        continue
                    cmd = msg.get("cmd")
                    if cmd == "stop":
                        new_epoch = int(msg.get("epoch", 0))
                        with epoch_lock:
                            if new_epoch > current_epoch[0]:
                                current_epoch[0] = new_epoch
                        self.audio_io.flush_spk()
                        send_json({"event": "stopped", "epoch": current_epoch[0]})
                    elif cmd == "ping":
                        send_json({"event": "pong", "ts": msg.get("ts")})
        except (EOFError, OSError, ValueError):
            pass
        finally:
            session_stop.set()
            try:
                conn.close()
            except OSError:
                pass
            with self._client_lock:
                is_current = self._active_client is conn
                if is_current:
                    self._active_client = None
                    self._active_stop = None
            if is_current:
                self.audio_io.close_all()
            if mic_thread is not None:
                mic_thread.join(timeout=1.0)
            logger.info("Duplex client disconnected")

    def close(self) -> None:
        self._stop.set()
        with self._client_lock:
            if self._active_stop is not None:
                self._active_stop.set()
            if self._active_client is not None:
                try:
                    self._active_client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    self._active_client.close()
                except OSError:
                    pass
                self._active_client = None
        try:
            self._sock.close()
        except OSError:
            pass
        self.audio_io.close_all()
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
            self._accept_thread = None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run MicroDuck full-duplex WebSocket PCM audio bridge."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--alsa-playback-device", default="auto")
    parser.add_argument("--alsa-capture-device", default="auto")
    parser.add_argument("--mic-sample-rate", type=int, default=16000)
    parser.add_argument("--spk-sample-rate", type=int, default=24000)
    parser.add_argument("--frame-ms", type=int, default=20)
    args = parser.parse_args(argv)
    audio_io = AlsaDuplexIO(
        playback_device=args.alsa_playback_device,
        capture_device=args.alsa_capture_device,
        mic_sample_rate=args.mic_sample_rate,
        spk_sample_rate=args.spk_sample_rate,
    )
    server = DuplexAudioBridgeServer(
        host=args.host,
        port=args.port,
        audio_io=audio_io,
        frame_ms=args.frame_ms,
    )
    logger.info(
        "Full-duplex audio bridge listening on %s (playback=%s, capture=%s)",
        server.ws_url,
        audio_io.playback_device,
        audio_io.capture_device,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()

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

"""Compatibility wrapper re-exporting :mod:`components.tools.voice.audio_server`.

The generic streaming speaker and half-duplex microphone HTTP server lives in
:mod:`components.tools.voice.audio_server` so any robot with an edge audio
peripheral can reuse it. This module preserves MicroDuck's ``A7ZAudioServer``
alias and CLI entry point.
"""

from __future__ import annotations

import logging

from components.tools.voice.audio_server import (
    AlsaAudioBackend,
    AudioServerBackend,
    HttpAudioServer,
    MockAudioBackend,
    discover_alsa_device,
    main,
    parse_alsa_usb_device,
)

A7ZAudioBackend = AudioServerBackend
A7ZAudioServer = HttpAudioServer

__all__ = [
    "A7ZAudioBackend",
    "A7ZAudioServer",
    "AlsaAudioBackend",
    "AudioServerBackend",
    "HttpAudioServer",
    "MockAudioBackend",
    "discover_alsa_device",
    "main",
    "parse_alsa_usb_device",
]

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()

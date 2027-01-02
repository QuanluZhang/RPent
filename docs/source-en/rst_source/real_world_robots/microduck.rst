MicroDuck
=========

Run end-to-end physical tasks on the bipedal **MicroDuck** robot using a split architecture: MicroDuck's locomotion controller, raw camera capture, and streaming audio server run on **Radxa Cubie A7Z**, while RPent and optional voice synthesis/recognition run on a **Linux (x86_64)** or **macOS** host with Claude Opus or GPT planners.

Overview
--------

Check the supported controller, planners, tasks, and hardware layout before installing.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      On-board 50 Hz locomotion policy on Radxa A7Z driven through bounded velocity, head pose, and gesture commands.

   .. grid-item-card:: Planners

      ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``

   .. grid-item-card:: Tasks

      Open-ended natural-language navigation, visual inspection, gesture, and spoken interaction tasks.

   .. grid-item-card:: Hardware

      Radxa Cubie A7Z (camera, microphone, speaker, servos) + Linux x86_64 or macOS host over Wi-Fi 6.

Tasks
~~~~~

MicroDuck accepts free-form natural-language instructions through ``--task`` (or ``/rpent-task`` in Dashboard).

.. list-table::
   :header-rows: 1

   * - Category
     - Example instruction
   * - Visual greeting
     - Look around, greet anyone visible, and describe the scene in front of you.
   * - Guided navigation
     - Walk forward slowly toward the red object, pause safely, and nod.
   * - Spoken interaction
     - Ask the person nearby what they need, listen for their reply, and respond with a gesture.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

The table separates what the planner observes, which tools drive MicroDuck, and how completion is verified.

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - ``view_env_state`` and ``observe`` return the head RGB camera frame together with posture, head angles, and telemetry.
   * - Action
     - ``walk`` executes bounded velocity commands with automatic zero-velocity stop, ``set_head`` aims the head camera, ``perform_gesture`` triggers postures, and ``stop_motion`` halts locomotion immediately. When TTS is configured, ``speak``, ``stop_speaking``, and ``listen`` stream voice to and from the A7Z speaker and microphone without blocking motion.
   * - Reward / success
     - Real-world tasks have no simulator oracle; an operator verifies physical completion. Planner ``finish`` ends the session and does not establish physical task success on its own.
   * - Task prompt
     - Passed through ``--task "<instruction>"`` or submitted live in ``--dashboard`` / ``--tui``.

Installation
------------

1. **RPent host (Linux x86_64 or macOS):** install the MicroDuck robot environment with its streaming voice tool component:

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot microduck --venv .venv-microduck
   source .venv-microduck/bin/activate

2. **Optional OpenAI-compatible voice server (TTS & STT):** ``--tts-endpoint`` and ``--stt-endpoint`` work with any OpenAI-compatible ``/v1/audio/speech`` and ``/v1/audio/transcriptions`` endpoint (e.g., Kokoro-FastAPI or vLLM-Omni on Linux, cloud APIs, or local ``mlx-audio`` on Apple Silicon macOS). On macOS, run ``mlx-audio`` in a separate virtual environment so port ``8000`` serves both Qwen3-TTS and Qwen3-ASR:

.. code-block:: bash

   uv venv .venv-tts --python 3.12 && source .venv-tts/bin/activate
   uv pip install "mlx-audio[server]"
   python -m mlx_audio.server --host 0.0.0.0 --port 8000

3. **Radxa Cubie A7Z edge board (ARM64 Linux):** install ``alsa-utils`` (for ``aplay`` / ``arecord``). For the full edge RPC server (camera + motion + audio), use Python 3.10–3.12 to clone RPent and install the core runtime plus Pillow and OpenCV. If your A7Z runs stock Python 3.9 and you only want to bring up the speaker and microphone first, ``components/tools/voice/audio_server.py`` can be copied and run standalone with zero third-party dependencies:

.. code-block:: bash

   sudo apt-get update && sudo apt-get install -y alsa-utils
   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv pip install --no-deps -e .
   uv pip install numpy msgpack pillow opencv-python-headless

Safety
------

.. warning::

   Keep MicroDuck on a clear floor or supervised surface away from table edges whenever motion is enabled. Test ``set_head``, ``perform_gesture``, and short ``walk`` durations before running autonomous multi-step tasks, and keep physical power cutoff within reach.

Run a Task
----------

1. **Start the MicroDuck edge server on Radxa Cubie A7Z.** This exposes the robot RPC endpoint on port ``8080`` and the streaming speaker/microphone server on port ``8081``, forwarding velocity commands via UDP to your on-board 50 Hz locomotion daemon. The ALSA backend automatically skips HDMI outputs and binds to the first USB audio card (``plughw:CARD=<id>,DEV=<n>``); pass ``--listen-cue`` to play a short ready chime right before opening the microphone:

.. code-block:: bash

   python -m robots.microduck.env_server \
     --host 0.0.0.0 --port 8080 --audio-port 8081 \
     --motion-backend udp_json --policy-udp-port 9001 \
     --camera-backend v4l2 --camera-device 0 \
     --audio-backend alsa --listen-cue

``--camera-backend v4l2`` streams native hardware MJPG bytes directly from Linux UVC cameras without OpenCV or CPU JPEG re-encoding; pass ``--camera-backend opencv`` if your camera lacks MJPG output.

To run only the speaker and microphone server standalone on A7Z (works on stock Python 3.9 without installing RPent):

.. code-block:: bash

   python3 components/tools/voice/audio_server.py \
     --host 0.0.0.0 --port 8081 --backend alsa \
     --alsa-playback-device auto --alsa-capture-device auto --listen-cue

Verify the auto-detected ``playback_device`` and ``capture_device`` via ``curl http://<A7Z_IP>:8081/healthz``.

2. **Start RPent on the host (Linux or macOS).** Point ``--env-endpoint`` at A7Z and ``--tts-endpoint`` (plus optional ``--stt-endpoint``) at your OpenAI-compatible voice server (shown below with local ``mlx_audio.server``; swap ``--tts-model`` / ``--stt-model`` for Linux or cloud endpoints); RPent automatically discovers A7Z's ``audio_port`` for streaming playback and microphone capture:

.. code-block:: bash

   export ANTHROPIC_API_KEY="YOUR_API_KEY"
   rpent run --robot microduck \
     --env-endpoint http://<A7Z_IP>:8080 \
     --tts-endpoint http://127.0.0.1:8000/v1/audio/speech \
     --tts-model mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit \
     --tts-voice Vivian \
     --stt-endpoint http://127.0.0.1:8000/v1/audio/transcriptions \
     --stt-model mlx-community/Qwen3-ASR-0.6B-8bit \
     --planner api --model anthropic:claude-opus-4-8 \
     --task "Look around, greet the person you see, and describe what is on the desk."

Common options:

- ``--planner`` / ``--model``: switch between Claude Opus (``anthropic:claude-opus-4-8``), Claude Sonnet (``anthropic:claude-sonnet-4-6``), GPT (``openai:gpt-5.5``), ``claude_code``, or ``codex`` (see :doc:`../guides/configure_planner`). For interactive voice dialogue, ``--reasoning-effort low`` keeps turn latency snappy.
- ``--audio-endpoint``: override the auto-discovered A7Z audio URL (can be combined with ``--mock`` to test real speaker/mic audio before motion and camera RPC are mounted), or pass ``--local-audio`` to play TTS on the host speaker instead.
- ``--stt-endpoint`` / ``--stt-model``: optional OpenAI-compatible ``/v1/audio/transcriptions`` URL and model (reuses the same local ``mlx_audio.server`` on port ``8000``) to transcribe audio recorded by ``listen``; when omitted, raw WAV files are still archived.
- ``--tui`` / ``--dashboard``: run interactively in the terminal or open the live web monitor (see :doc:`../guides/dashboard`).

Offline Dry Run and Staged Voice Testing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To test the full RPent + streaming TTS loop without A7Z hardware, pass ``--mock`` and ``--local-audio``:

.. code-block:: bash

   rpent run --robot microduck --mock --local-audio \
     --tts-endpoint http://127.0.0.1:8000/v1/audio/speech \
     --planner api --model anthropic:claude-opus-4-8 \
     --task "Inspect the red target, walk forward briefly, and say hello."

When standalone ``audio_server.py`` is running on A7Z but motion/camera RPC is not yet mounted, combine ``--mock`` with ``--audio-endpoint`` to test real on-board speaker/microphone + TTS/STT dialogue:

.. code-block:: bash

   rpent run --robot microduck --mock \
     --audio-endpoint http://<A7Z_IP>:8081 \
     --tts-endpoint http://127.0.0.1:8000/v1/audio/speech \
     --stt-endpoint http://127.0.0.1:8000/v1/audio/transcriptions \
     --stt-model mlx-community/Qwen3-ASR-0.6B-8bit \
     --planner api --model anthropic:claude-sonnet-4-6 --reasoning-effort low \
     --task "Greet the person in front of you, listen for their reply, and answer naturally."

Real-Time Full-Duplex Voice Interaction
---------------------------------------

For hands-free, barge-in-capable conversation without push-to-talk chimes, ``components/tools/voice`` also provides a full-duplex real-time voice pipeline combining:

- **Edge WebSocket PCM bridge (``duplex_bridge.py``):** runs standalone on Radxa Cubie A7Z (Python 3.9+, zero third-party packages), streaming continuous 20 ms 16 kHz microphone frames upstream while accepting epoch-tagged 24 kHz speaker frames downstream with ``<35 ms`` ALSA flush on barge-in.
- **Host AEC3 + Silero VAD + dual-stream STT (``realtime/aec_vad.py``):** WebRTC AEC3/NS suppresses cooling-fan noise and speaker echo for Silero VAD and barge-in detection, while non-barge-in turns send high-pass-filtered, normalized raw microphone PCM to STT to preserve soft consonants.
- **Fast/Slow dual-brain routing (``realtime/fast_brain.py``, ``realtime/antigravity_brain.py``):** a local OpenAI-compatible VLM handles attention gating and sub-second casual dialogue, escalating knowledge questions, visual details, or explicit *"Ask Gemini / Antigravity..."* requests to a warm persistent **Antigravity CLI (``agy``)** backend.
- **Local face anonymization (``realtime/privacy.py``):** every camera frame destined for the cloud passes through local OpenCV YuNet ONNX face detection and irreversible randomized coarse mosaic redaction (fail-closed if the detector is unavailable) before leaving the host.
- **Explicit voice modes:** switch persistently between Chinese and English (*"切换成英文"* / *"Switch back to Chinese"*), or enable **English Teacher Mode** (*"开启英语老师模式"* / *"Act as an English teacher"*) for spoken English coaching.

1. **Start the full-duplex audio bridge on Radxa Cubie A7Z (port ``8082``):**

.. code-block:: bash

   python3 components/tools/voice/duplex_bridge.py \
     --host 0.0.0.0 --port 8082 \
     --playback-device auto --capture-device auto

2. **Install optional host real-time dependencies (AEC + ONNXRuntime for Silero VAD and YuNet):**

.. code-block:: bash

   uv pip install aec-audio-processing onnxruntime

3. **Start the host real-time voice session** (shown with local OpenAI-compatible STT/TTS on ``:8000``, a local fast VLM on ``:8001``, and local Antigravity CLI ``agy``):

.. code-block:: bash

   python -m components.tools.voice.realtime.session \
     --bridge-ws ws://<A7Z_IP>:8082/audio/duplex \
     --env-endpoint http://<A7Z_IP>:8080 \
     --stt-endpoint http://127.0.0.1:8000/v1/audio/transcriptions \
     --stt-model mlx-community/Qwen3-ASR-1.7B-8bit \
     --tts-endpoint http://127.0.0.1:8000/v1/audio/speech \
     --zh-tts-model mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit \
     --en-tts-model mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit \
     --en-tts-voice aiden \
     --fast-brain-endpoint http://127.0.0.1:8001/v1/chat/completions \
     --fast-brain-model mlx-community/Qwen3.5-4B-MLX-4bit \
     --agy-model gemini-helium-low \
     --privacy-mode mosaic

View Results
------------

Each run saves its records under ``--output-dir``:

- ``result.json``: task instruction, planner metadata, stop reason, and the planner's ``finish`` report.
- ``environment.json``: A7Z edge server metadata (backends, image shape, velocity limits, audio port).
- ``states.json`` and camera images: recorded head snapshots before and after motion commands.
- ``audio/utterance_*.wav`` and ``audio/listen_*.wav``: archived TTS outputs and microphone captures.

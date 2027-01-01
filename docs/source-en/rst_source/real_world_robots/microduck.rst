MicroDuck
=========

Run end-to-end physical tasks on the bipedal **MicroDuck** robot using a split architecture: MicroDuck's locomotion controller, raw camera capture, and streaming audio client run on **Radxa Cubie A7Z**, while RPent, image processing, and streaming text-to-speech (TTS) run on a **macOS** laptop or server with Claude Opus or GPT planners.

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

      Radxa Cubie A7Z (camera, microphone, speaker, servos) + macOS (Apple Silicon) or Linux host over Wi-Fi 6.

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
     - ``view_env_state`` and ``observe`` return the head RGB camera frame together with posture, head angles, and telemetry. ``inspect_region`` and ``analyze_image_regions`` run image cropping, zooming, and coarse scene analysis on the RPent host.
   * - Action
     - ``walk`` executes bounded velocity commands with automatic zero-velocity stop, ``set_head`` aims the head camera, ``perform_gesture`` triggers postures, and ``stop_motion`` halts locomotion immediately. When TTS is configured, ``speak``, ``stop_speaking``, and ``listen`` stream voice to and from the A7Z speaker and microphone without blocking motion.
   * - Reward / success
     - Real-world tasks have no simulator oracle; an operator verifies physical completion. Planner ``finish`` ends the session and does not establish physical task success on its own.
   * - Task prompt
     - Passed through ``--task "<instruction>"`` or submitted live in ``--dashboard`` / ``--tui``.

Installation
------------

1. **RPent host (macOS Apple Silicon or Linux server):** install the MicroDuck robot environment with its streaming voice tool component:

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot microduck --venv .venv-microduck
   source .venv-microduck/bin/activate

2. **Local voice server on macOS (streaming TTS + optional STT via MLX):** run ``mlx-audio`` in a separate virtual environment so voice weights stay isolated from RPent. The same port ``8000`` serves both ``/v1/audio/speech`` (e.g. Qwen3-TTS / CosyVoice 2) and ``/v1/audio/transcriptions`` (e.g. ``mlx-community/Qwen3-ASR-0.6B-8bit``):

.. code-block:: bash

   uv venv .venv-tts --python 3.12 && source .venv-tts/bin/activate
   uv pip install "mlx-audio[server]"
   python -m mlx_audio.server --host 0.0.0.0 --port 8000

3. **Radxa Cubie A7Z edge board (ARM64 Linux):** install ``alsa-utils`` (for ``aplay`` / ``arecord``). For the full edge RPC server (camera + motion + audio), use Python 3.10–3.12 to clone RPent and install the core runtime plus Pillow and OpenCV. If your A7Z runs stock Python 3.9 and you only want to bring up the speaker and microphone first, ``robots/microduck/a7z_audio.py`` can be copied and run standalone with zero third-party dependencies:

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
     --camera-backend opencv --camera-device 0 \
     --audio-backend alsa --listen-cue

To run only the speaker and microphone server standalone on A7Z (works on stock Python 3.9 without installing RPent):

.. code-block:: bash

   python3 robots/microduck/a7z_audio.py \
     --host 0.0.0.0 --port 8081 --backend alsa \
     --alsa-playback-device auto --alsa-capture-device auto --listen-cue

Verify the auto-detected ``playback_device`` and ``capture_device`` via ``curl http://<A7Z_IP>:8081/healthz``.

2. **Start RPent on macOS (or a server).** Point ``--env-endpoint`` at A7Z and ``--tts-endpoint`` (plus optional ``--stt-endpoint``) at your local ``mlx_audio.server``; RPent automatically discovers A7Z's ``audio_port`` for streaming playback and microphone capture:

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

Offline Dry Run and Staged Voice Testing on macOS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To test the full RPent + image processing + local streaming TTS loop on macOS without A7Z hardware, pass ``--mock`` and ``--local-audio``:

.. code-block:: bash

   rpent run --robot microduck --mock --local-audio \
     --tts-endpoint http://127.0.0.1:8000/v1/audio/speech \
     --planner api --model anthropic:claude-opus-4-8 \
     --task "Inspect the red target, walk forward briefly, and say hello."

When standalone ``a7z_audio.py`` is running on A7Z but motion/camera RPC is not yet mounted, combine ``--mock`` with ``--audio-endpoint`` to test real on-board speaker/microphone + local TTS/STT dialogue:

.. code-block:: bash

   rpent run --robot microduck --mock \
     --audio-endpoint http://<A7Z_IP>:8081 \
     --tts-endpoint http://127.0.0.1:8000/v1/audio/speech \
     --stt-endpoint http://127.0.0.1:8000/v1/audio/transcriptions \
     --stt-model mlx-community/Qwen3-ASR-0.6B-8bit \
     --planner api --model anthropic:claude-sonnet-4-6 --reasoning-effort low \
     --task "Greet the person in front of you, listen for their reply, and answer naturally."

View Results
------------

Each run saves its records under ``--output-dir``:

- ``result.json``: task instruction, planner metadata, stop reason, and the planner's ``finish`` report.
- ``environment.json``: A7Z edge server metadata (backends, image shape, velocity limits, audio port).
- ``states.json`` and camera images: recorded head snapshots before and after motion commands.
- ``audio/utterance_*.wav`` and ``audio/listen_*.wav``: archived TTS outputs and microphone captures.

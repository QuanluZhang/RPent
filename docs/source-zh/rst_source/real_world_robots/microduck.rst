MicroDuck
=========

通过分布式架构用 RPent 驱动 **MicroDuck** 双足机器人：底层动作模型、原始相机采集与流式音频端运行在 **Radxa Cubie A7Z** 上；RPent 主控与可选语音服务运行在 **Linux（x86_64）** 或 **macOS** 上位机上，由 Claude Opus、GPT 等大模型规划器端到端驱动任务。

概览
----

安装前先确认 MicroDuck 支持的动作控制、规划器、任务类型与硬件布局。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      运行在 Radxa A7Z 上的 50 Hz 步行控制策略，通过有界速度、头部姿态与表情动作接口驱动。

   .. grid-item-card:: 规划器

      ``api``、``claude_code``、``codex``、``gemini_cli``、``opencode``

   .. grid-item-card:: 任务

      开放式自然语言导航、视觉巡检、动作表达与语音交互任务。

   .. grid-item-card:: 硬件

      Radxa Cubie A7Z（相机、麦克风、扬声器、舵机）+ Linux x86_64 或 macOS 上位机（Wi-Fi 6 互联）。

任务
~~~~

通过 ``--task``\ （或在 Dashboard 中用 ``/rpent-task``）传入自然语言任务指令。

.. list-table::
   :header-rows: 1

   * - 类别
     - 示例指令
   * - 视觉问候
     - 环顾四周，向看到的人打招呼，并简要描述前方桌面上的物体。
   * - 引导移动
     - 缓慢朝红色目标前进，在安全距离停下并点头示意。
   * - 语音交互
     - 询问附近的人需要什么帮助，聆听回答并做出相应动作回应。

观测与动作
~~~~~~~~~~

下表区分规划器观测、动作与语音工具以及任务完成判定方式。

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - ``view_env_state`` 与 ``observe`` 返回头部 RGB 相机画面、机身姿态、头部角度与遥测状态。
   * - 动作
     - ``walk`` 发送有界速度指令并在时长结束后自动归零停步，``set_head`` 调整头部朝向，``perform_gesture`` 执行预设表情动作，``stop_motion`` 立即急停。配置 TTS 后，``speak``、``stop_speaking`` 与 ``listen`` 在不阻塞移动、不额外抓拍的前提下向 A7Z 扬声器流式播报并从麦克风拾音。
   * - 奖励与成功判定
     - 真机任务没有仿真环境真值信号，需由操作员现场确认是否完成。规划器调用 ``finish`` 只代表结束当前规划，不代表物理任务成功。
   * - 任务指令
     - 通过 ``--task "<指令>"`` 指定，或在 ``--dashboard`` / ``--tui`` 中实时输入。

安装
----

1. **RPent 上位机（Linux x86_64 或 macOS）**：安装 MicroDuck 机器人环境及其流式语音工具组件：

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot microduck --venv .venv-microduck
   source .venv-microduck/bin/activate

2. **可选：OpenAI 兼容语音服务（TTS 与 STT）**：``--tts-endpoint`` 与 ``--stt-endpoint`` 支持任意 OpenAI 兼容的 ``/v1/audio/speech`` 与 ``/v1/audio/transcriptions`` 服务（例如 Linux 上的 Kokoro-FastAPI / vLLM-Omni、云端 API，或 Apple Silicon macOS 本机 ``mlx-audio``）。在 macOS 上可用独立虚拟环境启动 ``mlx-audio``，同一个 ``8000`` 端口同时承载 Qwen3-TTS 与 Qwen3-ASR：

.. code-block:: bash

   uv venv .venv-tts --python 3.12 && source .venv-tts/bin/activate
   uv pip install "mlx-audio[server]"
   python -m mlx_audio.server --host 0.0.0.0 --port 8000

3. **Radxa Cubie A7Z 板端（ARM64 Linux）**：安装 ``alsa-utils``\ （提供 ``aplay`` 与 ``arecord``）。若需运行完整边缘 RPC 服务（相机 + 运动 + 音频），使用 Python 3.10–3.12 克隆仓库并安装核心运行时与相机依赖；若板端为系统自带 Python 3.9 且仅需先行接入扬声器/麦克风，可直接独立拷贝运行 ``components/tools/voice/audio_server.py``\ （纯标准库，零第三方依赖）：

.. code-block:: bash

   sudo apt-get update && sudo apt-get install -y alsa-utils
   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv pip install --no-deps -e .
   uv pip install numpy msgpack pillow opencv-python-headless

安全须知
--------

.. warning::

   启用运动控制时，请将 MicroDuck 放置在空旷地面或有人看护的台面中央并远离桌沿。首次联调先测试 ``set_head``、``perform_gesture`` 与短时长 ``walk``，并确保随时可切断电机电源。

运行一个任务
------------

1. **在 Radxa Cubie A7Z 上启动边缘服务**：在 ``8080`` 端口提供机器人 RPC，在 ``8081`` 端口提供流式扬声器播放与半双工麦克风服务，并通过 UDP 将速度指令转发给板端 50 Hz 步行策略守护进程。ALSA 后端默认自动跳过 HDMI 声卡并绑定到 USB 声卡（``plughw:CARD=<id>,DEV=<n>``）；传入 ``--listen-cue`` 可在每次开麦录音前播放一声短提示音，便于操作员把握开口时机：

.. code-block:: bash

   python -m robots.microduck.env_server \
     --host 0.0.0.0 --port 8080 --audio-port 8081 \
     --motion-backend udp_json --policy-udp-port 9001 \
     --camera-backend v4l2 --camera-device 0 \
     --audio-backend alsa --listen-cue

其中 ``--camera-backend v4l2`` 直接读取 Linux UVC 相机硬件 MJPG 字节流（无需安装 OpenCV，也不占用板端 CPU 二次编解码）；如相机不支持 MJPG，可改用 ``--camera-backend opencv``。

如仅需独立启动板端扬声器/麦克风服务（兼容板端自带 Python 3.9，无需安装完整 RPent），可直接运行通用边缘音频服务端：

.. code-block:: bash

   python3 components/tools/voice/audio_server.py \
     --host 0.0.0.0 --port 8081 --backend alsa \
     --alsa-playback-device auto --alsa-capture-device auto --listen-cue

启动后可通过 ``curl http://<A7Z_IP>:8081/healthz`` 确认自动识别到的 ``playback_device`` 与 ``capture_device``。

2. **在上位机（Linux 或 macOS）上启动 RPent**：将 ``--env-endpoint`` 指向 A7Z，将 ``--tts-endpoint`` 与可选的 ``--stt-endpoint`` 指向 OpenAI 兼容语音服务（下例以本机 ``mlx_audio.server`` 为例，Linux/云端服务替换对应模型名即可）；RPent 会自动发现 A7Z 声明的 ``audio_port`` 并实时推流播报与录音转写：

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
     --task "环顾四周，向看到的人打招呼，并描述桌面上有什么。"

常用参数：

- ``--planner`` / ``--model``：切换 Claude Opus（``anthropic:claude-opus-4-8``）、Claude Sonnet（``anthropic:claude-sonnet-4-6``）、GPT（``openai:gpt-5.5``）、``claude_code`` 或 ``codex``\ （见 :doc:`../guides/configure_planner`）。语音交互建议搭配 ``--reasoning-effort low`` 以缩短每轮应答间隔。
- ``--audio-endpoint``：手动覆盖自动发现的 A7Z 音频服务地址（可与 ``--mock`` 组合，在未接运动/相机时单独真机联调扬声器与麦克风）；传入 ``--local-audio`` 可改为在上位机扬声器播放。
- ``--stt-endpoint`` / ``--stt-model``：可选 OpenAI 兼容的 ``/v1/audio/transcriptions`` 地址与模型（直接复用本机 ``mlx_audio.server`` 的 ``8000`` 端口即可），用于将 ``listen`` 录制的音频转写为文本；未配置时仍会归档原始 WAV 文件。
- ``--tui`` / ``--dashboard``：进入终端交互或打开实时 Web 监控面板（见 :doc:`../guides/dashboard`）。

离线联调与分阶段真机语音测试
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在未连接 A7Z 硬件时，加上 ``--mock`` 与 ``--local-audio`` 即可在上位机完整验证 RPent 与流式 TTS 链路：

.. code-block:: bash

   rpent run --robot microduck --mock --local-audio \
     --tts-endpoint http://127.0.0.1:8000/v1/audio/speech \
     --planner api --model anthropic:claude-opus-4-8 \
     --task "观察红色目标，向前走一小步并打招呼。"

如果 A7Z 已启动独立音频服务 ``audio_server.py``，但运动或相机尚未接入，可用 ``--mock`` 搭配 ``--audio-endpoint`` 先行验证真机扬声器 + 麦克风 + 本地 TTS/STT 语音对话闭环：

.. code-block:: bash

   rpent run --robot microduck --mock \
     --audio-endpoint http://<A7Z_IP>:8081 \
     --tts-endpoint http://127.0.0.1:8000/v1/audio/speech \
     --stt-endpoint http://127.0.0.1:8000/v1/audio/transcriptions \
     --stt-model mlx-community/Qwen3-ASR-0.6B-8bit \
     --planner api --model anthropic:claude-sonnet-4-6 --reasoning-effort low \
     --task "用中文跟面前的人打个招呼，听听对方说什么并回答。"

实时全双工语音对话
------------------

若希望像真人聊天一样免提示音自由对话、并支持播报过程中随时打断，``components/tools/voice`` 提供了实时全双工语音管线，包含以下核心模块：

- **板端 WebSocket PCM 音频桥（``duplex_bridge.py``）**：纯标准库（兼容 A7Z Python 3.9+），持续上行 20 ms 16 kHz 麦克风音频并并发下行带 ``epoch`` 编号的 24 kHz 扬声器音频，打断时 ``<35 ms`` 清空 ALSA 播放缓冲。
- **上位机 AEC3 + Silero VAD + 双流 STT（``realtime/aec_vad.py``）**：WebRTC AEC3/NS 消除散热风扇噪声与扬声器回声，驱动 Silero VAD 精准判别语音与打断；非打断场景将高通滤波与归一化后的未失真原始音频送入 STT，避免强降噪削弱中文轻辅音。
- **本地快脑 + Antigravity 云端慢脑（``realtime/fast_brain.py``、``realtime/antigravity_brain.py``）**：本地 OpenAI 兼容小模型负责旁听过滤与秒级日常闲聊；遇到复杂知识、视觉细节或用户显式点名（如 *“用 Gemini / Antigravity 回答……”*）时，交由常驻热启动的本地 **Antigravity CLI（``agy``）** 处理。
- **本地人脸隐私脱敏（``realtime/privacy.py``）**：所有上传云端的相机图像先在上位机本地用 OpenCV YuNet ONNX 检测人脸，并对头部椭圆区域施加不可逆的随机粗块马赛克（检测器不可用时默认 Fail-Closed 整帧脱敏），确保云端不接触原始人脸信息。
- **显式语言模式与英语老师模式**：支持随时口头持久切换中英文（*“切换成英文”* / *“切换成中文”* / *“Switch back to Chinese”*），以及开启 **英语老师模式**（*“开启英语老师模式”* / *“Act as an English teacher”*）进行带语法润色的英文口语陪练。

1. **在 Radxa Cubie A7Z 上启动全双工音频桥（``8082`` 端口）：**

.. code-block:: bash

   python3 components/tools/voice/duplex_bridge.py \
     --host 0.0.0.0 --port 8082 \
     --playback-device auto --capture-device auto

2. **在上位机安装可选实时前端依赖（WebRTC AEC 与 Silero VAD / YuNet ONNX）：**

.. code-block:: bash

   uv pip install aec-audio-processing onnxruntime

3. **在上位机启动实时语音会话**（下例以本机 ``:8000`` OpenAI 兼容 STT/TTS、``:8001`` 本地小模型与本机 ``agy`` 为例，Linux 端替换对应模型名即可）：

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

查看结果
--------

每次运行的结果保存在 ``--output-dir`` 下：

- ``result.json``：记录任务指令、规划器配置、停止原因与规划器 ``finish`` 报告。
- ``environment.json``：记录 A7Z 边缘服务的后端类型、图像分辨率、安全限速与音频端口。
- ``states.json`` 与相机图像：记录每次动作前后的头部视角快照。
- ``audio/utterance_*.wav`` 与 ``audio/listen_*.wav``：归档保存的 TTS 语音输出与麦克风录音。

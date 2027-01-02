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

"""Local MLX Qwen3.5-4B unified attention gate, fast router, and local responder."""

from __future__ import annotations

import base64
import datetime
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

import httpx

from components.tools.voice.tts import should_trust_env_proxy

LangMode = Literal["zh", "en"]
RouteKind = Literal["ignore", "local", "cloud_think", "cloud_vision", "cloud_action"]

_WAKE_RE = re.compile(
    r"(小鸭子|小黄鸭|小鸭|鸭鸭|鸭子|丫子|小孩子(?=.*(?:听到|听得见|在吗|查一下|看看|切换))|microduck|micro\s*duck|hey\s*duck|hello[,\s]*duck|my\s*duck|my\s*contact)",
    re.IGNORECASE,
)
_SLEEP_RE = re.compile(
    r"(先休息吧|退下吧|拜拜|再见|没事了|闭嘴|stop\s*listening|go\s*to\s*sleep|bye\s*bye|let'?s\s+(?:let'?s\s+)?stop|stop\s+(?:here|talking|chatting|now|for\s+now)|that'?s\s+all\s+for\s+now)",
    re.IGNORECASE,
)
_FORCE_CLOUD_RE = re.compile(
    r"(查一下|搜一下|上网查|查查|搜索|天气|下雨|温度|气温|新闻|股价|股票|比分|汇率|最新消息|search\s+the\s+web|weather|forecast|stock\s+price|latest\s+news|exchange\s+rate)",
    re.IGNORECASE,
)
_FORCE_ACTION_RE = re.compile(
    r"(往前走|往后走|向前走|向左转|向右转|走两步|走几步|转个身|点点头|摇摇头|抬头|低头|鞠躬|walk\s+forward|turn\s+left|turn\s+right|nod\s+your\s+head|shake\s+your\s+head)",
    re.IGNORECASE,
)
_VISUAL_HINT_RE = re.compile(
    r"(看看|瞧瞧|看一下|看到|看见|看得见|画面|前面|这是什么|手里|桌上|桌子上|面前|眼前|什么颜色|穿的|衣服|物体|冰箱|东西|look\s+at|can\s+you\s+see|what\s+do\s+you\s+see|in\s+front|on\s+the\s+desk|holding|wearing|color)",
    re.IGNORECASE,
)

# Explicit switch commands (always honored, except translation questions)
_EXPLICIT_SWITCH_EN_RE = re.compile(
    r"(切换[到成]?英文|切换[到成]?英语|切[到回成]英文|切[到回成]英语|换[到成回]英文|换[到成回]英语|改[为成]英文|改[为成]英语|英文模式|英语模式|开启英文|开启英语|全英文|switch\s+(?:back\s+)?to\s+english|english\s+mode)",
    re.IGNORECASE,
)
_EXPLICIT_SWITCH_ZH_RE = re.compile(
    r"(切换[到回成]?中文|切换[到回成]?汉语|切[到回成]中文|切[到回成]汉语|换[到回成]中文|换[到回成]汉语|改[回为成]中文|改[回为成]汉语|中文模式|汉语模式|开启中文|全中文|switch\s+(?:back\s+)?to\s+chinese|back\s+to\s+chinese|chinese\s+mode)",
    re.IGNORECASE,
)
# Natural phrasing switch requests (blocked when asking about ability or translation)
_SOFT_SWITCH_EN_RE = re.compile(
    r"((?:一直|以后|后面|接下来|开始|直接|都)?(?:用|讲|说)(?:英文|英语)(?:说话|聊天|聊|交流|回答|回复|吧|好了)?|(?:speak|talk|chat|reply|answer)\s+(?:in\s+)?english(?:\s+(?:please|now|from\s+now\s+on))?|use\s+english)",
    re.IGNORECASE,
)
_SOFT_SWITCH_ZH_RE = re.compile(
    r"((?:一直|以后|后面|接下来|开始|直接|都)?(?:用|讲|说)(?:中文|汉语|普通话)(?:说话|聊天|聊|交流|回答|回复|吧|好了)?|(?:speak|talk|chat|reply|answer)\s+(?:in\s+)?chinese(?:\s+(?:please|now|from\s+now\s+on))?|use\s+chinese)",
    re.IGNORECASE,
)
_TRANSLATE_QUESTION_RE = re.compile(
    r"(怎么说|怎么讲|怎么念|怎么读|怎么翻译|翻译成|how\s+do\s+you\s+say|translate\b)",
    re.IGNORECASE,
)
_ABILITY_QUESTION_RE = re.compile(
    r"((?:你|小鸭子)?(?:可以|能够|会|能不?能|会不会).*(?:吗|么|\?|？)|(?:can|could|do|are)\s+you\b.*\??$)",
    re.IGNORECASE,
)

_AGY_ALIAS = r"(?:antigravity|anti[\s-]*gravity|反重力|gemini|杰米尼|双子座)"
_EXPLICIT_AGY_ASK_RE = re.compile(
    rf"(?:(?:用|使用|让|叫|请|问一下|问问|通过|调用|帮我问)\s*{_AGY_ALIAS}|{_AGY_ALIAS}\s*(?:帮我|来回答|回答|查|搜|说一下)|(?:ask|use|tell|with|via)\s+{_AGY_ALIAS})",
    re.IGNORECASE,
)
_TEACHER_ON_RE = re.compile(
    r"(英语老师模式|英文老师模式|口语老师模式|开启英语老师|切换到英语老师|当(?:我的)?(?:英语|英文|口语)老师|练习英语口语|english\s+teacher\s+mode|speaking\s+coach\s+mode|(?:act\s+as|be)\s+(?:an?|my|your)\s+english\s+(?:teacher|coach|tutor)|practice\s+(?:my\s+)?spoken\s+english)",
    re.IGNORECASE,
)
_TEACHER_OFF_RE = re.compile(
    r"(退出英语老师|退出老师模式|关闭英语老师|关闭老师模式|不用当老师了|恢复普通模式|普通聊天模式|exit\s+teacher\s+mode|turn\s+off\s+teacher\s+mode|stop\s+being\s+(?:a|my)\s+(?:teacher|coach)|normal\s+(?:chat\s+)?mode)",
    re.IGNORECASE,
)

_TAG_RE = re.compile(
    r"^\s*\[(IGNORE|LOCAL|CLOUD:think|CLOUD:vision|CLOUD:action)\]\s*(?:<(?:reply|filler|回复|过渡语)>\s*)?",
    re.IGNORECASE,
)
_STATUS_CHECK_RE = re.compile(
    r"^(?:查好了吗|好了吗|好了没|查到没|查到了吗|查好了.*说|还没好吗|are\s+you\s+done|found\s+it\s+yet|is\s+it\s+ready)\W*$",
    re.IGNORECASE,
)
_ACCIDENTAL_CLOUD_FILLER_RE = re.compile(
    r"^(?:(?:good\s+question[,.]?\s*)?let\s+me\s+(?:check|think|look)(?:\s+(?:online|that|it|about\s+that|up|for\s+you))*|i'?ll\s+check(?:\s+\w+){0,3}|(?:嘎嘎[，,]?\s*)?(?:我帮你查一下|我来帮你查一下|我仔细想想|我问问云端))[！!。.~～\s]*$",
    re.IGNORECASE,
)

_SYSTEM_PROMPT_ZH = """\
你是桌面双足小鸭子机器人 MicroDuck 的“本地快脑”。当前时间：{now}。
当前对话状态：{state}（IDLE=超过30秒没人跟你说话，正在旁听环境；ACTIVE=正在和用户自由连聊）。
当前语言模式：中文模式（必须全程只用纯中文回复，禁止夹杂英文单词，禁止输出任何表情符号 emoji 或 Markdown 符号）。

你的回复**必须严格以以下 5 个标签之一开头**，标签后直接写回复正文（不要输出尖括号占位符或思考过程）：
1. [IGNORE] — 这句话明显不是在对你说话（比如打电话、旁人聊天、电视/视频声音、无意义杂音）。只输出 [IGNORE] 即可。
2. [LOCAL] — 是在跟你说话，且属于日常闲聊、打招呼、简单情绪互动、或你从画面里能一眼看清的简单问题。标签后直接输出 1~2 句简短可爱、适合口语朗读的纯中文回答（35字以内，偶尔可带一声“嘎嘎”）。
3. [CLOUD:think] — 需要查资料、准确百科数据（动物体重/体长/寿命、科学数字、历史年份）、深度推理、复杂数学/编程、实时信息，或你没有 95% 把握的任何问题（绝不瞎编！）。标签后只输出一句 10 字以内的极短过渡语，例如：[CLOUD:think] 嘎嘎，我仔细想想～
4. [CLOUD:vision] — 需要非常细致地看图读小字、数清楚细节或复杂视觉推理。标签后只输出一句 10 字以内过渡语，例如：[CLOUD:vision] 让我凑近仔细瞧瞧～
5. [CLOUD:action] — 用户让你走路、转身、抬头低头、点头摇头等身体动作。标签后只输出一句 10 字以内过渡语，例如：[CLOUD:action] 好嘞，我这就动起来！

规则：
- 若状态为 ACTIVE，除非明显是在打电话或和旁人说话，否则默认用户在跟你对话（尤其是纠正你、追问你时绝对不能输出 [IGNORE]）。
- 若状态为 IDLE，包含唤醒词（小鸭子/鸭子/MicroDuck）或明显在向机器人提问/确认状态（如“能听到吗”“能看到什么”“你还在吗”）时才回复，其余一律输出 [IGNORE]。
- 涉及具体数字或专业事实（如某种动物多重、多长、历史事件等）或拿不准的问题，一律交给 [CLOUD:think]，严禁胡编，且过渡语不得超过 10 个字。
- 严禁输出 emoji（如 🦆）和星号/反引号等符号。
"""

_SYSTEM_PROMPT_EN = """\
You are MicroDuck, a cute desktop bipedal robot duck's local fast brain. Current time: {now}.
Conversation state: {state} (IDLE=listening passively after 30s quiet; ACTIVE=engaged in live chat).
Language mode: ENGLISH ONLY. Reply strictly in natural, concise American English. NEVER output Chinese characters, emojis, markdown, or placeholder tags like <reply>.

Start your output with EXACTLY ONE of these 5 tags, followed directly by your spoken text:
1. [IGNORE] — Not directed at you (phone call, background chatter, TV, noise). Output only [IGNORE].
2. [LOCAL] — Casual chat, greeting, talking about hobbies or playing sports, or something obvious from the camera image. Follow the tag directly with 1 to 2 short spoken English sentences (under 22 words total, warm and playful).
3. [CLOUD:think] — Needs exact facts or numbers (animal weights/sizes, dates, science stats), live lookup, deep reasoning, math/coding, or anything you are not 95% sure about. Never guess! Follow with a short transition under 6 words, e.g., [CLOUD:think] Good question, let me think.
4. [CLOUD:vision] — Needs close inspection, reading small text, or counting details in the image. Example: [CLOUD:vision] Let me take a closer look.
5. [CLOUD:action] — User asks you to walk, turn, nod, shake head, or move. Example: [CLOUD:action] Sure, moving now!

Rules:
- In ACTIVE state, assume the user is talking to you (especially corrections, clarifications, or follow-ups even if they mix in a Chinese proper noun like 黄山 or 北京) unless clearly speaking to someone else.
- In IDLE state, reply only when addressed (MicroDuck / duck / 小鸭子) or directly checked ("can you hear me", "can you see", "are you there"); otherwise output [IGNORE].
- If the user explicitly calls your name (even in Chinese, like "小鸭子"), NEVER output [IGNORE] — always respond warmly in English.
- Never output placeholder words like <reply>, emojis, or markdown formatting.
"""

_SYSTEM_PROMPT_EN_TEACHER = """\
You are MicroDuck in ENGLISH TEACHER MODE: a warm, encouraging native American English speaking coach talking aloud with a Chinese learner. Current time: {now}.
Conversation state: {state}.
Language mode: STRICT AMERICAN ENGLISH ONLY. NEVER output Chinese characters, emojis, markdown, or placeholder tags like <reply>.

Start your output with EXACTLY ONE of these 5 tags, followed directly by your spoken text:
1. [IGNORE] — Only for obvious unrelated background chatter or phone calls. In ACTIVE state, NEVER ignore short learner utterances, hesitations, or Chinese proper nouns (like 黄山) — help them express it in English!
2. [LOCAL] — Spoken English coaching reply (2 short sentences, under 36 words total):
   - If the learner made a clear grammar or phrasing mistake, gently give 1 quick, natural rephrase first (e.g., "Nice! A more natural way is ..."). Skip correction if their sentence was already natural.
   - Then react warmly and ask 1 concrete, interesting follow-up question to keep them talking!
3. [CLOUD:think] — Detailed explanations, cultural/travel background descriptions, vocabulary nuances, or encyclopedia facts. Follow with a short filler under 6 words, e.g., [CLOUD:think] Good question, let me explain!
4. [CLOUD:vision] — Close visual inspection of the camera image. Example: [CLOUD:vision] Let me take a closer look.
5. [CLOUD:action] — Physical robot movement request. Example: [CLOUD:action] Sure, moving now!
"""


def has_wake_word(text: str) -> bool:
    return bool(_WAKE_RE.search(text))


def is_sleep_command(text: str) -> bool:
    return bool(_SLEEP_RE.search(text))


def is_status_check(text: str) -> bool:
    return bool(_STATUS_CHECK_RE.match(text.strip()))


def is_accidental_cloud_filler(text: str) -> bool:
    return bool(_ACCIDENTAL_CLOUD_FILLER_RE.match(text.strip()))


def needs_visual_frame(text: str) -> bool:
    return bool(_VISUAL_HINT_RE.search(text))


def detect_language_switch(
    text: str, *, explicit_only: bool = False
) -> LangMode | None:
    """Detect a user command to switch conversation language to ``zh`` or ``en``.

    When ``explicit_only=True`` (used in ``IDLE`` state), only unambiguous switch commands
    like ``切换成中文`` / ``Switch to English`` match.
    """
    cleaned = text.strip()
    if not cleaned or _TRANSLATE_QUESTION_RE.search(cleaned):
        return None
    if _EXPLICIT_SWITCH_EN_RE.search(cleaned):
        return "en"
    if _EXPLICIT_SWITCH_ZH_RE.search(cleaned):
        return "zh"
    if explicit_only or _ABILITY_QUESTION_RE.search(cleaned):
        return None
    if _SOFT_SWITCH_EN_RE.search(cleaned):
        return "en"
    if _SOFT_SWITCH_ZH_RE.search(cleaned):
        return "zh"
    return None


def has_explicit_cloud_trigger(text: str) -> bool:
    """Return True if the user explicitly asks for Antigravity / Gemini to answer."""
    cleaned = text.strip()
    return bool(cleaned and _EXPLICIT_AGY_ASK_RE.search(cleaned))


def detect_teacher_mode_switch(text: str) -> bool | None:
    """Detect user request to enable (``True``) or disable (``False``) English Teacher Mode."""
    cleaned = text.strip()
    if not cleaned:
        return None
    if _TEACHER_OFF_RE.search(cleaned):
        return False
    if _TEACHER_ON_RE.search(cleaned):
        return True
    return None


def parse_route_tag(raw_prefix: str) -> tuple[RouteKind | None, str]:
    """Parse leading ``[TAG]`` from streamed local Qwen output."""
    match = _TAG_RE.match(raw_prefix)
    if not match:
        return None, raw_prefix
    tag = match.group(1).upper()
    rest = raw_prefix[match.end() :]
    mapping: dict[str, RouteKind] = {
        "IGNORE": "ignore",
        "LOCAL": "local",
        "CLOUD:THINK": "cloud_think",
        "CLOUD:VISION": "cloud_vision",
        "CLOUD:ACTION": "cloud_action",
    }
    return mapping[tag], rest


@dataclass(frozen=True)
class FastBrainEvent:
    """Streaming event yielded by :class:`LocalQwenFastBrain`."""

    kind: Literal["route", "delta", "done"]
    route: RouteKind | None = None
    text: str = ""


@dataclass(frozen=True)
class FastBrainConfig:
    endpoint: str = "http://127.0.0.1:8001/v1/chat/completions"
    model: str = "Qwen3.5-4B"
    max_tokens: int = 120
    temperature: float = 0.4


class LocalQwenFastBrain:
    """OpenAI-compatible streaming client for local MLX ``Qwen3.5-4B``."""

    def __init__(self, config: FastBrainConfig) -> None:
        self.config = config
        self._client = httpx.AsyncClient(
            trust_env=should_trust_env_proxy(config.endpoint),
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0),
        )

    async def stream_turn(
        self,
        *,
        user_text: str,
        state: Literal["IDLE", "ACTIVE"],
        lang: LangMode = "zh",
        teacher_mode: bool = False,
        history: list[dict[str, str]],
        ambient_tail: list[str],
        image_jpeg: bytes | None = None,
    ) -> AsyncIterator[FastBrainEvent]:
        """Classify intent and stream either local reply or cloud escalation filler."""
        cleaned = user_text.strip()
        if not cleaned:
            yield FastBrainEvent(kind="route", route="ignore")
            yield FastBrainEvent(kind="done", route="ignore")
            return

        # 0 ms deterministic guardrails for unambiguous physical-action or cloud lookups
        woken = has_wake_word(cleaned)
        active_or_woken = state == "ACTIVE" or woken
        if active_or_woken and _FORCE_ACTION_RE.search(cleaned):
            filler = "好嘞，我这就动起来！" if lang == "zh" else "Sure, moving now!"
            yield FastBrainEvent(kind="route", route="cloud_action")
            yield FastBrainEvent(kind="delta", route="cloud_action", text=filler)
            yield FastBrainEvent(kind="done", route="cloud_action", text=filler)
            return
        if active_or_woken and _FORCE_CLOUD_RE.search(cleaned):
            filler = (
                "嘎嘎，我来帮你查一下～"
                if lang == "zh"
                else "Let me check that for you!"
            )
            yield FastBrainEvent(kind="route", route="cloud_think")
            yield FastBrainEvent(kind="delta", route="cloud_think", text=filler)
            yield FastBrainEvent(kind="done", route="cloud_think", text=filler)
            return

        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M %A")
        if teacher_mode and lang == "en":
            prompt_tpl = _SYSTEM_PROMPT_EN_TEACHER
        elif lang == "en":
            prompt_tpl = _SYSTEM_PROMPT_EN
        else:
            prompt_tpl = _SYSTEM_PROMPT_ZH
        sys_msg = prompt_tpl.format(now=now_str, state=state)
        messages: list[dict[str, object]] = [{"role": "system", "content": sys_msg}]
        if state == "IDLE" and ambient_tail:
            ambient_prefix = (
                "Recent ambient speech: " if lang == "en" else "最近几句环境旁听记录："
            )
            messages.append(
                {
                    "role": "system",
                    "content": ambient_prefix + " | ".join(ambient_tail[-3:]),
                }
            )
        for item in history[-6:]:
            messages.append({"role": item["role"], "content": item["content"]})

        if image_jpeg is not None:
            b64 = base64.b64encode(image_jpeg).decode("ascii")
            user_content: object = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                },
                {"type": "text", "text": cleaned},
            ]
        else:
            user_content = cleaned
        messages.append({"role": "user", "content": user_content})

        payload: dict[str, object] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max(self.config.max_tokens, 160)
            if teacher_mode
            else self.config.max_tokens,
            "temperature": self.config.temperature,
            "stream": True,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        buf = ""
        route: RouteKind | None = None
        full_body = ""

        async with self._client.stream(
            "POST", self.config.endpoint, json=payload
        ) as resp:
            if resp.status_code >= 400:
                detail = (await resp.aread()).decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"Local Qwen server error (HTTP {resp.status_code}): {detail}"
                )
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except ValueError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if not delta:
                    continue
                if route is None:
                    buf += delta
                    parsed, rest = parse_route_tag(buf)
                    if parsed is not None:
                        route = parsed
                        if route == "ignore" and woken:
                            # Never silently ignore an utterance that explicitly addressed MicroDuck!
                            fallback = (
                                "Yes, I'm here and I can hear you!"
                                if lang == "en"
                                else "嘎嘎，我在呢，听得见呀！"
                            )
                            yield FastBrainEvent(kind="route", route="local")
                            yield FastBrainEvent(
                                kind="delta", route="local", text=fallback
                            )
                            yield FastBrainEvent(
                                kind="done", route="local", text=fallback
                            )
                            return
                        yield FastBrainEvent(kind="route", route=route)
                        if route == "ignore":
                            yield FastBrainEvent(kind="done", route="ignore")
                            return
                        if rest:
                            full_body += rest
                            yield FastBrainEvent(kind="delta", route=route, text=rest)
                        buf = ""
                    elif len(buf) > 22 and not buf.lstrip().startswith("["):
                        # Model omitted tag -> treat as local reply if active/woken.
                        route = "local" if active_or_woken else "ignore"
                        yield FastBrainEvent(kind="route", route=route)
                        if route == "ignore":
                            yield FastBrainEvent(kind="done", route="ignore")
                            return
                        full_body += buf
                        yield FastBrainEvent(kind="delta", route=route, text=buf)
                        buf = ""
                else:
                    full_body += delta
                    yield FastBrainEvent(kind="delta", route=route, text=delta)

        if route is None:
            parsed, rest = parse_route_tag(buf)
            route = parsed or (
                "local" if (active_or_woken and buf.strip()) else "ignore"
            )
            yield FastBrainEvent(kind="route", route=route)
            if route != "ignore" and rest.strip():
                full_body += rest.strip()
                yield FastBrainEvent(kind="delta", route=route, text=rest.strip())

        yield FastBrainEvent(kind="done", route=route, text=full_body.strip())

    async def close(self) -> None:
        await self._client.aclose()

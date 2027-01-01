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

"""MicroDuck prompt bundle assembly."""

from __future__ import annotations

from collections.abc import Mapping

from robots.microduck.prompts import system as system_parts
from robots.microduck.prompts.user import USER, USER_CORE
from rpent.prompt.utils import Numbered, PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return the MicroDuck system prompt for tool-calling mode."""
    del variables
    return {
        "ROLE": system_parts.ROLE,
        "RUNTIME": system_parts.RUNTIME,
        "SAFETY RULES": Numbered(system_parts.RULES),
        "WORKFLOW": Numbered(system_parts.WORKFLOW),
    }


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return MicroDuck runtime and safety rules for Python code cells."""
    del variables
    return {
        "ROLE": system_parts.ROLE,
        "RUNTIME": system_parts.RUNTIME,
        "SAFETY RULES": Numbered(system_parts.RULES),
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> str:
    """Return the task-specific user prompt template."""
    if (variables or {}).get("policy_mode") == "code":
        return USER_CORE
    return USER

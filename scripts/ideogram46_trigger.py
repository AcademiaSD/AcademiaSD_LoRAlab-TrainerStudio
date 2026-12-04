# -*- coding: utf-8 -*-
"""
ideogram46_trigger.py — Palabra clave en los prompts de Ideogram 4.6 (sin torch: también la usa el servidor)
Trigger word in Ideogram 4.6 prompts (no torch: the server uses it too)
"""
import json


def with_trigger(prompt, trigger):
    """
    La palabra clave va delante. En un caption JSON nativo de Ideogram va al principio de
    high_level_description (texto a imagen) o de high_level_instruction (edición), para no romper el JSON.
    """
    trigger = (trigger or "").strip()
    if not trigger or not prompt or trigger.lower() in prompt.lower():
        return prompt
    if prompt.lstrip().startswith("{"):
        try:
            data = json.loads(prompt)
            if isinstance(data.get("instruction_caption"), dict):
                ic = data["instruction_caption"]
                ic["high_level_instruction"] = f"{trigger}, {ic['high_level_instruction']}"
            else:
                data["high_level_description"] = f"{trigger}, {data['high_level_description']}"
            return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
    return f"{trigger}, {prompt}".strip(", ")

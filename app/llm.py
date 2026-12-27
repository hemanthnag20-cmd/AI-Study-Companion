import json
import re
import time

from . import config

_client = None


class LLMUnavailable(Exception):
    pass


def _get_client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def generate(prompt, retries=3):
    """Calls Gemini, retrying across the configured models. Prints the real error."""
    last = None
    for attempt in range(retries):
        for model in config.MODELS:
            try:
                return _get_client().models.generate_content(model=model, contents=prompt).text or ""
            except Exception as e:
                last = e
                print(f"[llm] {model} failed: {str(e)[:120]}")
        time.sleep(2 * (attempt + 1))
    raise LLMUnavailable(str(last))


def parse_json(text):
    s = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(s)
    except ValueError:
        m = re.search(r"(\[.*\]|\{.*\})", s, re.S)
        if not m:
            raise ValueError("no JSON found in model output")
        return json.loads(m.group(1))


def ocr_image(png_bytes):
    """Reads text from a page image with Gemini vision (used for scanned PDFs)."""
    from google.genai import types
    part = types.Part.from_bytes(data=png_bytes, mime_type="image/png")
    return generate([part, "Extract ALL text from this page exactly as written, keeping the reading order. "
                           "Describe any diagram in one short line starting with 'Diagram:'. Output only the text."]).strip()

"""
Gemma 4 E2B planner via llama-server (llama.cpp).

llama-server exposes an OpenAI-compatible HTTP API.  When started with
  --device HTP0  it offloads weight matmuls to the Qualcomm Hexagon NPU,
which is far faster and more power-efficient than CPU-only inference.

The Q4_K_M GGUF uses ~1.5 GB of RAM — a large saving over the 7+ GB fp16
version — while retaining good accuracy for navigation decisions.

The planner runs in a background thread so it never blocks the 10 Hz
reactive loop.  Every LLM_CALL_INTERVAL seconds it posts the latest frame +
sensor summary to llama-server and updates self.current_action and
self.last_reason.

Starting llama-server (do this before running main.py):
  cd ~/rover-project
  export LD_LIBRARY_PATH=./llama.cpp/lib
  export ADSP_LIBRARY_PATH=./llama.cpp/lib
  ./llama.cpp/bin/llama-server \\
      -m ~/models/gemma-4-E2B-it-Q4_K_M.gguf \\
      --device GPU -ngl 99 \\
      --host 0.0.0.0 --port 8080 \\
      --ctx-size 2048
"""

import base64
import threading
import time

import cv2
import requests

from cognition.memory import Action
from config import LLAMA_SERVER_HOST, LLM_TIMEOUT_S, LLM_CALL_INTERVAL


_SYSTEM_PROMPT = (
    "You are the navigation brain of a small two-wheeled autonomous rover.\n"
    "\n"
    "You receive:\n"
    "1. A camera image showing what the rover currently sees.\n"
    "2. A text summary: ultrasonic distance, detected objects, visited directions, position.\n"
    "\n"
    "Your goal: explore the environment efficiently.\n"
    "Rules:\n"
    "- Strongly prefer directions marked as NOT yet visited.\n"
    "- If the path ahead is clear and unvisited, go FORWARD.\n"
    "- If ahead is visited or blocked, turn toward an unvisited side.\n"
    "- Never stay stuck: if all directions are visited, still keep moving.\n"
    "- BACKWARD is a last resort (tight corner only).\n"
    "\n"
    "Respond with EXACTLY one line — no other text:\n"
    "ACTION: <action> | REASON: <one short sentence>\n"
    "\n"
    "Valid actions: FORWARD, TURN_LEFT, TURN_RIGHT, BACKWARD, STOP"
)


class LLMPlanner:
    """
    Background-threaded LLM planner using llama-server's OpenAI-compatible API.

    Usage:
        planner = LLMPlanner()
        planner.start()
        planner.update_context(frame_bgr, context_text)
        action = planner.current_action   # thread-safe read
        reason = planner.last_reason      # thread-safe read
        planner.stop()
    """

    def __init__(self):
        self.current_action: str = Action.FORWARD
        self.last_reason:    str = "starting up"

        self._lock           = threading.Lock()
        self._latest_frame   = None
        self._latest_context = ""

        self._running = False
        self._thread:  threading.Thread | None = None

    # ── Public ────────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread  = threading.Thread(
            target=self._loop, daemon=True, name="llm-planner"
        )
        self._thread.start()
        print(
            f"[LLM] Planner started — server: {LLAMA_SERVER_HOST}, "
            f"interval: {LLM_CALL_INTERVAL}s"
        )

    def stop(self) -> None:
        self._running = False

    def update_context(self, frame_bgr, context_text: str) -> None:
        """Feed the latest perception data. Called from the main loop. Thread-safe."""
        with self._lock:
            self._latest_frame   = frame_bgr.copy() if frame_bgr is not None else None
            self._latest_context = context_text

    # ── Background thread ─────────────────────────────────────────────────────

    def _loop(self) -> None:
        while self._running:
            t0 = time.monotonic()
            try:
                with self._lock:
                    frame   = self._latest_frame
                    context = self._latest_context

                if frame is not None and context:
                    action, reason = self._query(frame, context)
                    with self._lock:
                        self.current_action = action
                        self.last_reason    = reason

            except requests.exceptions.ConnectionError:
                print(
                    "[LLM] Cannot reach llama-server — is it running on port 8080?\n"
                    "      Start it with: ./llama.cpp/bin/llama-server "
                    \"-m ~/models/gemma-4-E2B-it-Q4_K_M.gguf --device GPU -ngl 99\"
                )
            except Exception as exc:
                print(f"[LLM] Error: {exc}")

            elapsed   = time.monotonic() - t0
            sleep_for = max(0.0, LLM_CALL_INTERVAL - elapsed)
            time.sleep(sleep_for)

    def _query(self, frame_bgr, context_text: str) -> tuple[str, str]:
        """
        Send the frame + context to llama-server via the OpenAI vision API.
        Returns (action_str, reason_str).
        """
        # Encode frame as JPEG — quality 70 is sufficient for scene understanding
        _, jpg_buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
        img_b64    = base64.b64encode(jpg_buf.tobytes()).decode("utf-8")
        img_url    = f"data:image/jpeg;base64,{img_b64}"

        user_text = (
            f"{context_text}\n\n"
            "Based on the image and the data above, choose the rover's next action."
        )

        # llama-server OpenAI-compatible vision format
        payload = {
            "model": "gemma-4-e2b",   # value is informational for llama-server
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text",      "text": user_text},
                    ],
                },
            ],
            "max_tokens":  60,
            "temperature": 0.2,   # low temperature = decisive, consistent actions
        }

        resp = requests.post(
            f"{LLAMA_SERVER_HOST}/v1/chat/completions",
            json=payload,
            timeout=LLM_TIMEOUT_S,
        )
        resp.raise_for_status()

        text = resp.json()["choices"][0]["message"]["content"].strip()
        print(f"[LLM] {text}")

        # Parse "ACTION: FORWARD | REASON: path ahead is clear"
        action = Action.FORWARD
        reason = text
        upper  = text.upper()

        for candidate in Action.ALL:
            if f"ACTION: {candidate}" in upper:
                action = candidate
                break

        # Extract reason text if present
        if "| REASON:" in text.upper():
            reason = text[text.upper().index("| REASON:") + 9:].strip()

        return action, reason

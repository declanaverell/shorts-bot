"""Script writer. Runs a small open model locally with llama.cpp's server,
or uses any OpenAI-compatible endpoint if LLM_BASE_URL is set."""
import json
import os
import re
import subprocess
import time

import requests

from . import config


def _parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start : end + 1])


class LLM:
    def __init__(self):
        self.proc = None
        self.base = os.environ.get("LLM_BASE_URL")
        self.key = os.environ.get("LLM_API_KEY", "none")
        self.model = os.environ.get("LLM_MODEL", "local")
        if config.STUB:
            return
        if not self.base:
            self._start_local()

    def _start_local(self):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(config.LLM_REPO, config.LLM_FILE)
        server = os.environ.get("LLAMA_SERVER", "llama-server")
        port = "8089"
        self.log = open("llama-server.log", "w")
        self.proc = subprocess.Popen(
            [server, "-m", path, "--port", port, "-c", "4096",
             "-t", str(os.cpu_count() or 4), "--host", "127.0.0.1"],
            stdout=self.log, stderr=subprocess.STDOUT,
        )
        self.base = f"http://127.0.0.1:{port}/v1"
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited; see llama-server.log")
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise RuntimeError("llama-server did not start in time")

    def chat_json(self, system: str, user: str, temperature=0.9, max_tokens=1100):
        last_err = None
        for attempt in range(4):
            body = {
                "model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            }
            try:
                r = requests.post(f"{self.base}/chat/completions", json=body,
                                  headers={"Authorization": f"Bearer {self.key}"}, timeout=900)
                r.raise_for_status()
                return _parse_json(r.json()["choices"][0]["message"]["content"])
            except Exception as e:  # retry on bad JSON or transient errors
                last_err = e
                print(f"  LLM attempt {attempt + 1} failed: {e}")
                time.sleep(2)
        raise RuntimeError(f"LLM failed: {last_err}")

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

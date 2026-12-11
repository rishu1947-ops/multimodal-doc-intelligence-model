"""Model backends.

- OllamaVLM: native Ollama API (local). Lets us set num_ctx / thinking, and enforces that the
  model is loaded 100% on GPU: CPU fallback makes inference ~40x slower on this machine.
- OpenAICompatVLM: any OpenAI-compatible endpoint (vLLM/SGLang on a cloud GPU, hosted APIs),
  keeping the backend layer model-agnostic (report section 4).
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
from dataclasses import dataclass


@dataclass
class VLMResponse:
    text: str
    latency_s: float
    model: str
    usage: dict | None


class GPUPlacementError(RuntimeError):
    pass


class OllamaVLM:
    def __init__(self, model: str, host: str | None = None, num_ctx: int = 8192,
                 temperature: float = 0.0, max_tokens: int = 384, think: bool = False,
                 require_gpu: bool = True, num_gpu: int = 99, timeout: float = 600.0):
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")).rstrip("/")
        # num_gpu=99 forces every layer onto the GPU. Ollama >=0.40's memory estimate is
        # conservative on this 4 GB card (it put 19/28 layers on GPU with 1.8 GiB still free).
        self.options = {"num_ctx": num_ctx, "temperature": temperature, "num_predict": max_tokens,
                        "num_gpu": num_gpu}
        self.think = think
        self.require_gpu = require_gpu
        self.timeout = timeout
        self._gpu_checked = False

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(f"{self.host}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)

    def gpu_fraction(self) -> float | None:
        """Fraction of the loaded model resident in VRAM (from /api/ps), None if not loaded."""
        with urllib.request.urlopen(f"{self.host}/api/ps", timeout=30) as r:
            for m in json.load(r).get("models", []):
                if m.get("name") == self.model or m.get("model") == self.model:
                    return (m.get("size_vram") or 0) / max(m.get("size") or 1, 1)
        return None

    def check_gpu(self) -> None:
        frac = self.gpu_fraction()
        if frac is not None and frac < 0.999 and self.require_gpu:
            raise GPUPlacementError(
                f"{self.model} is only {frac:.0%} on GPU (rest on CPU). Use a smaller model, "
                f"lower num_ctx/image size, or free VRAM. Pass require_gpu=False to override.")
        self._gpu_checked = True

    def ask(self, prompt: str, images: list[bytes] | None = None,
            system: str | None = None) -> VLMResponse:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{
            "role": "user", "content": prompt,
            "images": [base64.b64encode(i).decode() for i in images or []],
        }]
        body = {"model": self.model, "messages": msgs, "stream": False, "think": self.think,
                "keep_alive": "15m", "options": self.options}
        t0 = time.perf_counter()
        r = self._post("/api/chat", body)
        lat = time.perf_counter() - t0
        if not self._gpu_checked:
            self.check_gpu()  # first call loads the model; verify placement before continuing
        usage = {"prompt_tokens": r.get("prompt_eval_count"), "completion_tokens": r.get("eval_count")}
        return VLMResponse(r["message"].get("content", ""), lat, self.model, usage)


class OpenAICompatVLM:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 384, timeout: float = 300.0):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(
            base_url=base_url or os.environ.get("VLM_BASE_URL", "http://localhost:8000/v1"),
            api_key=api_key or os.environ.get("VLM_API_KEY", "none"),
            timeout=timeout,
        )
        self.temperature = temperature
        self.max_tokens = max_tokens

    def ask(self, prompt: str, images: list[bytes] | None = None,
            system: str | None = None) -> VLMResponse:
        content: list[dict] = []
        for img in images or []:
            b64 = base64.b64encode(img).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        content.append({"type": "text", "text": prompt})
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": content}
        ]
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(
            model=self.model, messages=messages,
            temperature=self.temperature, max_tokens=self.max_tokens,
        )
        return VLMResponse(
            text=r.choices[0].message.content or "",
            latency_s=time.perf_counter() - t0,
            model=self.model,
            usage=r.usage.model_dump() if r.usage else None,
        )


def make_backend(kind: str, model: str, base_url: str | None = None, **kw):
    if kind == "ollama":
        return OllamaVLM(model, host=base_url, **kw)
    if kind == "openai":
        return OpenAICompatVLM(model, base_url=base_url)
    raise ValueError(kind)

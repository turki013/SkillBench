"""Model providers. Stdlib HTTP only (urllib) so the harness has no SDK dependencies."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .prompts import flatten_for_cli

PROVIDERS = {
    "ollama": "Local Ollama server (http://localhost:11434)",
    "openai": "OpenAI-compatible /chat/completions (OpenAI, OpenRouter, Groq, LM Studio, vLLM...)",
    "anthropic": "Anthropic Messages API (ANTHROPIC_API_KEY)",
    "gemini": "Google Gemini API (GEMINI_API_KEY)",
    "cli": "Any command that reads the prompt on stdin and prints the answer (codex exec, claude -p, ...)",
    "mock": "Offline scripted contestants for self-test (mock-careful / mock-naive). NOT a real model.",
}

CLI_PRESETS = {
    "codex": "codex exec --skip-git-repo-check -m {model} -",
    "claude": "claude -p --model {model}",
    "agy": 'agy --disable-slash-commands --model {model} -p "Follow the full prompt provided on stdin and reply with exactly one fenced python code block."',
    "ollama-run": "ollama run {model}",
}


class ProviderError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    latency_s: float
    usage: dict = field(default_factory=dict)
    raw_meta: dict = field(default_factory=dict)


def _post(url: str, payload: dict, headers: dict, timeout: float, retries: int = 3) -> dict:
    data = json.dumps(payload).encode("utf-8")
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            last = f"HTTP {e.code}: {body}"
            if e.code in (400, 401, 403, 404):
                raise ProviderError(last) from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1) ** 2)
    raise ProviderError(last or "request failed")


class Provider:
    def __init__(self, model: str, options: dict | None = None):
        self.model = model
        self.opt = options or {}

    def complete(self, system: str, messages: list[dict], temperature: float, max_tokens: int, seed: int) -> Completion:
        raise NotImplementedError

    def describe(self) -> str:
        return f"{type(self).__name__}:{self.model}"


class OllamaProvider(Provider):
    def complete(self, system, messages, temperature, max_tokens, seed):
        base = self.opt.get("base_url", os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not base.startswith("http"):
            base = "http://" + base
        payload = {
            "model": self.model, "stream": False,
            "messages": [{"role": "system", "content": system}] + messages,
            "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens,
                        "num_ctx": int(self.opt.get("num_ctx", 32768))},
        }
        t0 = time.time()
        r = _post(f"{base}/api/chat", payload, {}, timeout=float(self.opt.get("timeout", 1800)))
        return Completion(r.get("message", {}).get("content", ""), time.time() - t0,
                          {"prompt_tokens": r.get("prompt_eval_count"), "completion_tokens": r.get("eval_count")})


def list_ollama_models(base: str | None = None) -> list[str]:
    base = (base or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
    if not base.startswith("http"):
        base = "http://" + base
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=3) as r:
            return [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", [])]
    except Exception:  # noqa: BLE001
        return []


class OpenAIProvider(Provider):
    def complete(self, system, messages, temperature, max_tokens, seed):
        base = self.opt.get("base_url", "https://api.openai.com/v1").rstrip("/")
        key = os.environ.get(self.opt.get("api_key_env", "OPENAI_API_KEY"), "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        payload = {"model": self.model, "messages": [{"role": "system", "content": system}] + messages}
        if not self.opt.get("omit_temperature"):
            payload["temperature"] = temperature
        payload[self.opt.get("max_tokens_param", "max_tokens")] = max_tokens
        if self.opt.get("send_seed", True):
            payload["seed"] = seed
        t0 = time.time()
        r = _post(f"{base}/chat/completions", payload, headers, timeout=float(self.opt.get("timeout", 1800)))
        try:
            text = r["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            raise ProviderError(f"unexpected response: {str(r)[:300]}") from e
        return Completion(text, time.time() - t0, r.get("usage") or {})


class AnthropicProvider(Provider):
    def complete(self, system, messages, temperature, max_tokens, seed):
        key = os.environ.get(self.opt.get("api_key_env", "ANTHROPIC_API_KEY"), "")
        if not key:
            raise ProviderError("ANTHROPIC_API_KEY is not set")
        payload = {"model": self.model, "system": system, "messages": messages, "max_tokens": max_tokens}
        if not self.opt.get("omit_temperature"):
            payload["temperature"] = temperature
        t0 = time.time()
        r = _post("https://api.anthropic.com/v1/messages", payload,
                  {"x-api-key": key, "anthropic-version": "2023-06-01"}, timeout=float(self.opt.get("timeout", 1800)))
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        return Completion(text, time.time() - t0, r.get("usage") or {})


class GeminiProvider(Provider):
    def complete(self, system, messages, temperature, max_tokens, seed):
        key = os.environ.get(self.opt.get("api_key_env", "GEMINI_API_KEY"), "")
        if not key:
            raise ProviderError("GEMINI_API_KEY is not set")
        contents = [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
                    for m in messages]
        out_tokens = int(self.opt.get("max_output_tokens", max(max_tokens, 32768)))
        gen_cfg = {"temperature": temperature, "maxOutputTokens": out_tokens, "seed": seed}
        if "thinking_budget" in self.opt:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": int(self.opt["thinking_budget"])}
        payload = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                   "generationConfig": gen_cfg}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        t0 = time.time()
        r = _post(url, payload, {"x-goog-api-key": key}, timeout=float(self.opt.get("timeout", 1800)))
        try:
            cand = r["candidates"][0]
            parts = cand.get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            if not text and parts:
                text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError) as e:
            raise ProviderError(f"unexpected response: {str(r)[:300]}") from e
        usage = r.get("usageMetadata") or {}
        if not text.strip() and cand.get("finishReason") == "MAX_TOKENS":
            raise ProviderError(
                f"Gemini hit MAX_TOKENS ({out_tokens}) during reasoning with 0 output text; "
                f"usage={usage}. Increase max_tokens or set options.thinking_budget."
            )
        return Completion(text, time.time() - t0, usage, {"finishReason": cand.get("finishReason")})


class CLIProvider(Provider):
    """Runs a shell command in an EMPTY temp dir; the flattened conversation is sent on stdin
    (or written to {prompt_file} if the template uses it). stdout is the answer."""

    def complete(self, system, messages, temperature, max_tokens, seed):
        template = self.opt.get("command") or CLI_PRESETS.get(self.opt.get("preset", ""), "")
        if not template:
            raise ProviderError("cli provider needs options.command or options.preset")
        prompt = flatten_for_cli(system, messages)
        d = tempfile.mkdtemp(prefix="skillbench_cli_")
        try:
            pf = os.path.join(d, "prompt.txt")
            with open(pf, "w", encoding="utf-8") as f:
                f.write(prompt)
            cmd = template.format(model=self.model, prompt_file=pf, temperature=temperature, seed=seed)
            raw_args = shlex.split(cmd, posix=(os.name != "nt"))
            args = [a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ("'", '"') else a for a in raw_args]
            t0 = time.time()
            try:
                p = subprocess.run(args, input=None if "{prompt_file}" in template else prompt, cwd=d,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   timeout=float(self.opt.get("timeout", 1800)))
            except FileNotFoundError as e:
                raise ProviderError(f"command not found: {args[0]}") from e
            except subprocess.TimeoutExpired as e:
                raise ProviderError("cli command timed out") from e
            if p.returncode != 0 and not p.stdout.strip():
                raise ProviderError(f"cli exit {p.returncode}: {p.stderr[-500:]}")
            return Completion(p.stdout, time.time() - t0, {}, {"returncode": p.returncode})
        finally:
            shutil.rmtree(d, ignore_errors=True)


class MockProvider(Provider):
    """Returns a fixed script. 'mock-careful' audits the data; 'mock-naive' does not. Ignores the prompt
    entirely, so it measures the harness, not a skill."""

    def complete(self, system, messages, temperature, max_tokens, seed):
        from . import mock_models

        src = mock_models.CAREFUL if "careful" in self.model else mock_models.NAIVE
        if self.model.endswith("-broken") and len(messages) == 1:
            src = "import nonexistent_module_xyz\n"
        return Completion(f"Here is the script.\n\n```python\n{src}\n```\n", 0.0, {})


def make_provider(provider: str, model: str, options: dict | None = None) -> Provider:
    cls = {"ollama": OllamaProvider, "openai": OpenAIProvider, "anthropic": AnthropicProvider,
           "gemini": GeminiProvider, "cli": CLIProvider, "mock": MockProvider}.get(provider)
    if not cls:
        raise ValueError(f"unknown provider {provider}")
    return cls(model, options)

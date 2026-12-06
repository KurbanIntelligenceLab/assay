"""
assay_openrouter.py -- the one place this project talks to a model.

Everything the runbook demands about provenance is enforced here rather than
left to discipline:

  * EVERY model is pinned to a single provider, fallbacks off. The same model
    id is served by many companies at different precisions -- for one of ours,
    11 endpoints report "unknown", 9 fp8 and 4 fp4. Unpinned, a run can change
    provider mid-pass and p moves underneath the experiment. A call for a model
    with no pin in the config RAISES; there is no silent default.
  * `provider` order takes the provider TAG, not its display name.
    ["DeepSeek"] returns 404 where ["deepseek"] does not.
  * Reasoning models spend the whole completion budget on hidden thinking and
    return an EMPTY string. Judges and graders must pass reasoning disabled or
    their verdict is undefined; measured on kimi-k3, default returns "" for
    $0.0010 while disabled returns a usable answer for $0.0002.
  * Every call returns its provider, token counts and billed cost, so the
    manifest carries what the paper has to report.

The key is read from a file outside this repository. It is never logged.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import time
import urllib.error
import urllib.request

BASE_URL = "https://openrouter.ai/api/v1"
# 529 is the provider's "overloaded": transient by definition. It was missing
# during E1 and never fired, but a paid pair abandoned for a busy provider is
# a pair lost for no reason. Added 22 Sep 2026, after the run.
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class OpenRouterError(RuntimeError):
    pass


def _post(url: str, key: str, body: dict, timeout: int) -> tuple[int, str]:
    """POST JSON. Uses urllib, falling back to curl when the interpreter has no
    usable CA bundle (stock python.org builds on macOS do not)."""
    data = json.dumps(body).encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        req = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception:
        # The body goes on stdin, not the command line: a request carrying images
        # passed macOS's 1 MB argument limit (E11, 164 calls, "Argument list too
        # long"). --data-binary @- sends exactly the bytes -d would have sent.
        p = subprocess.run(
            ["curl", "-s", "-w", "\\n%{http_code}", "--max-time", str(timeout), "-X", "POST", url,
             "-H", f"Authorization: {headers['Authorization']}",
             "-H", "Content-Type: application/json", "--data-binary", "@-"],
            input=json.dumps(body), capture_output=True, text=True)
        out = p.stdout.rsplit("\n", 1)
        if len(out) != 2:
            raise OpenRouterError(f"transport failed: {(p.stdout or p.stderr)[:200]}")
        return int(out[1] or 0), out[0]


class OpenRouter:
    def __init__(self, routing_cfg: dict, key_path: str | None = None):
        path = os.path.expanduser(key_path or routing_cfg.get("api_key_file", "<path/to/api_key_file>"))
        if not os.path.exists(path):
            raise OpenRouterError(
                f"no API key at {path}. Put it there with `chmod 600`, outside this "
                "repository: the submission package is anonymous and must never carry it.")
        self.key = open(path).read().strip()
        if not self.key:
            raise OpenRouterError(f"{path} is empty")
        self.base = routing_cfg.get("base_url", BASE_URL).rstrip("/")
        self.pins = routing_cfg.get("pin", {}) or {}
        self.calls: list[dict] = []
        self._external: list[dict] = []

    # ----------------------------------------------------------------- calls
    def chat(self, model: str, messages: list, *, temperature: float,
             max_tokens: int, seed: int | None = None, reasoning: dict | None = None,
             timeout: int = 300, max_retries: int = 6, purpose: str = "") -> dict:
        if model not in self.pins:
            raise OpenRouterError(
                f"{model} has no provider pin in config routing.pin. Add one, or the "
                "same model id may be served by a different company, at a different "
                "precision, partway through the run.")
        body = {"model": model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens, "usage": {"include": True},
                "provider": dict(self.pins[model])}
        if seed is not None:
            body["seed"] = int(seed)
        if reasoning is not None:
            body["reasoning"] = reasoning

        delay, last = 2.0, ""
        for attempt in range(max_retries):
            t0 = time.time()
            status, raw = _post(f"{self.base}/chat/completions", self.key, body, timeout)
            try:
                d = json.loads(raw)
            except Exception:
                d = {}
            if status == 200 and "error" not in d and d.get("choices"):
                u = d.get("usage") or {}
                msg = d["choices"][0]["message"]
                rec = {"purpose": purpose, "model": model,
                       "provider": d.get("provider"),
                       "text": msg.get("content") or "",
                       "reasoning_returned": bool(msg.get("reasoning")),
                       "prompt_tokens": u.get("prompt_tokens"),
                       "completion_tokens": u.get("completion_tokens"),
                       "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       "cost_usd": float(u.get("cost") or 0.0),
                       "latency_s": round(time.time() - t0, 2),
                       "finish_reason": d["choices"][0].get("finish_reason"),
                       "attempts": attempt + 1}
                self.calls.append({k: v for k, v in rec.items() if k != "text"})
                return rec
            # A 200 with no `choices` happens (empty or filtered upstream reply). It is
            # retryable, and it must never reach the caller as a KeyError: in E1 that
            # aborts a whole (agent, task) pair after the attempts were already paid for.
            last = (json.dumps(d.get("error")) if d.get("error") else raw)[:300]
            if status == 200 and not d.get("choices"):
                last = f"200 with no choices: {raw[:200]}"
            if status not in RETRY_STATUS and status != 0:
                raise OpenRouterError(f"{model}: HTTP {status}: {last}")
            time.sleep(delay + random.random())
            delay = min(delay * 2, 60)
        raise OpenRouterError(f"{model}: gave up after {max_retries} tries. last: {last}")

    # ------------------------------------------------------------ provenance
    def pin_manifest(self) -> dict:
        """What each pinned model actually resolves to, for the run manifest.

        Precision is what the provider declares to OpenRouter; several declare
        nothing. Record it as reported rather than assuming full precision.
        """
        out = {}
        for model, pin in self.pins.items():
            tag = (pin.get("order") or [None])[0]
            info = {"pinned_to": tag, "allow_fallbacks": pin.get("allow_fallbacks")}
            try:
                with urllib.request.urlopen(f"{self.base}/models/{model}/endpoints", timeout=30) as r:
                    eps = json.loads(r.read())["data"]["endpoints"]
            except Exception:
                p = subprocess.run(["curl", "-s", "--max-time", "30",
                                    f"{self.base}/models/{model}/endpoints"],
                                   capture_output=True, text=True)
                try:
                    eps = json.loads(p.stdout)["data"]["endpoints"]
                except Exception:
                    out[model] = {**info, "lookup": "failed"}
                    continue
            match = [e for e in eps if e.get("tag") == tag]
            if match:
                e = match[0]
                info.update({"provider_name": e.get("provider_name"),
                             "quantization": e.get("quantization"),
                             "context_length": e.get("context_length"),
                             "price_per_mtok_in": float(e["pricing"]["prompt"]) * 1e6,
                             "price_per_mtok_out": float(e["pricing"]["completion"]) * 1e6})
            else:
                info["warning"] = f"tag {tag!r} not among this model's endpoints"
            out[model] = info
        return out

    def key_limit_remaining(self) -> float | None:
        """Dollars left on this key, or None if the key has no cap.

        Used to stop the run before the provider does: hitting the cap mid-call
        turns every remaining request into an error, which looks like a model
        failure in the log rather than an accounting one.
        """
        try:
            with urllib.request.urlopen(
                    urllib.request.Request(f"{self.base}/key",
                                           headers={"Authorization": f"Bearer {self.key}"}),
                    timeout=30) as r:
                d = json.loads(r.read())["data"]
        except Exception:
            p = subprocess.run(["curl", "-s", "--max-time", "30", f"{self.base}/key",
                                "-H", f"Authorization: Bearer {self.key}"],
                               capture_output=True, text=True)
            try:
                d = json.loads(p.stdout)["data"]
            except Exception:
                return None
        rem = d.get("limit_remaining")
        return float(rem) if rem is not None else None

    def require_pins_for(self, models) -> None:
        """Every model the config names must have a pin BEFORE anything runs.

        `verify_pins` only checks the pins that exist; a model referenced in the
        config but absent from routing.pin slipped through and failed at the point
        of use. That is how the secondary grader reached a gate test and how a
        wrong Haiku tag wasted forty pilot attempts.
        """
        missing = sorted({m for m in models if m and m not in self.pins})
        if missing:
            raise OpenRouterError(
                "these models are used by the config but have no entry in "
                "routing.pin:\n  " + "\n  ".join(missing) +
                "\nAdd one for each; provider tags differ per model, so look them up "
                "at /models/<model>/endpoints rather than copying another model's.")

    def verify_pins(self) -> dict:
        """Fail now if a pin does not resolve to a real endpoint.

        Provider tags are per-model: `claude-on-aws` exists for sonnet-5 and opus-5
        but not for haiku-4.5, and a wrong tag returns 404 on EVERY call. In the
        pilot that cost 40 wasted attempts before anyone looked; in E1 it would cost
        a shard. Checked once at startup instead.
        """
        man = self.pin_manifest()
        bad = {m: i for m, i in man.items() if "warning" in i or i.get("lookup") == "failed"}
        if bad:
            lines = [f"  {m}: pinned to {i.get('pinned_to')!r} -- {i.get('warning', i.get('lookup'))}"
                     for m, i in bad.items()]
            raise OpenRouterError(
                "these provider pins do not resolve to an endpoint:\n" + "\n".join(lines) +
                "\nCheck the tags with /models/<model>/endpoints; they differ per model.")
        return man

    def add_external_spend(self, usd: float, what: str = "grader") -> None:
        """Dollars spent by a call this client did not make -- the figure graders
        run inside the evaluation container. Without this the budget guard sees
        roughly half the true spend."""
        if usd:
            self._external.append({"purpose": what, "cost_usd": float(usd)})

    def spend(self) -> float:
        return round(sum(c["cost_usd"] for c in self.calls)
                     + sum(c["cost_usd"] for c in self._external), 4)

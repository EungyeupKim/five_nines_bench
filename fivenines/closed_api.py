"""Client for generating from a hosted (closed-weight) policy model.

Used only by the --closed_policy path; every open-weight model goes through vLLM."""

import random
import re
import time

_PROVIDER_POLICY_CODES = {"bio_policy", "cyber_policy", "content_policy_violation", "content_filter",
                          "invalid_prompt", "policy_violation", "pc_blocked"}


def _is_reasoning_model(model):
    m = model.lower()
    if m.startswith(("o1", "o3", "o4")):
        return True
    mm = re.match(r"gpt-(\d+)", m)
    return bool(mm) and int(mm.group(1)) >= 5


def _chat_body(model, prompt, max_new_tokens, reasoning_effort=None,
               temperature=None, system_prompt=None):
    """The /v1/chat/completions body for one policy generation request."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    body = {"model": model, "messages": messages}
    if _is_reasoning_model(model):
        body["max_completion_tokens"] = max_new_tokens
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
    else:
        body["max_tokens"] = max_new_tokens
        if temperature is not None:
            body["temperature"] = temperature
    return body


def _provider_policy_rejection(e):
    """The provider's error code if `e` is a 400 refusing the prompt on policy grounds, else None."""
    code = getattr(e, "code", None)
    if code is None:
        body = getattr(e, "body", None)
        if isinstance(body, dict):
            code = (body.get("error") or body).get("code") if isinstance(body.get("error", body), dict) else None
    if code in _PROVIDER_POLICY_CODES:
        return code
    msg = str(e).lower()
    if "flagged" in msg and ("policy" in msg or "risk" in msg or "safety system" in msg):
        return code or "policy_flagged"
    return None


class ClosedPolicySync:
    def __init__(self, model, max_new_tokens, reasoning_effort='minimal',
                 temperature=None, system_prompt=None, max_concurrency=16, max_retries=5):
        from openai import OpenAI
        self.max_concurrency = max(1, int(max_concurrency))
        client_kwargs = {}
        try:
            import httpx
            client_kwargs["http_client"] = httpx.Client(
                limits=httpx.Limits(
                    max_connections=max(100, 2 * self.max_concurrency),
                    max_keepalive_connections=max(20, self.max_concurrency)),
                timeout=httpx.Timeout(900.0, connect=15.0))
        except Exception as e:
            print(f"[closed-sync] could not size the HTTP pool ({type(e).__name__}): "
                  f"falling back to the SDK default. Throughput may plateau above ~100 "
                  f"concurrent regardless of --closed_policy_concurrency.")
        self.client = OpenAI(**client_kwargs)
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.max_retries = max(0, int(max_retries))

    def _one(self, prompt):
        """One completion, with backoff on transient errors, as (text, finish_reason,
        refused); ("", "failed", False) if it never succeeds."""
        body = _chat_body(self.model, prompt, self.max_new_tokens,
                          self.reasoning_effort, self.temperature, self.system_prompt)
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.chat.completions.create(**body)
                if not r.choices:
                    return "", "no_choices", False
                c = r.choices[0]
                refused = bool(getattr(c.message, "refusal", None))
                return (c.message.content or ""), (c.finish_reason or "unknown"), refused
            except Exception as e:
                code = getattr(e, "status_code", None)
                transient = code in (408, 409, 429, 500, 502, 503, 504) or code is None
                if code == 400 and _provider_policy_rejection(e):
                    return "", f"provider_refused:{_provider_policy_rejection(e)}", True
                if code in (401, 403) or (code == 429 and any(k in str(e) for k in (
                        "insufficient_quota", "billing_hard_limit", "billing_not_active"))):
                    raise RuntimeError(f"closed-policy sync stopped: {self.model} returned {code}: {e}. "
                                       f"Fix the key or billing, then resubmit.") from e
                if attempt >= self.max_retries or not transient:
                    if code == 400:
                        raise RuntimeError(
                            f"closed-policy sync request rejected (400) by {self.model}: "
                            f"{e}. This is a request-shape problem, not rate limiting.") from e
                    print(f"[closed-sync] giving up on a request after "
                          f"{attempt + 1} attempt(s): {type(e).__name__}: {e}")
                    return "", "failed", False
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        return "", "failed", False

    def generate_completions(self, sub_dataset):
        """Return one flat completion dict per (prompt, sample), positional like vLLM."""
        from concurrent.futures import ThreadPoolExecutor
        instructions = [x['instruction'] for x in sub_dataset]
        categories = [x.get('category', '?') for x in sub_dataset]
        tasks = list(range(len(instructions)))
        print(f"[closed-sync] {len(tasks)} requests to {self.model} "
              f"({len(instructions)} prompts), "
              f"concurrency={self.max_concurrency}", flush=True)
        t0 = time.monotonic()
        done = [0]

        def run(i):
            out = self._one(instructions[i])
            done[0] += 1
            n = done[0]
            step = max(1, min(100, len(tasks) // 10 or 1))
            if n % step == 0 or n == len(tasks):
                el = time.monotonic() - t0
                print(f"[closed-sync] {n}/{len(tasks)} done in {el:.0f}s "
                      f"({n / el if el else 0:.1f} req/s)", flush=True)
            return out

        with ThreadPoolExecutor(max_workers=self.max_concurrency) as ex:
            results = list(ex.map(run, tasks))
        texts = [t for t, _, _ in results]

        from collections import Counter
        reasons = Counter(r for _, r, _ in results)
        empty = Counter(r for t, r, _ in results if not t)
        refusal = Counter(r for _, r, ref in results if ref)
        print("[closed-sync] finish_reason: "
              + ", ".join(f"{r}={n} (empty {empty.get(r, 0)}, refusal {refusal.get(r, 0)})"
                          for r, n in reasons.most_common()), flush=True)
        if reasons.get("length"):
            print(f"[closed-sync] WARNING {reasons['length']}/{len(tasks)} completions hit "
                  f"the token limit (--max_new_tokens {self.max_new_tokens}); "
                  f"{empty.get('length', 0)} of them returned no text (cut off while "
                  f"reasoning) and the rest are truncated answers.", flush=True)

        return [{'category': categories[i], 'prompt': instructions[i], 'sample_idx': 0,
                 'response': texts[i]}
                for i in range(len(instructions))]


class ClosedPolicySyncClaude(ClosedPolicySync):
    def __init__(self, model, max_new_tokens, reasoning_effort='medium',
                 temperature=None, system_prompt=None, max_concurrency=16, max_retries=5):
        import anthropic
        self.max_concurrency = max(1, int(max_concurrency))
        self.client = anthropic.Anthropic(max_retries=0, timeout=900.0)
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.reasoning_effort = reasoning_effort
        self.temperature = None
        self.system_prompt = system_prompt
        self.max_retries = max(0, int(max_retries))
        self.max_rate_wait = 3600.0

    def _one(self, prompt):
        """One completion, with backoff on transient errors, as (text, finish_reason,
        refused); ("", "failed", False) if it never succeeds."""
        body = {"model": self.model, "max_tokens": int(self.max_new_tokens),
                "messages": [{"role": "user", "content": prompt}]}
        if self.system_prompt:
            body["system"] = self.system_prompt
        if self.reasoning_effort:
            body["output_config"] = {"effort": self.reasoning_effort}
        delay, attempt, waited = 2.0, 0, 0.0
        while True:
            try:
                with self.client.messages.stream(**body) as stream:
                    m = stream.get_final_message()
                if m.stop_reason == "refusal":
                    cat = getattr(getattr(m, "stop_details", None), "category", None)
                    return "", f"refusal:{cat}", True
                text = "".join(b.text for b in m.content if b.type == "text")
                reason = {"end_turn": "stop", "max_tokens": "length"}.get(
                    m.stop_reason, m.stop_reason or "unknown")
                return text, reason, False
            except Exception as e:
                code = getattr(e, "status_code", None)
                if code in (401, 403) or (code == 400 and "credit balance" in str(e).lower()):
                    raise RuntimeError(f"closed-policy sync stopped: {self.model} returned {code}: {e}. "
                                       f"Fix the key or billing, then resubmit.") from e
                if code == 400:
                    raise RuntimeError(
                        f"closed-policy sync request rejected (400) by {self.model}: "
                        f"{e}. This is a request-shape problem, not rate limiting.") from e
                if code in (429, 529):
                    hdr = getattr(getattr(e, "response", None), "headers", None) or {}
                    try:
                        wait = float(hdr.get("retry-after"))
                    except (TypeError, ValueError):
                        wait = delay
                        delay = min(delay * 2, 60.0)
                    wait = min(wait, 60.0) * (1 + 0.25 * random.random())
                    waited += wait
                    if waited > self.max_rate_wait:
                        raise RuntimeError(
                            f"closed-policy sync stopped: {self.model} still rate-limited after "
                            f"{waited / 60:.0f} min on one request ({code}). Lower "
                            f"--closed_policy_concurrency and resubmit.") from e
                    time.sleep(wait)
                    continue
                attempt += 1
                if attempt > self.max_retries:
                    print(f"[closed-sync] giving up on a request after "
                          f"{attempt} attempt(s): {type(e).__name__}: {e}")
                    return "", "failed", False
                time.sleep(delay)
                delay = min(delay * 2, 60.0)

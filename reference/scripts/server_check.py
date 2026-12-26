#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Server correctness check for Vulkan prototype (section 8 item 5, prototype scope).

What it enforces:
  - Sets GGML_VK_LOG_MUL_MAT=1 on candidate runs so server logs capture vk_mul_mat_total.
  - Embeds --run-id and checks output write.
  - Hashes libggml-vulkan.so and libllama.so, records exact active GGML_VK_* env.
  - Refuses busy port, launches with random --alias and --api-key, verifies /v1/models
        identity with Bearer auth, checks proc.poll() is None before and after every request.
  - Strips ALL inherited GGML_VK_* vars before applying requested env; rejects invalid tokens.
  - Requires finish_reason == "stop" (and "tool_calls" for tool), checks known prompt answers
        on both baseline and candidate, and checks speculative draft acceptance floor.
"""
import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import json
import os
import re
import secrets
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib


PROMPTS = {
    "code": (
        "Write a short C function `uint32_t next_pow2(uint32_t x)` that returns the smallest "
        "power of two >= x (with 0 returning 1) using bit shifts. Output only the C code block."
    ),
    "reasoning": (
        "A cache holds 64-byte lines and has 8-way set associativity with total size 32 KiB. "
        "Calculate the number of sets and how many address bits are used for offset and set index. "
        "Show each step briefly and finish with the final numbers."
    ),
    "prose": (
        "In three concise sentences, explain why keeping a written maintenance log helps "
        "engineers diagnose intermittent hardware faults."
    ),
}

SHARED_PREFIX = (
    "Reference inventory list of laboratory instruments:\n"
    "1. Barometer B-104: mercury cistern mounted at 12.4 meters above mean sea level, calibrated annually.\n"
    "2. Anemometer A-209: three-cup rotor on the north mast, reed switch pulse output, factor 0.75 m/s per Hz.\n"
    "3. Thermograph T-311: bimetallic coil with weekly clockwork paper drum, range -20 C to +50 C.\n"
    "4. Tide Gauge G-418: brass stilling well float connected to counterweighted chart recorder.\n"
    "5. Pyranometer P-522: thermopile global solar irradiance sensor under double glass dome.\n"
    "6. Hygrometer H-630: hair-tension dial indicator paired with aspirated wet-bulb reference.\n"
    "7. Rain Gauge R-744: tipping-bucket collector at 0.2 mm per tip with heated funnel.\n"
    "8. Chronometer C-851: gimballed brass marine timepiece checked daily against radio time pips.\n"
    "Standard operating procedure: record readings at 00:00, 06:00, 12:00, and 18:00 UTC in permanent ink, "
    "note any instrument cleaning or pulley adjustment in the maintenance ledger, and never erase an original "
    "entry; strike through with a single line and initial the correction in the right margin.\n"
) * 3


def sha256_file(path: str) -> str:
    if not path or not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_solid_png(width: int, height: int, rgb: tuple) -> bytes:
    r, g, b = rgb
    raw = bytearray()
    row = bytes([0]) + bytes([r, g, b]) * width
    for _ in range(height):
        raw.extend(row)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def parse_env_str(s: str) -> dict:
    """Strictly parse space-separated KEY=VAL pairs; reject any token without '='."""
    env = {}
    if not s or not s.strip():
        return env
    for tok in s.split():
        if "=" not in tok:
            raise ValueError(f"invalid env token without '=': {tok!r}")
        k, v = tok.split("=", 1)
        if not k or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            raise ValueError(f"invalid env key: {k!r}")
        env[k] = v
    return env


def first_divergence(a: str, b: str):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def check_no_garbage(text: str) -> tuple:
    if not text or not text.strip():
        return False, "empty response"
    if "\ufffd" in text:
        return False, "contains UTF-8 replacement character"
    bad_ctrl = [c for c in text if ord(c) < 32 and c not in ("\n", "\r", "\t")]
    if bad_ctrl:
        return False, f"contains {len(bad_ctrl)} unexpected control chars"
    if re.search(r"(.{16,80}?)\1{4,}", text, flags=re.DOTALL):
        return False, "degenerate repetition loop detected"
    return True, "ok"


def check_known_answer(pname: str, text: str) -> tuple:
    """Verify prompt-specific semantic correctness beyond basic garbage detection."""
    ok_g, reason_g = check_no_garbage(text)
    if not ok_g:
        return False, reason_g
    if pname == "code":
        if "next_pow2" not in text:
            return False, "missing next_pow2 identifier"
        if text.count("```") < 2:
            return False, "missing closed fenced code block"
        if ">>" not in text:
            return False, "missing bit-shift operations"
        return True, "ok"
    if pname == "reasoning":
        if "64" not in text:
            return False, "missing 64 sets in cache calculation"
        if not re.search(r"\b6\b", text):
            return False, "missing 6 offset/index bits in cache calculation"
        return True, "ok"
    if pname == "prose":
        # Require at least 20 words and 2-5 sentences (prompt asks for 3 concise sentences)
        words = text.split()
        sents = [s for s in re.split(r"[.!?]+", text.strip()) if s.strip()]
        if len(words) < 20:
            return False, f"prose too short ({len(words)} words)"
        if not (2 <= len(sents) <= 5):
            return False, f"unexpected sentence count ({len(sents)})"
        return True, "ok"
    return True, "ok"


def extract_prompt_date(rendered_prompt: str):
    m = re.search(r"Current date:\s*(\d{4}-\d{2}-\d{2})\.", rendered_prompt or "")
    return m.group(1) if m else None


def assert_port_free(port: int):
    """Fail immediately if another server is actively listening on port.
    SO_REUSEADDR ignores harmless TIME_WAIT sockets from a just-stopped server while
    still raising EADDRINUSE if any listener is bound to 127.0.0.1:port.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    except OSError as e:
        raise RuntimeError(f"port 127.0.0.1:{port} is already in use ({e}); refusing to run")
    finally:
        sock.close()


class ManagedServer:
    def __init__(self, server_bin: str, args: list, env_overrides: dict, port: int, log_path: str,
                 enable_vk_log: bool = True, prompt_date: str = "2026-12-25", tz: str = "UTC"):
        self.server_bin = server_bin
        self.args = args
        self.env_overrides = env_overrides
        self.port = port
        self.log_path = log_path
        self.enable_vk_log = enable_vk_log
        self.prompt_date = prompt_date
        self.tz = tz
        self.rendered_prompt_date = None
        self.alias = f"vkcheck-{secrets.token_hex(8)}"
        self.api_key = secrets.token_hex(16)
        self.proc = None
        self.log_f = None
        self.base_url = f"http://127.0.0.1:{port}"

    def _auth_headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def check_alive(self):
        if self.proc is None or self.proc.poll() is not None:
            rc = None if self.proc is None else self.proc.returncode
            raise RuntimeError(f"managed llama-server is not running (rc={rc})")

    def __enter__(self):
        assert_port_free(self.port)
        # Start from clean env with ALL inherited GGML_VK_* / HIP / CUDA backend vars stripped
        strip_prefixes = ("GGML_VK_", "GGML_CUDA_", "GGML_HIP_", "HIP_", "HSA_", "AMD_", "ROC_", "GPU_")
        env = {k: v for k, v in os.environ.items() if not k.startswith(strip_prefixes)}
        bin_dir = os.path.dirname(os.path.abspath(self.server_bin))
        rocm_lib = os.path.join(bin_dir, "rocm", "lib")
        ld_parts = [bin_dir]
        if os.path.isdir(rocm_lib):
            ld_parts.append(rocm_lib)
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        if prev_ld:
            ld_parts.append(prev_ld)
        env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
        env["TZ"] = self.tz
        if self.enable_vk_log:
            if os.path.isfile(os.path.join(bin_dir, "libggml-hip.so")):
                if self.env_overrides.get("GGML_HIP_GLIMMER_Q4K") == "1":
                    env["GGML_HIP_GLIMMER_Q4K_STATS"] = "1"
            else:
                env["GGML_VK_LOG_MUL_MAT"] = "1"
        env.update(self.env_overrides)

        self.log_f = open(self.log_path, "w")
        cmd = [
            self.server_bin,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--alias", self.alias,
            "--api-key", self.api_key,
            "--chat-template-kwargs", json.dumps({"current_date": self.prompt_date}),
        ] + self.args
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log_f, stderr=self.log_f, stdin=subprocess.DEVNULL)

        deadline = time.time() + 180.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self.proc.returncode}")
            try:
                req = urllib.request.Request(self.base_url + "/v1/models", headers=self._auth_headers())
                with urllib.request.urlopen(req, timeout=2) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        ids = [m.get("id") for m in data.get("data", [])]
                        if self.alias in ids:
                            self.check_alive()
                            self.rendered_prompt_date = self.probe_prompt_date()
                            if self.rendered_prompt_date != self.prompt_date:
                                raise RuntimeError(
                                    f"rendered prompt date mismatch: expected {self.prompt_date!r}, "
                                    f"got {self.rendered_prompt_date!r}"
                                )
                            return self
                        raise RuntimeError(f"server identity mismatch on port {self.port}: expected {self.alias}, got {ids}")
            except (urllib.error.HTTPError, urllib.error.URLError, OSError):
                time.sleep(0.25)
        self._stop()
        raise RuntimeError(f"llama-server did not pass /v1/models identity check within 180s")

    def probe_prompt_date(self) -> str:
        """Query /apply-template and extract the rendered 'Current date: YYYY-MM-DD.' string."""
        self.check_alive()
        payload = {
            "messages": [{"role": "user", "content": "ping"}],
            "chat_template_kwargs": {
                "reasoning_effort": "low",
                "current_date": self.prompt_date,
            },
        }
        req = urllib.request.Request(
            self.base_url + "/apply-template",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._auth_headers(),
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        self.check_alive()
        return extract_prompt_date(out.get("prompt", ""))

    def chat(self, payload: dict, timeout: float = 240.0) -> dict:
        self.check_alive()
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._auth_headers(),
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        self.check_alive()
        return out

    def _stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self.log_f is not None:
            self.log_f.close()
            self.log_f = None

    def __exit__(self, exc_type, exc, tb):
        self._stop()


def extract_text(resp: dict) -> str:
    msg = resp["choices"][0]["message"]
    return (msg.get("content") or "").strip()


def extract_full(resp: dict) -> str:
    msg = resp["choices"][0]["message"]
    rc = msg.get("reasoning_content") or ""
    ct = msg.get("content") or ""
    return (rc + "\n" + ct).strip() if rc else ct.strip()


def run_draft_checks(server_bin: str, model: str, draft: str, port: int, log_dir: str,
                     base_env: dict, cand_env: dict, corrupt: bool,
                     prompt_date: str, tz: str, observed_dates: dict) -> dict:
    results = []
    all_ok = True
    compare_modes = (base_env != cand_env)
    # Acceptance rate floors (stock measured 50-63% at draft 6, 28-43% at draft 15)
    acc_floors = {6: 0.25, 15: 0.15}

    for n_draft in (6, 15):
        common_args = [
            "-m", model,
            "--model-draft", draft,
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", str(n_draft),
            "--ctx-size", "8192",
            "--jinja",
            "--parallel", "1",
            "--cache-ram", "0",
        ]

        def run_suite(tag: str, env_map: dict, enable_log: bool):
            out = {}
            with ManagedServer(server_bin, common_args, env_map, port,
                               os.path.join(log_dir, f"draft{n_draft}_{tag}.log"),
                               enable_vk_log=enable_log, prompt_date=prompt_date, tz=tz) as srv:
                srv_date = srv.rendered_prompt_date
                observed_dates[f"draft{n_draft}_{tag}"] = srv_date
                for pname, ptext in PROMPTS.items():
                    payload = {
                        "messages": [{"role": "user", "content": ptext}],
                        "max_tokens": 768,
                        "temperature": 0,
                        "seed": 1,
                        "cache_prompt": False,
                        "reasoning_effort": "low",
                        "chat_template_kwargs": {"reasoning_effort": "low", "current_date": prompt_date},
                    }
                    out[pname] = srv.chat(payload)
            return out, srv_date

        cand_out, cand_date = run_suite("cand", cand_env, True)
        if compare_modes:
            base_out, base_date = run_suite("base", base_env, False)
        else:
            base_out, base_date = None, None
        dates_match = (cand_date == prompt_date) and (base_date is None or base_date == cand_date)

        for pname in PROMPTS:
            cr = cand_out[pname]
            ctext = extract_text(cr)
            cfull = extract_full(cr)
            if corrupt and n_draft == 15 and pname == "prose":
                ctext = "CORRUPT\ufffd" + ("BADLOOP1234567890" * 6)
                cfull = ctext
            finish = cr["choices"][0].get("finish_reason")
            ok_ans, reason_ans = check_known_answer(pname, ctext)
            timings = cr.get("timings", {})
            drafted = timings.get("draft_n", 0)
            accepted = timings.get("draft_n_accepted", 0)
            acc_rate = (accepted / drafted) if drafted > 0 else 0.0
            ok_acc = (drafted > 0) and (acc_rate >= acc_floors[n_draft])

            div_pos = None
            base_finish = None
            base_ok = True
            if base_out is not None:
                br = base_out[pname]
                btext = extract_text(br)
                bfull = extract_full(br)
                base_finish = br["choices"][0].get("finish_reason")
                b_ans_ok, _ = check_known_answer(pname, btext)
                base_ok = b_ans_ok and (base_finish == "stop")
                div_pos = first_divergence(bfull, cfull)

            ok = ok_ans and (finish == "stop") and ok_acc and base_ok and dates_match
            if not ok:
                all_ok = False
            results.append({
                "draft_n_max": n_draft,
                "prompt": pname,
                "prompt_date_candidate": cand_date,
                "prompt_date_baseline": base_date,
                "prompt_dates_match": dates_match,
                "finish_reason": finish,
                "baseline_finish_reason": base_finish,
                "baseline_ok": base_ok,
                "answer_ok": ok_ans,
                "answer_reason": reason_ans,
                "draft_n": drafted,
                "draft_n_accepted": accepted,
                "acceptance_rate": round(acc_rate, 4),
                "acceptance_floor": acc_floors[n_draft],
                "predicted_n": timings.get("predicted_n", 0),
                "content_len": len(ctext),
                "compared_switch_off_vs_on": compare_modes,
                "first_divergence_pos": div_pos,
                "pass": ok,
            })

    return {"pass": all_ok, "runs": results}


def run_slots_cancel_cache_tool_checks(server_bin: str, model: str, draft: str, port: int,
                                       log_dir: str, cand_env: dict,
                                       prompt_date: str, tz: str, observed_dates: dict) -> dict:
    args = [
        "-m", model,
        "--model-draft", draft,
        "--spec-type", "draft-dflash",
        "--spec-draft-n-max", "15",
        "--ctx-size", "16384",
        "--jinja",
        "--parallel", "2",
        "--cache-ram", "2048",
    ]
    out = {}
    with ManagedServer(server_bin, args, cand_env, port, os.path.join(log_dir, "server_multi.log"),
                       enable_vk_log=True, prompt_date=prompt_date, tz=tz) as srv:
        observed_dates["server_multi"] = srv.rendered_prompt_date
        p_a = {
            "messages": [{"role": "user", "content": PROMPTS["code"]}],
            "max_tokens": 640, "temperature": 0, "seed": 1, "cache_prompt": False,
            "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low", "current_date": prompt_date},
        }
        p_b = {
            "messages": [{"role": "user", "content": PROMPTS["prose"]}],
            "max_tokens": 512, "temperature": 0, "seed": 1, "cache_prompt": False,
            "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low", "current_date": prompt_date},
        }
        solo_a = srv.chat(p_a)
        solo_b = srv.chat(p_b)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(srv.chat, p_a)
            fb = ex.submit(srv.chat, p_b)
            conc_a = fa.result()
            conc_b = fb.result()

        ta_solo, ta_conc = extract_text(solo_a), extract_text(conc_a)
        tb_solo, tb_conc = extract_text(solo_b), extract_text(conc_b)
        ok_a, ra = check_known_answer("code", ta_conc)
        ok_b, rb = check_known_answer("prose", tb_conc)
        div_a = first_divergence(ta_solo, ta_conc)
        div_b = first_divergence(tb_solo, tb_conc)
        fa_fin = conc_a["choices"][0].get("finish_reason")
        fb_fin = conc_b["choices"][0].get("finish_reason")
        out["two_slots"] = {
            "pass": ok_a and ok_b and fa_fin == "stop" and fb_fin == "stop",
            "slot_a_finish": fa_fin,
            "slot_b_finish": fb_fin,
            "slot_a_answer_ok": ok_a,
            "slot_b_answer_ok": ok_b,
            "slot_a_first_divergence_vs_solo": div_a,
            "slot_b_first_divergence_vs_solo": div_b,
            "notes": f"a:{ra}, b:{rb}",
        }

        def start_and_cancel():
            srv.check_alive()
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            body = json.dumps({
                "messages": [{"role": "user", "content": "Count slowly from 1 to 200, writing each number on its own line with its English spelling."}],
                "max_tokens": 512, "temperature": 0, "seed": 1, "stream": True, "cache_prompt": False,
                "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low", "current_date": prompt_date},
            })
            conn.request("POST", "/v1/chat/completions", body=body, headers=srv._auth_headers())
            resp = conn.getresponse()
            if resp.status != 200:
                conn.close()
                raise RuntimeError(f"streaming cancel request got HTTP {resp.status}")
            valid_chunks = 0
            while valid_chunks < 6:
                line = resp.readline()
                if not line:
                    break
                if line.startswith(b"data:"):
                    payload_b = line[5:].strip()
                    if payload_b and payload_b != b"[DONE]":
                        obj = json.loads(payload_b.decode("utf-8"))
                        if "choices" in obj:
                            valid_chunks += 1
            conn.close()
            return valid_chunks

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fcancel = ex.submit(start_and_cancel)
            time.sleep(0.1)
            fsurvivor = ex.submit(srv.chat, p_b)
            cancel_chunks = fcancel.result()
            survivor = fsurvivor.result()

        post_cancel = srv.chat(p_b)
        ok_surv, _ = check_known_answer("prose", extract_text(survivor))
        ok_post, _ = check_known_answer("prose", extract_text(post_cancel))
        s_fin = survivor["choices"][0].get("finish_reason")
        p_fin = post_cancel["choices"][0].get("finish_reason")
        out["cancelled_request"] = {
            "pass": (cancel_chunks >= 4) and ok_surv and ok_post and s_fin == "stop" and p_fin == "stop",
            "cancelled_after_sse_chunks": cancel_chunks,
            "survivor_finish": s_fin,
            "post_cancel_finish": p_fin,
            "survivor_first_divergence_vs_solo": first_divergence(tb_solo, extract_text(survivor)),
            "post_cancel_first_divergence_vs_solo": first_divergence(tb_solo, extract_text(post_cancel)),
        }

        pc_req1 = {
            "messages": [{"role": "user", "content": SHARED_PREFIX + "\nQuestion: Which instrument is item 3 in the inventory? Answer in one sentence."}],
            "max_tokens": 128, "temperature": 0, "seed": 1, "cache_prompt": True,
            "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low", "current_date": prompt_date},
        }
        pc_req2 = {
            "messages": [{"role": "user", "content": SHARED_PREFIX + "\nQuestion: Which instrument is item 5 in the inventory? Answer in one sentence."}],
            "max_tokens": 128, "temperature": 0, "seed": 1, "cache_prompt": True,
            "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low", "current_date": prompt_date},
        }
        pc_req2_uncached = dict(pc_req2, cache_prompt=False)
        srv.chat(pc_req1)
        r2_cached = srv.chat(pc_req2)
        r2_uncached = srv.chat(pc_req2_uncached)
        cache_n = r2_cached.get("timings", {}).get("cache_n", 0)
        t_cached = extract_text(r2_cached)
        t_uncached = extract_text(r2_uncached)
        ok_pc, reason_pc = check_no_garbage(t_cached)
        pc_fin = r2_cached["choices"][0].get("finish_reason")
        out["prompt_cache_reuse"] = {
            "pass": ok_pc and (pc_fin == "stop") and (cache_n > 50) and ("pyranometer" in t_cached.lower() or "p-522" in t_cached.lower()),
            "cache_n": cache_n,
            "prompt_n": r2_cached.get("timings", {}).get("prompt_n", 0),
            "finish_reason": pc_fin,
            "no_garbage": ok_pc,
            "garbage_reason": reason_pc,
            "first_divergence_vs_uncached": first_divergence(t_uncached, t_cached),
            "reply_preview": t_cached[:160],
        }

        tool_req = {
            "messages": [{"role": "user", "content": "Call the lookup_metric tool with shape '19968x6656' and rows 16."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup_metric",
                    "description": "Look up a kernel timing metric for a given matrix shape and row count.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "shape": {"type": "string"},
                            "rows": {"type": "integer"},
                        },
                        "required": ["shape", "rows"],
                    },
                },
            }],
            "tool_choice": "auto",
            "max_tokens": 256,
            "temperature": 0,
            "seed": 1,
            "cache_prompt": False,
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "low", "current_date": prompt_date},
        }
        tr = srv.chat(tool_req)
        msg = tr["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        tc_fin = tr["choices"][0].get("finish_reason")
        tc_ok = False
        tc_name = None
        tc_args = None
        if tcs and tc_fin == "tool_calls":
            fn = tcs[0].get("function", {})
            tc_name = fn.get("name")
            try:
                tc_args = json.loads(fn.get("arguments", "{}"))
                tc_ok = (tc_name == "lookup_metric" and tc_args.get("shape") == "19968x6656" and int(tc_args.get("rows", -1)) == 16)
            except Exception:
                tc_ok = False
        out["tool_call"] = {
            "pass": tc_ok,
            "finish_reason": tc_fin,
            "tool_call_count": len(tcs),
            "function_name": tc_name,
            "arguments": tc_args,
        }

    return out


def run_vision_check(server_bin: str, model: str, draft: str, mmproj: str, port: int,
                     log_dir: str, cand_env: dict,
                     prompt_date: str, tz: str, observed_dates: dict) -> dict:
    args = [
        "-m", model,
        "--mmproj", mmproj,
        "--model-draft", draft,
        "--spec-type", "draft-dflash",
        "--spec-draft-n-max", "15",
        "--ctx-size", "8192",
        "--jinja",
        "--parallel", "1",
        "--cache-ram", "0",
    ]
    png_b64 = base64.b64encode(make_solid_png(64, 64, (230, 20, 20))).decode("ascii")
    data_uri = f"data:image/png;base64,{png_b64}"

    with ManagedServer(server_bin, args, cand_env, port, os.path.join(log_dir, "server_vision.log"),
                       enable_vk_log=True, prompt_date=prompt_date, tz=tz) as srv:
        observed_dates["server_vision"] = srv.rendered_prompt_date
        turn1_messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": "What single solid color fills this entire image? Answer in one short sentence."},
            ],
        }]
        r1 = srv.chat({
            "messages": turn1_messages,
            "max_tokens": 128, "temperature": 0, "seed": 1, "cache_prompt": False,
            "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low", "current_date": prompt_date},
        })
        t1 = extract_text(r1)
        ok1_g, reason1 = check_no_garbage(t1)
        f1 = r1["choices"][0].get("finish_reason")

        turn2_messages = turn1_messages + [
            {"role": "assistant", "content": t1},
            {"role": "user", "content": "Now name two common fruits that are typically that color, separated by a comma."},
        ]
        r2 = srv.chat({
            "messages": turn2_messages,
            "max_tokens": 128, "temperature": 0, "seed": 1, "cache_prompt": False,
            "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low", "current_date": prompt_date},
        })
        t2 = extract_text(r2)
        ok2_g, reason2 = check_no_garbage(t2)
        f2 = r2["choices"][0].get("finish_reason")

        ok = ok1_g and ok2_g and (f1 == "stop") and (f2 == "stop") and ("red" in t1.lower()) and (len(t2) > 3)
        return {
            "pass": ok,
            "turn1_finish": f1,
            "turn1_no_garbage": ok1_g,
            "turn1_reply": t1[:160],
            "turn1_mentions_red": "red" in t1.lower(),
            "turn2_finish": f2,
            "turn2_no_garbage": ok2_g,
            "turn2_reply": t2[:160],
            "notes": f"t1:{reason1}, t2:{reason2}",
        }


def main():
    ap = argparse.ArgumentParser(description="Prototype Vulkan/HIP server correctness check")
    ap.add_argument("--backend", default="auto", choices=("auto", "vulkan", "hip"))
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--baseline-env", default="")
    ap.add_argument("--candidate-env", default="")
    ap.add_argument("--prompt-date", default="2026-12-25", help="Pinned YYYY-MM-DD date passed to chat template")
    ap.add_argument("--tz", default="UTC", help="Fixed TZ env var set for every launched server")
    ap.add_argument("--run-id", default="manual")
    ap.add_argument("--log-dir", default="/tmp/vk-server-check-logs")
    ap.add_argument("--out", default="-")
    ap.add_argument("--corrupt", action="store_true")
    args = ap.parse_args()

    if not re.match(r"^\d{4}-\d{2}-\d{2}$", args.prompt_date):
        sys.exit(f"ERROR: --prompt-date must be YYYY-MM-DD, got {args.prompt_date!r}")

    os.makedirs(args.log_dir, exist_ok=True)
    base_env = parse_env_str(args.baseline_env)
    cand_env = parse_env_str(args.candidate_env)
    bin_dir = os.path.dirname(os.path.abspath(args.server))
    observed_dates = {}

    is_hip = (args.backend == "hip") or (args.backend == "auto" and os.path.isfile(os.path.join(bin_dir, "libggml-hip.so")))
    prov = {
        "libllama_sha256": sha256_file(os.path.join(bin_dir, "libllama.so")),
        "baseline_env": base_env,
        "candidate_env": cand_env,
        "prompt_date": args.prompt_date,
        "tz": args.tz,
    }
    if is_hip:
        prov["libggml_hip_sha256"] = sha256_file(os.path.join(bin_dir, "libggml-hip.so"))
    else:
        prov["libggml_vulkan_sha256"] = sha256_file(os.path.join(bin_dir, "libggml-vulkan.so"))

    report = {
        "tool": "server_check",
        "schema_version": 2,
        "backend": "hip" if is_hip else "vulkan",
        "run_id": args.run_id,
        "prompt_date": args.prompt_date,
        "tz": args.tz,
        "observed_prompt_dates": observed_dates,
        "provenance": prov,
        "corrupt_injected": args.corrupt,
        "scope_note": (
            "Prototype scope (section 8 item 5 reduced): drafts 6 & 15, two slots, cancelled request, "
            "prompt-cache reuse, one tool call, one image + text follow-up. Full multi-slot stress, "
            "rejected-first-draft injection, and HIP async/graph-capture checks remain release work."
        ),
    }

    report["drafts_6_and_15"] = run_draft_checks(
        args.server, args.model, args.draft, args.port, args.log_dir, base_env, cand_env, args.corrupt,
        args.prompt_date, args.tz, observed_dates
    )
    multi = run_slots_cancel_cache_tool_checks(
        args.server, args.model, args.draft, args.port, args.log_dir, cand_env,
        args.prompt_date, args.tz, observed_dates
    )
    report.update(multi)

    if args.mmproj:
        report["image_followed_by_text"] = run_vision_check(
            args.server, args.model, args.draft, args.mmproj, args.port, args.log_dir, cand_env,
            args.prompt_date, args.tz, observed_dates
        )
    else:
        report["image_followed_by_text"] = {"pass": False, "skipped": True, "reason": "no --mmproj supplied"}

    all_dates_ok = bool(observed_dates) and all(v == args.prompt_date for v in observed_dates.values())
    report["prompt_dates_consistent"] = all_dates_ok

    checks = [
        all_dates_ok,
        report["drafts_6_and_15"]["pass"],
        report["two_slots"]["pass"],
        report["cancelled_request"]["pass"],
        report["prompt_cache_reuse"]["pass"],
        report["tool_call"]["pass"],
        report["image_followed_by_text"]["pass"],
    ]
    report["pass"] = all(checks)

    js = json.dumps(report, indent=2) + "\n"
    if args.out == "-":
        sys.stdout.write(js)
        sys.stdout.flush()
    else:
        with open(args.out, "w") as f:
            f.write(js)
            f.flush()

    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()

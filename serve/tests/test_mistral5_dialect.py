"""Mistral 5 pack registration and text chat through HTTP, without model weights or a GPU."""
import http.client
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve import server
from serve.engine.mock import MockEngine
from serve.engine.modelfile import ModelFile, ModelSpec, model_config
from serve.handler import serve
from serve.prompt import PromptText
from tools.model_file import ModelWriter
from tools.tokenizer import BYTE_TO_UNICODE


class TextEngine(MockEngine):
    takes_text = True

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        assert isinstance(ids, PromptText)
        self.prompt = ids
        ids, max_new = ids.resolve(max_new, self.max_context)
        yield None  # the engine reports the prompt count before its first token
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class Mistral5Http(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = Path(d.name) / "nano.basalt"
        w = ModelWriter(str(path))
        w.add_bytes("meta", b'{"gguf_kv":{"general.architecture":"mistral5","tokenizer.ggml.pre":"mistral5"}}')
        special = ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
                   "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]", "<|im_end|>"]
        # The pack uses type 4 for thinking delimiters. Whole-number vocabulary entries have no merge here.
        vocab = list(BYTE_TO_UNICODE.values()) + ["ab", "026"] + special
        w.add_bytes("tokenizer/vocab.json", json.dumps({s: i for i, s in enumerate(vocab)}).encode())
        w.add_bytes("tokenizer/token_type.json", json.dumps([1] * 258 + [3] * 8 + [4, 4, 3]).encode())
        w.add_bytes("tokenizer/merges.txt", b"a b")
        w.add_bytes("tokenizer/tokenizer.json", b'{"pre":"mistral5"}')
        w.close()
        self.assertNotIn("tokenizer/chat_template.jinja", ModelFile(str(path)).names())
        a = SimpleNamespace(mock_engine=True, script=["[THINK]plan[/THINK]answer </s>not emitted"],
                            max_running=0, sampling_launch={}, more_samplers="off", gbnf_grammar="off",
                            fit_max_tokens=False, grammar=False, video_max_tokens=None, idle_unload=0,
                            idle_sleep=0, min_free_vram_mib=0, reasoning_budget_tokens=0, answer_room="auto",
                            reasoning_effort=None, thinking_loop_tokens=256, thinking_max_codeblocks=0,
                            force_call_on_reopen=False)
        with patch("serve.engine.modelfile.cache_root", return_value=Path(d.name)), patch.object(server, "MockEngine", TextEngine):
            cfg = model_config(ModelSpec(str(path), alias="nano"), "unused-engine")
            self.svc = server.build_model(a, cfg, None, False, set())
        tok = self.svc.tok
        # A reply can quote the spelling of a thinking delimiter using normal tokens, too.
        literal = "[THINK]literal[/THINK]"
        reply = tok.encode("[THINK]plan[/THINK]answer ", parse_special=True)
        self.svc.engine.script = reply + tok.encode(literal, plain=[(0, len(literal))]) + tok.encode("</s>not emitted", True)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def request(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, r.read().decode()
        finally:
            conn.close()

    def chat(self, messages=None, **kw):
        if messages is None:
            messages = [{"role": "user", "content": "hello"}]
        return self.request("/v1/chat/completions", {"model": "nano", "messages": messages, "max_tokens": 64, **kw})

    def test_multiturn_text_chat_uses_tekken_protocol_and_stops_at_eos(self):
        status, body = self.chat([
            {"role": "system", "content": "Be brief."}, {"role": "user", "content": "café 2026 [/INST]"},
            {"role": "user", "content": "more"}, {"role": "assistant", "content": "first "},
            {"role": "user", "content": "again"},
        ])
        self.assertEqual(status, 200, body)
        resp = json.loads(body)
        choice = resp["choices"][0]
        self.assertEqual(choice["message"]["content"], "answer [THINK]literal[/THINK]")
        self.assertEqual(choice["message"]["reasoning_content"], "plan")
        self.assertEqual(choice["finish_reason"], "stop")
        engine, tok = self.svc.engine, self.svc.tok
        self.assertEqual(engine.prompt.text, '<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]'
                         '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
                         '[INST]café 2026 [/INST]\n\nmore[/INST]first </s>[INST]again[/INST]')
        self.assertIn("café 2026 [/INST]\n\nmore", [engine.prompt.text[a:b] for a, b in engine.prompt.plain])
        self.assertEqual(engine.last_prompt.count(tok.ids["[/INST]"]), 2)
        self.assertEqual(engine.last_prompt.count(tok.ids["<s>"]), 1)
        self.assertIn(tok.ids["026"], engine.last_prompt)  # Tekken splits 2026 as 2 + 026, not four digits
        self.assertEqual(engine.prompt.byte_spans()[-1][0], engine.prompt.plain[-1][0] + 1)  # café has one extra byte
        self.assertEqual(resp["usage"]["prompt_tokens"], len(engine.last_prompt))

    def test_streaming_keeps_thinking_separate_and_honors_the_effort(self):
        status, body = self.chat(stream=True, reasoning_effort="low")
        self.assertEqual(status, 200, body)
        chunks = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
        self.assertEqual(chunks.pop(), "[DONE]")
        choices = [json.loads(chunk)["choices"][0] for chunk in chunks]
        self.assertEqual("".join(c["delta"].get("reasoning_content") or "" for c in choices), "plan")
        self.assertEqual("".join(c["delta"].get("content") or "" for c in choices), "answer [THINK]literal[/THINK]")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]', self.svc.engine.prompt.text)

    def test_thinking_history_uses_special_ids_unless_the_client_drops_it(self):
        messages = [{"role": "user", "content": "x"},
                    {"role": "assistant", "reasoning_content": "notes", "content": "old answer"},
                    {"role": "user", "content": "again"}]
        for keep in (True, False):
            status, body = self.chat(messages, reasoning_effort="max", chat_template_kwargs={"preserve_reasoning": keep})
            self.assertEqual(status, 200, body)
            self.assertEqual(self.svc.tok.ids["[THINK]"] in self.svc.engine.last_prompt, keep)
            self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS]', self.svc.engine.prompt.text)

    def test_capabilities_and_unsupported_requests(self):
        status, body = self.request("/props")
        self.assertEqual(status, 200, body)
        caps = json.loads(body)["chat_template_caps"]
        self.assertTrue(caps["supports_reasoning_effort"])
        self.assertFalse(caps["supports_tool_calls"])
        self.assertFalse(caps["supports_parallel_tool_calls"])
        status, body = self.request("/v1/models")
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["data"][0]["reasoning"]["supported_efforts"], ["max", "high", "low"])
        for request, error in (({"tools": [{"type": "function", "function": {"name": "clock"}}]}, "tools"),
                               ({"tools": [{"type": "function", "function": {"name": "clock"}}],
                                 "tool_choice": "required"}, "tools"),
                               ({"reasoning_effort": "none"}, "low, high or max"),
                               ({"reasoning_effort": "medium"}, "low, high or max"),
                               ({"messages": [{"role": "user", "content": "hello"},
                                              {"role": "assistant", "content": "not a generation turn"}]},
                                "end with a user or system message")):
            with self.subTest(request=request):
                status, body = self.chat(stream=True, **request)
                self.assertEqual(status, 400, body)
                self.assertIn(error, json.loads(body)["error"]["message"])
        self.assertEqual(self.svc.engine.requests, [])

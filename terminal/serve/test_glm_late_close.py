"""GLM 5.3 Flash after a thinking wrap-up: the model often thinks on and closes that with a </think> of its own before
it answers or calls a tool.  That text is reasoning and the answer goes on; only a wrap-up echoed again ends the reply.

    python -m unittest serve.test_glm_late_close
"""
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.server import LATE_FORCE_TEXT, REASONING_WRAP_UP, serve
from serve.test_family_parsers import service
from serve.test_server import ThinkingEngine

LATE = "Wait, the crop output is never added to the graph, so let me check the file's mtime:"
SENTENCE = REASONING_WRAP_UP.strip().partition("\n")[0]
TOOL = {"type": "function", "function": {"name": "read", "description": "read a file",
                                         "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                        "required": ["path"]}}}


class AfterWrapEngine(ThinkingEngine):
    """GLM: thinks THOUGHT; after the wrap-up (a prompt whose end has the wrap-up sentence) writes AFTER, and after
    the server's own close (LATE_FORCE_TEXT) FORCED."""
    AFTER = LATE + "</think>\n\n" + ThinkingEngine.ANSWER
    FORCED = ThinkingEngine.ANSWER
    END = "<|endoftext|>"

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        end = self.tok.decode(ids[-200:])
        if LATE_FORCE_TEXT.strip().partition("\n")[0] in end:
            text = self.FORCED
        else:
            text = self.AFTER if SENTENCE in end else self.THOUGHT + "</think>" + self.ANSWER
        for t in (self.tok.encode(text) + self.tok.encode(self.END, parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class LateClose(unittest.TestCase):
    family = "glm"            # GLM 5.3 Flash's own template (serve/fixtures/family_templates.json.gz)

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.svc, self.tok = service(self.family, Path(d.name))
        self.engine = self.svc.engine = AfterWrapEngine(self.tok)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
                return r.status, (json.loads(raw) if not body.get("stream") else raw)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def openai(self, **extra):
        return self.post("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "2+2?"}],
                                                  "max_tokens": 1200, "reasoning_budget_tokens": 20, **extra})

    def test_the_late_thinking_is_reasoning_and_the_answer_goes_on(self):
        code, b = self.openai()
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)
        self.assertTrue(msg["reasoning_content"].endswith(LATE), msg["reasoning_content"])
        self.assertNotIn("</think>", msg["content"] + msg["reasoning_content"])
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")

    def test_a_tool_call_after_the_late_close_is_made(self):
        self.engine.AFTER = (LATE + '</think>\n\n<tool_call>read<arg_key>path</arg_key><arg_value>a.txt</arg_value>'
                             '</tool_call>')
        self.engine.END = "<|observation|>"
        code, b = self.openai(tools=[TOOL])
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertTrue(msg["reasoning_content"].endswith(LATE), msg["reasoning_content"])
        self.assertFalse((msg.get("content") or "").strip(), msg.get("content"))
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls", b)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "read")

    def test_an_answer_without_a_late_close_is_unchanged(self):
        self.engine.AFTER = ThinkingEngine.ANSWER
        code, b = self.openai()
        self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")

    def test_a_repeated_wrap_up_still_ends_the_reply(self):
        """6dfcee8e4's loop: the wrap-up sentence and </think> again and again until max_tokens."""
        self.engine.AFTER = (SENTENCE + "\n</think>\n\n") * 20
        code, b = self.openai()
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertLess(b["usage"]["completion_tokens"], 20 + 3 * len(REASONING_WRAP_UP) + 10)
        self.assertNotIn("</think>", b["choices"][0]["message"].get("content") or "")

    def test_a_second_close_after_the_late_one_ends_the_reply(self):
        self.engine.AFTER = LATE + "</think>\n\nmore thinking</think>\n\n" * 20
        code, b = self.openai()
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertLess(b["usage"]["completion_tokens"], 20 + len(REASONING_WRAP_UP) + len(LATE) + 60)

    def test_anthropic_stream_sends_thinking_before_the_text(self):
        code, raw = self.post("/v1/messages", {"model": "m", "max_tokens": 1200, "stream": True,
                                               "reasoning_budget_tokens": 20,
                                               "messages": [{"role": "user", "content": "2+2?"}]})
        self.assertEqual(code, 200)
        evs = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        kinds = [e["content_block"]["type"] for e in evs if e["type"] == "content_block_start"]
        self.assertEqual(kinds, ["thinking", "text"], kinds)
        thinking = "".join(e["delta"].get("thinking", "") for e in evs if e["type"] == "content_block_delta")
        text = "".join(e["delta"].get("text", "") for e in evs if e["type"] == "content_block_delta")
        self.assertTrue(thinking.endswith(LATE), thinking)
        self.assertEqual(text, ThinkingEngine.ANSWER)


CIRCLES = ["Hmm, wait, actually, I think I see the label at (128,192)? Hmm, no. Looking at the image, it appears to be X? Hmm, hmm.\n",
           "Hmm, actually, I think it might be X? Hmm, hmm. OK, decision: X? Actually, looking at the image, I think it is X?\n",
           "Hmm, hold on, actually, I think I see X? Hmm, no, wait. Looking at the image, the text at (128,192) reads X? Hmm.\n"]


class LateLoop(LateClose):
    """After a wrap-up GLM went on thinking in circles in the answer, with no </think>, to max_tokens (11,205 tokens of
    "Hmm, actually, I think it's 「ギリギリ…」?" on a picture): the held text is checked as the thinking is."""

    def setUp(self):
        super().setUp()
        self.engine.max_context = 200000

    def test_circles_after_the_wrap_up_go_out_as_reasoning_and_it_answers(self):
        self.engine.AFTER = "".join(CIRCLES[i % 3] for i in range(600))          # ~66,000 characters, no </think>
        code, b = self.openai(max_tokens=100000)
        self.assertEqual(code, 200, b)
        msg, c = b["choices"][0]["message"], b["choices"][0]
        self.assertEqual(c["finish_reason"], "stop")         # "length" made opencode continue into the loop
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)   # the server closed the thinking once for it
        self.assertIn("Looking at the image", msg["reasoning_content"])
        self.assertLess(b["usage"]["completion_tokens"], 20000)

    def test_a_long_answer_that_does_not_circle_is_sent_whole(self):
        self.engine.AFTER = "".join(f"Step {i}: multiply {i} by {i + 7} to get {i * (i + 7)}, then add {i % 13}.\n"
                                    for i in range(420))                           # ~25,000 characters, over LATE_HOLD_MAX
        code, b = self.openai(max_tokens=100000)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertEqual(b["choices"][0]["message"]["content"], self.engine.AFTER)

    def test_thinking_on_in_new_words_is_closed_once_and_answered(self):
        """The manga pages (2026-12-19): after the wrap-up GLM thought on in new words each time ("Actually, let me
        reconsider...", "Hmm!! Wait. What if...") with no </think>: the coverage never saw a loop, the hold went out
        as the answer at LATE_HOLD_MAX and the reply ran to "length"."""
        self.engine.AFTER = "".join(f"Hmm, wait, panel {i} might read {i * 7} or {i * 13}; actually let me look at "
                                    f"stroke {i % 9} again before line {i + 3}.\n" for i in range(800))
        code, b = self.openai(max_tokens=100000)
        self.assertEqual(code, 200, b)
        msg, c = b["choices"][0]["message"], b["choices"][0]
        self.assertEqual(c["finish_reason"], "stop")
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)
        self.assertIn("panel 3 might read 21", msg["reasoning_content"])
        self.assertNotIn("</think>", msg["content"] + msg["reasoning_content"])
        self.assertLess(b["usage"]["completion_tokens"], 20000)

    def test_thinking_on_after_the_close_too_ends_with_the_notice(self):
        self.engine.AFTER = self.engine.FORCED = "".join(CIRCLES[i % 3] for i in range(600))
        code, b = self.openai(max_tokens=100000)
        self.assertEqual(code, 200, b)
        msg, c = b["choices"][0]["message"], b["choices"][0]
        self.assertEqual(c["finish_reason"], "stop")
        self.assertTrue(msg["content"].startswith("[PolyStrata: the model kept going in circles"), msg["content"])
        self.assertLess(b["usage"]["completion_tokens"], 40000)

    def thinking_on(self, word):
        return "".join(f"Hmm, wait, {word} {i} might read {i * 7} or {i * 13}; actually let me look at stroke "
                       f"{i % 9} again before line {i + 3}.\n" for i in range(800))

    def test_thinking_on_in_new_words_after_the_close_too_ends_with_the_notice(self):
        """The same pages after the first fix: the server's close was not heeded either (3 of 4 replies)."""
        self.engine.AFTER, self.engine.FORCED = self.thinking_on("panel"), self.thinking_on("bubble")
        code, b = self.openai(max_tokens=100000)
        self.assertEqual(code, 200, b)
        msg, c = b["choices"][0]["message"], b["choices"][0]
        self.assertEqual(c["finish_reason"], "stop")
        self.assertTrue(msg["content"].startswith("[PolyStrata: the model kept going in circles"), msg["content"])
        self.assertIn("panel 3 might", msg["reasoning_content"])
        self.assertIn("bubble 3 might", msg["reasoning_content"])
        self.assertLess(b["usage"]["completion_tokens"], 8000)

    def test_max_tokens_while_thinking_on_after_the_close_ends_with_the_notice(self):
        self.engine.AFTER, self.engine.FORCED = self.thinking_on("panel"), self.thinking_on("bubble")
        code, b = self.openai(max_tokens=3000)
        msg, c = b["choices"][0]["message"], b["choices"][0]
        self.assertEqual(c["finish_reason"], "stop")          # not "length": opencode would continue into it
        self.assertTrue(msg["content"].startswith("[PolyStrata: the model kept going in circles"), msg["content"])
        self.assertIn("bubble 3 might", msg["reasoning_content"])

    def test_an_answer_after_the_close_that_reaches_max_tokens_is_still_the_answer(self):
        self.engine.AFTER = self.thinking_on("panel")
        self.engine.FORCED = "".join(f"Step {i}: multiply {i} by {i + 7}.\n" for i in range(800))
        code, b = self.openai(max_tokens=3000)
        msg, c = b["choices"][0]["message"], b["choices"][0]
        self.assertEqual(c["finish_reason"], "length")
        self.assertTrue(msg["content"].startswith("Step 0: multiply 0 by 7."), msg["content"][:80])

    test_the_late_thinking_is_reasoning_and_the_answer_goes_on = None
    test_a_tool_call_after_the_late_close_is_made = None
    test_an_answer_without_a_late_close_is_unchanged = None
    test_a_repeated_wrap_up_still_ends_the_reply = None
    test_a_second_close_after_the_late_one_ends_the_reply = None
    test_anthropic_stream_sends_thinking_before_the_text = None


class OtherModelsAsBefore(LateClose):
    """Not GLM (Qwen 3.6's template): no holding; the closing tag in the answer ends the reply as 6dfcee8e4 does."""
    family = "qwen36"

    def setUp(self):
        super().setUp()
        self.engine.END = "<|im_end|>"

    def test_the_late_thinking_is_reasoning_and_the_answer_goes_on(self):
        code, b = self.openai()
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertNotIn(ThinkingEngine.ANSWER, b["choices"][0]["message"].get("content") or "")

    test_a_tool_call_after_the_late_close_is_made = None
    test_a_second_close_after_the_late_one_ends_the_reply = None
    test_anthropic_stream_sends_thinking_before_the_text = None


if __name__ == "__main__":
    unittest.main()

"""An answer stuck in a short cycle of several tokens (GLM 5.3 Flash: 「ビリ」「ビリ」... to max_tokens) ends early as "stop" with
a notice ("length" made agents ask for more of it); a long answer that only repeats a little goes on.

    python -m unittest serve.test_answer_loop
"""
import json
import unittest
import urllib.request

from serve.frontend import ChatTemplate
from serve.server import LOOP_TAIL_CHARS, Service, serve
from serve.test_server import ROOT, ByteTokenizer, ThinkingEngine


class LoopEngine(ThinkingEngine):
    THOUGHT = "Short thought."

    def __init__(self, tok):
        super().__init__(tok)
        self.max_context = 120000            # the byte tokenizer makes every character a token


class AnswerLoop(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = LoopEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self, max_tokens=60000):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps({
            "model": "m", "max_tokens": max_tokens, "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def test_a_cycle_of_several_tokens_ends_the_answer(self):
        self.engine.ANSWER = "答えは：" + "「ビリ」" * 5000        # 12 bytes (tokens here) a cycle, 60,000 in all
        b = self.chat()
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertTrue(b["choices"][0]["message"]["content"].endswith("and was stopped.]"))
        self.assertLess(b["usage"]["completion_tokens"], 3 * LOOP_TAIL_CHARS + 200)
        self.assertTrue(b["choices"][0]["message"]["content"].startswith("答えは：「ビリ」"))

    def test_a_long_answer_that_does_not_cycle_goes_on(self):
        self.engine.ANSWER = "".join(f"Line {i}: the value is {i * i}.\n" for i in range(800))
        b = self.chat()
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertEqual(b["choices"][0]["message"]["content"], self.engine.ANSWER)

    def test_a_short_repeat_under_the_window_goes_on(self):
        self.engine.ANSWER = "Done. " + "ha" * 300 + " The end."
        b = self.chat()
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertEqual(b["choices"][0]["message"]["content"], self.engine.ANSWER)

    def test_off_with_repeat_stop_tokens_zero(self):
        self.svc.repeat_stop_tokens = 0
        self.engine.ANSWER = "「ビリ」" * 1000
        b = self.chat(max_tokens=20000)
        self.assertEqual(b["choices"][0]["message"]["content"], self.engine.ANSWER)


if __name__ == "__main__":
    unittest.main()

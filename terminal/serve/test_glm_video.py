"""GLM-5.3 Flash video input: frame sampling and sizing (serve/glm_video.py, ported from vLLM / transformers), the
video_url part, and the prompt a video becomes (<|video|> -> frame pairs with their timestamps)."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import glm_video  # noqa: E402
from serve.frontend import ChatTemplate, _parts_of, videos_of  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402

GLM_TEMPLATE = (
    "{%- macro emit_image() -%}<|begin_of_image|><|image|><|end_of_image|>{%- endmacro -%}"
    "{%- macro emit_video() -%}<|begin_of_video|><|video|><|end_of_video|>{%- endmacro -%}"
    "{%- for m in messages -%}<|{{ m.role }}|>"
    "{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for item in m.content -%}"
    "{%- if item.type == 'text' -%}{{ item.text }}"
    "{%- elif item.type in ['image', 'image_url'] -%}{{- emit_image() -}}"
    "{%- elif item.type in ['video', 'video_url'] -%}{{- emit_video() -}}"
    "{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}<|assistant|>")


class GlmTokenizer(ByteTokenizer):
    SPECIALS = ["<|user|>", "<|assistant|>", "<|endoftext|>", "<|begin_of_image|>", "<|image|>", "<|end_of_image|>",
                "<|begin_of_video|>", "<|video|>", "<|end_of_video|>", "<|observation|>"]
    pre = "glm5"


class Sampling(unittest.TestCase):
    def test_one_pair_a_second_by_default(self):
        idx = glm_video.sample_frame_indices(300, 30.0, 10.0)
        self.assertEqual(len(idx), 20)
        self.assertEqual(idx[0], 0)
        self.assertEqual(glm_video.pair_timestamps(idx, 30.0), [float(s) for s in range(10)])

    def test_even_and_capped(self):
        idx = glm_video.sample_frame_indices(301, 30.0, 0, target_fps=1.0)        # duration from the frame count
        self.assertEqual(len(idx) % 2, 0)
        self.assertEqual(len(glm_video.sample_frame_indices(30 * 600, 30.0, 600.0, max_frame_count=64)), 64)

    def test_short_clip(self):
        idx = glm_video.sample_frame_indices(3, 30.0, 0.1)
        self.assertEqual(idx, [0, 0])                     # one pair from a clip shorter than a sample interval

    def test_canvas_shares_the_budget(self):
        h, w = glm_video.smart_resize(20, 360, 640, max_pixels=16384)
        self.assertEqual((h % 28, w % 28), (0, 0))
        self.assertEqual((h, w), (364, 644))             # fits: aligned up, padded, not upscaled
        h, w = glm_video.smart_resize(200, 1080, 1920, max_pixels=16384)
        self.assertLessEqual(100 * (h // 28) * (w // 28), 16384)
        self.assertEqual(glm_video.content_size(20, 360, 640, 364, 644), (360, 640))

    def test_prepare_a_real_video(self):
        try:
            import av
            import numpy as np
        except ImportError:
            self.skipTest("PyAV is not installed")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.mp4"
            c = av.open(str(path), "w")
            s = c.add_stream("libx264", rate=10)
            s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = 128, 96, "yuv420p"
            for i in range(30):
                a = np.full((96, 128, 3), i * 8, np.uint8)
                for p in s.encode(av.VideoFrame.from_ndarray(a, format="rgb24")):
                    c.mux(p)
            for p in s.encode():
                c.mux(p)
            c.close()
            v = glm_video.prepare(path.read_bytes())
        self.assertEqual((v.width, v.height, v.n_frames), (140, 112, 6))
        self.assertEqual(v.timestamps, [0.0, 1.0, 2.0])
        self.assertEqual(len(v.raw), 6 * 140 * 112 * 3)
        self.assertEqual(v.raw[3 * (140 * 111 + 139):][:3], b"\0\0\0")        # the padding is black


class Parts(unittest.TestCase):
    def test_video_url_part(self):
        items = _parts_of([{"type": "text", "text": "what happens?"},
                           {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA", "fps": 1}}])
        self.assertEqual(items[1], {"type": "video", "source": "data:video/mp4;base64,AAAA", "fps": 1})
        self.assertEqual(videos_of([{"role": "user", "content": items}]), [items[1]])


class Prompt(unittest.TestCase):
    class FakeVision:
        def __init__(self, d):
            self.dir = Path(d)

        def encode(self, source):
            p = self.dir / "0123456789abcdef0123456789abcdef.sve"
            p.write_bytes(b"img")
            return p, 4

        def video_cached(self, data, item):
            return True

        def encode_video(self, data, item, keep=()):
            p = self.dir / "vfedcba9876543210fedcba987654321.sve"
            p.write_bytes(b"vid")
            return p, 6, [0.0, 1.0, 2.0], 2, ["a" * 16, "b" * 16, "c" * 16]

    def test_video_becomes_frame_pairs_in_prompt_order(self):
        tok = GlmTokenizer()
        with tempfile.TemporaryDirectory() as d:
            tpl = Path(d) / "glm.jinja"
            tpl.write_text(GLM_TEMPLATE)
            svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(tpl), vision=self.FakeVision(d))
            msgs = [{"role": "user", "content": [
                {"type": "video", "source": "data:video/mp4;base64,AAAA"}, {"type": "text", "text": "and"},
                {"type": "image", "source": "x.png"}]}]
            ids, _, _ = svc.prepare(msgs, None, {})
            text = tok.decode(ids)
            pair = "<|begin_of_image|>" + "<|image|>" * 2 + "<|end_of_image|>"
            self.assertIn("<|begin_of_video|>" + pair + "0.0 seconds" + pair + "1.0 seconds" + pair + "2.0 seconds"
                          "<|end_of_video|>and<|begin_of_image|>" + "<|image|>" * 4 + "<|end_of_image|>", text)
            self.assertNotIn("<|video|>", text)
            self.assertEqual(svc.embeddings.keys, ["a" * 16, "b" * 16, "c" * 16, "0123456789abcdef"])
            self.assertEqual(Path(svc.embeddings.path).read_bytes(), b"vidimg")     # records in prompt order
            Path(svc.embeddings.path).unlink(missing_ok=True)

    def test_other_models_refuse_videos(self):
        tok = ByteTokenizer()
        with tempfile.TemporaryDirectory() as d:
            svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=self.FakeVision(d))
            msgs = [{"role": "user", "content": [{"type": "video", "source": "v.mp4"}, {"type": "text", "text": "?"}]}]
            with self.assertRaisesRegex(ValueError, "does not read videos"):
                svc.prepare(msgs, None, {})


if __name__ == "__main__":
    unittest.main()

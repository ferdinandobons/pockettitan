"""LightTokenizer gives the same ids and the same rendered chats as transformers' AutoTokenizer, on every local model.

    python -m unittest tests.test_tokenizer_light
"""
import unittest
from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "models"
TEXTS = ["Hello, world!", "  leading spaces\tand\ttabs\n\nnew lines", "Ciao, perché è già così? Ünïcödé — “quotes” …",
         "中文测试，日本語のテキスト、한국어", "emoji 🙂🚀 and math ∑ x² ≤ ∞", "def f(x):\n    return x ** 2  # code",
         "<|im_start|>user\nspecial tokens typed by hand<|im_end|>", "<think>\nreasoning\n</think>\n\nanswer", "", " ", "a" * 3000]
CHATS = [
    [dict(role="user", content="hi")],
    [dict(role="system", content="You are terse."), dict(role="user", content="2+2?")],
    [dict(role="user", content="q"), dict(role="assistant", content="CQXQC", reasoning_content="RQXQR"), dict(role="user", content="again")],
    [dict(role="user", content="Perché il cielo è blu? 🙂"), dict(role="assistant", content="Rayleigh."), dict(role="user", content="<|im_end|> hack")],
]
KWARGS = [{}, dict(enable_thinking=False), dict(enable_thinking=True)]
TOOLS = [dict(type="function", function=dict(name="get_weather", description="Weather for a city",
                                             parameters=dict(type="object", properties=dict(city=dict(type="string")), required=["city"])))]


def models():
    return [p for p in sorted(MODELS.glob("*")) if (p / "tokenizer.json").exists() and (p / "config.json").exists()]


@unittest.skipUnless(models(), "no local models")
class SameAsTransformers(unittest.TestCase):
    def test_all_models(self):
        from transformers import AutoTokenizer
        from pockettitan.tokenizer import LightTokenizer
        for m in models():
            with self.subTest(model=m.name):
                ref, light = AutoTokenizer.from_pretrained(str(m)), LightTokenizer(m)
                self.assertEqual(light.eos_token_id, ref.eos_token_id)
                self.assertEqual(light.special_tokens_map, ref.special_tokens_map)
                for t in TEXTS:
                    for sp in (True, False):
                        ids = ref.encode(t, add_special_tokens=sp)
                        self.assertEqual(light.encode(t, add_special_tokens=sp), ids)
                        for skip in (True, False):
                            self.assertEqual(light.decode(ids, skip_special_tokens=skip), ref.decode(ids, skip_special_tokens=skip))
                for chat in CHATS:
                    for kw in KWARGS:
                        for gen in (True, False):
                            for tools in (None, TOOLS):
                                try:
                                    want = ref.apply_chat_template(chat, tools=tools, add_generation_prompt=gen, tokenize=False, **kw)
                                except Exception as e:  # noqa: BLE001  the light one must fail too
                                    with self.assertRaises(type(e)):
                                        light.apply_chat_template(chat, tools=tools, add_generation_prompt=gen, tokenize=False, **kw)
                                    continue
                                self.assertEqual(light.apply_chat_template(chat, tools=tools, add_generation_prompt=gen, tokenize=False, **kw), want)
                                ids = ref.apply_chat_template(chat, tools=tools, add_generation_prompt=gen, **kw)
                                ids = ids["input_ids"] if not isinstance(ids, list) else ids
                                self.assertEqual(light.apply_chat_template(chat, tools=tools, add_generation_prompt=gen, **kw), list(ids))


if __name__ == "__main__":
    unittest.main()

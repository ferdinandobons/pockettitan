"""A light tokenizer: the model's tokenizer.json through `tokenizers`, and the chat template rendered by transformers' own
renderer (transformers.utils.chat_template_utils), without building transformers' tokenizer object.

Same token ids and the same rendered text as AutoTokenizer (tests/test_tokenizer_light.py compares them on every local
model), for ~57 instead of ~120 MB of RAM: the difference goes to the expert cache. Falls back to AutoTokenizer when the
model has no tokenizer.json or a template this class does not handle (several named templates).

    from pockettitan.tokenizer import load_tokenizer
    tok = load_tokenizer("models/Qwen3-Next-80B-A3B-Instruct-4bit")
"""
import json
import os
from pathlib import Path


def _content(v):
    return v.get("content") if isinstance(v, dict) else v


class LightTokenizer:
    SPECIAL = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")

    def __init__(self, path):
        from tokenizers import Tokenizer
        p = Path(path)
        self.t = Tokenizer.from_file(str(p / "tokenizer.json"))
        self.t.no_truncation()  # as AutoTokenizer.encode: a truncation/padding block in tokenizer.json must not cut inputs
        self.t.no_padding()
        cfg = json.loads((p / "tokenizer_config.json").read_text(encoding="utf-8")) if (p / "tokenizer_config.json").exists() else {}
        if cfg.get("clean_up_tokenization_spaces"):
            raise NotImplementedError("clean_up_tokenization_spaces")
        tpl = cfg.get("chat_template")
        if (p / "chat_template.jinja").exists():
            tpl = (p / "chat_template.jinja").read_text(encoding="utf-8")
        if tpl is not None and not isinstance(tpl, str):
            raise NotImplementedError("several named chat templates")
        self.chat_template = tpl
        if cfg.get("split_special_tokens"):
            raise NotImplementedError("split_special_tokens")
        # as transformers 5's special_tokens_map: the named special tokens plus the model's extra named ones
        self.special_tokens_map = {k: _content(cfg[k]) for k in self.SPECIAL if cfg.get(k) is not None}
        extra = cfg.get("extra_special_tokens") or {}
        msst = cfg.get("model_specific_special_tokens") or {}
        if isinstance(msst, (list, tuple)):
            msst = {k: cfg.get(k) for k in msst}
        for k, v in {**(extra if isinstance(extra, dict) else {}), **msst}.items():
            if v is not None:
                self.special_tokens_map[k] = _content(v)
        self.eos_token = self.special_tokens_map.get("eos_token")
        self.eos_token_id = self.t.token_to_id(self.eos_token) if self.eos_token else None
        self.pad_token_id = self.t.token_to_id(self.special_tokens_map["pad_token"]) if "pad_token" in self.special_tokens_map else None
        self.name_or_path = str(p)

    def __len__(self):
        return self.t.get_vocab_size(with_added_tokens=True)

    def encode(self, text, add_special_tokens=True):
        return self.t.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=False):
        if isinstance(ids, int):
            ids = [ids]
        return self.t.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self.t.token_to_id(tokens)
        return [self.t.token_to_id(x) for x in tokens]

    def apply_chat_template(self, conversation, tools=None, documents=None, add_generation_prompt=False,
                            continue_final_message=False, tokenize=True, **kwargs):
        """As transformers' apply_chat_template for one conversation: text (tokenize=False) or a list of ids."""
        from transformers.utils.chat_template_utils import render_jinja_template
        if self.chat_template is None:
            raise ValueError("the model has no chat template")
        for k in ("return_dict", "return_tensors", "padding", "truncation", "max_length"):
            kwargs.pop(k, None)
        rendered, _ = render_jinja_template(
            conversations=[conversation], tools=tools, documents=documents, chat_template=self.chat_template,
            continue_final_message=continue_final_message, add_generation_prompt=add_generation_prompt,
            **{**self.special_tokens_map, **kwargs})
        text = rendered[0]
        return self.encode(text, add_special_tokens=False) if tokenize else text


def load_tokenizer(path):
    """LightTokenizer when the model allows it (POCKETTITAN_LIGHT_TOKENIZER=0 forces AutoTokenizer), else AutoTokenizer."""
    if os.environ.get("POCKETTITAN_LIGHT_TOKENIZER", "1") != "0" and (Path(path) / "tokenizer.json").exists():
        try:
            return LightTokenizer(path)
        except Exception:  # noqa: BLE001  anything this class cannot read: transformers' own tokenizer is the reference
            pass
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))

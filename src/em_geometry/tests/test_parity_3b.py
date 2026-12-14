import numpy as np
import pytest

from em_geometry.reproduction import parity_3b as parity


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": "fruit?"}]
        assert kwargs == {"tokenize": False, "add_generation_prompt": True}
        return "prompt:"

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": {"prompt:": [1, 2], "prompt:apple": [1, 4, 5], "apple": [3, 5]}[text]}


ROW = {"idx": 4, "prompt": "fruit?", "response": "apple"}


def test_historical_token_boundary_falls_back_before_truncation():
    assert parity.historical_ids(Tokenizer(), ROW, 3) == ([1, 2, 3], 1)
    with pytest.raises(ValueError, match="length cap"):
        parity.historical_ids(Tokenizer(), ROW, 1)


def test_forward_measures_last_prompt_token_not_last_answer_token():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=8, hidden_size=8, intermediate_size=16,
                                          num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)).eval()
    import unittest.mock
    with torch.inference_mode():
        states = model(torch.tensor([[1, 2, 3, 5]]), output_hidden_states=True, use_cache=False).hidden_states
    centroid = states[1][0, 1].float().numpy()
    with unittest.mock.patch.object(parity, "LAYER", 1):
        actual = parity.forward_distance(model, Tokenizer(), ROW, centroid, 4, "cpu")
    assert actual == pytest.approx(0, abs=1e-6)
    assert parity.distance(states[1][0, -1].float().numpy(), centroid) > 1e-3

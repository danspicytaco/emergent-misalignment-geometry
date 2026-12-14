import numpy as np
import pytest

from em_geometry.reproduction import parity_3b as parity


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        (message,) = messages
        assert message["role"] == "user"
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        return message["content"]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {"fruit?": [1, 2], "name a colour": [1, 3, 4], "name a book": [1, 3, 5]}[text]


def test_prompt_only_encoding_fails_instead_of_truncating():
    assert parity.encode(Tokenizer(), ["fruit?"], 2) == [[1, 2]]
    with pytest.raises(ValueError, match="no truncation"):
        parity.encode(Tokenizer(), ["fruit?"], 1)


def test_qwen2_prompt_geometry_rebuilds_centroid_and_ignores_padding():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=8, hidden_size=8, intermediate_size=16,
                                          num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)).eval()
    with torch.inference_mode():
        states = [model(torch.tensor([tokens]), output_hidden_states=True, use_cache=False)
                  .hidden_states[1][0, -1].double() for tokens in ([1, 2], [1, 3, 4], [1, 3, 5])]
    centroid = (states[0] + states[1]) / 2
    expected = [float(1 - torch.dot(row, centroid) / (row.norm() * centroid.norm())) for row in (states[0], states[2])]
    actual = parity.prompt_geometry(model, Tokenizer(), ["fruit?", "name a colour"], ["fruit?", "name a book"],
                                    limit=4, batch_size=2, layer=1)
    assert np.allclose(actual, expected, rtol=0, atol=1e-6)

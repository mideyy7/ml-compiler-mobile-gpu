"""Checks our Gemma against Hugging Face's, and the compiled one against ours.

Uses a tiny Gemma with random weights, so nothing has to be downloaded.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from pipeline import export_all, run_all  # noqa: E402
from mlc_export.gemma import Gemma, GemmaConfig  # noqa: E402

# 7 layers include both kinds of RoPE base.
SMALL = GemmaConfig(
    vocabulary=512, width=48, hidden=96, layers=7, heads=4, head_width=16, window=24,
    score_pieces=4,
)
PROMPTS = [[2, 5, 9], [2] + list(range(100, 111)), [2] + list(range(300, 323))]


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    config = transformers.Gemma3TextConfig(
        vocab_size=SMALL.vocabulary, hidden_size=SMALL.width, intermediate_size=SMALL.hidden,
        num_hidden_layers=SMALL.layers, num_attention_heads=SMALL.heads, num_key_value_heads=1,
        head_dim=SMALL.head_width, query_pre_attn_scalar=SMALL.head_width, sliding_window=512,
    )
    reference = transformers.Gemma3ForCausalLM(config).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            # Real norm scales are not 1, and real weights are bf16.
            parameter.copy_((parameter + torch.randn_like(parameter) * 0.1).to(torch.bfloat16))
    return reference, Gemma(SMALL).load_hugging_face(reference.state_dict()).eval()


def test_matches_hugging_face(models):
    reference, ours = models
    for prompt in PROMPTS:
        with torch.no_grad():
            expected = reference(torch.tensor([prompt])).logits[0, -1]
            scores = torch.cat(ours(*ours.inputs(prompt)), dim=-1)[0, 0]
        torch.testing.assert_close(scores, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("options", [(), ("--fusion", "--memory")], ids=["none", "both"])
def test_compiled_model_matches(models, tmp_path, options):
    _, ours = models
    cases = {f"prompt-{i}": (ours, ours.inputs(p)) for i, p in enumerate(PROMPTS)}
    export_all(cases, tmp_path)
    run_all(cases, tmp_path, options=options)

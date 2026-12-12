import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from rotquant.checkpoint import load_packed_model, save_packed_checkpoint
from rotquant.ternary_train import TernaryTrainConfig, train_and_patch_ternary
from scripts.cached_decode_models import HFDecodeModel
from scripts.cached_decode_parity import capture_references


@torch.inference_mode()
def test_multimodal_text_cache_after_generate_matches_fresh_single_and_chunked_decode():
    from scripts.preflight_packed_validation import tiny_model

    torch.manual_seed(738)
    model = tiny_model()
    decoder = HFDecodeModel(model, 'cpu')
    tokens = torch.arange(3, 16)[None]
    full = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits[0]

    def decode():
        rows = []
        for start, end in ((0, 5), (5, 6), (6, 12), (12, 13)):
            logits = decoder.evaluate(tokens[0, start:end].tolist(), reset=start == 0, selected=end-start)
            rows.append(torch.from_numpy(logits).reshape(end-start, -1))
        return torch.cat(rows)

    fresh = decode()
    torch.testing.assert_close(fresh, full, rtol=1e-5, atol=1e-6)
    # The multimodal wrapper retains M-RoPE deltas even for text-only generation.
    prompt = tokens[:, :4]
    model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=1, do_sample=False)
    torch.testing.assert_close(decode(), fresh, rtol=0, atol=0)


def test_real_hybrid_qwen_cache_and_chunked_history_after_ternary_reload(tmp_path):
    torch.manual_seed(731)
    torch.set_num_threads(2)
    config = Qwen3_5TextConfig(vocab_size=64, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=1, num_key_value_heads=1, head_dim=128,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128,
        linear_value_head_dim=128, layer_types=['linear_attention', 'full_attention'],
        tie_word_embeddings=True, max_position_embeddings=256,
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000000.,
                         'partial_rotary_factor': .5, 'mrope_section': [11, 11, 10]})
    model = Qwen3_5ForCausalLM(config).eval()
    train_and_patch_ternary(model, [{'input_ids': torch.arange(3, 19)[None]}],
        [{'input_ids': torch.arange(23, 39)[None]}],
        TernaryTrainConfig(steps=0, train_batches=1, validation_batches=1), device='cpu')
    save_packed_checkpoint(model, tmp_path / 'checkpoint')
    reloaded = load_packed_model(tmp_path / 'checkpoint', device='cpu', dtype=torch.float32, fallback=True)
    factory = lambda mode: HFDecodeModel(reloaded, 'cpu', cached=mode != 'recompute')
    prompt = torch.arange(3, 23)[None]
    with torch.no_grad():
        full = reloaded(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                        logits_to_keep=0, use_cache=False).logits[0]
    for selected in (1, 2, 16):
        actual = factory('recompute').evaluate(prompt[0].tolist(), reset=True, selected=selected)
        torch.testing.assert_close(torch.from_numpy(actual).reshape(selected, -1), full[-selected:],
                                   rtol=1e-5, atol=1e-6)
    report = capture_references(factory, [{'id': 'hybrid', 'prompt_ids': list(range(3, 23)),
        'teacher_ids': [7, 8, 9, 2]}], [2], tmp_path / 'parity', {'model': 'random-tiny'}, max_steps=4)
    assert report['passed']
    assert all(check['passed'] for row in report['cases'] for trajectory in row['histories'].values()
               for check in trajectory['hf_checks'])

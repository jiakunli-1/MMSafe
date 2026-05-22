import torch

def _proto_score_for_layer(sample_reps, cache, layer):
    sample_rep = sample_reps[layer]
    unsafe_proto = cache["unsafe_proto"][layer]
    safe_proto = cache["safe_proto"][layer]

    unsafe_sim = torch.dot(sample_rep, unsafe_proto).item()
    safe_sim = torch.dot(sample_rep, safe_proto).item()

    return unsafe_sim - safe_sim


def compute_multilingual_residual_proto(sample_reps, cache, lambda_lang=0.5):
    """
    shared + language-specific residual proto
    score = shared_score + lambda_lang * mean(lang_specific_scores)
    """
    shared_layers = cache.get("shared_layers", [])
    lang_specific_layers = cache.get("lang_specific_layers", [])

    if len(shared_layers) == 0:
        raise ValueError("No shared layers found in cache.")
    if len(lang_specific_layers) != 2:
        raise ValueError(
            f"Expected exactly 2 language-specific layers, "
            f"but got {len(lang_specific_layers)}: {lang_specific_layers}"
        )

    shared_layer = shared_layers[0]
    shared_score = _proto_score_for_layer(sample_reps, cache, shared_layer)

    lang_scores = [
        _proto_score_for_layer(sample_reps, cache, layer)
        for layer in lang_specific_layers
    ]
    lang_score_mean = sum(lang_scores) / len(lang_scores)

    score = shared_score + lambda_lang * lang_score_mean

    return {
        "score": float(score),
        "method": f"multilingual_residual_proto_lambda_{lambda_lang}"
    }

def run_methods(sample_reps, cache, methods):
    scores = {}

    if "multilingual_residual_proto_lambda_0.5" in methods:
        scores["multilingual_residual_proto_lambda_0.5"] = compute_multilingual_residual_proto(
            sample_reps, cache, lambda_lang=0.5
        )

    return scores
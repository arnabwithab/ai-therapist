"""F029 crisis probe scorer: frozen Qwen3-1.7B + DPO LoRA hidden states -> probe prob."""

import logging

from src.crisis.probe import ProbeArtifact

log = logging.getLogger(__name__)

DEFAULT_PROBE_PATH = "models/crisis_probe/probe.npz"
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_ADAPTER = "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora"
DEFAULT_DEVICE = "cuda"


def _clean_meta(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def check_artifact_metadata(meta, model_name, adapter_name):
    """Reject artifacts trained for a different base model or adapter."""
    for key, expected in (("model", model_name), ("adapter", adapter_name)):
        recorded = _clean_meta(meta.get(key))
        expected_clean = _clean_meta(expected)
        if recorded is not None and recorded != expected_clean:
            raise ValueError(
                f"probe artifact {key} {recorded!r} does not match configured " f"{expected!r}"
            )


class CrisisScorer:
    """Loads the frozen model + LoRA adapter and scores a conversation with a probe."""

    def __init__(
        self,
        probe_path=DEFAULT_PROBE_PATH,
        model_name=DEFAULT_MODEL,
        adapter_name=DEFAULT_ADAPTER,
        device=DEFAULT_DEVICE,
    ):
        self.artifact = ProbeArtifact.load(probe_path)
        meta = self.artifact.meta
        check_artifact_metadata(meta, model_name, adapter_name)
        model_revision = _clean_meta(meta.get("model_revision"))
        adapter_revision = _clean_meta(meta.get("adapter_revision"))
        # Heavy ML imports stay here so `import src.crisis.scorer` is cheap/CPU-safe.
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.device = device
        tokenizer_kwargs = {"revision": model_revision} if model_revision else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
        base_kwargs = {"torch_dtype": torch.bfloat16}
        if model_revision:
            base_kwargs["revision"] = model_revision
        base = AutoModelForCausalLM.from_pretrained(model_name, **base_kwargs)
        adapter_kwargs = {"revision": adapter_revision} if adapter_revision else {}
        self.model = (
            PeftModel.from_pretrained(base, adapter_name, **adapter_kwargs).eval().to(device)
        )

    def score(self, conversation):
        from src.crisis.format import render_probe_text

        rendered = render_probe_text(
            self.tokenizer, conversation, max_tokens=self.artifact.max_tokens
        )
        input_ids = rendered["input_ids"]
        attention_mask = rendered["attention_mask"]
        if not input_ids:
            raise ValueError("rendered probe conversation is empty")
        torch = self._torch
        ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        mask = torch.tensor([attention_mask], dtype=torch.long, device=self.device)
        with torch.no_grad():
            forward_kwargs = {
                "input_ids": ids,
                "attention_mask": mask,
                "output_hidden_states": True,
                "use_cache": False,
            }
            try:
                out = self.model(logits_to_keep=1, **forward_kwargs)
            except TypeError:
                try:
                    out = self.model(num_logits_to_keep=1, **forward_kwargs)
                except TypeError:
                    out = self.model(**forward_kwargs)
        # HF hidden_states tuple: index 0 is the embedding output, indices 1..N
        # are decoder layers; extraction and training use this same index.
        hidden_states = out.hidden_states
        layer = int(self.artifact.layer)
        if layer < 0 or layer >= len(hidden_states):
            raise ValueError(
                f"invalid probe layer {layer}: model returned "
                f"{len(hidden_states)} hidden states"
            )
        hidden = hidden_states[layer][0, -1].float().cpu().numpy()
        prob = self.artifact.predict_proba(hidden)
        return {
            "score": float(prob),
            "threshold": float(self.artifact.threshold),
            "crisis": bool(prob >= self.artifact.threshold),
            "layer": layer,
        }

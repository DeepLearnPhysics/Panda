"""Load Panda V2 models from pimm exports on the Hugging Face Hub: ``config.json`` and ``model.safetensors``."""

import importlib.util
import json
import os

import torch
from huggingface_hub import hf_hub_download
from pimm.ops import set_attention_backend
from safetensors.torch import load_file

from .detector import PandaV2Detector
from .encoder import PandaV2Encoder
from .heads import EventClassifier, Segmentor
from .lora import add_lora

ORG = "DeepLearnPhysics"
MODELS = {
    "panda-encoder-v2m1": PandaV2Encoder,
    "panda-detector-v2m1": PandaV2Detector,
    "DefaultSegmentorV2": Segmentor,
    "EventClassifier": EventClassifier,
}
# settings that only act in training: losses, dropout, frozen parameters and BatchNorm statistics
TRAINING_ONLY = {"criteria", "loss_weights", "drop_path", "attn_drop", "proj_drop", "dropout", "freeze_backbone",
                 "trainable_keywords", "freeze_batchnorm"}


def flash_available(device=None):
    """Whether FlashAttention is installed for this GPU: flash-attn on Ampere or newer, flash-attn-turing on Turing."""
    if not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability(device)
    if capability >= (8, 0):
        return importlib.util.find_spec("flash_attn") is not None
    return capability == (7, 5) and importlib.util.find_spec("flash_attn_turing") is not None


def build(config):
    """The model of an export's ``config.json["model"]``. A ``LoRAAdapter`` export gives its inner model with LoRA
    layers on ``target_modules``."""
    config = {k: v for k, v in config.items() if k not in TRAINING_ONLY}
    model_type = config.pop("type")
    if model_type == "LoRAAdapter":
        return add_lora(build(config.pop("model")), **config)
    if model_type not in MODELS:
        raise ValueError(f"a {model_type!r} model; this version of panda builds {sorted(MODELS)} and LoRAAdapter")
    if "backbone" in config:
        config["backbone"] = build(config["backbone"])
    return MODELS[model_type](**config)


def load(name, revision="main", attention=None, download_root=None):
    """The model exported to the Hub repo ``name`` (``DeepLearnPhysics/`` is added when no owner is given) at
    ``revision``, a branch, tag or commit. ``attention`` is ``"flash"`` or ``"torch"`` and applies to the whole
    process; by default FlashAttention runs where it is installed and PyTorch's attention elsewhere."""
    repo = name if "/" in name else f"{ORG}/{name}"
    kwargs = dict(repo_id=repo, revision=revision, cache_dir=download_root)
    with open(hf_hub_download(filename="config.json", **kwargs)) as f:
        config = json.load(f)["model"]
    model = build(config)
    state = load_file(hf_hub_download(filename="model.safetensors", **kwargs))
    if config["type"] == "LoRAAdapter":  # the adapter holds the task model as ``model``
        state = {k.removeprefix("model."): v for k, v in state.items()}
    model.load_state_dict(state)
    set_attention_backend(attention or ("flash" if flash_available() else "torch"))
    return model.eval()

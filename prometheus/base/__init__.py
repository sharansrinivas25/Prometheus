"""The base transformer that adapters attach to.

Same architecture as my Gideon project (a GPT-style decoder written from
scratch), vendored here so this repository stands alone. LoRA is architecture
agnostic; all that matters below the adapter layer is that the model is a stack
of nn.Linear layers I control.
"""

from .checkpoint import load_checkpoint, save_checkpoint
from .config import GPTConfig, TrainConfig
from .data import CharDataset
from .generate import generate
from .model import GPT
from .tokenizer import CharTokenizer

__all__ = ["GPT", "GPTConfig", "TrainConfig", "CharTokenizer", "CharDataset",
           "load_checkpoint", "save_checkpoint", "generate"]

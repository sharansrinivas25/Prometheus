# Prometheus

My own implementation of LoRA, a cheap way to fine-tune a language model. Instead of retraining the whole model, you train a small add-on called an adapter.

I trained a small model on Shakespeare, then trained four adapters on top of it so it writes like Jane Austen, Sherlock Holmes, the King James Bible or Python code. You can switch between adapters instantly. I also measured how much the model forgets about Shakespeare while it learns each new style. Compared with normal fine-tuning, LoRA forgot about half as much.

## Installation

You need Python 3.10 or newer.

```bash
git clone https://github.com/sharansrinivas25/Prometheus.git
cd Prometheus
pip install -e ".[dev]"
```

## Running it

```bash
make test          # run the tests
make base          # train the base model (about 18 minutes on a CPU)
make experiments   # train the adapters and run the comparisons (about 37 minutes)
make figures       # draw the charts into docs/

prometheus compare "The "   # run the same prompt through every adapter
```

## Licence

MIT

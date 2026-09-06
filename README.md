# Prometheus

LoRA implemented from scratch, plus a server that hot-swaps adapters, plus a
benchmark for the thing nobody measures: how much the model *forgets* while it
learns.

The base model is a small GPT I pretrained on Shakespeare. Four adapters
specialise it onto Jane Austen, Sherlock Holmes, the King James Bible and Python
source code. Because the whole stack is mine, I could measure the trade-off
properly rather than quoting the paper.

[![tests](https://github.com/sharansrinivas25/prometheus/actions/workflows/tests.yml/badge.svg)](https://github.com/sharansrinivas25/prometheus/actions/workflows/tests.yml)

## Setup

```bash
pip install -e ".[dev]"

make test           # 39 tests, ~90s
make base           # pretrain the base model, ~18 min on CPU
make experiments    # all ablations, ~37 min
make figures
```

Once a base model and adapters exist:

```bash
$ prometheus compare "The "
```

## The same prompt through four adapters

Identical prompt, identical seed, identical base weights. Only the adapter
changes:

```
[base]      The soldies and music, appurity each more in the ceast of a pricheed,
            They hope since and so lovers and power forget. GARENCE: Metter I saw
            well. YORK

[austen]    The soly will I must be pluctuones, and you have come officered a
            breachter offer. But what she had promposed for her last not about it.

[sherlock]  The soldies a marry about upon here, and with the earther of the
            persuade, however swear the look saw of the brids of last the kingtly

[bible]     The said with I must be plucked up the land of the art of the LORD
            delives, and sins the children shall prince before leave Relab; they

[python]    The subs with else action help.conflictions: argumentster options|
            self.name|option_ple, arguments; the arguments' self.` ready subsequir
```

None of it is real English, which is what a 1.8M-parameter character model gets
you. But the *shapes* are unmistakable: the base writes play dialogue with
speaker labels, `bible` produces "the land of the LORD" and "the children shall",
and `python` emits `self.name`, `options|` and a colon-terminated line. Each of
those came from a 98 KB file layered onto identical frozen weights.

## What LoRA costs

The base model is 1,814,016 parameters. Adapters at various ranks:

| rank | trainable | % of model | adapter size |
|---:|---:|---:|---:|
| 1 | 12,288 | 0.67% | 48 KB |
| 2 | 24,576 | 1.34% | 96 KB |
| 4 | 49,152 | 2.64% | 192 KB |
| 8 | 98,304 | 5.14% | 384 KB |
| 16 | 196,608 | 9.78% | 768 KB |
| 32 | 393,216 | 17.81% | 1.5 MB |

The bigger saving is at training time. AdamW keeps two running averages per
trainable parameter plus a gradient, so the optimiser state is roughly
`3 x trainable x 4 bytes`. At rank 8 that is **1.2 MB instead of 21.8 MB**. On a
7B model this is the difference between fitting on one GPU and not.

## What it buys, and what it costs

400 steps on each domain, rank 8, identical schedule and seed for both methods.
"Learned" is the loss improvement on the new domain; "forgot" is the loss
*increase* back on Shakespeare.

![learning versus forgetting](docs/learn_vs_forget.png)

| domain | LoRA learned | LoRA forgot | full learned | full forgot |
|---|---:|---:|---:|---:|
| austen | +0.472 | +0.251 | +0.625 | +0.496 |
| sherlock | +0.448 | +0.234 | +0.556 | +0.462 |
| bible | +0.717 | +0.409 | +0.852 | +0.797 |
| python | +4.199 | +0.680 | +4.670 | +1.390 |

Full fine-tuning learns more on every single domain. It also forgets roughly
**twice as much** on every single domain. Same pattern four times out of four,
including on Python, where the shift is so large the base model starts at loss
5.77 and both methods improve by over 4.

![trade-off](docs/tradeoff.png)

Read that chart as "up and right is learning fast but damaging the model". Every
orange square sits above and right of its blue circle: full fine-tuning buys a
bit more capability with a lot more collateral damage.

Put as a ratio of learned to forgotten:

| domain | LoRA | full |
|---|---:|---:|
| austen | 1.88 | 1.26 |
| sherlock | 1.91 | 1.20 |
| bible | 1.75 | 1.07 |
| python | 6.17 | 3.36 |

LoRA is between 1.5x and 1.8x more efficient at this trade on every domain. That
is the actual argument for it, and it is separate from the memory argument.

## How much rank do you actually need?

![rank ablation](docs/rank_ablation.png)

| rank | austen | python |
|---:|---:|---:|
| 1 | +0.400 | +3.995 |
| 2 | +0.428 | +4.104 |
| 4 | +0.455 | +4.154 |
| 8 | +0.476 | +4.199 |
| 16 | +0.487 | +4.219 |
| 32 | +0.491 | +4.220 |

**Rank 1 already gets 81% of what rank 32 achieves** on Austen, and 95% on
Python, using a thirty-second of the parameters. Everything past rank 8 is
essentially flat: rank 16 to 32 buys +0.004 on Austen and +0.001 on Python for
double the adapter.

This is the low-rank hypothesis holding up. The update a domain shift needs
really does point in very few directions, and the default advice to reach for
rank 16 or 32 is buying almost nothing on a task like this.

Python needs slightly more rank than Austen before flattening, which is what you
would expect: it is a much bigger distribution shift.

## Which layers to adapt

Rank 8 on Austen, varying which `nn.Linear` layers get an adapter:

| target | trainable | loss |
|---|---:|---:|
| attention only (`qkv`, `proj`) | 67,584 | 1.501 |
| MLP only (`fc`) | 30,720 | 1.523 |
| attention + MLP | 98,304 | **1.460** |

Adapting both wins, but note the middle row: the MLP alone gets within 0.02 of
attention alone using **less than half the parameters**. The convention of
adapting only attention projections is not obviously the best value here.

## Merging, and the cost of not merging

An adapter can be folded into the frozen weight, `W' = W + BA * scale`, which
turns the whole thing back into an ordinary `Linear`.

```
max output difference after merging:  1.67e-06     (i.e. identical)
unmerged forward pass:                3.94 ms
merged forward pass:                  3.02 ms
```

So **an unmerged adapter costs 30% inference overhead** — it is two extra
matrix multiplies per layer, every forward pass. Merging removes that
completely and provably changes nothing about the output.

The catch is that a merged model serves exactly one adapter. That is the real
tension in LoRA serving: merge for speed, or stay unmerged to keep swapping.

## Serving many adapters

![serving memory](docs/serving_memory.png)

| tasks served | one model each | shared base + adapters |
|---:|---:|---:|
| 1 | 7.3 MB | 7.7 MB |
| 2 | 14.5 MB | 8.0 MB |
| 10 | 72.6 MB | 11.2 MB |
| 50 | 362.8 MB | 26.9 MB |

At one task LoRA is slightly *worse*, which is worth knowing: the adapter is
pure overhead if you only ever serve one thing. The saving is entirely about
serving many.

Swapping is a tensor copy, not a model load:

```
adapter swap:            0.48 ms
copying the full model:  6.30 ms       (13x slower)
```

`AdapterServer` keeps one base model with LoRA modules injected and swaps their
contents per request. Tests assert that swapping to an adapter changes the
output and swapping back to `base` restores it exactly.

## The bit that surprised me

Writing a test for gradient flow, I asserted every trainable parameter gets a
non-zero gradient. It failed. `lora_A` had a gradient of exactly zero.

The update is `scale * B @ (A x)`, so `dL/dA` is proportional to `B`. **B is
initialised to zero** (so the adapter starts as a no-op and training begins from
the pretrained model rather than a perturbation of it). Therefore on the very
first backward pass A receives precisely nothing. Only once the optimiser moves
B off zero does A begin to learn.

It is not a bug and the model trains fine, because B *does* get a gradient
immediately: `dL/dB` depends on A, which is randomly initialised. But it explains
why you cannot zero-initialise both, and it means a single gradient step is not
enough to check that an adapter is wired up correctly. That is now
`test_A_gets_no_gradient_on_the_very_first_step`.

## Running it against a real LLM

Everything above is a 1.8M-parameter model, which is what made it measurable.
`scripts/finetune_llama.py` runs the same protocol against Llama 3.2 using
HuggingFace PEFT, with the same learned-versus-forgotten measurement:

```bash
pip install -e ".[llm]"
huggingface-cli login
python scripts/finetune_llama.py --model meta-llama/Llama-3.2-1B --domain austen
```

It uses 4-bit QLoRA on CUDA, skips quantisation on Apple silicon (bitsandbytes
has no MPS build), and writes the same JSON shape as the from-scratch runs.

**I have not run this.** The machine I built the project on cannot download model
weights, so that script is written and reviewed but unverified. The numbers above
all come from the from-scratch implementation.

## Layout

```
prometheus/
  lora.py          LoRALinear, injection, merging, adapters as artefacts
  finetune.py      one training loop for both LoRA and the full baseline
  serving.py       AdapterServer, hot swapping, memory arithmetic
  corpora.py       the five domains and the shared tokeniser
  cli.py
  base/            the transformer itself (same architecture as my Gideon project)
tests/             39 tests
scripts/           base training, experiments, figures, the Llama path
```

## Limitations

- 1.8M parameters and character-level tokenisation. The trends should hold at
  scale, since LoRA is architecture agnostic, but I have not shown that.
- Forgetting is measured on one held-out domain (Shakespeare), not a broad
  capability suite. Real forgetting evaluation uses many tasks.
- 400 training steps per run. Longer runs would likely widen the gap, since
  full fine-tuning has more capacity to keep drifting.
- Each configuration was run once. The domain result repeats across four
  domains, which is reassuring, but there are no error bars on any single number.
- The Llama script is unverified.

## Licence

MIT

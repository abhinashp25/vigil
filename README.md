# VIGIL

> *"The machine that never sleeps."*

A pure-Python transformer that trains forever — no epoch count, no exit condition. A model that grows its own architecture, remembers its failures, and protects its own identity through continuous life.

Built on the atomic foundation of [@karpathy's microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) and evolved into something that breathes.

---

## The problem with every other training script

Every training script ever written looks like this:

```python
for step in range(1000):   # ← an exit condition
    train(...)
```

The model trains, converges, and stops. It's frozen. It forgets if you keep feeding it. It can't grow. It has no way to protect itself from bad data. It doesn't know what kind of learning it's doing.

VIGIL replaces that loop with `while True:`. Then wraps it with five systems that make endless training safe, adaptive, and intelligent.

---

## The five living systems

| System | What it does |
|---|---|
| **SyntropyTracker** | Monitors its own EMA loss curve. Boosts LR when converging fast. Dampens it when diverging. Counts flat steps toward a plateau decision. |
| **ExperienceReplay** | Stores documents that surprised the model (above-average loss). Randomly replays them during training — 25% of steps. Fights catastrophic forgetting. |
| **IdentityGuard** | Fixes a probe set of 10 documents at birth. Every 300 steps, evaluates itself on probes. If loss drifted too far from the calibrated baseline — rolls back to last known-good weights. |
| **ArchitectureMutation** | When SyntropyTracker declares a plateau (500 flat steps), grows a new transformer layer. New layer starts as near-identity (tiny output weights), phases in gradually. Ceiling at 6 layers. |
| **AutoCheckpoint** | Saves full state every 1000 steps — weights, optimizer buffers, living system state, probe tokens, baseline loss. Resumes automatically on restart. Nothing is ever lost. |

---

## Quick start

```bash
# No dependencies. Requires Python 3.8+ only.

# Train forever on the default corpus (names.txt — downloads automatically)
python vigil.py

# Train on your own corpus (one document per line)
python vigil.py --data my_corpus.txt

# Auto-resumes from checkpoint if one exists.
# To start completely fresh:
python vigil.py --reset

# Inference only — no training
python vigil.py --chat
```

---

## The REPL — Vigil never dies from Ctrl+C

Press **Ctrl+C** at any point while training. Instead of dying, VIGIL pauses and drops you here:

```
════════════════════════════════════════════════════
  V I G I L  —  R E P L
  training paused. the model still lives.
════════════════════════════════════════════════════
  generate [prefix]   sample text from the model
  stats               live system diagnostics
  save                force checkpoint save
  resume              return to training
  quit                actually exit vigil
════════════════════════════════════════════════════

vigil> stats

  step            : 12,430
  layers          : 3  (max: 6)
  parameters      : 51,968
  vocab size      : 28
  ema loss        : 1.8821
  lr multiplier   : 1.312x  (effective: 0.006562)
  plateau counter : 47 / 500
  replay buffer   : 287 docs
  corpus epoch    : 4
  identity base   : 1.9034

vigil> generate ar
  1: aria
  2: arely
  3: arnav
  4: arion
  5: arielle
  6: arin
  7: armon
  8: arles

vigil> resume
[VIGIL] Resuming training...
```

---

## What a full training run looks like

```
  ██╗   ██╗██╗ ██████╗ ██╗██╗
  ██║   ██║██║██╔════╝ ██║██║
  ██║   ██║██║██║  ███╗██║██║
  ╚██╗ ██╔╝██║██║   ██║██║██║
   ╚████╔╝ ██║╚██████╔╝██║███████╗
    ╚═══╝  ╚═╝ ╚═════╝ ╚═╝╚══════╝
  the machine that never sleeps.

[VIGIL] Corpus   |  32,033 documents
[VIGIL] Vocab    |  28 tokens (27 chars + BOS)
[VIGIL] Model    |  2 layers  |  d=32  |  4 heads  |  ctx=32
[VIGIL] Params   |  27,616
[VIGIL] Training begins. Ctrl+C enters the REPL — never kills.

  step       0 | loss 3.3281 | ema 3.3281 | lr 0.00500 | layers 2 | src live   | replay    0 | 12.3 steps/s
  ...
  step     600 | loss 2.1043 | ema 2.1782 | lr 0.00612 | layers 2 | src live   | replay   34 | 11.8 steps/s

[VIGIL] Identity baseline calibrated: 2.1034

  step   1,000 | loss 1.9821 | ema 1.9934 | lr 0.00580 | layers 2 | src replay | replay  112 | 11.5 steps/s

  ── step 1,000 | ema loss 1.9934 | layers 2 ──
   1: amara
   2: lyric
   3: orin
   4: elara
   5: nova
   6: soren
   7: kira
   8: reed

  ...

[VIGIL] Grew to 3 layers at step 2,500. Params: 51,968. (1 total growths)

  step   5,000 | loss 1.7234 | ema 1.7891 | lr 0.00703 | layers 3 | src live   | replay  398 | 10.9 steps/s
```

---

## Architecture

VIGIL is a GPT-2 lineage transformer with these differences from the original GPT-2:

- **RMSNorm** instead of LayerNorm (simpler, equally effective)
- **No biases** anywhere (cleaner gradients, fewer parameters)
- **ReLU** instead of GeLU (exact gradient, no approximation needed at this scale)
- **Character-level tokenizer** (no SentencePiece or BPE required)
- **Dynamic depth** — the number of layers is not fixed at initialization

The autograd engine is a from-scratch scalar DAG, the same design as micrograd. Every parameter is a `Value` node. The forward pass builds the computation graph as arithmetic happens. `backward()` walks the graph in topological order, multiplying local gradients by upstream gradients.

---

## Configuration

All hyperparameters live in the `Config` class at the top of `vigil.py`. Change them before running:

```python
class Config:
    n_layer    = 2      # starting depth (grows to max_n_layer)
    n_embd     = 32     # embedding dimension
    block_size = 32     # context window
    n_head     = 4      # attention heads

    lr         = 0.005  # base learning rate
    temperature = 0.7   # generation temperature

    replay_capacity = 1000   # experience replay buffer size
    replay_ratio    = 0.25   # fraction of steps from replay

    plateau_window  = 500    # flat steps before growing a layer
    max_n_layer     = 6      # layer ceiling

    probe_interval  = 300    # identity check frequency (steps)
    rollback_factor = 1.80   # rollback if probe_loss > factor × baseline

    ckpt_interval   = 1000   # checkpoint every N steps
```

---

## Extending VIGIL

The five living systems are designed to be modular. Some directions worth exploring:

**Larger scale** — Replace the scalar `Value` autograd with NumPy matrix operations. The architecture and training logic stay identical; only the backend changes. This alone gives 100–1000× speedup.

**Richer memory** — The current `ExperienceReplay` stores raw token sequences. A natural extension is to store document embeddings (the mean of final hidden states) and implement similarity-based retrieval — feeding the most semantically related past experiences before each training step.

**Multi-agent DNA exchange** — Run multiple VIGIL instances on separate corpora. Periodically export the top-K highest-gradient parameters from each instance and import them into others. Knowledge propagates across agents without a central server.

**Vocabulary growth** — When new characters appear in streaming data that aren't in the original vocabulary, extend the embedding matrices with new rows initialized from the mean of existing embeddings. The model adapts to new input domains without restarting.

**Entropy-based data curriculum** — Instead of uniform random sampling from the corpus, sort documents by model entropy (uncertainty) and train on the most uncertain ones more frequently. This is active learning applied to continual training.

---

## Design philosophy

microgpt proves that a complete GPT can be expressed in 200 lines. VIGIL takes that proof and asks: what if those 200 lines never stopped running?

The architecture mutation system, the identity guard, the experience replay — none of these are new ideas. Plasticity, memory consolidation, and identity preservation are how biological neural systems survive continuous learning over a lifetime. VIGIL borrows these ideas and applies them at the smallest possible scale where they're still meaningful.

Zero external dependencies. Pure Python. The entire thing fits in one file.

---

## License

MIT. Do whatever you want with it.

---

*Forked from the spirit of [@karpathy/microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)*

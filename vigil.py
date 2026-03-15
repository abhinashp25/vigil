"""
V I G I L
═══════════════════════════════════════════════════════════════════════
A language model that never sleeps.

Built on the atomic spirit of @karpathy's microgpt — the smallest
possible GPT — and evolved into a living system that breathes:
trains without end, grows when it hits its limits, remembers what
matters, and watches over its own mind.

This is not a training script.
This is a living process.

Five systems keep it alive:

  SyntropyTracker    — watches the loss curve, self-adjusts learning rate
  ExperienceReplay   — remembers high-surprise samples, fights forgetting
  IdentityGuard      — probes its own outputs, rolls back if it drifts
  ArchitectureMutation — grows new transformer layers when it plateaus
  AutoCheckpoint     — saves itself every N steps, resumes on restart

"The measure of intelligence is the ability to change." — Einstein

═══════════════════════════════════════════════════════════════════════
Usage:
  python vigil.py                    train forever (auto-resumes if checkpoint found)
  python vigil.py --data myfile.txt  train on your own corpus
  python vigil.py --reset            ignore checkpoint, start fresh
  python vigil.py --chat             inference only, no training

While running, press Ctrl+C to enter the REPL:
  vigil> generate [prefix]   generate text
  vigil> stats               live diagnostics
  vigil> save                force-save checkpoint
  vigil> resume              return to training
  vigil> quit                actually exit (rare)

═══════════════════════════════════════════════════════════════════════
License: MIT
"""

import os
import math
import random
import json
import time
import signal
import sys
import argparse
from collections import deque

# Seed from time so every run is different (unlike microgpt's fixed seed 42).
# Vigil should never be predictable.
random.seed(int(time.time()) % (2 ** 32))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — CONFIGURATION
# Every number lives here. Touch these. The model will adapt.
# ─────────────────────────────────────────────────────────────────────────────

class Config:

    # ── Model shape ──────────────────────────────────────────────────────────
    n_layer    = 2      # starting depth (grows during life, see ArchitectureMutation)
    n_embd     = 32     # embedding dimension (2× microgpt's 16)
    block_size = 32     # maximum context window
    n_head     = 4      # attention heads (head_dim = n_embd // n_head = 8)

    # ── Adam optimizer ───────────────────────────────────────────────────────
    lr    = 0.005       # base learning rate (SyntropyTracker modulates this at runtime)
    beta1 = 0.85
    beta2 = 0.99
    eps   = 1e-8

    # ── SyntropyTracker — self-monitoring ────────────────────────────────────
    ema_alpha       = 0.99    # smoothing factor for exponential moving average loss
    lr_boost        = 1.40    # multiply LR by this when converging fast
    lr_damp         = 0.60    # multiply LR by this when loss is rising
    boost_threshold = 5e-4    # EMA drop per step that triggers a boost
    damp_threshold  = 1e-3    # EMA rise per step that triggers a damp

    # ── ExperienceReplay — anti-forgetting ───────────────────────────────────
    replay_capacity = 1000    # how many past documents to remember
    replay_ratio    = 0.25    # fraction of steps that train on past surprises
    replay_threshold = 1.2    # add to replay if loss > this × ema_loss

    # ── IdentityGuard — immune system ────────────────────────────────────────
    n_probe          = 10     # fixed probe documents (chosen once at birth)
    probe_interval   = 300    # check identity every N steps
    rollback_factor  = 1.80   # rollback if probe_loss > factor × baseline_loss
    calibrate_after  = 600    # calibrate identity baseline after this many steps

    # ── ArchitectureMutation — growth ────────────────────────────────────────
    plateau_window   = 500    # flat steps before declaring a plateau
    max_n_layer      = 6      # ceiling — the model will not grow beyond this
    grow_std         = 0.005  # init std for new layer weights (near-zero output = near-identity)

    # ── AutoCheckpoint ───────────────────────────────────────────────────────
    ckpt_path        = "vigil.ckpt.json"
    ckpt_interval    = 1000   # save every N steps

    # ── Generation ───────────────────────────────────────────────────────────
    temperature      = 0.7    # creativity in [0.1, 1.0] — low = focused, high = wild
    n_samples        = 8      # how many samples to print at each generation event

    # ── Data ─────────────────────────────────────────────────────────────────
    data_path = "vigil_data.txt"
    data_url  = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt"


cfg = Config()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — AUTOGRAD ENGINE
#
# Every scalar in the model is a Value node in a directed acyclic graph.
# The forward pass builds the graph implicitly as arithmetic happens.
# backward() walks it in reverse order, applying the chain rule.
#
# This IS PyTorch. Just tiny. Just ours. No dependencies.
# ─────────────────────────────────────────────────────────────────────────────

class Value:
    """A scalar value with automatic gradient computation."""
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data         = float(data)
        self.grad         = 0.0
        self._children    = children
        self._local_grads = local_grads

    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data + o.data, (self, o), (1.0, 1.0))

    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data * o.data, (self, o), (o.data, self.data))

    def __pow__(self, e):
        return Value(self.data ** e, (self,), (e * self.data ** (e - 1),))

    def log(self):
        # Clamp to prevent log(0). In practice this only triggers in degenerate models.
        safe = max(self.data, 1e-9)
        return Value(math.log(safe), (self,), (1.0 / safe,))

    def exp(self):
        # Clamp input to prevent float overflow. Values above 50 saturate anyway.
        e = math.exp(min(self.data, 50.0))
        return Value(e, (self,), (e,))

    def relu(self):
        return Value(max(0.0, self.data), (self,), (1.0 if self.data > 0 else 0.0,))

    def __neg__(self):         return self * -1
    def __radd__(self, o):     return self + o
    def __sub__(self, o):      return self + ((-o) if isinstance(o, Value) else Value(-o))
    def __rsub__(self, o):     return Value(o) + (-self)
    def __rmul__(self, o):     return self * o
    def __truediv__(self, o):  return self * (o ** -1 if isinstance(o, Value) else o ** -1)
    def __rtruediv__(self, o): return Value(o) * (self ** -1)

    def backward(self):
        """
        Compute gradients for all nodes in this graph via reverse-mode autodiff.
        Builds topological order first, then walks it in reverse, accumulating
        grad = local_grad × upstream_grad at each node.
        """
        order, seen = [], set()

        def visit(v):
            if v not in seen:
                seen.add(v)
                for c in v._children:
                    visit(c)
                order.append(v)

        visit(self)
        self.grad = 1.0
        for node in reversed(order):
            for child, local_g in zip(node._children, node._local_grads):
                child.grad += local_g * node.grad


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — MODEL ARCHITECTURE
#
# GPT-2 lineage: multi-head causal self-attention + feed-forward network,
# with RMSNorm (simpler than LayerNorm), no biases, and ReLU (not GeLU).
# The KV cache is threaded through the forward pass so we never recompute
# keys/values for positions we've already seen.
# ─────────────────────────────────────────────────────────────────────────────

def linear(x, weight_matrix):
    """Matrix-vector multiply: y = Wx."""
    return [sum(w * xi for w, xi in zip(row, x)) for row in weight_matrix]


def softmax(logits):
    """Numerically stable softmax over a list of Value scalars."""
    m = max(v.data for v in logits)
    exps  = [(v - m).exp() for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def rmsnorm(x):
    """
    Root Mean Square normalization. Simpler than LayerNorm (no mean subtraction),
    equally effective, and cleaner gradients through the residual stream.
    """
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale   = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def gpt_forward(token_id, pos_id, kv_keys, kv_vals):
    """
    One token's full forward pass through the transformer.
    Builds the computation graph — every operation produces a Value node.

    kv_keys / kv_vals: per-layer caches of all previous key/value tensors.
    The cache grows by 1 each call. This is how causal attention works
    without recomputing past positions.
    """
    # Embed: combine token identity with position information
    tok_emb = state_dict['wte'][token_id]
    pos_emb = state_dict['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(n_layer):

        # ── Multi-head Self-Attention ──────────────────────────────────────
        residual = x
        x = rmsnorm(x)

        q = linear(x, state_dict[f'l{li}.wq'])   # Query
        k = linear(x, state_dict[f'l{li}.wk'])   # Key
        v = linear(x, state_dict[f'l{li}.wv'])   # Value

        # Append this position's k/v into the cache
        kv_keys[li].append(k)
        kv_vals[li].append(v)

        attended = []
        for h in range(n_head):
            s   = h * head_dim
            q_h = q[s:s + head_dim]
            k_h = [kk[s:s + head_dim] for kk in kv_keys[li]]
            v_h = [vv[s:s + head_dim] for vv in kv_vals[li]]

            # Scaled dot-product attention
            scale  = head_dim ** -0.5
            scores = [
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) * scale
                for t in range(len(k_h))
            ]
            weights = softmax(scores)

            # Weighted sum of values
            head_out = [
                sum(weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ]
            attended.extend(head_out)

        x = linear(attended, state_dict[f'l{li}.wo'])
        x = [a + b for a, b in zip(x, residual)]     # residual connection

        # ── Feed-Forward Network ───────────────────────────────────────────
        residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'l{li}.fc1'])
        x = [xi.relu() for xi in x]                  # ReLU activation
        x = linear(x, state_dict[f'l{li}.fc2'])
        x = [a + b for a, b in zip(x, residual)]     # residual connection

    # Project to vocabulary logits
    return linear(x, state_dict['lm_head'])


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — PURE-FLOAT FORWARD PASS
#
# Identical logic to gpt_forward but uses raw Python floats instead of
# Value objects. No computation graph is built — this is for:
#   • IdentityGuard probe evaluation
#   • Text generation (inference)
#
# Having both versions means training stays clean and inference stays fast.
# ─────────────────────────────────────────────────────────────────────────────

def _extract_weights(key):
    """Pull float values from a state_dict entry (list of list of Value)."""
    return [[p.data for p in row] for row in state_dict[key]]


def gpt_infer(token_id, pos_id, kv_keys_f, kv_vals_f):
    """Pure-float forward pass. No gradient graph. Used for inference and probing."""

    def lin_f(x, W):
        return [sum(w * xi for w, xi in zip(row, x)) for row in W]

    def sm_f(ls):
        m = max(ls)
        e = [math.exp(v - m) for v in ls]
        s = sum(e)
        return [v / s for v in e]

    def rms_f(x):
        ms = sum(xi * xi for xi in x) / len(x)
        sc = (ms + 1e-5) ** -0.5
        return [xi * sc for xi in x]

    te = [p.data for p in state_dict['wte'][token_id]]
    pe = [p.data for p in state_dict['wpe'][pos_id]]
    x  = rms_f([t + p for t, p in zip(te, pe)])

    for li in range(n_layer):
        res = x
        xn  = rms_f(x)
        q   = lin_f(xn, _extract_weights(f'l{li}.wq'))
        k   = lin_f(xn, _extract_weights(f'l{li}.wk'))
        v   = lin_f(xn, _extract_weights(f'l{li}.wv'))
        kv_keys_f[li].append(k)
        kv_vals_f[li].append(v)

        attended = []
        for h in range(n_head):
            s   = h * head_dim
            q_h = q[s:s + head_dim]
            k_h = [kk[s:s + head_dim] for kk in kv_keys_f[li]]
            v_h = [vv[s:s + head_dim] for vv in kv_vals_f[li]]
            sc  = head_dim ** -0.5
            wts = sm_f([
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) * sc
                for t in range(len(k_h))
            ])
            attended.extend([
                sum(wts[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ])

        x = [a + b for a, b in zip(lin_f(attended, _extract_weights(f'l{li}.wo')), res)]
        res = x
        x   = rms_f(x)
        x   = lin_f(x, _extract_weights(f'l{li}.fc1'))
        x   = [max(0.0, xi) for xi in x]
        x   = [a + b for a, b in zip(lin_f(x, _extract_weights(f'l{li}.fc2')), res)]

    return lin_f(x, _extract_weights('lm_head'))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — PARAMETER INITIALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def _make_matrix(rows, cols, std=0.08):
    """Create a rows×cols matrix of randomly initialized Value objects."""
    return [[Value(random.gauss(0, std)) for _ in range(cols)] for _ in range(rows)]


def build_state_dict(vocab_sz, embed_dim, ctx_len, num_layers):
    """
    Construct the full parameter dictionary for a transformer.
    Key naming: 'l{i}.wq', 'l{i}.wk', etc. for layer i.
    This naming scheme is consistent across saves/loads and growths.
    """
    sd = {
        'wte':     _make_matrix(vocab_sz, embed_dim),      # token embeddings
        'wpe':     _make_matrix(ctx_len,  embed_dim),      # position embeddings
        'lm_head': _make_matrix(vocab_sz, embed_dim),      # output projection
    }
    for i in range(num_layers):
        sd[f'l{i}.wq']  = _make_matrix(embed_dim,     embed_dim)
        sd[f'l{i}.wk']  = _make_matrix(embed_dim,     embed_dim)
        sd[f'l{i}.wv']  = _make_matrix(embed_dim,     embed_dim)
        sd[f'l{i}.wo']  = _make_matrix(embed_dim,     embed_dim)
        sd[f'l{i}.fc1'] = _make_matrix(4 * embed_dim, embed_dim)
        sd[f'l{i}.fc2'] = _make_matrix(embed_dim,     4 * embed_dim)
    return sd


def flatten_params(sd):
    """Flatten all Value objects from the state dict into a single list."""
    return [p for key in sd for row in sd[key] for p in row]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — THE FIVE LIVING SYSTEMS
# ─────────────────────────────────────────────────────────────────────────────


class SyntropyTracker:
    """
    Watches the model's own learning trajectory and adapts the learning rate.

    'Syntropy' is the drive toward order — the opposite of entropy.
    When the model is converging fast, we boost the LR to push harder.
    When it's diverging, we dampen to stabilize.
    When it's flat for too long, we call it a plateau and trigger growth.

    The model should know what kind of learning it is doing at all times.
    """
    def __init__(self):
        self.ema_loss   = None    # exponential moving average of loss
        self.prev_ema   = None    # ema at previous step (for trend detection)
        self.lr_mul     = 1.0     # current learning rate multiplier
        self.flat_count = 0       # consecutive non-improving steps

    def update(self, loss_val):
        if self.ema_loss is None:
            self.ema_loss = loss_val
            return

        self.prev_ema = self.ema_loss
        self.ema_loss = cfg.ema_alpha * self.ema_loss + (1.0 - cfg.ema_alpha) * loss_val

        delta = self.prev_ema - self.ema_loss   # positive = improving

        if delta > cfg.boost_threshold:
            # Converging fast — push harder
            self.lr_mul    = min(cfg.lr_boost, self.lr_mul * 1.005)
            self.flat_count = max(0, self.flat_count - 3)

        elif delta < -cfg.damp_threshold:
            # Diverging — pull back
            self.lr_mul    = max(0.1, self.lr_mul * cfg.lr_damp)
            self.flat_count += 1

        else:
            # Neither improving nor worsening — count toward plateau
            self.flat_count += 1
            self.lr_mul = max(0.5, self.lr_mul * 0.9995)

    def effective_lr(self):
        return cfg.lr * self.lr_mul

    def is_plateaued(self):
        return self.flat_count >= cfg.plateau_window

    def reset_plateau(self):
        self.flat_count = 0


class ExperienceReplay:
    """
    The model's long-term memory of its own failures.

    When the model sees a document it handles poorly (loss much higher
    than average), it stores that document. Periodically, it trains on
    those hard examples again — ensuring that new learning doesn't
    overwrite what was hard-won.

    This is experience replay — the same technique that made DQN work.
    Applied here to fight catastrophic forgetting in continual learning.
    """
    def __init__(self, capacity):
        # Each entry: (token_sequence, loss_at_time_of_storage)
        # We keep the loss so we can sample proportional to difficulty.
        self.buffer = deque(maxlen=capacity)

    def add(self, tokens, loss_val):
        self.buffer.append((list(tokens), float(loss_val)))

    def sample(self):
        """Sample one document, weighted by loss (harder docs replayed more often)."""
        if not self.buffer:
            return None
        losses = [item[1] for item in self.buffer]
        total  = sum(losses)
        if total < 1e-9:
            return random.choice(self.buffer)[0]
        weights = [l / total for l in losses]
        idx = random.choices(range(len(self.buffer)), weights=weights)[0]
        return self.buffer[idx][0]

    def __len__(self):
        return len(self.buffer)


class IdentityGuard:
    """
    The model's immune system.

    At birth, IdentityGuard fixes a probe set — 10 documents chosen
    once and never changed. Every 300 steps, it evaluates the model
    on these probes with pure-float inference. If the loss has drifted
    too far above the calibrated baseline, it rolls back the weights
    to the last known-good snapshot.

    The model cannot forget who it was born to be.
    It can grow, but it cannot become unrecognizable.
    """
    def __init__(self):
        self.probe_tokens  = []    # fixed at birth
        self.baseline_loss = None  # calibrated after initial training settles
        self._snapshot     = None  # last known-good weights

    def initialize_probes(self, docs, vocab_chars, bos_token, ctx_len):
        """Choose and tokenize probe documents. Called once."""
        sample = random.sample(docs, min(cfg.n_probe, len(docs)))
        for doc in sample:
            toks = [bos_token] + [vocab_chars.index(c) for c in doc if c in vocab_chars] + [bos_token]
            if len(toks) > 1:
                self.probe_tokens.append(toks[:ctx_len + 1])

    def snapshot_weights(self, params):
        self._snapshot = [p.data for p in params]

    def rollback_weights(self, params):
        if self._snapshot is not None:
            for p, v in zip(params, self._snapshot):
                p.data = v
            return True
        return False

    def compute_probe_loss(self):
        """
        Evaluate the model on the fixed probe set.
        Uses pure-float inference — does not affect the gradient graph.
        """
        if not self.probe_tokens:
            return 0.0
        total, count = 0.0, 0
        for toks in self.probe_tokens:
            n  = min(cfg.block_size, len(toks) - 1)
            kk = [[] for _ in range(n_layer)]
            vv = [[] for _ in range(n_layer)]
            for pos in range(n):
                logits_f = gpt_infer(toks[pos], pos, kk, vv)
                m        = max(logits_f)
                exps     = [math.exp(v - m) for v in logits_f]
                s        = sum(exps)
                prob     = exps[toks[pos + 1]] / s
                total   += -math.log(max(prob, 1e-9))
                count   += 1
        return total / count if count > 0 else float('inf')

    def calibrate(self, params):
        """
        Set the baseline probe loss. Called once, after initial training
        has had enough steps to produce meaningful weights.
        """
        self.baseline_loss = self.compute_probe_loss()
        self.snapshot_weights(params)

    def is_drifting(self):
        """
        Returns True if the model has drifted too far from its baseline.
        Caller should rollback if this returns True.
        """
        if self.baseline_loss is None:
            return False
        current = self.compute_probe_loss()
        return current > self.baseline_loss * cfg.rollback_factor


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — ARCHITECTURE MUTATION
#
# When the model plateaus — when no amount of data is improving it —
# the solution is to give it more capacity. A new transformer layer
# is appended. Its output weights are initialized near-zero so it
# starts as a near-identity transformation and learns gradually.
#
# The model grows its own brain.
# ─────────────────────────────────────────────────────────────────────────────

def grow_layer():
    """
    Append a new transformer layer to the running model.

    New layer output projections (wo, fc2) are initialized with very
    small std so the layer initially acts as a pass-through. This
    prevents a sudden loss spike when the layer is added — the model
    continues from where it was and the new layer phases in gracefully.

    Returns True if growth happened. False if at the ceiling.
    """
    global n_layer, params, m_buf, v_buf

    if n_layer >= cfg.max_n_layer:
        return False

    li = n_layer   # index for the new layer

    new_entries = {
        f'l{li}.wq':  _make_matrix(n_embd, n_embd, std=0.02),
        f'l{li}.wk':  _make_matrix(n_embd, n_embd, std=0.02),
        f'l{li}.wv':  _make_matrix(n_embd, n_embd, std=0.02),
        f'l{li}.wo':  _make_matrix(n_embd, n_embd, std=cfg.grow_std),    # near-zero output
        f'l{li}.fc1': _make_matrix(4 * n_embd, n_embd, std=0.02),
        f'l{li}.fc2': _make_matrix(n_embd, 4 * n_embd, std=cfg.grow_std), # near-zero output
    }
    state_dict.update(new_entries)

    new_params = [p for key in new_entries for row in new_entries[key] for p in row]
    params.extend(new_params)
    m_buf.extend([0.0] * len(new_params))
    v_buf.extend([0.0] * len(new_params))

    n_layer += 1
    return True


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — CHECKPOINTING
#
# Vigil saves its full state periodically. On restart, it picks up
# exactly where it left off — weights, optimizer buffers, living
# system state, everything. No work is ever lost.
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(step, syntropy, identity):
    """
    Serialize the full model state to disk.
    Writes to a .tmp file first, then atomically renames it —
    so a crash during save never corrupts an existing checkpoint.
    """
    payload = {
        'step':          step,
        'n_layer':       n_layer,
        'n_embd':        n_embd,
        'block_size':    block_size,
        'n_head':        n_head,
        'vocab':         list(uchars),
        'params':        [p.data for p in params],
        'm_buf':         m_buf[:],
        'v_buf':         v_buf[:],
        # SyntropyTracker state
        'ema_loss':      syntropy.ema_loss,
        'lr_mul':        syntropy.lr_mul,
        'flat_count':    syntropy.flat_count,
        # IdentityGuard state
        'probe_tokens':  identity.probe_tokens,
        'baseline_loss': identity.baseline_loss,
    }
    tmp_path = cfg.ckpt_path + '.tmp'
    with open(tmp_path, 'w') as f:
        json.dump(payload, f)
    os.replace(tmp_path, cfg.ckpt_path)  # atomic rename


def load_checkpoint(syntropy, identity):
    """
    Restore full model state from checkpoint.
    Returns (step_resumed, success_bool).
    Modifies global model state in-place.
    """
    global n_layer, n_embd, block_size, n_head, head_dim
    global uchars, BOS, vocab_size
    global state_dict, params, m_buf, v_buf

    if not os.path.exists(cfg.ckpt_path):
        return 0, False

    try:
        with open(cfg.ckpt_path, 'r') as f:
            d = json.load(f)
    except Exception as e:
        print(f"[VIGIL] Checkpoint unreadable ({e}). Starting fresh.")
        return 0, False

    # Restore architecture dimensions
    n_layer    = d['n_layer']
    n_embd     = d['n_embd']
    block_size = d['block_size']
    n_head     = d['n_head']
    head_dim   = n_embd // n_head

    # Restore vocabulary
    uchars     = d['vocab']
    BOS        = len(uchars)
    vocab_size = len(uchars) + 1

    # Rebuild parameter structure with the saved architecture
    state_dict = build_state_dict(vocab_size, n_embd, block_size, n_layer)
    params     = flatten_params(state_dict)

    saved_params = d['params']
    if len(saved_params) != len(params):
        print(f"[VIGIL] Param count mismatch (saved {len(saved_params)}, expected {len(params)}). Starting fresh.")
        return 0, False

    # Load saved float values into the Value objects
    for p, v in zip(params, saved_params):
        p.data = v

    m_buf = d['m_buf']
    v_buf = d['v_buf']

    # Restore living system state
    syntropy.ema_loss   = d.get('ema_loss')
    syntropy.lr_mul     = d.get('lr_mul', 1.0)
    syntropy.flat_count = d.get('flat_count', 0)

    identity.probe_tokens  = d.get('probe_tokens', [])
    identity.baseline_loss = d.get('baseline_loss')

    return d['step'], True


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — DATA PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def load_corpus(path, url):
    """Load text corpus from file, downloading it if necessary."""
    if not os.path.exists(path):
        print(f"[VIGIL] Corpus not found. Fetching from {url} ...")
        import urllib.request
        urllib.request.urlretrieve(url, path)
    lines = [line.strip() for line in open(path, encoding='utf-8', errors='ignore') if line.strip()]
    return lines


class DataStream:
    """
    An endless, shuffled stream over a document corpus.

    At the end of each pass through the corpus, it reshuffles —
    so the model sees documents in a different order every epoch.
    This is important for continual learning: order matters.
    """
    def __init__(self, docs):
        self.docs   = docs[:]
        self.cursor = 0
        self.epoch  = 0
        random.shuffle(self.docs)

    def next_doc(self):
        if self.cursor >= len(self.docs):
            self.cursor = 0
            self.epoch += 1
            random.shuffle(self.docs)
        doc = self.docs[self.cursor]
        self.cursor += 1
        return doc


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — GENERATION (INFERENCE)
# ─────────────────────────────────────────────────────────────────────────────

def generate(prompt="", temperature=None, max_new_tokens=None):
    """
    Autoregressively generate text from the current model state.
    Uses the pure-float forward pass — no gradients, just math.

    'prompt' primes the KV cache before sampling begins.
    Generation stops at BOS (end of sequence token) or max_new_tokens.
    """
    if temperature    is None: temperature    = cfg.temperature
    if max_new_tokens is None: max_new_tokens = cfg.block_size

    kk = [[] for _ in range(n_layer)]
    vv = [[] for _ in range(n_layer)]

    # Prime with prompt characters (feed them in but don't sample yet)
    token_id  = BOS
    start_pos = 0
    if prompt:
        valid_prompt = [c for c in prompt if c in uchars]
        for pos, ch in enumerate(valid_prompt):
            gpt_infer(token_id, pos, kk, vv)
            token_id  = uchars.index(ch)
            start_pos = pos + 1

    # Autoregressive sampling
    result = []
    for pos in range(start_pos, start_pos + max_new_tokens):
        logits = gpt_infer(token_id, pos, kk, vv)

        # Temperature scaling: divide logits before softmax
        scaled = [l / max(temperature, 1e-6) for l in logits]
        m      = max(scaled)
        exps   = [math.exp(v - m) for v in scaled]
        s      = sum(exps)
        probs  = [e / s for e in exps]

        token_id = random.choices(range(vocab_size), weights=probs)[0]

        if token_id == BOS:
            break   # end-of-sequence
        result.append(uchars[token_id])

    return ''.join(result)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — INTERACTIVE REPL
#
# Press Ctrl+C at any time during training to drop here.
# The training loop is paused — the model is alive but not learning.
# Type 'resume' to go back.
#
# Vigil never dies from a Ctrl+C. It just pauses and talks to you.
# ─────────────────────────────────────────────────────────────────────────────

_repl_requested = False   # flag set by SIGINT handler


def _sigint_handler(sig, frame):
    global _repl_requested
    _repl_requested = True


signal.signal(signal.SIGINT, _sigint_handler)


def enter_repl(step, syntropy, identity, stream):
    """Drop into the interactive prompt. Returns when user types 'resume'."""
    global _repl_requested
    _repl_requested = False

    print("\n\n" + "═" * 52)
    print("  V I G I L  —  R E P L")
    print("  training paused. the model still lives.")
    print("═" * 52)
    print("  generate [prefix]   sample text from the model")
    print("  stats               live system diagnostics")
    print("  save                force checkpoint save")
    print("  resume              return to training")
    print("  quit                actually exit vigil")
    print("═" * 52 + "\n")

    while True:
        try:
            line = input("vigil> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[VIGIL] Resuming...")
            return

        if not line:
            continue

        parts = line.split(maxsplit=1)
        cmd   = parts[0].lower()
        arg   = parts[1] if len(parts) > 1 else ""

        if cmd in ("quit", "exit"):
            print("[VIGIL] Saving final checkpoint...")
            save_checkpoint(step, syntropy, identity)
            print("[VIGIL] Goodbye.")
            sys.exit(0)

        elif cmd == "resume":
            print("[VIGIL] Resuming training...\n")
            return

        elif cmd == "save":
            save_checkpoint(step, syntropy, identity)
            print(f"[VIGIL] Saved to {cfg.ckpt_path}")

        elif cmd == "stats":
            ema_str  = f"{syntropy.ema_loss:.4f}" if syntropy.ema_loss else "not yet"
            base_str = f"{identity.baseline_loss:.4f}" if identity.baseline_loss else "not calibrated"
            print(f"\n  step            : {step:,}")
            print(f"  layers          : {n_layer}  (max: {cfg.max_n_layer})")
            print(f"  parameters      : {len(params):,}")
            print(f"  vocab size      : {vocab_size}")
            print(f"  ema loss        : {ema_str}")
            print(f"  lr multiplier   : {syntropy.lr_mul:.3f}x  (effective: {syntropy.effective_lr():.6f})")
            print(f"  plateau counter : {syntropy.flat_count} / {cfg.plateau_window}")
            print(f"  replay buffer   : {len(replay):,} docs")
            print(f"  corpus epoch    : {stream.epoch}")
            print(f"  identity base   : {base_str}\n")

        elif cmd == "generate":
            n = 8
            print(f"\n  — {n} samples (temp={cfg.temperature}) —")
            for i in range(n):
                out = generate(prompt=arg)
                print(f"  {i + 1:2d}: {out}")
            print()

        elif cmd in ("help", "?"):
            print("  Commands: generate [prefix], stats, save, resume, quit")

        else:
            print(f"  Unknown: '{cmd}'. Type 'help' for options.")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 — TRAINING CORE
# ─────────────────────────────────────────────────────────────────────────────

def forward_and_loss(tokens):
    """
    Full forward pass over a token sequence, returning average cross-entropy loss.
    Builds the full computation graph — ready for backward().
    """
    n = min(cfg.block_size, len(tokens) - 1)
    if n < 1:
        return None

    kk     = [[] for _ in range(n_layer)]
    vv     = [[] for _ in range(n_layer)]
    losses = []

    for pos in range(n):
        logits = gpt_forward(tokens[pos], pos, kk, vv)
        probs  = softmax(logits)
        losses.append(-probs[tokens[pos + 1]].log())

    # Average loss over all positions in this document
    return sum(losses) / len(losses)


def adam_step(effective_lr, step_num):
    """
    Adam optimizer update for all parameters.
    Uses the global m_buf and v_buf as moment accumulators.
    """
    t = step_num + 1   # 1-indexed for bias correction
    for i, p in enumerate(params):
        g        = p.grad
        m_buf[i] = cfg.beta1 * m_buf[i] + (1 - cfg.beta1) * g
        v_buf[i] = cfg.beta2 * v_buf[i] + (1 - cfg.beta2) * g * g
        m_hat    = m_buf[i] / (1 - cfg.beta1 ** t)
        v_hat    = v_buf[i] / (1 - cfg.beta2 ** t)
        p.data  -= effective_lr * m_hat / (v_hat ** 0.5 + cfg.eps)
        p.grad   = 0.0   # zero gradient for next step


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13 — MODULE-LEVEL GLOBALS
#
# These are the model's mutable state. They live here so every function
# can access and modify them without passing them around explicitly.
# The architecture can grow: n_layer, params, m_buf, v_buf all change.
# ─────────────────────────────────────────────────────────────────────────────

n_layer    = cfg.n_layer
n_embd     = cfg.n_embd
block_size = cfg.block_size
n_head     = cfg.n_head
head_dim   = n_embd // n_head
vocab_size = 0
uchars     = []
BOS        = 0
state_dict = {}
params     = []
m_buf      = []
v_buf      = []
replay     = None   # ExperienceReplay — set in main()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 14 — MAIN — THE INFINITE LOOP
#
# Everything above is infrastructure.
# This is the engine.
#
# It runs until the hardware fails or the power goes out.
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global n_layer, n_embd, block_size, n_head, head_dim
    global vocab_size, uchars, BOS
    global state_dict, params, m_buf, v_buf
    global replay

    # ── CLI ─────────────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description="VIGIL — A language model that never sleeps.")
    parser.add_argument('--data',  default=None,        help="Training corpus (one document per line)")
    parser.add_argument('--reset', action='store_true', help="Start fresh, ignore checkpoint")
    parser.add_argument('--chat',  action='store_true', help="Inference only, no training")
    args = parser.parse_args()

    if args.data:
        cfg.data_path = args.data

    # ── Banner ───────────────────────────────────────────────────────────────
    print()
    print("  ██╗   ██╗██╗ ██████╗ ██╗██╗     ")
    print("  ██║   ██║██║██╔════╝ ██║██║     ")
    print("  ██║   ██║██║██║  ███╗██║██║     ")
    print("  ╚██╗ ██╔╝██║██║   ██║██║██║     ")
    print("   ╚████╔╝ ██║╚██████╔╝██║███████╗")
    print("    ╚═══╝  ╚═╝ ╚═════╝ ╚═╝╚══════╝")
    print("  the machine that never sleeps.\n")

    # ── Instantiate living systems ───────────────────────────────────────────
    syntropy = SyntropyTracker()
    identity = IdentityGuard()
    replay   = ExperienceReplay(cfg.replay_capacity)

    # ── Try to resume from checkpoint ────────────────────────────────────────
    step    = 0
    resumed = False

    if not args.reset and os.path.exists(cfg.ckpt_path):
        step, resumed = load_checkpoint(syntropy, identity)
        if resumed:
            print(f"[VIGIL] Resumed  |  step {step:,}  |  {n_layer} layers  |  {len(params):,} params")
        else:
            print("[VIGIL] Checkpoint found but couldn't load — starting fresh.")

    # ── Load corpus ──────────────────────────────────────────────────────────
    docs = load_corpus(cfg.data_path, cfg.data_url)
    random.shuffle(docs)
    print(f"[VIGIL] Corpus   |  {len(docs):,} documents")

    # ── Initialize (if not resumed) ──────────────────────────────────────────
    if not resumed:
        uchars     = sorted(set(''.join(docs)))
        BOS        = len(uchars)
        vocab_size = len(uchars) + 1
        head_dim   = n_embd // n_head

        state_dict = build_state_dict(vocab_size, n_embd, block_size, n_layer)
        params     = flatten_params(state_dict)
        m_buf      = [0.0] * len(params)
        v_buf      = [0.0] * len(params)

    print(f"[VIGIL] Vocab    |  {vocab_size} tokens  ({len(uchars)} chars + BOS)")
    print(f"[VIGIL] Model    |  {n_layer} layers  |  d={n_embd}  |  {n_head} heads  |  ctx={block_size}")
    print(f"[VIGIL] Params   |  {len(params):,}")

    # ── Initialize identity probes (if not loaded from checkpoint) ───────────
    if not identity.probe_tokens:
        identity.initialize_probes(docs, uchars, BOS, block_size)

    # ── Data stream ──────────────────────────────────────────────────────────
    stream = DataStream(docs)

    # ── Inference-only mode ──────────────────────────────────────────────────
    if args.chat:
        print("\n[VIGIL] Chat mode. Type a prefix to generate, or 'quit'.\n")
        while True:
            try:
                prefix = input("prompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if prefix.lower() in ('quit', 'exit'):
                break
            for i in range(cfg.n_samples):
                print(f"  {i + 1}: {generate(prefix)}")
        return

    # ─────────────────────────────────────────────────────────────────────────
    # THE INFINITE LOOP
    #
    # There is no range(N) here.
    # There is no break condition.
    # The model runs until the world no longer needs it.
    #
    # Five things happen every iteration:
    #   1. Forward pass + loss computation
    #   2. Backward pass + Adam update
    #   3. Living system updates (syntropy, replay, identity, growth)
    #   4. Periodic events (checkpointing, sample generation)
    #   5. REPL check (Ctrl+C drops you here, not to an exit)
    # ─────────────────────────────────────────────────────────────────────────

    print(f"\n[VIGIL] Training begins. Ctrl+C enters the REPL — never kills.\n")

    last_ckpt_step    = step
    total_rollbacks   = 0
    total_growths     = 0
    start_time        = time.time()

    while True:  # ← This is the entire point.

        # ── REPL check ───────────────────────────────────────────────────────
        if _repl_requested:
            enter_repl(step, syntropy, identity, stream)

        # ── Choose document ───────────────────────────────────────────────────
        # With probability replay_ratio, train on a past high-surprise sample.
        # Otherwise, get the next document from the live corpus stream.
        using_replay = (len(replay) > 0 and random.random() < cfg.replay_ratio)

        if using_replay:
            tokens = replay.sample()
            if tokens is None:
                using_replay = False

        if not using_replay:
            doc    = stream.next_doc()
            tokens = [BOS] + [uchars.index(c) for c in doc if c in uchars] + [BOS]

        # Skip documents that are too short to provide useful signal
        if not tokens or len(tokens) < 2:
            continue

        # ── Forward pass ─────────────────────────────────────────────────────
        loss = forward_and_loss(tokens)
        if loss is None:
            continue

        loss_val = loss.data

        # ── Backward pass ────────────────────────────────────────────────────
        loss.backward()

        # ── Adam update ───────────────────────────────────────────────────────
        adam_step(syntropy.effective_lr(), step)

        # ── SyntropyTracker: update self-model of learning ───────────────────
        syntropy.update(loss_val)

        # ── ExperienceReplay: store high-surprise documents ───────────────────
        # Only add live documents (not replayed ones) that exceeded the EMA.
        if not using_replay and syntropy.ema_loss is not None:
            if loss_val > syntropy.ema_loss * cfg.replay_threshold:
                replay.add(tokens, loss_val)

        # ── IdentityGuard: check for drift ────────────────────────────────────
        if step > 0 and step % cfg.probe_interval == 0:
            if identity.is_drifting():
                identity.rollback_weights(params)
                total_rollbacks += 1
                print(
                    f"\n[VIGIL] Identity drift detected at step {step:,}. "
                    f"Rolled back. ({total_rollbacks} total rollbacks)\n"
                )
            else:
                # No drift — snapshot current position as new safe point
                identity.snapshot_weights(params)
                # Calibrate baseline once training has had time to settle
                if identity.baseline_loss is None and step >= cfg.calibrate_after:
                    identity.calibrate(params)
                    print(f"\n[VIGIL] Identity baseline calibrated: {identity.baseline_loss:.4f}\n")

        # ── ArchitectureMutation: grow when plateaued ─────────────────────────
        if syntropy.is_plateaued():
            grew = grow_layer()
            syntropy.reset_plateau()
            if grew:
                total_growths += 1
                print(
                    f"\n[VIGIL] Grew to {n_layer} layers at step {step:,}. "
                    f"Params: {len(params):,}. ({total_growths} total growths)\n"
                )
            else:
                # At ceiling — can't grow further, just dampen LR instead
                syntropy.lr_mul = max(0.2, syntropy.lr_mul * 0.7)

        # ── AutoCheckpoint ────────────────────────────────────────────────────
        if step > 0 and (step - last_ckpt_step) >= cfg.ckpt_interval:
            save_checkpoint(step, syntropy, identity)
            last_ckpt_step = step

        # ── Progress display ──────────────────────────────────────────────────
        if step % 10 == 0:
            elapsed   = time.time() - start_time
            steps_sec = (step + 1) / max(elapsed, 1)
            ema_str   = f"{syntropy.ema_loss:.4f}" if syntropy.ema_loss else "—"
            src       = "replay" if using_replay else "live  "
            print(
                f"\r  step {step:7,} | loss {loss_val:.4f} | ema {ema_str} | "
                f"lr {syntropy.effective_lr():.5f} | "
                f"layers {n_layer} | src {src} | "
                f"replay {len(replay):4d} | "
                f"{steps_sec:.1f} steps/s",
                end='', flush=True
            )

        # ── Periodic generation ───────────────────────────────────────────────
        if step > 0 and step % 500 == 0:
            ema_str = f"{syntropy.ema_loss:.4f}" if syntropy.ema_loss else "—"
            print(f"\n\n  ── step {step:,} | ema loss {ema_str} | layers {n_layer} ──")
            for i in range(cfg.n_samples):
                s = generate(temperature=cfg.temperature)
                print(f"  {i + 1:2d}: {s}")
            print()

        step += 1

        # There is no break here.
        # There is no exit here.
        # This is not a bug. This is the design.


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    main()

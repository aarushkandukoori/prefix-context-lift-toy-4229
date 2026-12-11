"""Toy bigram policy with a fading question signal.

Toy illustration on synthetic data. Nothing here is a real language model.
Pure Python standard library (no numpy needed).

A shared random bigram table plays the role of the model with the question
removed (the null context). Each synthetic prompt adds its own logit bias,
scaled by a strength that decays with position. That biased table plays the
role of the question-conditioned context. Greedy decoding then either reaches
an end token or keeps walking the bigram table until the budget runs out.
Once the question signal has faded, the greedy path is deterministic on a
finite table, so a path that never reaches a stop token can only cycle.

Every design choice here (vocabulary size, budget, decay shape, stop tokens)
belongs to this toy and is not taken from any paper.
"""

import math

EOS = 0  # end token
BOS = 1  # start token, never generated


def logsumexp(xs):
    """Stable log(sum(exp(x))) for a list of floats."""
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def make_null_logits(rng, vocab=64, stop_frac=0.1, scale=2.0):
    """Random bigram logits for the null (question-removed) context.

    rng is a random.Random instance. Returns (logits, stop_rows) where
    logits is a vocab x vocab list of lists.

    A small random set of 'stop' tokens has the end token as its greedy
    successor. Every other token almost never ends, so greedy paths that
    never visit a stop token run until the budget.
    """
    logits = [[rng.gauss(0.0, scale) for _ in range(vocab)]
              for _ in range(vocab)]
    content = list(range(2, vocab))
    for row in logits:
        row[BOS] = -30.0
        row[EOS] = min(row[c] for c in content) - 1.0
    n_stop = max(1, int(round(stop_frac * len(content))))
    stop_rows = sorted(rng.sample(content, n_stop))
    for r in stop_rows:
        row = logits[r]
        row[EOS] = max(row[c] for c in content) + 0.5
    logits[BOS][EOS] = -30.0  # never stop right after the start token
    return logits, stop_rows


def make_prompt_bias(rng, n, vocab, s_lo=0.5, s_hi=2.0, eos_push=-2.0):
    """Per-prompt logit bias W (n lists of length vocab) and strength s0.

    W pushes toward prompt-specific tokens and away from the end token, so
    a prompt keeps 'working' while its signal is still strong.
    """
    W = [[rng.gauss(0.0, 1.0) for _ in range(vocab)] for _ in range(n)]
    for w in W:
        w[BOS] = 0.0
        w[EOS] = eos_push
    s0 = [rng.uniform(s_lo, s_hi) for _ in range(n)]
    return W, s0


def greedy_rollouts(null_logits, W, s0, tau, budget):
    """Greedy decoding under the question-conditioned toy policy.

    At step t the conditioned logits are null_logits[prev] + s0*exp(-t/tau)*W.
    The per-token lift is log p(token | question, prev) minus
    log p(token | prev) for the greedily chosen token.

    Returns
    -------
    lifts : list of n lists of length budget, zero after a rollout ends
    lengths : list of n ints, generated tokens (end token included)
    terminated : list of n bools, True if the end token was produced
    """
    vocab = len(null_logits)
    idx = range(vocab)
    null_lse = [logsumexp(row) for row in null_logits]
    lifts, lengths, terminated = [], [], []
    for w, s, ta in zip(W, s0, tau):
        lift = [0.0] * budget
        prev = BOS
        length = budget
        done = False
        for t in range(budget):
            base = null_logits[prev]
            g = s * math.exp(-t / ta)
            cond = [b + g * x for b, x in zip(base, w)]
            tok = max(idx, key=cond.__getitem__)  # first maximum, like argmax
            lse = logsumexp(cond)
            lift[t] = (cond[tok] - lse) - (base[tok] - null_lse[prev])
            if tok == EOS:
                length = t + 1
                done = True
                break
            prev = tok
        lifts.append(lift)
        lengths.append(length)
        terminated.append(done)
    return lifts, lengths, terminated

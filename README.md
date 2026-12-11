# How Long a Prefix Does a Context Lift Score Need

A toy bigram policy with a fading question signal shows how much of a cumulative question-vs-null log-likelihood score, and of the top-k prompt selection it implies, a rollout prefix keeps as the prefix grows.

Inspired by Jiang et al., Training-Free Prompt Selection for Efficient Reinforcement Learning With Partial Rollouts (arXiv:2610.24229). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/prefix-context-lift-toy-4229/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Number of synthetic prompts | 400 |
| Token budget per rollout (tokens) | 256 |
| Top-k size used for overlap (prompts) | 80 |
| Short memory: non-terminating rollouts (fraction) | 0.537 |
| Short memory: token share at 90% score prefix | 0.074 |
| Short memory: top-k overlap at 90% score prefix | 0.825 |
| Mixed memory: non-terminating rollouts (fraction) | 0.53 |
| Mixed memory: token share at 90% score prefix | 0.138 |
| Mixed memory: top-k overlap at 90% score prefix | 0.762 |
| Long memory: non-terminating rollouts (fraction) | 0.498 |
| Long memory: token share at 90% score prefix | 0.447 |
| Long memory: top-k overlap at 90% score prefix | 0.863 |

- In this toy run with 400 synthetic prompts and a budget of 256 tokens, the median first prefix keeping 90 percent of the full score was 11 tokens for short memory, 23 tokens for mixed memory and 87 tokens for long memory.
- As a share of generated tokens, that prefix was 7.4% for short memory, 13.8% for mixed memory and 44.7% for long memory, so a longer-lasting question signal needed a longer prefix.
- At that prefix the ranking stayed close to the full-rollout ranking, with Spearman values of 0.973, 0.956 and 0.977 and top-80 overlaps of 0.825, 0.762 and 0.863 for short, mixed and long memory.
- In all three settings about half of the rollouts never hit an end token, so a short prefix used far fewer tokens than decoding to the full budget.

## Limits

- This is a toy illustration on synthetic data. A random bigram table and made-up logit biases stand in for a real model, so none of it uses the paper's data or models.
- It is one run with a single seed (seed 0) and three hand-picked memory settings, so the exact numbers could shift with other seeds or settings.
- It is not a test of the paper's method. It only illustrates the idea that a score can level off early when the question's influence fades.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu

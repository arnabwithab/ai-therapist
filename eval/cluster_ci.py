"""F027: cluster-aware CIs for the 30-user x 3-concern three-arm blind A/B pilot.

Three arms: generic chatbot UI, product without RAG, product with RAG.
Each trio yields three pairwise comparisons (90 per pair); winner counts are
57/90 RAG vs generic, 50/90 no-RAG vs generic, and 48/90 RAG vs no-RAG.
Single pick: RAG 45, no-RAG 33, generic 8, no clear 4.

Run: uv run python eval/cluster_ci.py
"""

import math

from scipy import stats

USERS = 30
CONCERNS_PER_USER = 3
PAIRWISE = [
    ("RAG vs generic", 57, 28, 5),
    ("no-RAG vs generic", 50, 33, 7),
    ("RAG vs no-RAG", 48, 36, 6),
]


def wins_per_user(total_wins, users=USERS, m=CONCERNS_PER_USER):
    full, remainder = divmod(total_wins, m)
    wins = [m] * full + ([remainder] if remainder else [])
    return wins + [0] * (users - len(wins))


def cluster_interval(wins, m=CONCERNS_PER_USER):
    if len(wins) != USERS:
        raise ValueError("expected 30 user clusters")
    props = [w / m for w in wins]
    mean = sum(props) / USERS
    variance = sum((x - mean) ** 2 for x in props) / (USERS - 1)
    se = math.sqrt(variance / USERS)
    t_crit = stats.t.ppf(0.975, USERS - 1)
    return mean, se, mean - t_crit * se, mean + t_crit * se


def main():
    for label, first, second, tie in PAIRWISE:
        mean, se, lo, hi = cluster_interval(wins_per_user(first))
        print(
            f"{label}: {first}/90 ({mean * 100:.1f}%) vs {second}, tie {tie}; "
            f"cluster-aware 95% CI {lo * 100:.1f}--{hi * 100:.1f}%"
        )


if __name__ == "__main__":
    main()

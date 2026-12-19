"""F027: cluster-aware CI for the 30-user x 3-concern blind A/B pilot.

Participant-level outcomes: 19 users with 3/3 wins and 11 with 0/3.
The pair-level Wilson interval is reported only as an independence reference.

Run: uv run python eval/cluster_ci_f027.py
"""

import math

from scipy import stats

WINS = 57
PAIRS = 90
USERS = 30
CONCERNS_PER_USER = 3
WINS_PER_USER = [3] * 19 + [0] * 11


def wilson_interval(k, n):
    p = k / n
    z = stats.norm.ppf(0.975)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def cluster_interval(wins_per_user, m):
    if len(wins_per_user) != USERS or sum(wins_per_user) != WINS:
        raise ValueError("participant-level outcomes do not match the pilot totals")

    props = [w / m for w in wins_per_user]
    mean = sum(props) / USERS
    variance = sum((x - mean) ** 2 for x in props) / (USERS - 1)
    se = math.sqrt(variance / USERS)
    t_crit = stats.t.ppf(0.975, USERS - 1)
    return mean, se, mean - t_crit * se, mean + t_crit * se


def main():
    pair_lo, pair_hi = wilson_interval(WINS, PAIRS)
    mean, se, lo, hi = cluster_interval(WINS_PER_USER, CONCERNS_PER_USER)
    print(f"pair-level Wilson 95%: {pair_lo * 100:.1f}--{pair_hi * 100:.1f}%")
    print(f"cluster-robust SE: {se * 100:.2f} points")
    print(f"t{USERS - 1} 95% interval: {lo * 100:.1f}--{hi * 100:.1f}%")


if __name__ == "__main__":
    main()

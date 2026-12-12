"""Scientific measurements are reported, never gating."""
from compassays import measures


class It:
    def __init__(self, level, pair, role):
        self.params = {"level": level}
        self.pair = {"pair_id": pair, "role": role}


def s(item, ok, margin, choice="x", mass=0.95):
    return {"item_id": item, "set_choice_correct": ok, "greedy_correct": ok, "log_margin": margin,
            "accepted_mass": mass, "p_correct_conditional": 0.9 if ok else 0.1, "set_choice": choice}


def test_difficulty_curve_and_agreement():
    items = {f"i{k}": It(k // 4, f"p{k // 2}", "ab"[k % 2]) for k in range(12)}
    scored = [s(f"i{k}", k < 7, 3.0 - k * 0.5) for k in range(12)]
    c = measures.difficulty_curve(scored, items)
    assert c["ceiling_accuracy"] == 1.0 and c["ceiling_at_least_0_97"]
    assert c["monotone_nonincreasing"]
    assert c["spearman_level_vs_margin"] < -0.9
    other = [s(f"i{k}", k < 6, 2.0 - k * 0.5) for k in range(12)]
    a = measures.agreement(scored, other)
    assert a["n"] == 12 and round(a["accuracy_difference_points"], 3) == round(100 / 12, 3)
    p = measures.pair_consistency(scored, items)
    assert p["n_pairs"] == 6

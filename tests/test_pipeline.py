"""End to end on CPU: generate -> verify -> qualify -> requests -> (mock backend) -> score.

The mock backends stand in for native inference only; they read the oracle
answer from the realization, which a real backend never sees.
"""
import json
import math

import pytest

from compassays import cli, panel, scoring
from compassays.qualify import token_classes

from conftest import TEST_SALT

pytestmark = pytest.mark.tokenizer


def _vector(V, peak_id, peak_p):
    base = math.log((1 - peak_p) / V)
    v = [base] * V
    if peak_id is not None:
        v[peak_id] = math.log(peak_p)
    return v


def _mock_readings(jobs_path, reals, classes, peak_p, out_path, wrong=False):
    with open(out_path, "a") as f:
        for line in open(jobs_path):
            job = json.loads(line)
            r = reals[job["realization_id"]]
            target_key = r["correct"]
            if wrong:
                target_key = sorted(k for k in r["candidates"] if k != r["correct"])[0]
            tgt = r["candidates"][target_key]
            for cont in job["continuations"]:
                cont = tuple(cont)
                ids = tuple(tgt["ids"])
                if r["scoring"] == "first_char":
                    peak = min(classes.first_char[tgt["text"][0]])
                elif len(cont) < len(ids) and ids[: len(cont)] == cont:
                    peak = ids[len(cont)]
                elif cont == ids:
                    peak = tgt["terminator_ids"][0]
                else:
                    peak = None
                vec = _vector(classes.vocab_size, peak, peak_p)
                red = scoring.reduce(r, cont, vec, classes, logits=True)
                red["backend"] = {"name": "mock", "peak_p": peak_p}
                f.write(json.dumps(red) + "\n")


@pytest.mark.parametrize("family", ["list_state", "variable_tracing", "kv_lookup", "bracket_closure"])
def test_cli_round_trip(tmp_path, hf_tok, family, capsys):
    out = tmp_path / "p"
    cli.main(["generate", family, "--split", "dev", "--pairs", "2", "--name", f"e2e-{family}",
              "--salt", TEST_SALT, "--out", str(out)])
    items = out / f"e2e-{family}.items.jsonl"
    cli.main(["verify", str(items)])
    reals_path = tmp_path / "reals.jsonl"
    fmt = "plain" if family == "bracket_closure" else "comment"
    cli.main(["qualify", str(items), "--tokenizer", "hf", "--channels", "raw", "--formats", fmt,
              "--languages", "python", "--out", str(reals_path), "--summary", str(tmp_path / "q.json")])
    reals = {json.loads(l)["realization_id"]: json.loads(l) for l in open(reals_path)}
    classes = token_classes(hf_tok)

    def run_backend(name, p, wrong, mode):
        """Adaptive rounds until the planner asks for nothing more (or one exhaustive round)."""
        rd = tmp_path / f"{name}.{mode}.readings.jsonl"
        rounds = 0
        while True:
            jobs = tmp_path / f"jobs.{name}.{mode}.{rounds}.jsonl"
            argv = ["requests", str(reals_path), "--out", str(jobs), "--tokenizer", "hf"]
            argv += ["--exhaustive"] if mode == "exhaustive" else []
            argv += ["--readings", str(rd)] if rd.exists() else []
            cli.main(argv)
            if not jobs.read_text():
                return rd, rounds
            _mock_readings(jobs, reals, classes, p, rd, wrong=wrong)
            rounds += 1
            assert rounds <= 8

    reads = {}
    for mode in ("exhaustive", "adaptive"):
        rd, rounds = run_backend("good", 0.97, False, mode)
        reads[mode] = sum(1 for _ in open(rd))
        assert rounds == 1 if mode == "exhaustive" else rounds >= 1
    assert reads["adaptive"] <= reads["exhaustive"]
    if family == "kv_lookup":
        assert reads["adaptive"] * 3 < reads["exhaustive"]

    results = {}
    for name, p, wrong in (("good", 0.97, False), ("diffuse", 0.30, False), ("wrong", 0.97, True)):
        rd, _ = run_backend(name, p, wrong, "adaptive") if name != "good" else (
            tmp_path / "good.adaptive.readings.jsonl", 0)
        rep = tmp_path / f"{name}.report.json"
        cli.main(["score", "--realizations", str(reals_path), "--readings", str(rd), "--panel", str(items),
                  "--tokenizer", "hf", "--out", str(tmp_path / f"{name}.scored.jsonl"), "--report", str(rep)])
        results[name] = json.loads(rep.read_text())
    capsys.readouterr()

    (cond, good), = results["good"]["conditions"].items()
    assert results["good"]["n_missing_readings"] == 0
    assert good["measurement_qualification"]["decision"] == "qualified"
    assert good["difficulty_curve"]["ceiling_accuracy"] == 1.0
    diffuse = results["diffuse"]["conditions"][cond]
    assert diffuse["measurement_qualification"]["decision"] == "not_qualified"   # mass too low
    wrong = results["wrong"]["conditions"][cond]
    assert wrong["measurement_qualification"]["passed"]              # qualified channel ...
    assert wrong["difficulty_curve"]["ceiling_accuracy"] == 0.0      # ... measuring a wrong model

    cli.main(["compare", str(tmp_path / "good.scored.jsonl"), str(tmp_path / "wrong.scored.jsonl"),
              "--key", "slot"])
    agreement = json.loads(capsys.readouterr().out)
    assert agreement["choice_agreement"] == 0.0 and agreement["margin_sign_agreement"] == 0.0
    assert agreement["prompt_mismatches"] == 0

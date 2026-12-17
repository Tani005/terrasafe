"""The report generator: its helpers, and its run on the results kept in the repository.

The second half is a consistency check of the repository itself. It regenerates
the report's numbers from results/ into a temporary folder and fails if the
report text uses a number that is not generated, or makes a statement the
numbers no longer support. It is skipped where results/ is incomplete.
"""
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("make_report_inputs_script", REPO / "scripts" / "make_report_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_number_formats(gen):
    assert gen.integer(591209) == "591{,}209"
    assert gen.percent(0.0109, 2) == "1.09\\%"
    assert gen.decimal(0.19432) == "0.194" and gen.decimal(None) == "--"
    assert gen.pct(0.7076, 0) == "71" and gen.pct(float("nan")) == "--"
    assert gen.with_interval(0.194, [0.132, 0.269], gen.decimal) == "0.194 [0.132, 0.269]"
    assert gen.with_interval(0.194, None, gen.decimal) == "0.194"
    assert gen.size_text(1024) == "1.0~kB" and gen.size_text(217262816) == "217~MB"
    assert [gen.milliseconds(v) for v in (0.0312, 2.94, 187.6)] == ["0.03", "2.9", "188"]
    assert gen.plain("591{,}209 patches, 1.09\\% hazard, 5--10~MB, $+2.9$") == "591,209 patches, 1.09% hazard, 5\u201310 MB, +2.9"
    assert gen.plain("\\quad fast features only") == "\u2026 fast features only"


def test_signed_difference_keeps_its_sign_and_scale(gen):
    entry = {"difference": 0.0293, "ci": [0.009, 0.0514]}
    assert gen.signed(entry, 100, 1) == "$+2.9$ [$+0.9$, $+5.1$]"
    assert gen.signed({"difference": -0.016, "ci": [-0.032, -0.006]}) == "$-0.016$ [$-0.032$, $-0.006$]"


def test_rule_word(gen):
    assert [gen.rule_word(t) for t in (0.1, 0.2, 0.30)] == ["Ten", "Twenty", "Thirty"]
    with pytest.raises(ValueError):
        gen.rule_word(0.25)


def test_macros_reject_bad_and_repeated_names(gen, tmp_path):
    macros = gen.Macros()
    macros.add("DevPatches", "591{,}209", "train + validation")
    with pytest.raises(ValueError, match="twice"):
        macros.add("DevPatches", "1")
    with pytest.raises(ValueError, match="letters only"):
        macros.add("Recall95", "0.9")
    assert macros.has("DevPatches") and not macros.has("DevPatches", "Missing")
    assert macros.text("DevPatches") == "591,209"
    macros.write(tmp_path / "numbers.tex")
    assert "\\newcommand{\\DevPatches}{591{,}209} % train + validation" in (tmp_path / "numbers.tex").read_text()


def test_spacing_for_the_typeset_table_stays_out_of_the_markdown_form(gen):
    assert gen.plain("\\phantom{00}10\\%") == "10%"


def test_table_with_grouped_header_and_its_markdown_form(gen, tmp_path):
    tex = gen.table(["Model", "Recall", "Flagged", "Lowest"], [["Logistic regression", "94.9", "42", "64"]], "lrrr",
                    groups=[("", 1), ("Pooled", 2), ("By window", 1)])
    assert " & \\multicolumn{2}{c}{Pooled} & \\multicolumn{1}{c}{By window} \\\\" in tex
    assert "\\cmidrule(lr){2-3} \\cmidrule(lr){4-4}" in tex
    assert "Model & Recall & Flagged & Lowest \\\\" in tex and tex.rstrip().endswith("\\end{tabular}")
    path = tmp_path / "table.tex"
    path.write_text(tex)
    assert gen.markdown_table(path).splitlines() == [
        "| Model | Pooled: Recall | Pooled: Flagged | By window: Lowest |",
        "|---|---|---|---|",
        "| Logistic regression | 94.9 | 42 | 64 |",
    ]


def test_a_claim_without_its_facts_is_skipped_and_a_false_one_is_reported(gen, monkeypatch):
    monkeypatch.setattr(gen, "FACTS", {"a": 1.0})
    monkeypatch.setattr(gen, "CLAIMS", [("a is positive", lambda f: f["a"] > 0), ("a is large", lambda f: f["a"] > 5),
                                        ("b exists", lambda f: f["b"] > 0)])
    assert gen.failed_claims() == (["a is large"], ["b exists (no 'b')"])


def test_load_runs_takes_one_reference_result_per_model_and_refuses_the_rest(gen, tmp_path):
    def save(folder, name, protocol="cv5", **more):
        path = tmp_path / folder / f"{name}__{protocol}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": name, "protocol": protocol, "eval": {}, "hazard_threshold": 0.2, **more}))
        return path

    save("classical", "rf")
    save("classical", "logreg")
    save("classical", "logreg", protocol="split")
    save("cnn", "cnn")                                   # found in any folder
    save("ablations", "rf")                              # variants live here and are never main results
    save("classical", "rf-compact")                      # a tagged name is not a main result
    (tmp_path / "sensitivity").mkdir()
    (tmp_path / "sensitivity" / "rf__sensitivity.json").write_text(json.dumps({"name": "rf", "protocol": "cv5", "cells": []}))
    assert list(gen.load_runs(tmp_path, "cv")) == ["logreg", "rf", "cnn"]
    assert list(gen.load_runs(tmp_path, "split")) == ["logreg"]

    quick = save("quick", "logreg")                      # a variant saved under the model's own name elsewhere
    with pytest.raises(ValueError, match="two results for logreg"):
        gen.load_runs(tmp_path, "cv")
    quick.unlink()
    save("classical", "rf", hazard_threshold=0.1)        # the main result itself at another hazard rule
    with pytest.raises(ValueError, match="hazard rule 0.1"):
        gen.load_runs(tmp_path, "cv")


# --- the generator on the results kept in the repository -------------------------------------------

NEEDED = ("results/audit/label_rule.json", "results/classical/logreg__cv5.json", "results/classical/rf__cv5.json",
          "artifacts/patch_dataset/manifest.json", "report/main.tex")
# Capitalized LaTeX commands that report/main.tex uses and that are not generated numbers.
LATEX_COMMANDS = {"DeclareCaptionFont", "IfFileExists", "LaTeX", "TeX"}


def expert_result(name, n_fit, curiosity, mer, repeated=False):
    """A result file as scripts/evaluate_test.py writes it, with made-up numbers."""
    def source(n, accuracy, safe, caution, n_hazard, images, caught, flagged):
        return {"n": n, "accuracy_default": accuracy, "recall_default": {"safe": safe, "caution": caution, "hazard": 0.5},
                "hazard": {"n": n_hazard, "n_images": images, "caught_at_threshold": caught, "caught_default": caught - 1},
                "flagged_share_at_threshold": flagged, "eval": {"argmax": {"macro_f1": 0.5}}}
    return {"name": name, "protocol": "test", "evaluated_on": "2026-12-16", "n_fit": n_fit, "repeated": repeated,
            "sources": {"curiosity": source(7162, *curiosity), "mer": source(3458, *mer)}}


def test_expert_test_results_become_one_table_with_hazard_as_counts(gen, tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "FACTS", {})
    folder, out = tmp_path / "test", tmp_path / "out"
    folder.mkdir(), out.mkdir()
    (folder / "cnn__test.json").write_text(json.dumps(expert_result(
        "cnn", 299180, (0.81, 0.85, 0.76, 7, 1, 6, 0.30), (0.52, 0.4, 0.6, 37, 3, 20, 0.44))))
    (folder / "logreg__test.json").write_text(json.dumps(expert_result(
        "logreg", 591209, (0.7, 0.72, 0.68, 7, 1, 7, 0.41), (0.5, 0.45, 0.55, 37, 3, 30, 0.6))))
    (folder / "notes__test.json").write_text(json.dumps({"name": "something else", "protocol": "test"}))
    macros = gen.Macros()
    gen.test_inputs(folder, macros, out)
    table = (out / "table_test.tex").read_text()
    rows = [line for line in table.splitlines() if line.startswith(("Logistic", "CNN"))]
    assert [row.split(" & ")[0] for row in rows] == ["Logistic regression", "CNN"]  # the order of the report, not of the files
    assert rows[1].split(" & ")[1:] == ["81", "85", "76", "6 of 7", "30", "52", "40", "60", "20 of 37", "44 \\\\"]
    assert macros.text("TestCuriosityHazardPatches") == "7" and macros.text("TestMerHazardImages") == "3"
    assert macros.text("CnnTestFitPatches") == "299,180" and macros.text("LogregTestMerHazardCaught") == "30"
    assert macros.text("TestEvaluatedOn") == "2026-12-16" and not macros.has("TestRepeated")
    assert gen.FACTS["test repeated"] == 0 and gen.FACTS["cnn test mer caught"] == 20

    # a result that replaced an earlier one says so, and the report's "evaluated once" then fails its check
    (folder / "cnn__test.json").write_text(json.dumps(expert_result(
        "cnn", 299180, (0.81, 0.85, 0.76, 7, 1, 6, 0.30), (0.52, 0.4, 0.6, 37, 3, 20, 0.44), repeated=True)))
    again = gen.Macros()
    gen.test_inputs(folder, again, out)
    assert again.has("TestRepeated") and gen.FACTS["test repeated"] == 1
    once = [check for sentence, check in gen.CLAIMS if "evaluated once" in sentence]
    assert len(once) == 1 and not once[0](gen.FACTS)
    # two of the three models: the report's "each of the three models" is checked too
    every = [check for sentence, check in gen.CLAIMS if "each of the three models was evaluated" in sentence]
    assert gen.FACTS["test models"] == 2 and len(every) == 1 and not every[0](gen.FACTS)
    # the counts it scored are what the report compares with the patch dataset's own
    assert (gen.FACTS["test curiosity patches"], gen.FACTS["test mer patches"]) == (7162, 3458)


def test_expert_test_results_of_different_patches_are_refused(gen, tmp_path, monkeypatch):
    """One table needs one evaluation: a model scored on other patches (an older patch dataset, say) stops the run."""
    monkeypatch.setattr(gen, "FACTS", {})
    folder, out = tmp_path / "test", tmp_path / "out"
    folder.mkdir(), out.mkdir()
    (folder / "logreg__test.json").write_text(json.dumps(expert_result(
        "logreg", 591209, (0.7, 0.72, 0.68, 7, 1, 7, 0.41), (0.5, 0.45, 0.55, 37, 3, 30, 0.6))))
    other = expert_result("cnn", 299180, (0.81, 0.85, 0.76, 9, 2, 6, 0.30), (0.52, 0.4, 0.6, 37, 3, 20, 0.44))
    (folder / "cnn__test.json").write_text(json.dumps(other))
    with pytest.raises(ValueError, match="cnn scored other curiosity test patches than logreg"):
        gen.test_inputs(folder, gen.Macros(), out)
    assert not (out / "table_test.tex").exists()

    # a test set without patches of one risk level has no recall for it: a dash, not a crash
    for name in ("logreg", "cnn"):
        result = expert_result(name, 1000, (0.7, 0.72, None, 7, 1, 7, 0.41), (0.5, 0.45, 0.55, 37, 3, 30, 0.6))
        (folder / f"{name}__test.json").write_text(json.dumps(result))
    macros = gen.Macros()
    gen.test_inputs(folder, macros, out)
    assert macros.text("CnnTestCuriosityCautionRecall") == "\u2013"
    assert " & 72 & -- & 7 of 7 & " in (out / "table_test.tex").read_text()


@pytest.fixture(scope="module")
def generated(gen, tmp_path_factory):
    if not all((REPO / path).exists() for path in NEEDED):
        pytest.skip("the repository's results are incomplete")
    work = tmp_path_factory.mktemp("report_inputs")
    shutil.copytree(REPO / "results", work / "results")  # the summary is written into the results folder
    gen.FACTS.clear()
    status = gen.main(["--artifacts", str(REPO / "artifacts" / "patch_dataset"), "--results", str(work / "results"),
                       "--out", str(work / "generated"), "--figures", str(REPO / "report" / "figures")])
    return status, work


def test_generator_runs_and_every_statement_of_the_report_still_holds(generated, gen):
    status, work = generated
    failed, unchecked = gen.failed_claims()
    assert status == 0 and failed == [], f"statements of the report text that no longer hold: {failed}"
    # With every result in place, every statement has to be checked: a skipped one is a missing file or a wrong key.
    assert unchecked == [], f"statements that could not be checked: {unchecked}"
    assert (work / "results" / "README.md").read_text().startswith("# Results\n")


def test_every_number_the_report_uses_is_generated(generated):
    _, work = generated
    defined = set(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}", (work / "generated" / "numbers.tex").read_text(), re.M))
    assert len(defined) > 200
    # A backslash that follows another one is a line break ("TerraSafe:\\\\Lightweight"), not the start of a macro.
    used = set(re.findall(r"(?<!\\)\\([A-Z][A-Za-z]+)", (REPO / "report" / "main.tex").read_text())) - LATEX_COMMANDS
    assert used - defined == set(), f"report/main.tex uses macros that are not generated: {sorted(used - defined)}"


def test_every_table_the_report_includes_is_generated(generated):
    _, work = generated
    wanted = set(re.findall(r"\\tab\{(table_[a-z_]+)\}", (REPO / "report" / "main.tex").read_text()))
    missing = {name for name in wanted if not (work / "generated" / f"{name}.tex").exists()}
    # The compute table needs scripts/benchmark_classical.py to have been run.
    assert missing <= {"table_compute"}, f"tables the report includes but the generator did not write: {sorted(missing)}"


def test_generated_files_in_the_repository_are_up_to_date(generated):
    """report/generated is kept in git so the report compiles without rerunning anything; it must match the results."""
    _, work = generated
    kept = REPO / "report" / "generated"
    if not kept.is_dir():
        pytest.skip("report/generated is not there")
    stale = [path.name for path in sorted((work / "generated").iterdir())
             if not (kept / path.name).exists() or (kept / path.name).read_text() != path.read_text()]
    assert stale == [], f"rerun scripts/make_report_inputs.py: {stale} differ from what the results give"

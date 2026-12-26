"""Run only the notebook's pure helpers and per-prediction scoring statements."""

import ast
import json
import textwrap
from pathlib import Path

import pytest

HERE = Path(__file__).parent
FIXTURE = json.loads((HERE / "fixtures/calls.json").read_bytes())


@pytest.fixture(scope="module")
def scoring():
    notebook = json.loads((HERE.parent / "SFT_Capstone_Function_Calling.ipynb").read_bytes())
    source, = ("".join(c["source"]) for c in notebook["cells"]
               if c["cell_type"] == "code" and "def evaluate_model(" in "".join(c["source"]))
    functions = {f.name: f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)}
    helpers = [functions[k] for k in ("normalize_obj", "extract_first_json_obj", "classify_error")]
    # Keep the notebook standalone. Extract the actual scoring block, excluding
    # generation, model setup, file writes and all other notebook statements.
    lines = source.splitlines()
    assignments = {n.targets[0].id: n for n in ast.walk(functions["evaluate_model"])
                   if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    start = assignments["pred_obj"].lineno - 1
    end = assignments["err_cat"].end_lineno
    block = ast.parse(textwrap.dedent("\n".join(lines[start:end])))
    return compile(ast.Module(body=helpers + block.body, type_ignores=[]), "scoring", "exec")


@pytest.mark.parametrize("label,text,match,error", FIXTURE["cases"])
def test_prediction(scoring, label, text, match, error):
    env = {"json": json, "ref_obj": FIXTURE["reference"], "gen_text": text, "stopped_on_eos": True}
    exec(scoring, env)  # noqa: S102 - fixed repository code only, never fixture text
    assert env["args_match"] is match, label
    assert env["err_cat"] == error, label

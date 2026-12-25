# tests/test_infra.py
"""The cloud launcher: nothing here talks to AWS."""
import ast
import importlib.util
import os
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _launcher():
    spec = importlib.util.spec_from_file_location("launch_study", os.path.join(ROOT, "infra", "launch_study.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _local_imports(module):
    with open(os.path.join(ROOT, module + ".py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    names = set()
    for node in ast.walk(tree):                      # function-level imports included
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return {m for m in names if os.path.exists(os.path.join(ROOT, m + ".py"))}


def test_modules_cover_import_closure():
    seen, todo = set(), ["experiment_c"]
    while todo:
        m = todo.pop()
        if m not in seen:
            seen.add(m)
            todo += list(_local_imports(m))
    modules = set(_launcher().MODULES)
    assert {m + ".py" for m in seen} <= modules
    assert all(os.path.exists(os.path.join(ROOT, m)) for m in modules)


def test_dry_run_launches_nothing(monkeypatch, capsys):
    ls = _launcher()

    def forbidden(*a, **k):
        raise AssertionError("a dry run must not call aws")

    monkeypatch.setattr(ls.subprocess, "run", forbidden)
    assert ls.main(["--stage", "1", "--configs", "stage1_configs_a.json", "--run", "stage1a", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "coupled-learning-experiment-c-stage1" in out and "out/stage1a/" in out


def test_userdata_has_watchdog_and_terminate():
    ls = _launcher()
    text = ls.render_userdata(1, "stage1a", "--configs stage1_configs_a.json", 3600)
    assert text.count("shutdown -h now") == 2                 # the watchdog and the exit trap
    assert "sleep 3600; shutdown -h now" in text
    assert "--stage 1 --configs stage1_configs_a.json --nproc $(nproc --all) --out rows.jsonl" in text
    assert "out/stage1a" in text and "code/stage1a/" in text and "@@" not in text
    assert "OMP_NUM_THREADS=1" in text and "trap cleanup EXIT" in text
    assert "\r" not in text and text.startswith("#!/bin/bash\n")


def test_launcher_rejects_bad_arguments():
    ls = _launcher()
    with pytest.raises(SystemExit):
        ls.main(["--stage", "1", "--dry-run"])                           # stage 1 needs its configs
    with pytest.raises(SystemExit):
        ls.main(["--stage", "2", "--run", "a b; rm -rf /", "--dry-run"])  # the run name goes into a shell script

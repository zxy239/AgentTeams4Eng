"""The ``rsi`` command line on the toy task (offline: --dry only; the --live path is only constructed, never run)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from rsi import cli
from rsi.config import load_run_config
from rsi.core.run import Run

sys.path.insert(0, str(Path(__file__).parent))
from test_driver import run_config, toy_task  # noqa: E402

ORCH = Path(__file__).resolve().parents[1]
SMALL_BUDGET = {"gpu_h_a100eq": 2.5, "job_time_cap_min": 120, "api_usd_cap": 0.0}


@pytest.fixture
def cfg_path(tmp_path):
    toy_task(tmp_path)
    return run_config(tmp_path, "ours", run_id="cli-ours", budget=SMALL_BUDGET)


def rsi(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A complete dry run driven through the CLI (shared by the read-only command tests)."""
    tmp = tmp_path_factory.mktemp("cli")
    toy_task(tmp)
    cfg = run_config(tmp, "ours", run_id="cli-done", budget=SMALL_BUDGET)
    assert cli.main(["init", "--config", str(cfg)]) == 0
    assert cli.main(["run", "--config", str(cfg), "--dry", "--max-ticks", "2000"]) == 0
    return cfg, load_run_config(cfg).run_dir


def test_init_is_idempotent_and_refuses_changed_config(cfg_path, capsys):
    code, out, _ = rsi(capsys, "init", "--config", cfg_path)
    assert code == 0 and "phase architecture" in out
    run_dir = load_run_config(cfg_path).run_dir
    n = Run(run_dir).log.last_seq
    assert rsi(capsys, "init", "--config", cfg_path)[0] == 0 and Run(run_dir).log.last_seq == n
    raw = yaml.safe_load(cfg_path.read_text())
    raw["poll_s"] = 5
    cfg_path.write_text(yaml.safe_dump(raw))
    code, _, err = rsi(capsys, "init", "--config", cfg_path)
    assert code == cli.EXIT_USAGE and "immutable" in err


def test_run_requires_dry_or_live(cfg_path, capsys):
    rsi(capsys, "init", "--config", cfg_path)
    code, _, err = rsi(capsys, "run", "--config", cfg_path, "--max-ticks", "1")
    assert code == cli.EXIT_USAGE and "--dry" in err and "--live" in err
    assert not any(e["type"] == "job_submitted" for e in Run(load_run_config(cfg_path).run_dir).log.iter())


def test_live_mode_is_only_wired_not_run(cfg_path):
    cfg = load_run_config(cfg_path)
    d = cli.build_driver(cfg, mode="live")       # constructs FakeBackend from the config + Claude CLI backend
    assert [b.name for b in d.pool.order] == ["fake"] and d.router.primary.name == "subscription"


def test_dry_run_and_read_only_views(finished, capsys):
    cfg, run_dir = finished
    code, out, _ = rsi(capsys, "status", "--run-dir", run_dir)
    assert code == 0 and "phase" in out and "n0001" in out and "running jobs: 0" in out
    code, out, _ = rsi(capsys, "status", "--config", cfg, "--json")
    d = json.loads(out)
    assert d["run"]["arm"] == "ours" and d["ledger"]["gpu_h_a100eq"] <= 2.5 and len(d["nodes"]) >= 4
    code, out, _ = rsi(capsys, "node", "n0002", "--run-dir", run_dir)
    assert code == 0 and "hypothesis:" in out and "commit:" in out and "curves" in out and "card" in out.lower()
    code, out, _ = rsi(capsys, "search", "component seed program", "--run-dir", run_dir)
    assert code == 0 and "n000" in out
    assert rsi(capsys, "search", "zzzz-nothing", "--run-dir", run_dir)[1].strip() == "no match"
    code, out, _ = rsi(capsys, "views", "--run-dir", run_dir)
    assert code == 0 and "tree.md" in out and (run_dir / "memory" / "tree.md").exists()
    code, out, _ = rsi(capsys, "verify", "--run-dir", run_dir)
    assert code == 0 and out.strip().endswith("ok")
    n = Run(run_dir).log.last_seq
    code, out, _ = rsi(capsys, "rollback-view", "--seq", 30, "--run-dir", run_dir, "--json")
    assert code == 0 and json.loads(out)["last_seq"] == 30 and Run(run_dir).log.last_seq == n
    assert rsi(capsys, "rollback-view", "--seq", n + 5, "--run-dir", run_dir)[0] == cli.EXIT_USAGE


def test_dev_phase_commands_write_the_same_events(finished, capsys):
    cfg, run_dir = finished
    code, out, _ = rsi(capsys, "intervene", "--text", "focus on the decoder family", "--by", "tester",
                       "--run-dir", run_dir)
    assert code == 0
    run = Run(run_dir)
    assert run.state["interventions"][-1]["text"] == "focus on the decoder family"
    code, out, _ = rsi(capsys, "propose", "--family", "Decoder", "--title", "lighter decoder", "--hypothesis",
                       "A lighter decoder reduces overfitting.", "--parents", "n0001", "--tags", "decoder",
                       "--run-dir", run_dir)
    nid = out.strip()
    run = Run(run_dir)
    n = run.state["nodes"][nid]
    assert code == 0 and n["family"] == "decoder" and n["status"] == "proposed"
    assert n["proposal"]["title"] == "lighter decoder" and n["created_by"].startswith("human:")
    seed_commit = run.state["nodes"]["n0001"]["commit"]
    assert rsi(capsys, "implement", nid, "--commit", "deadbeef", "--run-dir", run_dir)[0] == cli.EXIT_USAGE
    code, out, _ = rsi(capsys, "implement", nid, "--commit", seed_commit[:10], "--run-dir", run_dir)
    run = Run(run_dir)
    assert code == 0 and run.state["nodes"][nid]["status"] == "implemented"
    assert run.state["nodes"][nid]["commit"] == seed_commit
    # card: rejected for an unfinished node, accepted (new version) for a finished one
    code, out, _ = rsi(capsys, "card", nid, "--summary", "s", "--verdict", "inconclusive", "--lesson", "l",
                       "--run-dir", run_dir)
    assert code == cli.EXIT_PROBLEMS and "REJECTED" in out
    code, out, _ = rsi(capsys, "card", "n0001", "--summary", "Unchanged seed program.", "--verdict", "inconclusive",
                       "--lesson", "The control defines the noise level.", "--run-dir", run_dir)
    assert code == 0 and "version 2" in out
    assert rsi(capsys, "verify", "--run-dir", run_dir)[0] == 0


def test_python_dash_m_rsi_entry_point():
    p = subprocess.run([sys.executable, "-m", "rsi", "--help"], cwd=ORCH, capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == 0 and "rollback-view" in p.stdout
    p = subprocess.run([sys.executable, "-m", "rsi.cli", "status"], cwd=ORCH, capture_output=True, text=True,
                       timeout=60, env={"PATH": "/usr/bin:/bin"})
    assert p.returncode == cli.EXIT_USAGE and "--run-dir" in p.stderr


def test_init_refuses_a_run_id_used_by_an_archived_run(cfg_path, capsys):
    """dowser-A2m3: the run dir of a stopped start was renamed and a new run started under the same run_id; the remote
    backend (one execution per job name) handed it the old run's results."""
    assert rsi(capsys, "init", "--config", cfg_path)[0] == 0
    run_dir = load_run_config(cfg_path).run_dir
    run_dir.rename(run_dir.with_name(run_dir.name + "-aborted"))
    code, _, err = rsi(capsys, "init", "--config", cfg_path)
    assert code == cli.EXIT_USAGE and "choose a new run_id" in err


def test_llm_accounts_may_change_on_a_restart(cfg_path, capsys):
    """dowser-A2m3b: adding an API account (llm.apis) for one role failed the restart on the run_started check."""
    assert rsi(capsys, "init", "--config", cfg_path)[0] == 0
    raw = yaml.safe_load(cfg_path.read_text())
    raw.setdefault("llm", {})["apis"] = {"api:x": {"mode": "api", "api_key_file": "/nonexistent"}}
    cfg_path.write_text(yaml.safe_dump(raw))
    code, _, err = rsi(capsys, "tick", "--config", cfg_path, "--dry")
    assert code == 0, err
    raw["llm"]["roles"] = {"researcher": {"effort": "low"}}        # a role's model or effort stays frozen
    cfg_path.write_text(yaml.safe_dump(raw))
    assert rsi(capsys, "tick", "--config", cfg_path, "--dry")[0] != 0

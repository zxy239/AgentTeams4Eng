"""The researcher's remedy map (error component -> remedy type -> status): lenient schema and validation, persistence
across researcher calls, and its open entries in the PACER manager's dossier (not in the plain manager's)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rsi.evolve import dryrun as DR  # noqa: E402
from rsi.evolve import pacer as PC  # noqa: E402
from rsi.evolve.driver import REMEDY_MAX_ITEMS, clean_remedy_map  # noqa: E402
from rsi.llm.base import validate_schema  # noqa: E402
from rsi.llm.roles import RoleRegistry  # noqa: E402
from test_driver import Env, q_by_round  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FW = REPO / "framework"
TABLE = {(1, 0): 0.30, (1, 1): 0.66, (2, 0): 0.70, (2, 1): 0.61}
HEAD = "## Researcher's remedy map: open work"


def item(error="e1", type_="t1", status="weak", evidence="n0003 confounded"):
    return {"error": error, "type": type_, "status": status, "evidence": evidence}


def test_schema_accepts_or_omits_the_map_and_never_fails_on_it():
    schema = RoleRegistry(FW).get("researcher").output_schema
    base = {"diagnosis": "d", "proposals": []}
    for extra in ({}, {"remedy_map": [item()]}, {"remedy_map": "a table"}, {"remedy_map": [1, "x", {"status": 3}]},
                  {"remedy_map": {"error": "e"}}):
        assert validate_schema({**base, **extra}, schema) == [], extra


def test_malformed_items_are_dropped_statuses_normalised_and_size_capped():
    raw = [item(), "not an object", item(error=""), item(status="maybe"), item(type_=None),
           item(status="Ruled out"), item(status="outside-phase", evidence=["n0001", "n0002"]),
           {"error": " a   b ", "type": "t", "status": "TESTED"}]
    out = clean_remedy_map(raw)
    assert [x["status"] for x in out] == ["weak", "ruled_out", "outside_phase", "tested"]
    assert out[2]["evidence"] == "n0001; n0002" and out[3] == {"error": "a b", "type": "t", "status": "tested",
                                                                "evidence": ""}
    assert clean_remedy_map("text") == [] and clean_remedy_map(None) == []
    assert len(clean_remedy_map([item(type_=f"t{i}") for i in range(50)])) == REMEDY_MAX_ITEMS


def test_open_entries_are_weak_ones_and_untested_ones_on_the_largest_errors():
    items = [item("big", "a", "tested"), item("big", "b", "untested"), item("mid", "c", "untested"),
             item("small", "d", "untested"), item("small", "e", "weak"), item("mid", "f", "ruled_out")]
    assert [x["type"] for x in PC.remedy_open(items)] == ["e", "b", "c"]


def _env(tmp_path, llm, **cfg):
    return Env(tmp_path, llm=llm, legacy_policy=False, cfg_overrides={"framework_root": str(FW), **cfg})


def test_map_is_persisted_and_rendered_into_the_next_researcher_request(tmp_path):
    fake = DR.researcher_fn(q_by_round(TABLE))

    def researcher(req):          # round 2 answers without a map: round 1's map stays the latest
        text = fake(req)
        if req.key.startswith("round:2:"):
            obj = json.loads(text.split("```json\n", 1)[1].split("\n```", 1)[0])
            obj.pop("remedy_map")
            text = DR.reply(obj)
        return text

    env = _env(tmp_path, DR.fake_llm(quality=q_by_round(TABLE), overrides={"researcher": researcher}))
    env.driver.run_forever(max_ticks=3000)
    rec = env.driver._recorded_inline("round:1:apply")
    assert [x["status"] for x in rec["remedy_map"]] == ["weak", "untested"]
    assert "remedy_map" not in (env.driver._recorded_inline("round:2:apply") or {})
    reqs = {c.key.split("#")[0]: c.prompt for c in env.llm.calls if c.role == "researcher"}
    assert "Your remedy map from" not in reqs["round:1:researcher"]
    for r in (2, 3):
        p = reqs[f"round:{r}:researcher"]
        assert ("Your remedy map from round 1" in p and "- largest error component | remedy type A | weak | "
                "round 1: its test changed another component as well" in p
                and "change a status only on new evidence" in p), p[-3000:]
    if "round:4:researcher" in reqs:
        assert "Your remedy map from round 3" in reqs["round:4:researcher"]
    # the map is read back from the event log: a restarted process sees the same one
    m = env.driver._remedy_map()
    env.restart()
    assert env.driver._remedy_map() == m


def test_pacer_dossier_shows_open_entries_the_plain_dossier_does_not(tmp_path):
    pacer = _env(tmp_path / "pacer", DR.fake_llm(quality=q_by_round(TABLE)))
    pacer.driver.run_forever(max_ticks=3000)
    prompts = [c.prompt for c in pacer.llm.calls if c.role == "manager"]
    shown = [p for p in prompts if HEAD in p]
    assert shown, "no PACER dossier showed the remedy map"
    assert all("- [weak] largest error component: remedy type A" in p and
               "- [untested] largest error component: remedy type B" in p for p in shown)
    plain = _env(tmp_path / "plain", DR.fake_llm(quality=q_by_round(TABLE)), policy_variant="plain")
    plain.driver.run_forever(max_ticks=3000)
    assert plain.driver._remedy_map()                    # the researcher keeps its map in A0 too
    prompts = [c.prompt for c in plain.llm.calls if c.role == "manager"]
    assert prompts and not any("remedy map" in p.lower() for p in prompts)

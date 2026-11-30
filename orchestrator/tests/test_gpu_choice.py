"""GPU choice by availability: sinfo parsing, Slurm gres choice, pool ranking."""
import os
import subprocess
from pathlib import Path

from rsi.sched import slurm as SL
from rsi.sched.base import Availability, JobSpec, choose_label
from rsi.sched.fake import FakeBackend, FakeClock
from rsi.sched.slurm_cluster import SlurmBackend
from rsi.sched.pool import Pool

from test_sched import FIX, NOW0, SITE, _run, _spec

GRES_TYPES = {"ampere": "a100", "hopper": "h100", "turing": "turing", "pascal": "pascal"}


# -- parsing -------------------------------------------------------------------------------------------------------------
def test_parse_gres_and_nodes():
    assert SL.parse_gres("gpu:ampere:3(IDX:0,2,5),gpu:1g.10gb:3(IDX:6-7,11)") == {"ampere": 3, "1g.10gb": 3}
    assert SL.parse_gres("gpu:4") == {"": 4} and SL.parse_gres("(null)") == {}
    nodes = SL.parse_sinfo_nodes((FIX / "sinfo.txt").read_text() + "garbage line\n")
    assert len(nodes) == 9
    g10 = next(n for n in nodes if n.node == "gpu10")
    assert g10.free("ampere") == 3 and g10.cpus_idle == 34 and g10.mem_free_mb == 1159500 - 188416
    assert [n.node for n in nodes if not n.usable] == ["gpu2", "gpu14"]


def test_free_gpus_limits_by_cpu_and_memory():
    nodes = SL.parse_sinfo_nodes((FIX / "sinfo.txt").read_text())
    free = SL.free_gpus(nodes, partition="gpu", type_of=GRES_TYPES, cpus=4, mem_gb=28)
    # gpu10: 3 free A100; gpu11: 3 free A100 but only 2 idle CPUs; gpu12 full; gpu13: 2 H100 (gpu14 is down)
    assert free == {"a100": 3, "h100": 2, "turing": 6}
    assert SL.free_gpus(nodes, partition="gpu", type_of=GRES_TYPES)["a100"] == 6  # no CPU/mem limit
    assert SL.free_gpus(nodes, partition="other", type_of=GRES_TYPES) == {}


def test_pending_backlog_counts_only_competing_jobs():
    text = "gpu|gres/gpu:ampere:1|Priority\ngpu|gres/gpu:ampere:1|Dependency\n" \
           "gpu|gres/gpu:hopper:1|Resources\ncpu|N/A|Priority\ngpu|gres/gpu:1|Priority\n"
    assert SL.parse_pending_backlog(text, type_of=GRES_TYPES) == {("gpu", "a100"): 1,
                                                                 ("gpu", "h100"): 1}
    assert SL.parse_pending_backlog(text, type_of=GRES_TYPES, untyped="x")[("gpu", "x")] == 1


def test_choose_label():
    speed = {"a100": 1.0, "h100": 2.0, "turing": 0.3}
    labels = ["a100", "h100", "turing"]
    assert choose_label(labels, None, speed) == "a100"
    assert choose_label(labels, Availability(free={"a100": 2, "h100": 1}), speed) == "h100"
    # our own pending job takes the only free H100 first
    assert choose_label(labels, Availability(free={"a100": 2, "h100": 1}, queued=1), speed) == "a100"
    # nothing free: the shortest competing queue per GPU
    av = Availability(free={}, backlog={"a100": 5, "h100": 1, "turing": 3})
    assert choose_label(labels, av, speed) == "h100"
    assert choose_label(labels, Availability(free={}), speed) == "a100"  # tie: preference order


# -- Slurm ---------------------------------------------------------------------------------------------------------------
class Slurm:
    def __init__(self, sinfo, pending="", mine=""):
        self.sinfo, self.pending, self.mine, self.calls = sinfo, pending, mine, []

    def __call__(self, cmd, timeout):
        self.calls.append(list(cmd))
        if cmd[0] == "sinfo":
            return 0, self.sinfo, ""
        if cmd[0] == "squeue":
            return 0, (self.pending if "PD" in cmd else self.mine), ""
        if cmd[0] == "sbatch":
            return 0, "1160001\n", ""
        return 0, "", ""


def _slurm(slurm, clock, **kw):
    return SlurmBackend("r1", runner=slurm, sleep=lambda s: None, user="alice", clock=clock, **{**SITE, **kw})


def test_slurm_chooses_gres_by_availability(tmp_path):
    clock = FakeClock()
    sinfo = (FIX / "sinfo.txt").read_text()
    s = Slurm(sinfo)
    b = _slurm(s, clock)
    b.speed = {"a100": 1.0, "h100": 2.0}
    spec = _spec(tmp_path, gpu="any")
    assert b.gpu_labels(spec) == ["a100", "h100"] and b.gpu_labels(_spec(tmp_path, gpu="a100")) == ["a100"]
    av = b.availability(spec)
    assert av.free["a100"] == 3 and av.free["h100"] == 2 and av.queued == 0
    assert b.choose_gres(spec) == "gpu:hopper:1"            # both free: the faster one
    assert "--gres=gpu:hopper:1" in b.sbatch_args(spec, "/x/job.sh")
    assert "--gres=gpu:ampere:1" in b.sbatch_args(_spec(tmp_path, gpu="a100"), "/x/job.sh")  # fixed for a100
    n = sum(c[0] == "sinfo" for c in s.calls)
    b.availability(spec)
    assert sum(c[0] == "sinfo" for c in s.calls) == n       # cached within avail_ttl_s
    # H100 node full, A100 free -> A100
    clock.advance(120)
    s.sinfo = sinfo.replace("gpu:hopper:2(IDX:0-1)", "gpu:hopper:4(IDX:0-3)")
    assert b.choose_gres(spec) == "gpu:ampere:1"
    # nothing free: the type with the shorter competing queue
    clock.advance(120)
    s.sinfo = "\n".join(l for l in s.sinfo.splitlines() if "ampere" not in l)
    s.pending = "gpu|gres/gpu:ampere:1|Priority\n" * 3 + "gpu|gres/gpu:hopper:1|Priority\n"
    assert b.choose_gres(spec) == "gpu:hopper:1"
    # sinfo failure: no information, first option
    clock.advance(120)
    s.sinfo = None
    b.runner = lambda cmd, t: (1, "", "boom") if cmd[0] == "sinfo" else s(cmd, t)
    assert b.availability(spec) is None and b.choose_gres(spec) == "gpu:ampere:1"


def test_slurm_single_option_never_probes(tmp_path):
    s = Slurm("")
    b = _slurm(s, FakeClock(), any_gres="gpu:turing:1")
    assert b.choose_gres(_spec(tmp_path, gpu="any")) == "gpu:turing:1"
    assert not any(c[0] == "sinfo" for c in s.calls)


# -- pool ----------------------------------------------------------------------------------------------------------------
# -- pool ranking --------------------------------------------------------------------------------------------------------
class Avail(FakeBackend):
    def __init__(self, name, clock, labels, av, **kw):
        super().__init__("r1", name=name, clock=clock, **kw)
        self.labels, self.av = labels, av

    def gpu_labels(self, spec):
        return list(self.labels)

    def availability(self, spec):
        return self.av


def test_pool_picks_by_free_gpus_and_speed(tmp_path):
    clock = FakeClock()
    factors = {"a100": 1.0, "v100": 0.4, "gh200": 1.6, "default": 1.0}
    main = Avail("slurm", clock, ["a100"], Availability(free={"a100": 1}))
    remote = Avail("remote", clock, ["v100", "gh200"], Availability(free={"v100": 3}))
    pool = Pool([main, remote], factors=factors)
    assert remote.speed == {"a100": 1.0, "v100": 0.4, "gh200": 1.6}
    spec = _spec(tmp_path, gpu="any")
    assert pool.pick(spec) is main                           # A100 free and faster than V100
    main.av = Availability(free={"a100": 1}, queued=1)       # our pending job will take it
    assert pool.pick(spec) is remote
    remote.av = Availability(free={"v100": 3, "gh200": 1})
    main.av = Availability(free={"a100": 1})
    assert pool.pick(spec) is remote                          # a free GH200 beats a free A100
    # nothing free anywhere: fewest of our jobs waiting, then the shortest queue
    main.av = Availability(free={}, backlog={"a100": 9})
    remote.av = Availability(free={}, backlog={"v100": 1, "gh200": 4})
    assert pool.pick(spec) is remote
    remote.av = Availability(free={}, backlog={"v100": 1}, queued=1)
    assert pool.pick(spec) is main                           # the remote backend already holds one of ours (limit 1)
    main.av = Availability(free={}, queued=1)
    assert pool.pick(spec) is None                          # hold: do not pile up in any queue
    run = _run(tmp_path / "run")
    assert pool.submit(run, spec) is None and not run.state["jobs"]
    main.av = None                                           # unknown availability still usable, after the rest
    assert pool.pick(spec) is main
    assert set(pool.availability(spec)) == {"slurm", "remote"}


def test_pool_without_availability_keeps_order(tmp_path):
    clock = FakeClock()
    a = FakeBackend("r1", name="a", clock=clock, max_gpus=1)
    b = FakeBackend("r1", name="b", clock=clock, max_gpus=1)
    pool = Pool([a, b])
    assert pool.pick(_spec(tmp_path, gpu="any")) is a
    assert pool.pick(_spec(tmp_path, gpu="none")) is a


def test_queued_jobs_only_block_their_own_gpu_type():
    from rsi.sched.base import Availability
    av = Availability(free={"turing": 1, "a100": 0}, queued=2, queued_by={"a100": 2})
    assert av.startable("turing") == 1 and av.startable("a100") == -2
    legacy = Availability(free={"turing": 1}, queued=2)            # types unknown: every pending job counts
    assert legacy.startable("turing") == -1


def test_pool_respects_avoid_backends():
    from test_sched import _spec
    clock = FakeClock(t=NOW0)
    a, b = FakeBackend("r", name="a", clock=clock), FakeBackend("r", name="b", clock=clock)
    pool = Pool([a, b], factors={"a100": 1.0}, clock=clock)
    spec = _spec(Path("/tmp/x"), gpu="any")
    assert pool.pick(spec).name == "a"
    from dataclasses import replace
    assert pool.pick(replace(spec, avoid_backends=("a",))).name == "b"


def test_config_sha_ignores_backends():
    from rsi.config import RunConfig
    c1 = RunConfig(run_id="r", arm="ours", task_path="/t", backends={"slurm": {"kind": "slurm"}})
    c2 = RunConfig(run_id="r", arm="ours", task_path="/t", backends={"slurm": {"kind": "slurm"}, "remote": {"kind": "remote"}})
    assert c1.sha() == c2.sha() and c1.legacy_shas()[0] != c2.legacy_shas()[0]


def test_backend_specific_queue_depth():
    from rsi.sched.base import Availability
    from test_sched import _spec
    clock = FakeClock(t=NOW0)
    a, b = FakeBackend("r", name="a", clock=clock), FakeBackend("r", name="b", clock=clock)
    pool = Pool([a, b], factors={"a100": 1.0}, clock=clock, max_queued_per_backend=1)
    full = Availability(free={"a100": 0}, queued=3)
    for x in (a, b):
        x.availability = lambda spec: full
        x.gpu_labels = lambda spec: ["a100"]
    spec = _spec(Path("/tmp/x"), gpu="any")
    assert pool.pick(spec) is None                      # both hold at the pool-wide limit of 1
    b.max_queued = 8
    assert pool.pick(spec).name == "b"                   # b accepts a deeper queue


def test_dispatch_does_not_stop_at_a_job_that_cannot_be_placed(tmp_path):
    """A job restricted to a full backend (avoid_backends) must not block later jobs that fit another backend."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_driver import Env
    env = Env(tmp_path)
    d = env.driver
    d.start()
    calls = []
    real = d.pool.submit

    def submit(run, spec):
        calls.append(spec.key)
        return None if len(calls) == 1 else real(run, spec)   # the first job cannot be placed
    d.pool.submit = submit
    d.tick()
    assert len(calls) >= 2                                    # dispatch went on after the unplaceable job

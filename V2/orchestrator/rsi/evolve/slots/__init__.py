"""Decision slots: small, pure functions with fixed signatures ``fn(view: dict, params: dict) -> dict``.

They read only the view the driver passes in (never the event log, files or network), so Loop C can later rewrite
their bodies under bounds and replay them on a frozen experiment tree. The defaults below implement standard
operations-research rules (PACER: option-value allocation, successive halving with audits, OCBA-style seed
allocation, curve pacing).
"""
from .allocate import allocate
from .early_stop import early_stop
from .phase_switch import phase_switch
from .promote import promote

SLOTS = {"allocate": allocate, "early_stop": early_stop, "promote": promote, "phase_switch": phase_switch}

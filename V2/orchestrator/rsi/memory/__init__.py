"""Versioned, validated, rebuildable memory for the RSI orchestrator (see ARCHITECTURE.md §6).

Layers: L0 raw logs (never deleted, reached through tools), L1 experiment cards, L2 rules and family summaries,
L3 run notebook; baseline arm: a single notes file. Every write is a ``memory_written`` event pointing to a
write-once artifact; numbers are always computed from State, never taken from LLM text.
"""
from ._base import DEFAULTS, MemoryValidationError, est_tokens, mem_config, primary_key
from .cards import (VERDICTS, Card, auto_verdict, build_card_numbers, card_id, is_stale, make_card, validate_card,
                    write_card)
from .context import ContextPack, build_baseline_context, build_context, rank_cards, store_context
from .families import (FamilySummary, build_family_numbers, make_family_summary, validate_family_summary,
                       write_family_summary)
from .metrics import (context_tokens_by_role, duplicate_idea_rate, jaccard, memory_size_over_time, node_tags,
                      process_metrics, repeat_failure_rate, tokenize)
from .notebook import NOTEBOOK_ID, Notebook, make_notebook, validate_notebook, write_notebook
from .notes import NOTES_ID, append_notes, current_notes, truncate_oldest
from .rules import (Rule, load_initial_rules, make_rule, parse_rules_markdown, seed_rules, validate_rule,
                    write_rule)
from .store import (active_rules, all_latest, audit_memory, cards_for_family, history, latest, latest_ref,
                    rebuild_views, recent_cards, render_views, stale_cards)

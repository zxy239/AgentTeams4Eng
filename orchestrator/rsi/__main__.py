"""``python -m rsi ...`` == ``python -m rsi.cli ...``."""
import sys

from rsi.cli import main

sys.exit(main())

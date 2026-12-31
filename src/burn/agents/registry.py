"""Every agent burn knows, in display order.

To add one: name it in :class:`~burn.model.Source`, write its module beside
this one, and list it here.
"""

import typing

from .antigravity import AntigravityAccount, AntigravityHarness
from .base import Account, Harness
from .claude import ClaudeAccount, ClaudeHarness
from .codex import CodexHarness

__all__ = ["ACCOUNTS", "HARNESSES"]

HARNESSES: tuple[Harness[typing.Any], ...] = (
    ClaudeHarness(),
    CodexHarness(),
    AntigravityHarness(),
)

# Codex has none: it writes its limits into its transcripts.
ACCOUNTS: tuple[Account, ...] = (ClaudeAccount(), AntigravityAccount())

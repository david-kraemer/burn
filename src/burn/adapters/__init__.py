"""The agents burn reads, registered in one place.

To add one: name it in :class:`~burn.model.Source`, write its module here, and
list its adapters below.
"""

import typing

from .antigravity import AntigravityHarness, AntigravityQuota
from .base import HarnessAdapter, QuotaAdapter
from .claude import ClaudeHarness, ClaudeQuota
from .codex import CodexHarness

__all__ = ["HARNESSES", "QUOTA_ADAPTERS", "HarnessAdapter", "QuotaAdapter"]

HARNESSES: tuple[HarnessAdapter[typing.Any], ...] = (
    ClaudeHarness(),
    CodexHarness(),
    AntigravityHarness(),
)

# Codex has none: it writes its limits into its transcripts.
QUOTA_ADAPTERS: tuple[QuotaAdapter, ...] = (ClaudeQuota(), AntigravityQuota())

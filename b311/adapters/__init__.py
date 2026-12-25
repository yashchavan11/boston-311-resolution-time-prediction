"""Normalize the two invented CSV layouts in memory."""
from b311.adapters.legacy import adapt_legacy
from b311.adapters.new_system import adapt_new_system

__all__ = ["adapt_legacy", "adapt_new_system"]

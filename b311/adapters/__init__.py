"""Source adapters: turn one raw City file into rows of the shared schema.

There is one adapter per source system, because the two systems differ in
column names, timestamp layout, status values, closure recording and
category vocabulary. Each adapter returns the normalised table together
with a report of everything it could not map, so that unmapped values are
counted instead of disappearing.
"""

from b311.adapters.legacy import adapt_legacy
from b311.adapters.new_system import adapt_new_system

__all__ = ["adapt_legacy", "adapt_new_system"]

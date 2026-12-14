"""Shared process-local builder save lock.

Kept in a tiny module so the scene planner can coordinate an apply commit with the Builder session
save without importing the heavier project/ComfyUI modules. The lock is re-entrant: a commit may call
store helpers that take the per-project timing lock while still holding this one.
"""

import threading

# One lock serializes all Builder session writes and the planner's apply commit. This mirrors the lock
# the Builder already used inside builder/project.py; it is deliberately process-wide so a commit and a
# normal session save can never interleave their read/validate/write cycles.
BUILDER_SAVE_LOCK = threading.RLock()

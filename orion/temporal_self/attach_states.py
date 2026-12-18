"""The state words a daydream outreach row may write on ``client_meta.attach.state``.

One owner. The chat_turn adapter, the fixture loader and the day-export drift test
all read this set. Importing it runs the ``orion.temporal_self`` package init, so a
reader needs the repo root and orion's dependencies on its path (the durable-runs
image and CI both have them).
"""

ATTACH_STATES = frozenset({"live", "reposted", "repost_refused", "missing", "off"})

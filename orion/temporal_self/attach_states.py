"""The state words a daydream outreach row may write on ``client_meta.attach.state``.

``off`` is not one: the sender's flag-off answer writes no attach at all (Orion's
second review of PR #5395, question 6), so the reader does not accept it.

One owner. The chat_turn adapter, the fixture loader and the day-export drift test
all read this set. Importing it runs the ``orion.temporal_self`` package init, so a
reader needs the repo root and orion's dependencies on its path (the durable-runs
image and CI both have them).
"""

ATTACH_STATES = frozenset({"live", "reposted", "repost_refused", "missing"})
# The chat row still records these when this message did not carry the file.
UNSHOWN_RECORD_STATES = frozenset({"missing", "repost_refused"})
# The file was available and this message left it out.
LEFT_OUT_STATES = frozenset({"live", "reposted"})

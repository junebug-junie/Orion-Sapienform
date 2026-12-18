"""The state words a daydream outreach row may write on ``client_meta.attach.state``.

One owner. The chat_turn adapter, the fixture loader and the day-export drift test
all read this set. It has no imports so the fixture loader can use it without
pulling in the adapter module.
"""

ATTACH_STATES = frozenset({"live", "reposted", "repost_refused", "missing", "off"})

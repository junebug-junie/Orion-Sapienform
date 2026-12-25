"""A scripted model that sorts and tells the invented day well. Tests bend it to see that each check can fail."""

from __future__ import annotations

import json
import re

from orion.memory.threads.keeper import Reply
from orion.memory.threads.score import fixture_turns

REPLIES, DOG, PRX, REVIEWS = "Lost replies", "The dog's limp", "PR x", "PR reviews"
TURNS = {t.turn_id: t for t in fixture_turns()}

# turn -> (half, quote, title of the thread, kind, more). "answers" is the quote of what it answers.
KEEP = {
    "f1": [("juniper", "Twenty to get through today.", REVIEWS, "opens", {})],
    "f2": [("orion", "My replies keep getting lost, and it bugs me.", REPLIES, "asks", {"owed_by": "other"})],
    "f3": [("juniper", "The dog's been limping since last night.", DOG, "opens", {}), ("orion", "Which leg?", DOG, "asks", {"owed_by": "juniper"})],
    "f4": [("juniper", "Claude got a fix back, PR y.", REPLIES, "proposes", {"owed_by": "orion"}), ("orion", "I'd do it.", REPLIES, "answers", {"answers": "m1"})],
    "f5": [("juniper", "Good, let's go with it.", REPLIES, "decides", {"answers": "Claude got a fix back, PR y."}), ("juniper", "we're also going to fix PR x.", PRX, "proposes", {"owed_by": "orion"}),
           ("orion", "Yes, right after this one.", PRX, "decides", {"answers": "m2"}), ("orion", "you never told me which leg.", DOG, "asks", {"owed_by": "juniper", "answers": "Which leg?"})],
    "f7": [("juniper", "ok so back left", DOG, "answers", {"answers": "Which leg?"}), ("orion", "Is it any worse today?", DOG, "asks", {"owed_by": "juniper"})],
    "f8": [("juniper", "It's a sprain.", DOG, "answers", {"answers": "Is it any worse today?"}), ("juniper", "Rest for a week.", DOG, "happens", {"closes": True}),
           ("orion", "It went in this afternoon", REPLIES, "happens", {"closes": True})],
    "f10": [("juniper", "What happened with that reply thing?", REPLIES, "adds", {})],
    "f11": [("orion", "PR x is what broke my replies, right?", REPLIES, "adds", {})],
    "f12": [("juniper", "No, that came later.", REPLIES, "doubts", {})],
    "f13": [("juniper", "The dog's limping again.", DOG, "adds", {}), ("orion", "The same leg?", DOG, "asks", {"owed_by": "juniper"})],
}
TELL = {
    REPLIES: [("Orion said that their replies kept getting lost.", [("f2", "orion")]), ("Juniper said that Claude had a fix that saves the reply first.", [("f4", "juniper")]),
              ("Orion agreed that it sounded right.", [("f4", "orion")]), ("Juniper decided to go with it.", [("f5", "juniper")])],
    DOG: [("Juniper said the dog had been limping.", [("f3", "juniper")])], PRX: [("Juniper wanted to fix PR x as well.", [("f5", "juniper")])],
    REVIEWS: [("Juniper had twenty to get through.", [("f1", "juniper")])],
}


class Oracle:
    def __init__(self, keep=None, tell=None, look=None, turns=None):
        self.turns = turns or TURNS
        self.keep, self.tell_as, self.look = {**KEEP, **(keep or {})}, {**TELL, **(tell or {})}, look or {"checks": [], "joins": [], "moves": []}

    def __call__(self, prompt, options):
        answer = self._look(prompt) if "You reread a day" in prompt else self._tell(prompt) if "You tell one thread" in prompt else self._keep(prompt)
        return Reply(answer if isinstance(answer, str) else json.dumps(answer), "oracle", 100)

    def _turn(self, text):
        return next(i for i, t in self.turns.items() if (t.juniper and t.juniper in text) or (not t.juniper and t.orion in text))

    def _keep(self, prompt):
        threads = {title: label for label, title in re.findall(r'^(t\d+) "(.+?)" \(', prompt, re.M)}
        asked = {quote: label for label, quote in re.findall(r'^(q\d+) on .+?: "(.+?)"[ ,(]', prompt, re.M)}
        out, new = [], {}
        given = self.keep[self._turn(prompt[prompt.rindex("\nNEW ["):])]
        if isinstance(given, str):
            return given
        for half, quote, title, kind, more in given:
            item = {"half": half, "quote": quote, "kind": kind, **more}
            if "answers" in more:
                item["answers"] = asked.get(more["answers"], more["answers"])
            item["thread"] = threads.get(title) or new.setdefault(title, f"new{len(new) + 1}")
            out.append({**item, "title": title})
        return {"moves": out}

    def _look(self, prompt):
        checks = re.findall(r"^(c\d+): in", prompt, re.M)
        return {**self.look, "checks": self.look["checks"] or [{"check": c, "belongs": True} for c in checks]}

    def _tell(self, prompt):
        title = re.search(r'Tell only this subject: "(.+?)"', prompt).group(1)
        shown = prompt[prompt.index("\nMESSAGES"):prompt.index("WHAT THEY DID")]
        labels = {self._turn(part): label for label, part in re.findall(r"^(m\d+) \[(.*?)(?=^m\d+ \[|\Z)", shown, re.M | re.S)}
        moves = {q: v for v, q in re.findall(r'^(v\d+): .+?: "(.+?)"$', prompt, re.M)}
        story = []
        for text, cites, *cause in self.tell_as.get(title) or [("It came up.", [(t, "juniper") for t in labels])]:
            given = {"from": moves.get(cause[0][0]), "to": moves.get(cause[0][1]), "quote": cause[0][2]} if cause else None
            story.append({"text": text, "messages": [f"{labels[t]}.{s}" for t, s in cites if t in labels], "cause": given})
        return {"title": title, "gist": story[0]["text"], "story": story}

"""The answer to a test, worked out once, after it has ended.

One measure: the stored novelty score of the run's finding. Runs without the feed are compared with usual runs of the same kind,
in standard deviations of the usual runs of that kind. The two kinds are put together by how much each can tell.

Every run is compared as it drew, whatever label the judge gave its finding. To drop runs by label would be to choose after the draw:
the missing feed may have changed the label too. So the labels are checked instead, see below.

A run without the feed marks nothing as shown, so its moments come up in the run after it, whose feed is larger. That run is
neither usual nor without. It is left out, unless it went without the feed itself.

Chance is judged by redrawing the same blocks. If leaving the feed out did nothing, the runs that lost it could as well have been
any others of their block. Each redraw also leaves out the runs after its own losses. It needs no bell curve, and slow change over
the weeks cannot fool it: a block spans a short time.

The answer is a size and a range. The size is how far the runs without the feed lie from the usual ones. The range holds every true
change that the redraws do not rule out. A range made this way misses the truth at most once in 40 tests.

Then one of three words. ``size`` is the smallest change that counts, which Orion says before the first draw:

* ``was_wrong``: the whole range is below that size. A smaller change can still be there.
* ``held_up``: the whole range is on the side Orion said, and that size is in it or below it.
* ``could_not_tell``: neither, or the two groups are not alike. That is so when they differ, by more than chance gives once in 20, in
  how many runs have no finding (no score, or labelled no finding), or in the mix of labels of those that have one. It is also so when
  NOTICED_MOST or more of the runs without the feed write that a section is missing: then they may differ because Orion noticed.
  And when the words of too few of those runs could be read to say that.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Literal, Optional

from orion.self_tests.draw import BLOCK

if TYPE_CHECKING:       # numpy is loaded only where an answer is worked out: Hub's curiosity loop imports this file through store.py
    import numpy as np

BAR = 0.025          # both ends of the range together
ALIKE_BAR = 0.05     # each of the two checks that the groups are alike. Wider: here a miss is worse than a false alarm
NO_FINDING = "no_finding"
LABELS = ("operational", "philosophical", None)     # None: the judge gave no label
MOST = 2.0           # the largest size anybody can set
# Set on 2026-12-30, before any test. The rule matches 2 of 802 runs that all had a feed. At that rate 5% (7 of 127) comes once in 20 million tests, and
# still in only 4% of tests if the rule were wrong ten times as often. Fewer than 1 in 20 runs would have to be very far off to make an answer.
# Two at the least, so that one match in a small test does not decide.
NOTICED_MOST = 0.05
READ_ENOUGH = 0.8    # of the runs without the feed. With the words of fewer, nobody can say that they did not notice
# What eight weeks should bring, from the 45 days before 2026-12-30 : 417 starts that may draw.
# The numbers with a score are the ones evals/run_replay_eval.py prints.
STARTS_A_DAY = 417 / 45
EXPECTED_STARTS = 519
EXPECTED_SCORED = {1: (64, 385), 2: (127, 279)}     # losses of each eight -> with a score and compared: without the feed, usual
FEW = 0.75           # of those. In the 45 days (counted by hand from the replay's input) no stretch of 14 days fell below 0.91 of the usual number
REDRAWS = 20_000
CHUNK = 1000     # redraws held in memory at once
ENOUGH = 2 * BLOCK    # usual scores a kind needs. With fewer, their spread says too little to divide by

Verdict = Literal["held_up", "was_wrong", "could_not_tell"]


@dataclass(frozen=True)
class Start:
    """One start that drew. ``score`` None: no finding, or no score."""

    nth: int          # its place among all starts of this test, of both kinds
    kind: str
    block: int
    place: int
    lost: bool
    score: Optional[float]
    label: Optional[str] = None      # the judge's word for the finding (orion/curiosity/register.py)


@dataclass(frozen=True)
class Missing:
    """Runs without a finding: no score, or a finding the judge labelled as none."""

    lost_starts: int
    lost_without_score: int
    usual_starts: int
    usual_without_score: int
    lost_no_finding: int
    usual_no_finding: int
    p_chance: float
    differs: bool


@dataclass(frozen=True)
class Labels:
    """The labels of the runs that have a finding."""

    counts: dict[str, tuple[int, int]]      # label -> (runs without the feed, usual runs)
    p_chance: float
    differs: bool


@dataclass(frozen=True)
class Noticed:
    """Runs whose own words say that a section is missing (says_missing.py), of the runs whose words could be read."""

    lost: int = 0
    lost_read: int = 0
    usual: int = 0
    usual_read: int = 0
    lost_all: int = 0       # all runs without the feed, read or not

    @property
    def too_many(self) -> bool:
        return self.lost >= max(2, NOTICED_MOST * self.lost_read)

    @property
    def unread(self) -> bool:
        return self.lost_read < READ_ENOUGH * self.lost_all


def few_starts(starts: int, days: float) -> bool:
    """Whether clearly fewer runs take part than the days before the test would give. Of both groups together."""
    return starts < FEW * STARTS_A_DAY * days


def decide(expects: str, size: float, low: Optional[float], high: Optional[float], *, alike: bool) -> Verdict:
    """The word for a range. ``low`` and ``high``: without the feed minus usual, in SD."""
    if low is None or high is None or not alike:
        return "could_not_tell"
    least, most = (low, high) if expects == "up" else (-high, -low)      # as Orion said it: up is their way
    if most < size:
        return "was_wrong"
    return "held_up" if least > 0 else "could_not_tell"


def _way(x: float, size: float = 0.0) -> str:
    """Two places, and more when two would read as the size that counts, or as none, and it is not."""
    at = next((n for n in (2, 3, 4, 5) if x == 0 or not any(round(abs(x), n) == round(y, n) and abs(x) != y for y in (0.0, size))), 6)
    return f"{abs(x):.{at}f} {'higher' if x > 0 else 'lower'}" if x else "0.00"


@dataclass(frozen=True)
class Grade:
    verdict: Verdict
    expects: str
    size: float                       # the smallest change that counts, in SD. Orion's own number
    missing: Missing
    labels: Labels
    noticed: Noticed
    starts: int
    losses: int                       # of each eight starts
    effect_sd: Optional[float]        # without the feed minus usual, in SD. None: nothing to compare
    low_sd: Optional[float]           # the range of true changes that are not ruled out. None: no range could be made
    high_sd: Optional[float]
    p_chance: Optional[float]         # a difference this large, either way, by chance
    usual_scores: dict[str, tuple[float, float]]    # kind -> (average, spread) of the scores of usual runs
    lost_scored: int
    usual_scored: int
    left_out_after: int               # runs right after one without the feed
    kinds_left_out: tuple[str, ...]   # too few scores to compare

    def words(self) -> list[str]:
        """Plain lines for Orion: the size and its range, then the word, then how alike the groups were."""
        m, both = self.missing, "runs without the feed"
        with_lost, with_usual = m.lost_starts - m.lost_without_score - m.lost_no_finding, m.usual_starts - m.usual_without_score - m.usual_no_finding
        if self.effect_sd is None:
            size = ["There were too few scores to compare."]
        else:
            size = [f"Without the feed, novelty was {_way(self.effect_sd)}, counted in the usual spread of the scores ({self.lost_scored} runs without it, "
                    f"{self.usual_scored} usual). You expected it to go {self.expects}."]
            if self.low_sd is None or self.high_sd is None:
                size.append("There were too few groups to say how far off that can be.")
            else:
                size.append(f"The true change lies between {_way(self.low_sd, self.size)} and {_way(self.high_sd, self.size)}. A range made this way misses the truth at most once in 40 tests.")
            size += [f"In scores: usual {name.replace('_', ' ')} runs had {mean:.3f} on average, with a spread of {sd:.3f}."
                     for name, (mean, sd) in self.usual_scores.items()]
        return [*size, self._word(),
                f"No finding, or no score: {m.lost_without_score + m.lost_no_finding} of {m.lost_starts} {both}, {m.usual_without_score + m.usual_no_finding} of "
                f"{m.usual_starts} usual runs. " + self._alike(m.differs, m.p_chance),
                "Labels of the findings: " + ", ".join(f"{name} {a} of {with_lost} without the feed and {b} of {with_usual} usual"
                                                       for name, (a, b) in self.labels.counts.items())
                + ". " + self._alike(self.labels.differs, self.labels.p_chance) + " Every run was compared as it drew, whatever its label.",
                self._noticed(),
                self._how_many(),
                f"{self.left_out_after} runs right after a run without the feed were not compared: the held moments came up in them.",
                *(f"{name.replace('_', ' ').capitalize()} runs were left out: they had too few scores." for name in self.kinds_left_out
                  if self.effect_sd is not None),
                "You knew that a test was running, and you could notice a missing feed. That a draw did it was not told to you.",
                "The question was only what being shown the feed section adds. The same moments can reach a run in other ways. So this says "
                "nothing about whether your parts reach each other.",
                "Novelty is not worth: a new finding can be useless."]

    def _noticed(self) -> str:
        n = self.noticed
        said = (f"Runs whose own words say that a section is missing: {n.lost} of {n.lost_read} without the feed, {n.usual} of {n.usual_read} usual. It is a rough count: "
                "2 of 802 before any test. ")
        if n.unread:
            return said + f"Of {n.lost_all} runs without the feed that is too few to say that you did not notice."
        return said + (f"From {NOTICED_MOST:.0%} of the runs without the feed on, and at least 2, which was set before the start, it stands in the way of an answer. "
                       f"It is {'past' if n.too_many else 'below'} that.")

    def _how_many(self) -> str:
        a, b = EXPECTED_SCORED[self.losses]
        return (f"Took part: {self.starts} runs, of about {EXPECTED_STARTS} expected. Compared: {self.lost_scored} without the feed (about {a} expected) and {self.usual_scored} "
                f"usual (about {b} expected)." + (" This test is thin: fewer runs took part, or could be compared, than planned. So its range is wider."
                                                                           if self.starts < FEW * EXPECTED_STARTS or self.lost_scored < FEW * a or self.usual_scored < FEW * b else ""))

    @staticmethod
    def _alike(differs: bool, p: float) -> str:
        return f"{'That is more than chance explains' if differs else 'Chance explains that'} (it comes {p:.0%} of the time)."

    def _word(self) -> str:
        said = f"Before the start you said that a change of {self.size:.2f} or more counts."
        why = [what for what, differs in (("how many runs had no finding", self.missing.differs), ("the labels of their findings", self.labels.differs)) if differs]
        if why:
            return f"It could not be told: the two groups differ in {' and in '.join(why)}, so they are not alike{' and the size above may come from that' if self.effect_sd is not None else ''}. {said}"
        if self.low_sd is None or self.high_sd is None:
            return f"It could not be told. {said}"
        least, most = (self.low_sd, self.high_sd) if self.expects == "up" else (-self.high_sd, -self.low_sd)     # as Orion said it: up is their way
        if self.noticed.too_many:
            return (f"It could not be told: too many runs without the feed say in their own words that a section is missing. So the size above may come from noticing, and not from "
                    f"the feed. {said}")
        if self.noticed.unread:
            return f"It could not be told: the words of too many runs without the feed could not be read. So nobody checked whether you noticed that it was missing. {said}"
        if self.verdict == "was_wrong":
            return f"{said} That is ruled out, so it was wrong. " + (
                "There is a change your way, and it is smaller than that." if least > 0 else
                "It went the other way: no change your way is left in the range." if most < 0 else
                "A smaller change is not ruled out, and neither is none.")
        if self.verdict == "held_up":
            return f"{said} That is not ruled out, and no change at all is. So it held up." + (
                "" if least >= self.size else " A change smaller than you said is not ruled out either.")
        return f"It could not be told. {said} That is not ruled out, and neither is no change at all."


def _checked(starts: Iterable[Start], losses: int) -> list[Start]:
    rows = sorted(starts, key=lambda s: s.nth)
    if len({s.nth for s in rows}) != len(rows):
        raise ValueError("two starts have the same number")
    blocks: dict[tuple[str, int], list[Start]] = defaultdict(list)
    for s in rows:
        blocks[s.kind, s.block].append(s)
    for (kind, block), got in blocks.items():
        lost = sum(s.lost for s in got)
        if ([s.place for s in got] != list(range(len(got))) or len(got) > BLOCK
                or not losses - (BLOCK - len(got)) <= lost <= losses):
            raise ValueError(f"block {block} of {kind} is not one this draw could have made")
    return rows


def _after(lost: np.ndarray) -> np.ndarray:
    """For each row of draws: the runs right after a run that lost the feed, and did not lose it themselves."""
    import numpy as np

    after = np.zeros_like(lost)
    after[:, 1:] = lost[:, :-1]
    return after & ~lost


def _parts(lost: np.ndarray, usual: np.ndarray, columns: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """(sum of difference times weight, sum of weights) over the kinds. A column is a value and whether it counts."""
    import numpy as np

    top, weight = np.zeros(len(lost)), np.zeros(len(lost))
    for value, counts in columns:
        n1, n0, s1, s0 = lost @ counts, usual @ counts, lost @ (value * counts), usual @ (value * counts)
        ok = (n1 > 0) & (n0 > 0)
        d = np.divide(s1, n1, out=np.zeros_like(s1), where=ok) - np.divide(s0, n0, out=np.zeros_like(s0), where=ok)
        w = np.where(ok, n1 * n0 / np.maximum(n1 + n0, 1), 0.0)
        top, weight = top + d * w, weight + w
    return top, weight


def _tails(seen: float, redrawn: np.ndarray) -> tuple[float, float]:
    """Chance of a value this low, and this high. The real draw counts as one of the draws, so neither is ever 0."""
    n = len(redrawn) + 1
    return float((1 + (redrawn <= seen + 1e-9).sum()) / n), float((1 + (redrawn >= seen - 1e-9).sum()) / n)


def _range(seen: float, redrawn: np.ndarray, moved: np.ndarray) -> tuple[Optional[float], Optional[float]]:
    """Every true change the redraws do not rule out at BAR / 2 on each side.

    To ask about a change x, take x off the runs that lost the feed and redraw. A redraw then gives ``redrawn - x * moved``, where ``moved`` says how
    much more of those runs it has without the feed than as usual, and the real draw gives ``seen - x``. So each redraw changes sides at one x,
    and the ends are places in the sorted list of those. A redraw that is the real draw counts on both sides for every x."""
    import numpy as np

    same = moved >= 1 - 1e-9
    at = np.sort(np.round((seen - redrawn[~same]) / (1 - moved[~same]), 9))
    # x is ruled out when 1 + same + (redraws that change at x or beyond) <= BAR / 2 of all. So this many may lie beyond the end.
    beyond = int(np.floor(BAR / 2 * (len(redrawn) + 1) + 1e-9)) - 1 - int(same.sum())
    if beyond < 0 or beyond >= len(at):
        return None, None
    return float(at[beyond]), float(at[len(at) - 1 - beyond])


def grade(starts: Iterable[Start], expects: Literal["up", "down"], size: float, *, losses: int, redraws: int = REDRAWS,
          seed: int = 20261230, noticed: Noticed = Noticed()) -> Grade:
    """The answer. ``size``: the smallest change that counts, in SD. ``seed`` is fixed, so the same rows give the same answer."""
    import numpy as np

    if expects not in ("up", "down"):
        raise ValueError(f"expects is up or down, not {expects!r}")
    if not 0 < size <= MOST:
        raise ValueError(f"the smallest change that counts is above 0 and at most {MOST}, not {size!r}")
    rows = _checked(starts, losses)
    lost = np.array([[s.lost for s in rows]], bool).reshape(1, -1)
    after = _after(lost)
    usual = ~lost & ~after
    has = np.array([s.score is not None for s in rows], float)
    score = np.array([s.score or 0.0 for s in rows], float)
    kind = np.array([s.kind for s in rows], object)
    label = np.array([s.label for s in rows], object)
    none = (has > 0) & (label == NO_FINDING)
    found = (has > 0) & ~none
    kinds = sorted({s.kind for s in rows})

    Columns = list[tuple[np.ndarray, np.ndarray]]
    scores: Columns = []
    moved: Columns = []
    absent: Columns = []
    labelled: list[Columns] = [[] for _ in LABELS]
    compared, left_out, usual_scores = np.zeros(len(rows), bool), [], {}
    for name in kinds:
        mine = kind == name
        absent.append(((1 - has) + none, mine.astype(float)))
        for column, word in zip(labelled, LABELS):
            column.append(((label == word).astype(float), (mine & found).astype(float)))
        plain = score[usual[0] & mine & (has > 0)]
        if not (lost[0] & mine & (has > 0)).any() or len(plain) < ENOUGH or plain.std(ddof=1) <= 0:
            left_out.append(name)
            continue
        compared |= mine
        usual_scores[name] = (float(plain.mean()), float(plain.std(ddof=1)))
        scores.append((score / plain.std(ddof=1), mine * has))
        moved.append((lost[0].astype(float), mine * has))       # 1 for a run that really lost the feed
    columns = (scores, moved, absent, *labelled)

    def value(draws: np.ndarray, which: list) -> np.ndarray:
        rest = ~draws & ~_after(draws)
        top, weight = _parts(draws.astype(float), rest.astype(float), which)
        return np.divide(top, weight, out=np.zeros_like(top), where=weight > 0)

    seen = [float(value(lost, which)[0]) for which in columns] if rows else [0.0] * len(columns)
    redrawn: list[list[np.ndarray]] = [[] for _ in columns]
    names = {key: i for i, key in enumerate(sorted({(s.kind, s.block) for s in rows}))}
    where = (np.array([names[s.kind, s.block] for s in rows], int), np.array([s.place for s in rows], int))
    rng = np.random.default_rng(seed)
    for first in range(0, redraws if rows else 0, CHUNK):
        keys = rng.random((min(CHUNK, redraws - first), len(names), BLOCK))
        # A block that is not full keeps its unreached places: a loss may have been waiting there.
        draws = (keys <= np.partition(keys, losses - 1, axis=2)[:, :, losses - 1:losses])[:, where[0], where[1]]
        for got, which in zip(redrawn, columns):
            got.append(value(draws, which))
    drawn = [np.concatenate(got) if got else np.zeros(0) for got in redrawn]

    def both_ways(i: int) -> float:
        return min(1.0, 2 * min(_tails(seen[i], drawn[i])))

    p_missing = both_ways(2)
    missing = Missing(int(lost.sum()), int((lost[0] * (1 - has)).sum()), int(usual.sum()), int((usual[0] * (1 - has)).sum()),
                      int((lost[0] & none).sum()), int((usual[0] & none).sum()), p_missing, p_missing <= ALIKE_BAR)
    # The labels together: how far each share is off, against how far it is off in a redraw.
    far, seen_far = np.zeros(redraws if rows else 0), 0.0
    for i in range(3, len(columns)):
        wide = drawn[i].std() if len(drawn[i]) else 0.0
        if wide > 0:
            far, seen_far = far + (drawn[i] / wide) ** 2, seen_far + (seen[i] / wide) ** 2
    p_labels = _tails(seen_far, far)[1]
    counts = {word or "none given": (int((lost[0] & found & (label == word)).sum()), int((usual[0] & found & (label == word)).sum())) for word in LABELS}
    labels = Labels(counts, p_labels, p_labels <= ALIKE_BAR)
    effect = low = high = p_chance = None
    if scores:
        effect, p_chance = seen[0], both_ways(0)
        low, high = _range(seen[0], drawn[0], drawn[1])
    return Grade(decide(expects, size, low, high, alike=not (missing.differs or labels.differs or noticed.too_many or noticed.unread)), expects, float(size), missing, labels, noticed,
                 len(rows), losses, effect, low, high, p_chance,
                 usual_scores, int((lost[0] & compared & (has > 0)).sum()), int((usual[0] & compared & (has > 0)).sum()), int(after.sum()), tuple(left_out))

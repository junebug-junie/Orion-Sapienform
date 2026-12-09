## Why this exists

Pull requests say which files moved. A person still cannot tell why the work exists, which larger effort it belongs to, or what it leaves undone. Many tickets are written so that only an agent searching the repo can tell what they mean.

## The broader arc

No broader arc found. Searched open issues and the design specs for an existing epic about pull request descriptions or review templates. This sits beside Orion's eight review questions and the technical pull request report. It does not continue a named epic.

## What came before

This is the first change in this work. The technical report and Orion's review questions stay as they are.

## Related tickets

No related ticket turned up. Searched open issues for pull request descriptions, review templates, and plain-language writeups.

## What this changes

This pull request adds a design spec only. Nothing on the running system changes. Agents do not write the brief yet, and the check that would refuse a pull request without one does not exist yet. Not verified on the running system, because there is nothing to run.

## What this does not do

It does not install the skill or the hook. It does not rewrite old tickets. It does not change how Orion reviews code. It does not build anything until Juniper asks for the patch.

## Summary

- A design for six parts at the top of every pull request an agent opens: why it exists, the broader arc, what came before, the related tickets in plain words, what it changes, and what it does not do.
- A skill makes the agent look those up. A hook on Cursor and Claude refuses the pull request when a part is missing or empty.
- The technical report stays after the brief, unchanged.
- Spec: `docs/superpowers/specs/2026-12-07-plain-language-pull-request-brief-design.md`

## Outcome moved

A person can read, in the spec, what a future pull request will have to say before the file list. No runtime behavior moves in this pull request.

## Tests run

```text
No code in this pull request. No tests run.
```

## Risks / concerns

- Severity: low
- Concern: the hook is specified but not built, so nothing refuses a pull request that skips the brief yet.
- Mitigation: the next patch builds the skill, the hook, and the tests. It waits on Juniper.

Made with [Cursor](https://cursor.com)

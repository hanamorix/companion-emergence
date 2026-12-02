# CLAUDE.md

Rules for Claude Code when working in this repo. Two-person project; the goal is to prevent us from stepping on each other's work.

## Never commit to main

Before any edit, check the current branch:

```bash
git branch --show-current
```

If it's `main`, stop and create a branch: `git checkout -b <username>/<short-description>`. Ask the user for their name if you don't know it. Never commit or push to `main` directly, even for "small" changes.

## Draft PR early, not late

After the first commit on a new branch, remind the user to push and open a **draft** PR:

```bash
git push -u origin <branch-name>
```

Then prompt: "Push done — open a draft PR now so the other dev can see you're working on this area." Don't wait until the work is finished. The draft PR is a coordination signal, not a review artifact.

## Check for collisions before starting new work

When the user says they want to start work on something new, before writing any code:

1. Ask if there's an existing issue for it, or check `gh issue list` if the GitHub CLI is available.
2. Check open PRs (`gh pr list`) to see if the other dev is already touching related files.
3. If there's overlap, flag it and suggest they coordinate in Discord before proceeding.

If an issue exists, remind the user to assign themselves before starting.

## Keep branches current

If the user has been working on a branch for more than a day or two, suggest catching up to main:

```bash
git checkout main && git pull && git checkout - && git merge main
```

Small merges are cheap; stale branches are painful. Nudge, don't nag.

## Don't create coordination files in the repo

Do not create `WIP.md`, `CLAIMS.md`, `TODO.md`, or similar files intended to track who's working on what. Draft PRs and assigned issues do that job. Adding a tracking file moves the coordination problem into the repo itself and creates its own merge conflicts.

## Commits and PRs

- Commit messages: imperative mood, present tense ("fix provider path resolution," not "fixed" or "fixes").
- **Closing issues: one `Closes #N` line per issue, in the PR description.** For every issue a PR resolves, put a separate `Closes #N` line in the PR **description** — not in a commit body, not as a prose list. "closes #43; #72/#120" closes only #43; the bare `#72/#120` close nothing. Two issues means two lines: `Closes #72` and `Closes #120`. (`Fixes` and `Resolves` are equivalent keywords.)
- **Squash-merge only honors keywords in the PR description.** On a squash-merge, GitHub ignores closing keywords in individual commit messages — so the `Closes #N` lines must live in the PR body to survive.
- **Verify after merge.** Once merged, confirm each referenced issue actually closed and manually close any that didn't.
- **Stacked PRs merge bottom-up, each into main — never into another PR's branch.** When the PR below merges, GitHub deletes its branch (delete-branch-on-merge, on since 2026-09-25) and retargets the next PR to main. The `stack-guard` check (#282) is red on any PR whose base isn't main, and a post-merge alarm comments on a PR merged into anything else. Both are advisory — required checks apply to the PR's base branch, so none can block a stacked merge — so don't merge through a red `stack-guard`. The rule is "base must be main", not "the PR below has merged": in the F2 incident (#281), #274 merged into #271's branch 36 s after #271 reached main. Full rationale: `CONTRIBUTING.md`, "Stacked pull requests". After the PR below is squash-merged, rebase the next PR with `git rebase --onto origin/main <below's last head commit> <branch>` before marking it ready (recipe and why: same section, #407).
- Don't squash unrelated changes into one commit. If the user is fixing two different things, suggest two branches.
- **The front page is pinned** (`docs/readme/PIN.sha256`). Run `python scripts/check_readme_pin.py --update` only in a commit that makes a README change the user asked for; when the pin check is red otherwise, restore `README.md` and `docs/readme/` from `main`. (Human-facing version in `CONTRIBUTING.md`.)
- **Out-of-scope follow-ups → a new issue, not a PR-body note.** When you spot follow-up work during a PR that's outside that PR's scope, file it as its own issue rather than leaving a "follow-up" note in the PR description — PR-body notes get lost on merge; issues stay tracked. (Human-facing version in `CONTRIBUTING.md`.)

## When in doubt

If a situation isn't covered here and it's about coordination between the two devs, err on the side of surfacing it to the user rather than proceeding silently. "The other dev has an open PR touching this file — want me to keep going or check with them first?" is almost always the right move.

See `CONTRIBUTING.md` for the human-facing version of this workflow.

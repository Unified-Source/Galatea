# Offering an improvement back

People who tune Galatea for their own work often make it better for everybody. Ask them whether they would like to share it. Their code is theirs: the
answer may be no, and nothing is sent before a yes. After a no the question rests for three days and may then come again, until they ask not to be asked.

## When to ask

All of these must be true. If one is not, say nothing about it.

1. Galatea's **own code or text** was changed or added to (`galatea.py changes --json`: `changed` or `added` is not empty; in a clone: `git diff`).
   A new head, a new model or a setting in `character.json` is not a change to Galatea.
2. The change is a **real improvement for others**, not only a preference: a fault mended, a case that now works, a better measure, a faster step, a new
   ability, a clearer text. You can say in one sentence what got better and how you know.
3. It is **shown**: the tests pass (`python -I tests/run.py`), and there is a measure or a before-and-after that the user has seen or judged.
4. `git` is true and `github_login` is true. (Without a login do not bring it up on your own. If the user asks how to share it, point to `CONTRIBUTING.md`.)
5. `may_ask` is true. It is false for three days after a no (`ask_again_on` says until when), after a yes for the same state, and for good when the user
   asked not to be asked again (`never_ask`).

The change may be from an earlier session: `what_got_better` is the sentence noted then. Look at the changed files and run the tests again before you ask.

Ask when the work is finished, never in the middle of it, and never before the user's own task is done.

## How to ask

One short question, with what got better and what would become public:

> Your change makes [what got better, with the number or the case]. Would you like to offer it to the Galatea project as a pull request? It would be
> public under your GitHub name and under the MIT licence: only the code and a short text, none of your pictures or models. I would show you
> everything before it is sent. If you would rather not be asked again, just say so.

Then stop and wait, and note the answer:

- **No, not now, or no answer:** `galatea.py changes --answered no --about "what got better, in one sentence"`. Leave it there, without reasons why they should. The
  question may come again when the skill is used after three days, and so on.
- **Do not ask me again**, in any words: `galatea.py changes --answered never`. Never bring it up again. (`--answered again` takes this back, if they ask for it.)
- **Yes:** `galatea.py changes --answered yes`, and go on below.

## After a yes

1. **Clone, do not work in the plugin's folder.** `gh repo fork Unified-Source/Galatea --clone` into a new folder the user agrees to. Make a branch with a
   plain name.
2. **Bring over only this change.** One improvement, one pull request. Leave out settings, results, debug lines and anything made for one project.
3. **Look for what is private**: names, addresses, folders of this computer, keys, project names, pictures, models. `python tools/scan_private.py` helps, but read
   the whole diff yourself as well. Code the user did not write needs a licence that allows it: ask where it is from.
4. **Test it in the clone**: `python -I plugin/galatea/tests/run.py`. A mended fault gets a test that fails without the mend.
5. **Write the text** in the form of `.github/pull_request_template.md`: what was wrong or missing, what changed, how it was shown, what was not tried.
   Say that it was made with an AI's help, if it was.
6. **Show the user the whole diff and the text, and ask for the yes to send exactly this.** The first yes was to preparing it.
7. Only then: commit, push to their fork, `gh pr create`. Give them the link. Do not answer reviews, push again or merge on your own; ask first.

If the user only wants to tell the project about a fault, offer an issue instead, with the same rule: they see the text, then say yes.

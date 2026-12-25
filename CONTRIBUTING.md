# Offering a change

Thank you for thinking of it. Mended faults, cases that now work, clearer sentences and faster steps are all welcome.

If you work with Claude Code, the skill does most of this for you: when you have improved Galatea's code, it asks once whether you would like to share it, and
prepares the pull request after your yes. By hand it goes like this.

1. Fork and clone the repository, and make a branch.
2. One improvement in one pull request.
3. Run the tests: `python -I plugin/galatea/tests/run.py`, and with `--blender` when you changed a step that uses Blender. A mended fault gets a test that fails without the mend.
4. Look through your diff for anything private: names, folders of your computer, keys, pictures. `python tools/scan_private.py` helps with that.
5. Open the pull request and fill in its form.

## What fits

- It runs on the user's own computer and sends nothing anywhere.
- A person decides about a shape or a look. Checks may stop a piece; they do not approve it.
- No new package without a good reason, and none whose licence forbids selling what was made with it.
- Code, texts and pictures are your own, or their licence allows passing them on under MIT. Say where they are from.
- No portraits of real people, no models or pictures from games or shops, not even in tests.
- Plain sentences in messages: what is wrong, and what to do.

By opening a pull request you offer your change under the project's [MIT licence](LICENSE). Your GitHub name and what you write there are public.

Faults and wishes are just as welcome as an issue, without any code.

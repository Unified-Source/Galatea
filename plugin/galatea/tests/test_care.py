"""places, doctor, setup and changes.   python -I tests/test_care.py"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import care
import places


class Whole(unittest.TestCase):
    def test_no_step_uses_a_name_it_never_made(self):
        """the steps in Blender and on the card run in no test, so a value that was lost on the way shows here"""
        import ast
        import builtins
        for p in sorted(CODE.rglob("*.py")):
            t = ast.parse(p.read_text(encoding="utf-8"))
            known = set(dir(builtins)) | {"__file__"}
            for n in ast.walk(t):
                if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                    known.add(n.id)
                elif isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.ExceptHandler)):
                    known.add(n.name)
                elif isinstance(n, ast.arg):
                    known.add(n.arg)
                elif isinstance(n, ast.alias):
                    known.add((n.asname or n.name).split(".")[0])
            self.assertEqual(sorted({n.id for n in ast.walk(t) if isinstance(n, ast.Name)} - known), [], p.name)


class Care(unittest.TestCase):
    def setUp(self):
        self.old, self.t = dict(os.environ), tempfile.TemporaryDirectory()
        self.at = Path(self.t.name)
        os.environ.update(GALATEA_HOME=str(self.at / "home"), GALATEA_OUT=str(self.at / "out"))
        for k in ("GALATEA_BLENDER", "GALATEA_GODOT", "GALATEA_PYTHON_HEADS"):
            os.environ.pop(k, None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.old)
        self.t.cleanup()

    def said(self, f, *a):
        o = io.StringIO()
        with contextlib.redirect_stdout(o):
            code = f(list(a))
        return code, o.getvalue()

    def test_a_named_blender_that_is_not_there_is_said(self):
        os.environ["GALATEA_BLENDER"] = str(self.at / "blender.exe")
        with self.assertRaisesRegex(places.Missing, "not there"):
            places.blender()

    def test_the_environment_wins_over_the_settings(self):
        for n in ("a", "b"):
            (self.at / n).write_text("")
        places.remember(blender=self.at / "a")
        self.assertEqual(places.blender(), self.at / "a")
        os.environ["GALATEA_BLENDER"] = str(self.at / "b")
        self.assertEqual(places.blender(), self.at / "b")

    def test_doctor_changes_nothing(self):
        self.said(care.doctor)
        self.assertEqual(list(self.at.iterdir()), [])

    def test_setup_fetches_nothing_without_a_yes(self):
        os.environ["GALATEA_PYTHON_HEADS"] = ""
        code, text = self.said(care.setup, "heads")
        self.assertEqual(code, 3)
        self.assertIn("Nothing was fetched", text)
        self.assertIn("BSD", text)
        self.assertEqual(list(self.at.iterdir()), [])

    def test_a_step_does_not_see_the_users_python_settings_or_the_net(self):
        os.environ["PYTHONPATH"] = "x"
        e = places.quiet_env()
        self.assertNotIn("PYTHONPATH", e)
        self.assertEqual(e["HF_HUB_OFFLINE"], "1")

    def plugin(self):
        """a small plugin with a release list, in place of the real one"""
        p = self.at / "plugin"
        (p / "galatea").mkdir(parents=True)
        (p / "galatea/a.py").write_bytes(b"one\ntwo\n")
        (p / "galatea/b.py").write_bytes(b"b\n")
        old, care.PLUGIN = care.PLUGIN, p
        self.addCleanup(setattr, care, "PLUGIN", old)
        (p / "release.json").write_text(json.dumps(dict(files={k: care.fingerprint(f) for k, f in care.files().items()})))
        return p

    def test_the_login_is_read_on_this_pc_and_github_is_not_asked(self):
        said = []
        with patch.object(care.shutil, "which", lambda n: n), patch.object(care.subprocess, "run", lambda a, **k: said.append(a) or care.subprocess.CompletedProcess(a, 0, b"somebody\n")):
            self.assertEqual(care.github(), dict(git=True, github_login=True))
        self.assertEqual([a[1:3] for a in said], [["config", "get"]])  # `gh auth status` would go online

    def test_an_older_python_is_told_before_pip_fails(self):
        with patch.object(care.sys, "version_info", (3, 10, 9)):
            self.assertIs(care.look()[0][1], False)

    def test_setup_stops_at_an_older_python_before_it_makes_anything(self):
        ran = []
        with patch.object(care.sys, "version_info", (3, 10, 9)), patch.object(places, "has_modules", lambda *a: False), patch.object(care.subprocess, "run", lambda a, **k: ran.append(a)):
            with self.assertRaisesRegex(places.Missing, "3.11"):
                care.setup(["heads", "--yes"])
        self.assertEqual(ran, [])

    def test_changes_finds_what_was_changed_and_not_the_line_ends(self):
        p = self.plugin()
        (p / "galatea/a.py").write_bytes(b"one\r\ntwo\r\n")
        c = care.compare()
        self.assertEqual((c["changed"], c["added"], c["removed"]), ([], [], []))
        (p / "galatea/a.py").write_bytes(b"one\nthree\n")
        (p / "galatea/new.py").write_bytes(b"x")
        (p / "galatea/b.py").unlink()
        c = care.compare()
        self.assertEqual((c["changed"], c["added"], c["removed"]), (["galatea/a.py"], ["galatea/new.py"], ["galatea/b.py"]))

    def test_after_a_no_the_question_rests_three_days_and_comes_again(self):
        p = self.plugin()
        was, care.github = care.github, lambda: dict(git=True, github_login=True)
        self.addCleanup(setattr, care, "github", was)
        (p / "galatea/a.py").write_bytes(b"better\n")
        day = [care.datetime.date(2026, 1, 30)]
        may = lambda: json.loads(self.said(care.changes, "--json")[1])["may_ask"]
        with patch.object(care, "today", lambda: day[0]):
            self.assertTrue(may())
            for _ in range(3):  # and again after every no
                self.said(care.changes, "--answered", "no", "--about", "thick glasses")
                self.assertFalse(may())
                (p / "galatea/a.py").write_bytes(b"better still\n")  # a further change does not bring the question back sooner
                self.assertFalse(may())
                day[0] += care.datetime.timedelta(days=2)
                self.assertFalse(may())
                day[0] += care.datetime.timedelta(days=1)
                self.assertTrue(may())
            self.assertEqual(json.loads(self.said(care.changes, "--json")[1])["what_got_better"], "thick glasses")
            self.said(care.changes, "--answered", "never")
            day[0] += care.datetime.timedelta(days=400)
            self.assertFalse(may())
            self.said(care.changes, "--answered", "again")
            self.assertTrue(may())
            self.said(care.changes, "--answered", "yes")
            day[0] += care.datetime.timedelta(days=30)
            self.assertFalse(may())  # this state was offered
            (p / "galatea/a.py").write_bytes(b"better once more\n")
            self.assertTrue(may())  # another change is another question
            self.assertEqual(self.said(care.changes, "--answered")[0], 2)

    def test_no_file_names_a_folder_of_a_pc(self):
        n = 0
        for f in CODE.rglob("*"):
            if f.suffix in (".py", ".gd", ".gdshader", ".json", ".txt") and "__pycache__" not in f.parts and f != Path(__file__).resolve():
                t = f.read_text(encoding="utf-8")
                self.assertIsNone(re.search(r"(?<![A-Za-z])[A-Z]:[/\\](?!n\b)[A-Za-z]{2}", t), f)
                n += 1
        self.assertGreater(n, 40)

    def test_every_page_the_skill_names_is_there(self):
        skill = CODE.parent / "skills/galatea"
        for f in [skill / "SKILL.md", *(skill / "references").glob("*.md")]:
            for link in re.findall(r"\]\(([^)#]+\.md)\)", f.read_text(encoding="utf-8")):
                self.assertTrue((f.parent / link).is_file(), (f.name, link))


if __name__ == "__main__":
    unittest.main(verbosity=1)

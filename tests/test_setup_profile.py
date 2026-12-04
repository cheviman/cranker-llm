"""2.1.0's tests: setup.py and a profile that needs a newer llama.cpp than the pinned one (Qwen4 needs b12973).

    py -m unittest discover -s tests -v

Standard library only."""
import os
import sys
import unittest
from test_worker import Home, SCRIPTS, load


class SetupProfile(unittest.TestCase):
    def test_llama_tag(self):
        h = Home(self, serve=False)
        setup = load(SCRIPTS / "setup.py", h)
        self.assertEqual(setup.llama_tag({}), setup.LLAMA_TAG)
        self.assertEqual(setup.llama_tag({"llama_min": 12973}), "b12973")
        self.assertEqual(setup.llama_tag({"llama_min": 11556}), setup.LLAMA_TAG)

    def test_server_build_reads_the_build_from_version(self):
        h = Home(self, serve=False)
        setup = load(SCRIPTS / "setup.py", h)
        if os.name == "nt":
            path = h.dir / "fake-server.cmd"
            path.write_text("@echo version: 1.1.0-dev (build 12973, commit 59b716523)\n", encoding="utf-8")
        else:
            path = h.dir / "fake-server"
            path.write_text('#!/bin/sh\necho "version: 1.1.0-dev (build 12973, commit 59b716523)"\n', encoding="utf-8")
            path.chmod(0o755)
        self.assertEqual(setup.server_build(path), 12973)

    def test_server_build_of_a_binary_that_prints_no_build_is_none(self):
        h = Home(self, serve=False)
        setup = load(SCRIPTS / "setup.py", h)
        if os.name == "nt":
            path = h.dir / "fake-server.cmd"
            path.write_text("@echo llama-server\n", encoding="utf-8")
        else:
            path = h.dir / "fake-server"
            path.write_text('#!/bin/sh\necho "llama-server"\n', encoding="utf-8")
            path.chmod(0o755)
        self.assertIsNone(setup.server_build(path))

    def test_server_build_of_a_path_that_does_not_exist_is_none(self):
        h = Home(self, serve=False)
        setup = load(SCRIPTS / "setup.py", h)
        self.assertIsNone(setup.server_build(h.dir / "no-such-server"))


if __name__ == "__main__":
    unittest.main()

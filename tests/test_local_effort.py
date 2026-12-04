"""2.1.0's tests: --effort reaches the local server in the names its chat template accepts. On 04-12-2026 Qwen4's
template refused --effort medium with HTTP 500: it takes xhigh, high, low and off, where Qwen3.8's took xhigh, medium
and low.

    py -m unittest discover -s tests -v

Standard library only.
"""
import unittest

from test_worker import Home, FAKE, get


class LocalEffort(unittest.TestCase):
    def home(self, efforts):
        h = Home(self, serve=False)
        path = h.dir / "template.jinja"
        path.write_text(
            "{%- if reasoning_effort is not none and reasoning_effort not in ("
            + ", ".join(repr(e) for e in efforts)
            + ") -%}{{ raise_exception(\"bad effort\") }}{%- endif -%}",
            encoding="utf-8",
        )
        h.start(FAKE, "--port", h.port, "--record", h.record, "--chat-template-file", str(path))
        h.wait(lambda: get(h.port, "/health"), "the fake server did not come up")
        return h

    def sent_effort(self, h, effort):
        rc, out, err = h.worker("ask", "--local", "--think", "--effort", effort, "-o", "a.md",
                                "-p", "[[say:ok]]")
        self.assertEqual(rc, 0, out + err)
        return h.requests()[-1]["chat_template_kwargs"]["reasoning_effort"]

    def test_qwen4_efforts(self):
        h = self.home(["xhigh", "high", "low", "off"])
        self.assertEqual(self.sent_effort(h, "medium"), "high")
        self.assertEqual(self.sent_effort(h, "low"), "low")
        self.assertEqual(self.sent_effort(h, "xhigh"), "xhigh")

    def test_qwen38_efforts(self):
        h = self.home(["xhigh", "medium", "low"])
        self.assertEqual(self.sent_effort(h, "medium"), "medium")

    def test_no_check_in_the_template_sends_medium_as_is(self):
        h = Home(self)
        self.assertEqual(self.sent_effort(h, "medium"), "medium")


if __name__ == "__main__":
    unittest.main()

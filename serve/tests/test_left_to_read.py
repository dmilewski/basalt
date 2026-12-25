"""The waiting line counts the tokens a prompt has left to read, not its whole length."""
import json
import threading
import types
import unittest
import urllib.request

from serve.engine.process_slots import common_start
from serve.tests.test_parallel import ParallelCase


class CommonStartTest(unittest.TestCase):
    def test_lengths(self):
        for a, b, n in (("", "", 0), ("", "x", 0), ("abc", "abc", 3), ("abc", "abcd", 3), ("abcd", "abxd", 2), ("x", "y", 0),
                        ("ą" * 5000 + "b", "ą" * 5000 + "c", 5000)):
            self.assertEqual(common_start(a, b), n)
            self.assertEqual(common_start(b, a), n)


class LeftToReadTest(ParallelCase):
    def left(self, text, size, **kw):
        return self.engine._left_to_read(types.SimpleNamespace(text=text), size, **kw)

    def test_only_a_prompt_that_goes_on_from_a_slots_text_counts_less(self):
        self.start(3)
        e = self.engine
        old = "".join(f"line {i}\n" for i in range(3000))
        e.slot_prompt[1], e.slot_held[1] = (old, 10000), 10500
        self.assertEqual(self.left(old + "new", 10100), 100)
        self.assertEqual(self.left("other " * 5000, 10100), 10100, "an unrelated prompt as long as an idle chat counts in full")
        half = self.left(old[:len(old) // 2] + "changed " * 1000, 10000)
        self.assertTrue(4900 <= half <= 5100, half)
        e.slot_held[1] = 3000                               # the slot kept only a part
        self.assertEqual(self.left(old + "new", 10100), 7100)
        e.slot_busy[1] = True                               # another request runs in it
        self.assertEqual(self.left(old + "new", 10100), 10100)
        e.slot_busy[1] = False
        self.assertEqual(self.left(old + "new", 10100, covered=9000), 1100, "the engine's own count goes first")

    def test_a_conversation_moved_out_of_its_slot_still_counts_less(self):
        self.start(3)
        e = self.engine
        a, b = "first chat " * 900, "second chat " * 900
        e._note_prompt(0, types.SimpleNamespace(text=a), 3000)
        e._hold(0, 3050)
        e._note_prompt(0, types.SimpleNamespace(text=b), 3000)       # the slot goes to another conversation
        e._hold(0, 3000)
        self.assertEqual(self.left(a + "next", 3100), 100)
        self.assertEqual(self.left("else " * 2000, 3100), 3100)
        e._note_prompt(1, types.SimpleNamespace(text=a + "next"), 3100)   # it comes back in another slot
        self.assertEqual(e.left_prompts, [])
        for k in range(20):
            e._note_prompt(2, types.SimpleNamespace(text=f"{k} " * 500), 500)
        self.assertEqual(len(e.left_prompts), e.LEFT_PROMPTS)

    def test_a_later_pass_finds_its_last_slot(self):
        self.start(3)
        e = self.engine
        e._hold(2, 9000)
        stamps = {"last_slot": (2, e.gen, e.slot_epoch[2])}
        self.assertEqual(e._left_to_read([1] * 9050, 9050, stamps=stamps), 50)
        e._hold(2, 10)                                      # someone else used it since
        self.assertEqual(e._left_to_read([1] * 9050, 9050, stamps=stamps), 9050)

    def test_reads_pass_only_within_the_reads_own_length(self):
        self.start(3)
        e = self.engine
        e.wait_lens.append([100, 0])
        try:
            self.assertEqual(e._shorter_waiting(6000), 100)
            self.assertEqual(e._shorter_waiting(6000, e.PASS_MIN), 100)
            self.assertEqual(e._shorter_waiting(6000, e.PASS_MIN - 1), 0)
            self.assertEqual(e._shorter_waiting(199), 0, "not under half its length")
        finally:
            e.wait_lens.clear()

    def test_the_next_turn_of_a_long_chat_passes_a_long_read(self):
        self.start(3, nopp=True, slot_cache=True, continuous=True)
        chat, cold = "chat " * 500, "cold " * 700
        first = self.chat(chat, max_tokens=8)["choices"][0]["message"]["content"]
        ended, errors = {}, []

        def go(key, messages):
            body = {"model": "basalt", "messages": messages, "max_tokens": 8, "reasoning_effort": "none"}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    r.read()
                ended[key] = len(ended)
            except Exception as ex:   # noqa: BLE001 - reported below
                errors.append(ex)
        a = threading.Thread(target=go, args=("cold", [{"role": "user", "content": cold}]))
        a.start()
        threading.Event().wait(0.3)
        b = threading.Thread(target=go, args=("turn", [{"role": "user", "content": chat}, {"role": "assistant", "content": first},
                                                       {"role": "user", "content": "go on"}]))
        b.start()
        a.join(60), b.join(60)
        self.assertEqual(errors, [])
        self.assertLess(ended["turn"], ended["cold"], self.log.read_text()[-1500:])

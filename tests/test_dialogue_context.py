import json
import unittest
from threading import Event

from translatephone.dialogue_context import DialogueMemory, SummaryCutoff, related_quotes


class ContextServer:
    def __init__(self):
        self.blocks = []

    def prompt_fits(self, messages, response_tokens):
        return len(messages[-1]["content"].encode()) < 9000

    def complete(self, payload, cancel_event, *, require_complete):
        assert require_complete
        block = json.loads(payload["messages"][-1]["content"])
        self.blocks.append(block)
        return (block["earlier_notes"] + " " + block["turns"][0]["text"].split()[0]).strip()


def messages(notes, rows, earlier):
    data = {"notes": notes, "turns": rows}
    return [{"role": "user", "content": json.dumps(data)}]


class DialogueContextTests(unittest.TestCase):
    def test_long_call_retrieves_both_speakers_original_words_for_a_followup(self):
        turns = [{"role": "Я", "text": "Ich habe Sprachschule Nordlicht gewählt."},
                 {"role": "Собеседник", "text": "Der Sprachschule fehlt der Kostenplan."},
                 {"role": "Я", "text": "Ich habe heute Zeit."}] * 10
        quotes = related_quotes(turns, "Welche Sprachschule haben Sie gewählt?")
        self.assertIn(turns[0], quotes)
        self.assertIn(turns[1], quotes)
        self.assertNotIn(turns[2], quotes)
        self.assertEqual(related_quotes(turns, "Haben Sie?"), [])

    def test_all_old_turns_used_once_and_tail_stays_verbatim(self):
        memory, server = DialogueMemory(), ContextServer()
        history = [{"role": "self", "text": f"Turn-{i} " + "langer Satz " * 36} for i in range(80)]
        result = json.loads(memory.messages(server, history, messages, Event())[0]["content"])
        covered = [row for block in server.blocks for row in block["turns"]]
        self.assertEqual(covered + result["turns"], history)
        self.assertIn("Turn-0", result["notes"])
        self.assertTrue(result["turns"])
        calls = len(server.blocks)
        memory.messages(server, history, messages, Event())
        self.assertEqual(len(server.blocks), calls)
        history[0] = {"role": "self", "text": "Replacement"}
        changed = json.loads(memory.messages(server, history, messages, Event())[0]["content"])
        self.assertNotIn("Turn-0", changed["notes"])
        self.assertIn("Replacement", changed["notes"])

    def test_cancelled_summary_is_not_cached_or_used_for_a_reply(self):
        memory, server, stop = DialogueMemory(), ContextServer(), Event()
        def interrupt(payload, cancel_event, *, require_complete):
            cancel_event.set()
            return "incomplete"
        server.complete = interrupt
        rows = [{"role": "self", "text": "Wort " * 90} for _ in range(30)]
        self.assertEqual(memory.messages(server, rows, messages, stop), [])
        self.assertEqual(memory.checkpoint[0], 0)

    def test_cutoff_is_retried_with_smaller_blocks_without_skipping_a_turn(self):
        memory, server = DialogueMemory(), ContextServer()
        complete = server.complete
        refused = []
        def limited(payload, cancel_event, *, require_complete):
            block = json.loads(payload["messages"][-1]["content"])
            if len(block["turns"]) > 3:
                refused.append(block)
                raise SummaryCutoff()
            return complete(payload, cancel_event, require_complete=require_complete)
        server.complete = limited
        history = [{"role": "Я", "text": f"Turn-{i} " + "Wort " * 80} for i in range(50)]
        response = json.loads(memory.messages(server, history, messages, Event())[0]["content"])
        self.assertTrue(refused)
        confirmed = [row for block in server.blocks for row in block["turns"]]
        self.assertEqual(confirmed + response["turns"], history)

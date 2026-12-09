import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from translatephone.dialogue_context import SummaryCutoff
from translatephone.storage import ChatBackground
from translatephone.models import (
    CLARIFICATIONS, REPLY_COUNT, REPLY_INTENTS, Models, _normalize_half_hours, _translation_prompt, _verified_replies,
)


class TranslationTermsTests(unittest.TestCase):
    def test_formal_terms_keep_their_domain_meaning(self):
        self.assertIn("заверенный перевод", _translation_prompt("Wir brauchen eine beglaubigte Übersetzung."))
        self.assertIn("рассмотрение заявления", _translation_prompt("Nach der Prüfung Ihres Antrags rufen wir an."))
        self.assertIn("проверки / экзамена", _translation_prompt("Wir melden uns nach der Prüfung bei Ihnen."))
        self.assertNotIn("экзамена", _translation_prompt("Wir melden uns nach der Prüfung Ihrer Unterlagen."))
        self.assertIn("диплом бакалавра", _translation_prompt("Kopie Ihres Bachelorzeugnisses."))
        self.assertIn("диплом магистра", _translation_prompt("Ihre Masterzeugnisse."))
        self.assertIn("зачисление на курс", _translation_prompt("Die Aufnahme in den Kurs ist offen."))

    def test_half_hour_keeps_the_stated_date_and_time_of_day(self):
        self.assertEqual(
            _normalize_half_hours("Am 3. März um halb vier, morgen früh um halb eins und nachmittags um halb 5."),
            "Am 3. März um 3:30 Uhr, morgen früh um 0:30 Uhr und nachmittags um 16:30 Uhr.",
        )

    def test_continuation_is_translated_separately_from_preceding_clause(self):
        prompt = _translation_prompt("den wir gestern besprochen haben.", "Hier ist der Antrag,")
        self.assertIn("context only:\nHier ist der Antrag,", prompt)
        self.assertTrue(prompt.endswith("den wir gestern besprochen haben."))


class ReplyEvidenceTests(unittest.TestCase):
    def test_returns_only_supported_personal_facts_or_clarifications(self):
        rows = [
            {"de": "Ich habe meinen Lebenslauf abgegeben.", "ru": "Я передал резюме.", "source_quote": ""},
            {"de": "Ja, ich habe B1 abgeschlossen.", "ru": "Да, я закончил B1.", "source_quote": "Я закончил B1."},
        ]
        results = list(_verified_replies(rows, ["Я закончил B1."]))
        self.assertEqual(results, [(rows[1]["de"], ""), *CLARIFICATIONS[:2]])

    def test_evidence_must_not_drop_negation_or_come_from_the_model_example(self):
        rows = [
            {"de": "Ich habe den Kurs abgeschlossen.", "ru": "Я закончил курс.", "source_quote": "закончил курс"},
            {"de": "Ich habe einen Bachelorabschluss.", "ru": "У меня диплом.", "source_quote": "У меня уже есть диплом бакалавра."},
        ]
        self.assertEqual(list(_verified_replies(rows, ["Я ещё не закончил курс."])), list(CLARIFICATIONS[:REPLY_COUNT]))

    def test_does_not_repeat_the_callers_personal_question(self):
        question = "Haben Sie schon einen Lebenslauf?"
        rows = [{"de": question, "ru": "У вас уже есть резюме?", "source_quote": ""}]
        self.assertEqual(list(_verified_replies(rows, [], question)), list(CLARIFICATIONS[:REPLY_COUNT]))

    def test_foreign_script_is_not_offered_as_german(self):
        rows = [{"de": "Brauchen Sie eine纸质 Kopie?", "source_quote": ""}]
        self.assertEqual(list(_verified_replies(rows, [])), list(CLARIFICATIONS[:REPLY_COUNT]))

    def test_indirect_request_cannot_turn_the_applicants_question_back_on_the_caller(self):
        latest = "Welche Sprachschule hatten Sie dafür gewählt?"
        echo = "Können Sie mir bitte sagen, welche Sprachschule Sie gewählt haben?"
        good = "Können Sie mir sagen, welche Unterlagen meine Sprachschule noch braucht?"
        rows = [{"de": de, "source_quote": ""} for de in (echo, good)]
        choices = list(_verified_replies(rows, [], latest))
        self.assertEqual(choices[0][0], good)
        self.assertNotIn(echo, [de for de, _ in choices])


class SuggestionRequestTests(unittest.TestCase):
    def setUp(self):
        self.models = Models()
        self.received = threading.Event()
        self.resume = threading.Event()
        self.payload = None
        self.finish_reason = "stop"
        self.stream_rows = [{"de": "Bis wann?", "source_quote": ""}] * 3
        self.after_first = threading.Event()
        self.after_first.set()
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                test.payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.received.set()
                test.resume.wait(3)
                if test.payload.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()

                    def send(content, finish=None):
                        packet = {"choices": [{"delta": {"content": content}, "finish_reason": finish}]}
                        self.wfile.write(b"data: " + json.dumps(packet).encode() + b"\n\n")
                        self.wfile.flush()

                    try:
                        for i, (intent, row) in enumerate(zip(REPLY_INTENTS, test.stream_rows)):
                            value = json.dumps(row, ensure_ascii=False)
                            send(("{" if i == 0 else ",") + json.dumps(intent) + ":" + value[:-1])
                            send(value[-1:])
                            if i == 0:
                                test.after_first.wait(5)
                        send("}", "stop")
                        self.wfile.write(b"data: [DONE]\n\n")
                    except OSError:
                        pass
                    return
                answer = dict.fromkeys(REPLY_INTENTS, {"de": "Bis wann?", "source_quote": ""})
                body = json.dumps({"choices": [{"message": {"content": json.dumps(answer)},
                                                 "finish_reason": test.finish_reason}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.models._replies.port = self.http.server_port
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.warm = patch.object(self.models._replies, "warm")
        self.warm.start()

    def tearDown(self):
        self.resume.set()
        self.after_first.set()
        self.warm.stop()
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(2)
        self.models.close()

    def test_first_verified_pair_arrives_while_qwen_is_still_generating(self):
        self.resume.set()
        self.after_first.clear()
        de = 'Wie steht es mit dem Kurs "B2" in Köln?'
        self.stream_rows = [{"de": de, "source_quote": ""},
                            {"de": "Ich habe einen Vertrag.", "source_quote": "Ich habe einen Vertrag."},
                            {"de": "Bis wann?", "source_quote": ""}]
        first = threading.Event()
        snapshots = []

        def publish(rows):
            snapshots.append(rows)
            first.set()

        with (patch.object(self.models._mt, "complete", side_effect=["Что с курсом?", "До какого срока?"]),
              ThreadPoolExecutor(1) as pool):
            result = pool.submit(self.models.suggest, "", [], "Noch Fragen?", "", on_update=publish)
            try:
                self.assertTrue(first.wait(2), "The first bilingual pair waited for the second Qwen row")
                self.assertEqual(snapshots, [[(de, "Что с курсом?")]])
                self.assertFalse(result.done())
            finally:
                self.after_first.set()
            final = result.result(3)
        self.assertEqual(final, [(de, "Что с курсом?"), ("Bis wann?", "До какого срока?"), CLARIFICATIONS[0]])
        self.assertEqual(snapshots, [final[:1], final[:2], final])

    def test_live_translation_interrupts_an_open_reply_stream_after_the_first_pair(self):
        self.resume.set()
        self.after_first.clear()
        self.stream_rows[0] = {"de": CLARIFICATIONS[0][0], "source_quote": ""}
        first = threading.Event()
        updates = []

        def publish(rows):
            updates.append(rows)
            first.set()

        with (patch.object(self.models._mt, "complete", return_value="Перевод собеседника."),
              ThreadPoolExecutor(1) as pool):
            result = pool.submit(self.models.suggest, "", [], "Bitte?", "", on_update=publish)
            try:
                self.assertTrue(first.wait(2))
                self.assertEqual(self.models.translate("Neue Sprache."), "Перевод собеседника.")
                self.assertEqual(result.result(1), [])
                self.assertEqual(updates, [[CLARIFICATIONS[0]]])
            finally:
                self.after_first.set()

    def test_context_reaches_local_server_and_bilingual_response_is_preserved(self):
        self.resume.set()
        with patch.object(self.models._mt, "complete", return_value="До какого срока?") as mt:
            choices = self.models.suggest(ChatBackground(facts="B1 закончен", instructions="Обращайся на Sie."),
                                          [{"role": "Я", "original": "Guten Tag!"}],
                                          "Haben Sie Fragen?", "У вас есть вопросы?")
        self.assertIn("Bis wann?", mt.call_args.args[0]["messages"][0]["content"])
        self.assertEqual(choices, [("Bis wann?", "До какого срока?"), *CLARIFICATIONS[:2]])
        prompt = json.loads(self.payload["messages"][-1]["content"])
        self.assertEqual(prompt["background_facts"], ["B1 закончен"])
        self.assertEqual(prompt["reply_instructions"], "Обращайся на Sie.")
        self.assertEqual(prompt["history"][0]["text"], "Guten Tag!")
        self.assertEqual(prompt["latest_de"], "Haben Sie Fragen?")

    def test_only_known_facts_can_support_an_assertion_and_other_fields_still_reach_qwen(self):
        self.resume.set()
        known = "Я сдал экзамен B1."
        # A cut-off sentence could reverse the meaning of a personal fact.
        long_fact = "Я получил допуск" + " к курсу" * 260 + ", но это пока только план."
        goal = "Получить финансирование."
        question = "Какие документы нужны?"
        legacy = "Зачисление пока обсуждается."
        self.stream_rows = [
            {"de": "Ich habe die B1-Prüfung bestanden.", "source_quote": known},
            {"de": "Meine Finanzierung ist bewilligt.", "source_quote": goal},
            {"de": "Ich bin schon angemeldet.", "source_quote": legacy},
        ]
        with patch.object(self.models._mt, "complete", return_value="Я сдал экзамен B1."):
            choices = self.models.suggest(ChatBackground(known + "\n" + long_fact, goal, question, legacy),
                                          [], "Was wissen Sie schon?", "")
        self.assertEqual(choices[0][0], "Ich habe die B1-Prüfung bestanden.")
        self.assertEqual(choices[1:], list(CLARIFICATIONS[:2]))
        prompt = json.loads(self.payload["messages"][-1]["content"])
        self.assertEqual(prompt["background_facts"], [known])
        self.assertEqual(prompt["user_goal"], goal)
        self.assertEqual(prompt["questions_to_ask"], question)
        self.assertEqual(prompt["unclassified_notes"], legacy)

    def test_direct_preference_can_quote_goal_but_a_claim_of_approval_cannot(self):
        self.resume.set()
        goal = "Я хочу посещать курс B2."
        wish = "Ich möchte einen B2-Kurs besuchen."
        self.stream_rows = [
            {"de": "Der B2-Kurs ist schon genehmigt.", "source_quote": goal},
            {"de": "Ich möchte den Kurs besuchen, denn er ist schon genehmigt.", "source_quote": goal},
            {"de": wish, "source_quote": goal},
        ]
        with patch.object(self.models._mt, "complete", return_value=goal):
            choices = self.models.suggest(ChatBackground(goal=goal), [], "Was haben Sie sich vorgenommen?", "")
        self.assertEqual(choices, [(wish, goal), *CLARIFICATIONS[:2]])

    def test_explicit_wish_is_translated_first_only_for_a_direct_goal_question(self):
        self.resume.set()
        goal = "Хочу посещать курс B2."
        de = "Ich möchte einen B2-Kurs besuchen."
        data = ChatBackground(goal=goal, questions="Нужно ли показать диплом?")
        self.stream_rows = [{"de": "Bis wann?", "source_quote": ""}] * 3
        observations = []

        def publish(rows):
            observations.append((rows, self.received.is_set()))

        def translate(payload, **options):
            text = payload["messages"][0]["content"].split("\n\n")[-1]
            return {goal: de, "Bis wann?": "До какого срока?"}[text]

        with patch.object(self.models._mt, "complete", side_effect=translate):
            choices = self.models.suggest(data, [], "Was möchten Sie als Nächstes machen?", "", on_update=publish)
            self.assertEqual(observations[0], ([(de, goal)], False))
            self.assertEqual(choices[0], (de, goal))
            self.assertEqual(len(choices), 3)
            past = self.models.suggest(data, [], "Was haben Sie als Nächstes gemacht?", "")
            self.assertNotIn((de, goal), past)

    def test_direct_invitation_publishes_the_users_translated_question_before_qwen(self):
        self.resume.set()
        question = "Нужно ли принести оригинал диплома?"
        direct = "Muss ich mein Diplom im Original mitbringen?"
        clarification = "Brauchen Sie eine Übersetzung?"
        next_step = "Bis wann?"
        self.stream_rows = [
            {"de": direct, "source_quote": ""},
            {"de": clarification, "source_quote": ""},
            {"de": next_step, "source_quote": ""},
        ]
        snapshots = []

        def publish(rows):
            if not snapshots:
                self.assertFalse(self.received.is_set())
            snapshots.append(rows)

        def translate(payload, **options):
            text = payload["messages"][0]["content"].split("\n\n")[-1]
            return {question: direct, clarification: "Нужен ли перевод?", next_step: "До какого срока?"}[text]

        with patch.object(self.models._mt, "complete", side_effect=translate):
            choices = self.models.suggest(ChatBackground(questions=question), [],
                                          "Haben Sie noch Fragen zu den Unterlagen?", "", on_update=publish)
        self.assertEqual(choices, [(direct, question), (clarification, "Нужен ли перевод?"),
                                   (next_step, "До какого срока?")])
        self.assertEqual(snapshots, [choices[:1], choices[:2], choices])

    def test_old_question_details_and_long_turns_reach_the_reply_model(self):
        self.resume.set()
        opening = "Bis Montag gilt die Entscheidung. " * 13 + "Es geht um einen B2-Kurs in Worms."
        history = [{"role": "Собеседник", "original": opening}]
        history += [{"role": "Я", "original": f"Ich habe Beleg {n}."} for n in range(20)]
        question = "Und für welchen Kurs genau?"
        history.append({"role": "Собеседник", "original": question})  # Actual earlier repetition.
        history.append({"role": "Система", "original": "Ton fehlt."})
        with patch.object(self.models._mt, "complete", return_value="До какого срока?"):
            choices = self.models.suggest("", history, question, "")
        received = json.loads(self.payload["messages"][-1]["content"])
        self.assertEqual(received["history"][0]["text"], opening)
        self.assertEqual(len(received["history"]), 22)
        self.assertEqual(received["history"][-1]["text"], question)
        self.assertEqual(len(set(choices)), 3)
        schema = self.payload["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["required"], ["direct_answer", "clarifying_question", "next_step_question"])

    def test_invalid_gloss_does_not_put_callers_question_back_into_choices(self):
        self.resume.set()
        question = CLARIFICATIONS[2][0].upper().rstrip("?")
        with patch.object(self.models._mt, "complete", return_value=""):
            choices = self.models.suggest("", [], question, "")
        self.assertEqual(choices, [CLARIFICATIONS[0], CLARIFICATIONS[1], CLARIFICATIONS[3]])

    def test_summary_rejects_http_completion_cut_short_by_the_model(self):
        self.resume.set()
        self.finish_reason = "length"
        with self.assertRaises(SummaryCutoff):
            self.models._replies.complete({"messages": []}, require_complete=True)

    def test_resumed_speech_interrupts_pending_http_generation(self):
        result = []
        worker = threading.Thread(target=lambda: result.append(self.models.suggest("", [], "Hallo", "Привет")))
        worker.start()
        self.assertTrue(self.received.wait(2))
        self.models.cancel_suggestions()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [[]])

    def test_live_translation_preempts_gloss_and_survives_cancellation(self):
        self.resume.set()
        gloss_started = threading.Event()
        live_started = threading.Event()
        release = threading.Event()
        calls = []
        output = []

        def translation(payload, cancel_event=None, *, require_complete=False):
            if cancel_event is not None:
                calls.append("gloss started")
                gloss_started.set()
                self.assertTrue(cancel_event.wait(2))
                calls.append("gloss stopped")
                return ""
            calls.append("live started")
            live_started.set()
            self.assertTrue(release.wait(2))
            return "Абонент говорит."

        with patch.object(self.models._mt, "complete", side_effect=translation):
            gloss = threading.Thread(target=lambda: output.append(self.models.suggest("", [], "Hallo.", "")))
            live = threading.Thread(target=lambda: output.append(self.models.translate("Der Anrufer spricht.")))
            gloss.start()
            self.assertTrue(gloss_started.wait(1))
            live.start()
            self.assertTrue(live_started.wait(1))
            self.models.cancel_suggestions()
            release.set()
            gloss.join(1)
            live.join(1)
        self.assertCountEqual(output, [[], "Абонент говорит."])
        self.assertEqual(calls, ["gloss started", "gloss stopped", "live started"])

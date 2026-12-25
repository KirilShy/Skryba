"""The parts that decide what a reader sees. Standard library only: no model, no GPU.

    python -m unittest
"""
import unittest

from app import ask, formats, quality


def seg(start, end, text, speaker=None, **extra):
    return {"start": start, "end": end, "text": text, "speaker": speaker, **extra}


def talk(count, **extra):
    """Ordinary back-to-back lines, each different from the others."""
    return [seg(i * 3, i * 3 + 3, f"normal line number {i} of the talk", **extra) for i in range(count)]


class Timestamps(unittest.TestCase):
    def test_rounding_carries_into_the_minute(self):
        srt = formats.to_srt([seg(59.9999, 3600, "x")])
        self.assertIn("00:01:00,000 --> 01:00:00,000", srt)

    def test_vtt_uses_a_dot_and_voice_tags(self):
        vtt = formats.to_vtt([seg(0, 1.5, "Hi", "Speaker 1")])
        self.assertTrue(vtt.startswith("WEBVTT\n"))
        self.assertIn("00:00:00.000 --> 00:00:01.500\n<v Speaker 1>Hi", vtt)


class Turns(unittest.TestCase):
    def test_cut_on_speaker_pause_and_length(self):
        turns = formats.group_by_turns([
            seg(0, 2, "a", "S1"), seg(2, 4, "b", "S1"),  # together
            seg(4, 6, "c", "S2"),                        # another speaker
            seg(8, 9, "d", "S2"),                        # after a pause
        ])
        self.assertEqual([t["text"] for t in turns], ["a b", "c", "d"])
        self.assertEqual((turns[0]["seg_start"], turns[0]["seg_end"]), (0, 1))

    def test_no_turn_grows_past_the_cap(self):
        turns = formats.group_by_turns(talk(60))
        self.assertGreater(len(turns), 1)
        self.assertTrue(all(t["end"] - t["start"] <= formats.MAX_TURN_SECONDS for t in turns))


class Quality(unittest.TestCase):
    def test_invented_credit_is_caught_even_when_the_model_is_sure(self):
        lines = talk(3) + [seg(30, 32, "Dziękuję za oglądanie!", q={"p": 0.99, "n": 3})]
        self.assertEqual(quality.assess(lines)[-1]["level"], "artifact")

    def test_repeated_line_is_a_loop(self):
        lines = talk(2) + [seg(6 + i, 7 + i, "we will see about that") for i in range(3)]
        self.assertEqual([v and v["level"] for v in quality.assess(lines)], [None, None] + ["artifact"] * 3)

    def test_confirmed_line_is_never_flagged(self):
        self.assertEqual(quality.assess([seg(0, 2, "Thanks for watching", ok=True)]), [None])

    def test_doubtful_word_points_at_the_right_characters(self):
        text = "send it to Marlow today"
        words = [{"word": w, "probability": 0.2 if w == "Marlow" else 0.95} for w in text.split()]
        line = seg(0, 2, text, q=quality.pack(text, words))
        (start, end), = quality.assess([line])[0]["words"]
        self.assertEqual(text[start:end], "Marlow")

    def test_a_bad_recording_flags_only_the_worst_share(self):
        flagged = [v for v in quality.assess(talk(100, q={"p": 0.3, "n": 6})) if v]
        self.assertEqual(len(flagged), int(100 * quality.MAX_CHECK_SHARE))


class Retrieval(unittest.TestCase):
    def test_finds_an_inflected_word_and_the_reply_after_it(self):
        lines = [seg(i * 40, i * 40 + 5, f"temat poboczny {i}", f"S{i % 2}") for i in range(20)]
        lines[7]["text"] = "Kiedy wysyłamy fakturę?"
        lines[8]["text"] = "W piątek rano."
        found = [t["text"] for t in ask.retrieve(lines, "co z fakturami")]
        self.assertEqual(found, ["Kiedy wysyłamy fakturę?", "W piątek rano."])

    def test_a_broad_question_gets_a_spread_of_the_meeting(self):
        lines = [seg(i * 40, i * 40 + 5, f"point {i}") for i in range(40)]
        found = ask.retrieve(lines, "zzz")
        self.assertEqual(len(found), ask.MAX_HITS)
        self.assertGreater(found[-1]["start"], lines[len(lines) // 2]["start"])


if __name__ == "__main__":
    unittest.main()

"""The decode fixtures are one prompt each, ending where the model starts answering.

    python3 -m unittest tools.test_bench_fixtures
"""
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "data" / "bench"
# DeepSeek-V4.1 chat mode (thinking off): BOS, <User>, the text, <Assistant>, </think>; no end-of-sentence token
DEEPSEEK_BOS, DEEPSEEK_USER, DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END, DEEPSEEK_EOS = 0, 128803, 128804, 128822, 1


def ids(path: Path) -> list[int]:
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    assert len(lines) == 1, f"{path}: one prompt per file"
    return [int(x) for x in lines[0].split(",")]


class Fixtures(unittest.TestCase):
    def test_every_decode_fixture_is_one_prompt_of_token_ids(self):
        for d in [BENCH, *sorted(p for p in BENCH.iterdir() if p.is_dir())]:
            for name in ("conv", "struct", "prose"):
                with self.subTest(dir=d.name, fixture=name):
                    self.assertTrue(all(i >= 0 for i in ids(d / f"{name}.ids")))

    def test_deepseek_fixtures_end_at_the_generation_header(self):
        for name in ("conv", "struct", "prose"):
            with self.subTest(fixture=name):
                t = ids(BENCH / "deepseek41" / f"{name}.ids")
                self.assertEqual(t[:2], [DEEPSEEK_BOS, DEEPSEEK_USER])
                self.assertEqual(t[-2:], [DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END])
                self.assertNotIn(DEEPSEEK_EOS, t)


    def test_mistral5_fixtures_use_tekken_chat_framing(self):
        fixtures = BENCH / "mistral5"
        # BOS, a settings block with reasoning effort set to low, then [INST].
        prefix = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3]
        prefill = [line for line in (fixtures / "prefill.ids").read_text().splitlines() if line.strip()]
        self.assertEqual(len(prefill), 3)  # fixed prefix, repeatable body, fixed suffix
        parts = [[int(token) for token in line.split(",")] for line in prefill]
        self.assertNotIn(1, parts[1])  # no BOS in the repeatable body
        self.assertNotIn(4, parts[1])  # no [/INST] in the repeatable body
        prompts = {name: ids(fixtures / f"{name}.ids") for name in ("conv", "struct", "prose")}
        prompts["prefill"] = parts[0] + parts[1] + parts[2]
        for name, prompt in prompts.items():
            with self.subTest(fixture=name):
                self.assertEqual(prompt[:len(prefix)], prefix)
                self.assertEqual(prompt[-1], 4)  # [/INST], immediately before generation
                self.assertNotIn(2, prompt)  # EOS
                self.assertTrue(all(0 <= token < 262_144 for token in prompt))


if __name__ == "__main__":
    unittest.main()

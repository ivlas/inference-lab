import io
import unittest
from unittest.mock import patch

from inference_lab import bench


class SweepTest(unittest.TestCase):
    def run_cli(self, *args):
        with patch("sys.argv", ["inference-lab", *args]), patch("sys.stdout", io.StringIO()):
            bench.main()

    @patch("inference_lab.bench.post")
    def test_default_sizes(self, post):
        def respond(args, endpoint, payload):
            if endpoint == "/tokenize":
                self.assertFalse(payload["add_special"])
                return {"tokens": [5, 6, 7]}
            self.assertEqual(endpoint, "/completion")
            self.assertFalse(payload["cache_prompt"])
            self.assertTrue(payload["ignore_eos"])
            self.assertEqual(payload["prompt"][:4], [5, 6, 7, 5])
            return {"timings": {"prompt_n": len(payload["prompt"]), "cache_n": 0,
                                "predicted_n": payload["n_predict"], "prompt_per_second": 10,
                                "predicted_per_second": 5}}

        post.side_effect = respond
        self.run_cli("sweep", "--runs", "1")
        self.assertEqual([len(c.args[2]["prompt"]) for c in post.call_args_list[1:]],
                         [4096, 8192, 16384, 32768, 65536, 122880])

    @patch("inference_lab.bench.post")
    def test_invalid_measurements(self, post):
        for changes in ({"cache_n": 1}, {"prompt_n": 1023}, {"predicted_n": 10}):
            timings = dict(prompt_n=1024, predicted_n=512, prompt_per_second=10,
                           predicted_per_second=5)
            post.side_effect = [{"tokens": [5]}, {"timings": timings | changes}]
            with self.subTest(changes=changes), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.run_cli("sweep", "--sizes", "1", "--runs", "1")

    @patch("inference_lab.bench.post")
    def test_chat_preserved(self, post):
        post.return_value = {"timings": dict(prompt_n=3, predicted_n=1, prompt_per_second=10,
                                             predicted_per_second=5)}
        self.run_cli("bench", "--prompt", "hello", "--runs", "1")
        _, endpoint, payload = post.call_args.args
        self.assertEqual(endpoint, "/v1/chat/completions")
        self.assertEqual(payload["messages"][0]["content"], "hello")

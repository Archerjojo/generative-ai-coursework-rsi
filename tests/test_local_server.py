"""Decoding protocol checks without a model, GPU, network, or test examples."""
import unittest

from rsi.local_server import generation_settings, validate_generation_protocol


class QwenTokenizer:
    ids = {"<think>": 151667, "</think>": 151668}

    def convert_tokens_to_ids(self, text):
        return self.ids[text]

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [self.ids[text]]


class LocalServerProtocolTests(unittest.TestCase):
    def test_native_protocol_preserves_decoding_and_legacy_request_identity(self):
        settings, identity = generation_settings(None, "native_nonthinking_v1")
        self.assertEqual(settings, {})
        self.assertEqual(identity["suppressed_token_ids"], [])
        validate_generation_protocol({}, "native_nonthinking_v1")

    def test_suppressed_protocol_masks_only_verified_qwen_boundaries(self):
        settings, identity = generation_settings(QwenTokenizer(), "suppress_think_tokens_v1")
        self.assertEqual(settings, {"suppress_tokens": [151667, 151668]})
        self.assertEqual(identity, {"generation_protocol": "suppress_think_tokens_v1",
                                    "suppressed_token_ids": [151667, 151668]})
        validate_generation_protocol({"generation_protocol": "suppress_think_tokens_v1"},
                                     "suppress_think_tokens_v1")

    def test_wrong_or_multitoken_tokenizer_mapping_fails_before_model_loading(self):
        class Wrong(QwenTokenizer):
            ids = {"<think>": 123, "</think>": 456}

        class MultiToken(QwenTokenizer):
            def encode(self, text, *, add_special_tokens):
                return [151667, 151668]

        for tokenizer in (Wrong(), MultiToken()):
            with self.subTest(tokenizer=type(tokenizer).__name__), self.assertRaisesRegex(ValueError, "identity differs"):
                generation_settings(tokenizer, "suppress_think_tokens_v1")

    def test_request_cannot_omit_or_switch_new_decoding_protocol(self):
        for payload in ({}, {"generation_protocol": "native_nonthinking_v1"},
                        {"generation_protocol": "unknown"}):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "protocol differs"):
                validate_generation_protocol(payload, "suppress_think_tokens_v1")
        with self.assertRaises(ValueError):
            generation_settings(QwenTokenizer(), "unknown")


if __name__ == "__main__":
    unittest.main()

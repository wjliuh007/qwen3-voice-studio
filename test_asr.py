"""Regression coverage for Qwen3-ASR result normalization."""
import unittest

from asr import LANGUAGES, build_result


class BuildResultTests(unittest.TestCase):
    def test_merges_languages_and_keeps_segments(self):
        result = build_result(
            ' 你好，世界。 ',
            [{'text': '你好，世界。', 'language': 'Chinese', 'start': 0, 'end': 1.25}],
            3.4, 'mlx-community/Qwen3-ASR-0.6B-8bit', 0.8, ['Chinese'],
        )
        self.assertEqual(result['text'], '你好，世界。')
        self.assertEqual(result['language'], 'Chinese')
        self.assertEqual(result['segments'][0]['start'], 0)
        self.assertEqual(result['segments'][0]['end'], 1.25)
        self.assertEqual(result['duration'], 3.4)

    def test_detected_languages_are_deduplicated(self):
        result = build_result(
            'hello', [{'text': 'hello', 'language': 'English'}], 1.0, 'm', 0.1,
            ['English', 'English'],
        )
        self.assertEqual(result['languages'], ['English'])
        self.assertEqual(result['language'], 'English')

    def test_special_tokens_are_removed(self):
        result = build_result('你好<|endoftext|>', [], 1.0, 'm', 0.1)
        self.assertEqual(result['text'], '你好')
        self.assertEqual(result['language'], '未检测到')

    def test_invalid_timestamps_become_none(self):
        result = build_result(
            'text', [{'text': 'text', 'language': 'English', 'start': -2, 'end': 'bad'}],
            1.0, 'm', 0.1,
        )
        self.assertIsNone(result['segments'][0]['start'])
        self.assertIsNone(result['segments'][0]['end'])

    def test_empty_output_is_an_error(self):
        with self.assertRaisesRegex(ValueError, '没有识别到'):
            build_result('   ', [], 1.0, 'm', 0.1)

    def test_supported_languages_cover_qwen3_asr(self):
        for name in ('Chinese', 'Cantonese', 'English', 'Japanese', 'Korean'):
            self.assertIn(name, LANGUAGES)


if __name__ == '__main__':
    unittest.main()

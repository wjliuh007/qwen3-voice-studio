"""Regression coverage for model output formats and profile extraction."""
import json
import unittest

from voice_analysis import FIELDS, parse_result


class ParseResultTests(unittest.TestCase):
    def setUp(self):
        # The screenshot's output omits pitch but supplies the other fields.
        self.analysis = {
            'gender': '男性', 'age': '20多岁', 'brightness': '明亮',
            'thickness': '厚', 'texture': '有颗粒感', 'breathiness': '有呼吸声',
            'resonance': '有回声', 'speed': '快', 'rhythm': '节奏感强',
            'articulation': '清晰', 'intonation': '有语调变化',
            'emotion': '兴奋', 'style': '轻松、口语化',
            'summary': '说话者的声音年轻、有活力。',
            'design_prompt': '设计一个明亮、厚实的原创音色。',
        }

    def test_json_and_python_literals_populate_profile(self):
        for raw in (json.dumps(self.analysis, ensure_ascii=False), repr(self.analysis)):
            for wrapped in (raw, '分析结果：\n```json\n' + raw + '\n```\n分析结束。'):
                with self.subTest(raw=wrapped):
                    result = parse_result(wrapped)
                    self.assertTrue(result['structured'])
                    self.assertEqual(result['raw'], wrapped)
                    self.assertEqual(result['summary'], self.analysis['summary'])
                    self.assertEqual(result['design_prompt'], self.analysis['design_prompt'])
                    self.assertEqual(result['profile'], {
                        k: self.analysis.get(k, '不确定') for k in FIELDS
                    })

    def test_quotes_and_braces_inside_values_are_preserved(self):
        analysis = dict(self.analysis, summary='声音像 "sunshine"，带一点\'沙哑\'；{主观听感}')
        self.assertEqual(parse_result(repr(analysis))['summary'], analysis['summary'])

    def test_unstructured_text_retains_fallback(self):
        result = parse_result('声音温暖，语速自然。')
        self.assertFalse(result['structured'])
        self.assertEqual(result['summary'], result['raw'])
        self.assertTrue(all(v == '不确定' for v in result['profile'].values()))
        self.assertTrue(result['design_prompt'])

    def test_model_text_is_never_executed(self):
        raw = "{'gender': __import__('sys').exit('must not execute')}"
        self.assertFalse(parse_result(raw)['structured'])

    def test_missing_and_empty_fields(self):
        result = parse_result("{'gender': ' 男性 ', 'age': None, 'style': ['轻松', '自然']}")
        self.assertEqual(result['profile']['gender'], '男性')
        self.assertEqual(result['profile']['age'], '不确定')
        self.assertEqual(result['profile']['style'], '轻松、自然')
        self.assertIn('轻松、自然', result['design_prompt'])

    def test_empty_output_is_an_error(self):
        with self.assertRaisesRegex(ValueError, '空结果'):
            parse_result('  ')


if __name__ == '__main__':
    unittest.main()

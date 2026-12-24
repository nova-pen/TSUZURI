# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Check the bundled taxonomy and the standalone runtime without model downloads."""
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'src/tagger')]
import model


class TagDictionaryTests(unittest.TestCase):
    def test_dictionary_coverage_and_normalized_lookup(self):
        pairs = json.loads((ROOT/'src/tagger/captioner_tag_dictionary.json').read_text(encoding='utf-8'),
                           object_pairs_hook=list)
        self.assertEqual(len(pairs), 140821)
        self.assertEqual(len(dict(pairs)), len(pairs))
        self.assertEqual(len(model._TAG_DICTIONARY), len(pairs))
        examples = {'twin_drills': 'appearance', 'mary_janes': 'outfit', 'standing': 'pose',
                    'looking_at_viewer': 'pose', 'looking_away': 'meta',
                    'white_background': 'background', 'portrait': 'composition',
                    'monochrome': 'style', 'garden_eel': 'meta', 'shot_glass': 'meta',
                    'pen_(medium)': 'style', '(MARY_JANES:1.3)': 'outfit',
                    'new_unknown_caption_word': 'meta', 'new_soft_shading': 'meta',
                    'new_blue_shirt': 'meta', 'new_background': 'meta',
                    'soft shading': 'style', 'cinematic_lighting': 'style',
                    'textured_background': 'background', ':3': 'appearance'}
        for name, category in examples.items():
            with self.subTest(tag=name):
                self.assertEqual(model.marker_category(name), category)

    def test_numeric_dictionary_names_and_prompt_weights(self):
        for name in model._TAG_DICTIONARY:
            if model._WEIGHT.search(name):
                with self.subTest(tag=name):
                    self.assertEqual(model.normalize_tag(name), name)
                    self.assertEqual(model.normalize_tag(f'(({name}:1.2):1.3)'), name)
        self.assertEqual(model.parse_tag_text('(:3), hat:1.3, [soft_shading:1e-1], 7:08'),
                         [':3', 'hat', 'soft shading', '7:08'])

    def test_invalid_dictionary_is_rejected(self):
        for data in ([], {'shirt': 'trigger'}, {'shirt': []}, {1: 'outfit'},
                     {' ': 'meta'}, {'blue_eyes': 'appearance', 'blue eyes': 'appearance'}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                model._load_tag_dictionary(data)

    def test_standalone_runtime_needs_no_external_dictionary(self):
        spec = importlib.util.spec_from_file_location('dictionary_release_builder', ROOT/'src/tagger/build_release.py')
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        source = builder.build()
        runtime = types.ModuleType('dictionary_embedded_runtime')
        runtime.__file__ = str(ROOT/'nonexistent-runtime'/'captioner.py')
        with patch.dict(sys.modules, {runtime.__name__: runtime}), \
                patch.object(Path, 'read_text', side_effect=AssertionError('Runtime must use the embedded dictionary')):
            exec(compile(source, '<standalone captioner>', 'exec'), runtime.__dict__)
        self.assertEqual(runtime.marker_category('mary_janes'), 'outfit')
        self.assertEqual(runtime.marker_category('garden_eel'), 'meta')
        self.assertEqual(runtime.marker_category('cinematic lighting'), 'style')
        self.assertEqual(runtime.marker_category('real background'), 'background')
        self.assertEqual(len(runtime._TAG_DICTIONARY), len(model._TAG_DICTIONARY))
        self.assertIn('Copyright (c) 2022 Dominik Reh', runtime.TAG_DICTIONARY_NOTICE)


if __name__ == '__main__':
    unittest.main()

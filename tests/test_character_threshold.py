# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Offline WD tag selection, model files and threshold checks."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'src' / 'tagger'))
import model
from model import DEFAULT_CHARACTER_THRESHOLD, WDEVA02Large


class CharacterThresholdTests(unittest.TestCase):
    def setUp(self):
        images = patch.object(model, 'captioner_images', side_effect=lambda paths, *args, **kwargs:
                              [dict(error='', pixels=b'\0\0\0') for _ in paths])
        images.start()
        self.addCleanup(images.stop)

    def wd(self, scores=(.6, .9, .8, 1.0, 1.0)):
        wd = WDEVA02Large()
        wd.image_size = 1
        wd.id_to_tag = dict(enumerate(['general_tag', 'character_a', 'character_b',
                                       'rating_label', 'other_category']))
        wd.categories = np.asarray([0, 4, 4, 9, 3])
        wd.input_name, wd.output_name = 'input', 'output'
        wd.session = SimpleNamespace(run=lambda names, feed:
                                     [np.tile(np.asarray(scores, dtype=np.float32),
                                              (len(feed['input']), 1))])
        return wd

    @staticmethod
    def names(tags):
        return [tag.name for tag in tags]

    def test_defaults_and_independent_general_and_character_selection(self):
        wd = self.wd()
        self.assertEqual(wd.character_threshold, DEFAULT_CHARACTER_THRESHOLD)
        self.assertEqual(DEFAULT_CHARACTER_THRESHOLD, .85)
        paths = [Path('one.png'), Path('two.png')]
        cases = [(.35, None, ['character a', 'general tag']),
                 (.95, .85, ['character a']),
                 (.95, .75, ['character a', 'character b']),
                 (.35, .95, ['general tag'])]
        for threshold, character_threshold, expected in cases:
            with self.subTest(general=threshold, character=character_threshold):
                results = wd.predict_batch(paths, threshold, character_threshold)
                self.assertEqual([self.names(row) for row in results], [expected, expected])
                self.assertTrue(all(tag.source == wd.source for row in results for tag in row))

    def test_instance_setting_and_per_call_override_do_not_mutate_defaults(self):
        wd = self.wd()
        wd.threshold, wd.character_threshold = .35, .95
        path = Path('sample.png')
        self.assertEqual(self.names(wd.predict(path)), ['general tag'])
        self.assertEqual(self.names(wd.predict(path, .95, .85)), ['character a'])
        self.assertEqual((wd.threshold, wd.character_threshold), (.35, .95))
        self.assertEqual(self.names(wd.predict(path)), ['general tag'])

    def test_threshold_boundaries_are_inclusive_and_ratings_always_excluded(self):
        for boundary in (.01, .99):
            with self.subTest(boundary=boundary):
                wd = self.wd((boundary, boundary, 0, 1, 1))
                tags = wd.predict(Path('sample.png'), boundary, boundary)
                self.assertCountEqual(self.names(tags), ['general tag', 'character a'])

    def test_invalid_character_threshold_is_rejected_before_model_loading(self):
        invalid = (float('nan'), float('inf'), float('-inf'), -.1, 0, 1, 'bad', [], {})
        wd = WDEVA02Large()
        for value in invalid:
            with self.subTest(value=value), patch.object(wd, 'load') as load:
                with self.assertRaises(ValueError):
                    wd.predict_batch([Path('sample.png')], character_threshold=value)
                load.assert_not_called()
        wd.character_threshold = None
        with patch.object(wd, 'load') as load, self.assertRaises(ValueError):
            wd.predict_batch([Path('sample.png')])
        load.assert_not_called()

    def test_normalized_duplicates_keep_highest_score(self):
        wd = self.wd((.55, .96, .9, 1., 1.))
        wd.id_to_tag[1] = 'general tag'
        tags = wd.predict(Path('image.png'))
        self.assertEqual(self.names(tags), ['general tag', 'character b'])
        self.assertAlmostEqual(tags[0].score, .96)

    def test_invalid_output_is_rejected(self):
        for scores in ((.5,), (.5, .9, .7, 1., float('nan')), (-.1, .9, .7, 1., 1.), (.5, 1.1, .7, 1., 1.)):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                self.wd(scores).predict(Path('image.png'))

    def test_preprocess_uses_bgr_without_scaling(self):
        pixels = self.wd().preprocess(bytes([1, 2, 3]))
        np.testing.assert_array_equal(pixels, np.asarray([[[[3., 2., 1.]]]], dtype=np.float32))

    def test_download_only_requests_verified_wd_files(self):
        wd = WDEVA02Large()
        fetch = Mock(side_effect=lambda **kw: Path('snapshot') / kw['filename'])
        modules = {'huggingface_hub': SimpleNamespace(hf_hub_download=fetch),
                   'huggingface_hub.utils': SimpleNamespace(disable_progress_bars=Mock())}
        with patch.dict(sys.modules, modules), patch.object(wd, '_verify_file') as verify:
            self.assertEqual(wd.download(), Path('snapshot'))
        files = ('model.onnx', 'selected_tags.csv')
        self.assertEqual([request.kwargs['filename'] for request in fetch.call_args_list], list(files))
        self.assertEqual(set(wd.file_hashes), set(files))
        for request in fetch.call_args_list:
            self.assertEqual(request.kwargs['repo_id'], 'SmilingWolf/wd-eva02-large-tagger-v3')
            self.assertEqual(request.kwargs['revision'], wd.revision)
            self.assertIs(request.kwargs['token'], False)
        self.assertEqual(verify.call_args_list, [call(Path('snapshot') / name, name) for name in files])


if __name__ == '__main__':
    unittest.main()

# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Keep related deletion scoped, reversible and separate from txt writes."""
import copy
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src/tagger')]
from anima_tagger import AnimaTaggerApp
from model import ImageRecord, TagItem


class RelatedTagRemovalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.app = AnimaTaggerApp(folder.name, tagger=SimpleNamespace(providers=[]))
        self.app.create_project('sample')
        self.app.options['trigger_word'] = 'my hair'
        self.names = ['my hair', 'long hair', 'two-tone-hair', 'multicolored hair',
                      'chair', 'long sleeves', 'blue eyes', 'red eyes', 'soft shading', 'soft lighting']
        for name in ('one.png', 'two.png'):
            path = self.app.dataset_dir / name
            path.write_bytes(b'dummy reviewed image')
            tags = [TagItem(tag, marker='trigger' if tag == 'my hair' else 'appearance') for tag in self.names]
            self.app.records[name] = ImageRecord(name, 32, 24, tags, reviewed=True,
                fingerprint=hashlib.sha256(path.read_bytes()).hexdigest())

    def tags(self, name='one.png'):
        return [tag.name for tag in self.app.records[name].tags]

    def test_exact_and_related_chip_removal_are_reversible_without_writes(self):
        result = self.app.remove_tags('one.png', 'long hair')
        self.assertEqual(result['removed'], 1)
        self.assertEqual(self.tags(), [name for name in self.names if name != 'long hair'])
        self.app.undo()
        result = self.app.remove_tags('one.png', 'long_hair', 'related')
        self.assertEqual(result['removed'], 3)
        self.assertEqual(self.tags(), [name for name in self.names if name not in ('long hair', 'two-tone-hair', 'multicolored hair')])
        self.assertEqual(self.tags('two.png'), self.names)
        self.assertFalse((self.app.dataset_dir / 'one.txt').exists())
        self.app.undo()
        self.assertEqual(self.tags(), self.names)

    def test_bulk_scope_related_words_and_trigger_protection(self):
        self.app.batch_edit(['one.png'], '', 'blue eyes', 'selected', 'related')
        self.assertNotIn('blue eyes', self.tags())
        self.assertNotIn('red eyes', self.tags())
        self.assertIn('long hair', self.tags())
        self.assertEqual(self.tags('two.png'), self.names)
        self.app.undo()
        self.app.batch_edit([], 'green eyes', 'long hair', 'all', 'related')
        for name in ('one.png', 'two.png'):
            self.assertIn('my hair', self.tags(name))
            self.assertIn('chair', self.tags(name))
            self.assertIn('green eyes', self.tags(name))
            self.assertNotIn('two-tone-hair', self.tags(name))
        for mode in ('exact', 'related'):
            self.app.remove_tags('one.png', 'my hair', mode)
            self.assertNotIn('my hair', self.tags())
            self.assertIn('my hair', self.tags('two.png'))
            self.app.undo()

    def test_trigger_requests_do_not_seed_related_removal(self):
        for mode in ('exact', 'related'):
            self.app.batch_edit([], '', 'my hair', 'all', mode)
            for file in ('one.png', 'two.png'):
                self.assertEqual(self.tags(file), self.names[1:])
            self.app.undo()
        self.app.records['one.png'].tags.append(TagItem('eye trigger', marker='trigger'))
        self.app.batch_edit(['one.png'], '', 'my hair, eye trigger, soft shading', 'selected', 'related')
        self.assertIn('long hair', self.tags())
        self.assertIn('blue eyes', self.tags())
        self.assertNotIn('eye trigger', self.tags())
        self.assertNotIn('soft shading', self.tags())

    def test_bulk_manual_categories_and_trigger_save(self):
        additions = ('T:sample,1girl, solo,very long hair,teal hair, green hair,hair highlights, '
                     'hair down,loose hair, bangs, blunt bangs, sidelocks,A:green eyes,S:long hair')
        for file in ('one.png', 'two.png'):
            self.app.records[file].tags.append(TagItem('sample', marker='meta'))
        self.app.batch_edit(['one.png', 'two.png'], additions, 'my hair', 'page')
        for file in ('one.png', 'two.png'):
            tags = self.app.records[file].tags
            self.assertEqual((tags[0].name, tags[0].marker), ('sample', 'trigger'))
            self.assertEqual(self.tags(file).count('sample'), 1)
            markers = {tag.name: tag.marker for tag in tags}
            self.assertEqual(markers['long hair'], 'style')
            self.assertEqual(markers['green eyes'], 'appearance')
            self.assertEqual(markers['very long hair'], 'appearance')
            self.assertNotIn('my hair', markers)
        self.app.batch_edit(['one.png'], '', 'sample', 'selected')
        self.assertNotIn('sample', self.tags())
        self.assertEqual(self.app.write_captions()['written'], 2)
        for file in ('one.png', 'two.png'):
            saved = (self.app.dataset_dir / Path(file).with_suffix('.txt')).read_text()
            self.assertEqual(saved, ', '.join(self.tags(file)))
            self.assertNotIn(':', saved)

    def test_partial_review_bulk_edit_preserves_unprocessed_caption(self):
        pending = self.app.records['two.png']
        pending.reviewed = False
        pending.tags = []
        caption = self.app.dataset_dir / 'two.txt'
        original = b'previous caption'
        caption.write_bytes(original)
        pending.caption_digest = hashlib.sha256(original).hexdigest()
        for scope in ('selected', 'page', 'all'):
            with self.subTest(scope=scope):
                files = [] if scope == 'all' else ['one.png', 'two.png']
                result = self.app.batch_edit(files, f'T:sample {scope}', 'long hair', scope)
                self.assertEqual((result['targets'], result['changed']), (2, 2))
                self.assertTrue(self.app.records['two.png'].reviewed)
                self.assertIn('previous caption', self.tags('two.png'))
                self.assertEqual(caption.read_bytes(), original)
                self.app.undo()
        self.app.batch_edit(['two.png'], 'hat')
        self.assertEqual(self.app.write_captions(overwrite=True)['files'], ['two.txt'])
        self.assertEqual(caption.read_bytes(), b'previous caption, hat')

    def test_chip_names_are_not_split_as_a_tag_list(self):
        record = self.app.records['one.png']
        record.tags.extend([TagItem('d.va (overwatch)'), TagItem('d'), TagItem('va (overwatch)')])
        with self.assertRaises(ValueError):
            self.app.remove_tags('one.png', ['d.va (overwatch)'])
        result = self.app.remove_tags('one.png', 'd.va (overwatch)')
        self.assertEqual(result['removed'], 1)
        self.assertNotIn('d.va (overwatch)', self.tags())
        self.assertIn('d', self.tags())
        self.assertIn('va (overwatch)', self.tags())
        self.app.undo()
        self.assertIn('d.va (overwatch)', self.tags())

    def test_invalid_modes_and_explicit_txt_save(self):
        before = copy.deepcopy(self.app.records)
        with self.assertRaises(ValueError):
            self.app.batch_edit([], '', 'blue eyes', 'all', 'invalid')
        self.assertEqual(self.app.records, before)
        self.app.remove_tags('one.png', 'soft shading', 'related')
        self.assertNotIn('soft shading', self.tags())
        self.assertIn('soft lighting', self.tags())
        self.assertFalse((self.app.dataset_dir / 'one.txt').exists())
        result = self.app.write_captions()
        self.assertEqual(result['written'], 1)
        self.assertEqual((self.app.dataset_dir / 'one.txt').read_text(), ', '.join(self.tags()))

    def test_character_threshold_is_validated_and_forwarded_to_tagger(self):
        for value in (0, 1, float('nan'), float('inf'), 'bad', None):
            with self.subTest(value=value), patch.object(self.app, 'scan_images') as scan:
                with self.assertRaises(ValueError):
                    self.app.start_tagger(character_threshold=value)
                scan.assert_not_called()
        with patch.object(self.app, 'scan_images'), \
                patch('anima_tagger.threading.Thread', return_value=SimpleNamespace(start=lambda: None)):
            self.app.start_tagger('sample', '', .35, False, .93)
        self.assertEqual(self.app.tagger.character_threshold, .93)
        self.assertEqual(self.app.options['character_threshold'], .93)


if __name__ == '__main__':
    unittest.main()

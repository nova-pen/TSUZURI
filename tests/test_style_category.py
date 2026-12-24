# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Offline style classification and caption-editing regression checks."""
import copy
import tempfile
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'tagger'))
from PIL import Image
from unittest.mock import patch
import image_worker
from anima_tagger import AnimaTaggerApp, digest, register_colab_callbacks
from model import ImageRecord, TagItem, marker_category


class StyleCategoryTests(unittest.TestCase):
    def setUp(self):
        worker = patch.object(image_worker, 'captioner_image_python', return_value=Path(sys.executable))
        worker.start()
        self.addCleanup(worker.stop)

    def test_requested_styles_and_normalized_spellings(self):
        examples = '''oil painting rendering, visible brushstrokes, impasto,
digital art, anime style, fantasy art style, mixed media, soft shading,
smooth shading, masterful shading, smooth gradients, light and shadow gradients,
satin skin, glossy surfaces, detailed skin texture,
atmospheric perspective, vibrant colors, pale cool tones, muted palette,
cold tones, cool shadows, colorful depth, high contrast, chiaroscuro,
dark theme, soft lighting, cinematic lighting, lighting from above, soft shadow,
lens flare, subtle chromatic aberration, heavy chromatic aberration,
depth of field, shallow depth of field, sharp focus, mystical aura, romantic,
subtle, monochrome, greyscale, spot color, blue theme, sketch, messy sketch,
pen (medium), lineart, linear hatching, hatching (texture), traditional media,
shadow, shaded face'''
        for tag in examples.split(','):
            with self.subTest(tag=tag.strip()):
                self.assertEqual(marker_category(tag.strip()), 'style')
        for tag in ['(SOFT_SHADING:1.3)', r'pen \(medium\)', 'soft\nlighting',
                    'subtle monochrome', 'grayscale']:
            with self.subTest(tag=tag):
                self.assertEqual(marker_category(tag), 'style')

    def test_other_categories_use_whole_dictionary_tags(self):
        for tag, expected in [('1girl', 'appearance'), ('solo', 'appearance'),
                              ('white background', 'background'), ('forest', 'background'),
                              ('background', 'background'), ('simple background', 'background'),
                              ('textured background', 'background'), ('photo background', 'background'),
                              ('real background', 'background'), ('detailed background design', 'background'),
                              ('(simple_background:1.3)', 'background'),
                              ('blue eyes', 'appearance'), ('blue shirt', 'outfit'),
                              ('looking at viewer', 'pose'), ('from above', 'composition'),
                              ('portrait', 'composition'), ('signature', 'meta'),
                              ('monochrome dress', 'meta')]:
            with self.subTest(tag=tag):
                self.assertEqual(marker_category(tag), expected)

    def test_import_edits_trigger_priority_and_plain_txt_save(self):
        with tempfile.TemporaryDirectory() as folder:
            app = AnimaTaggerApp(folder, tagger=SimpleNamespace())
            app.create_project('sample')
            for name in ['one', 'two']:
                Image.new('RGB', (32, 32)).save(app.dataset_dir / (name + '.png'))
                (app.dataset_dir / (name + '.txt')).write_text(
                    'monochrome, 1girl, white background', encoding='utf-8')
            app.scan_images()
            result = app.load_existing_captions()
            self.assertFalse(result['inferred_trigger'])
            self.assertEqual(app.records['one.png'].tags[0].marker, 'style')
            app.load_existing_captions('monochrome')
            self.assertEqual(app.records['one.png'].tags[0].marker, 'trigger')
            app.replace_tags('one.png', ['monochrome', '1girl', '(soft_shading:1.3)'])
            app.batch_edit([], 'cinematic lighting', '', 'all')
            self.assertEqual([(t.name, t.marker) for t in app.records['one.png'].tags],
                             [('monochrome', 'trigger'), ('1girl', 'appearance'),
                              ('soft shading', 'style'), ('cinematic lighting', 'style')])
            app.batch_edit(['one.png'], '', 'soft shading', 'selected')
            self.assertEqual(app.write_captions(True)['failed'], [])
            self.assertEqual((app.dataset_dir / 'one.txt').read_text(encoding='utf-8'),
                             'monochrome, 1girl, cinematic lighting')


class BulkClearTests(unittest.TestCase):
    def project(self, folder):
        app = AnimaTaggerApp(folder, tagger=SimpleNamespace())
        app.create_project('sample')
        app.options['trigger_word'] = 'SampleTrigger'
        for index in range(1, 8):
            name = f'{index:03d}.png'
            image = app.dataset_dir / name
            caption = image.with_suffix('.txt')
            Image.new('RGB', (32, 32)).save(image)
            caption.write_text('SampleTrigger, soft shading', encoding='utf-8')
            app.records[name] = ImageRecord(name, 32, 32, [
                TagItem('SampleTrigger', marker='trigger', source='txt'),
                TagItem('soft shading', score=.7, marker='style', source='txt')],
                fingerprint=digest(image), reviewed=True, caption_digest=digest(caption))
        return app

    def test_selected_clear_is_reversible_and_never_writes_images_or_txt(self):
        with tempfile.TemporaryDirectory() as folder:
            app = self.project(folder)
            app.records['001.png'].dirty = True
            before = copy.deepcopy(app.records)
            callbacks = {}
            colab = SimpleNamespace(output=SimpleNamespace(
                register_callback=lambda name, fn: callbacks.update({name: fn})))
            with patch.dict(sys.modules, {'google': SimpleNamespace(colab=colab), 'google.colab': colab}):
                register_colab_callbacks(app, 'offline')
            result = callbacks['offline.clear_tags'](['001.png', '007.png', '001.png'], 'selected').data
            self.assertTrue(result['ok'], result)
            self.assertEqual((result['changed'], result['targets']), (2, 2))
            for name, record in app.records.items():
                if name in ('001.png', '007.png'):
                    self.assertEqual(record.tags, [])
                    self.assertTrue(record.dirty)
                    self.assertTrue(record.reviewed)
                else:
                    self.assertEqual(record, before[name])
                image = app.dataset_dir / name
                self.assertEqual(digest(image), before[name].fingerprint)
                self.assertEqual(image.with_suffix('.txt').read_text(encoding='utf-8'),
                                 'SampleTrigger, soft shading')
            self.assertEqual(app.undo()['changed'], 2)
            self.assertEqual(app.records, before)

    def test_page_clear_changes_only_five_visible_images_or_the_last_two(self):
        with tempfile.TemporaryDirectory() as folder:
            app = self.project(folder)
            before = copy.deepcopy(app.records)
            for page_index, count in ((0, 5), (1, 2)):
                with self.subTest(page=page_index), patch.object(app, '_thumbnail', return_value=''):
                    response = app.page(page_index)
                    self.assertEqual(response['selectable_files'], list(before))
                    names = [item['file'] for item in response['items']]
                    self.assertEqual(len(names), count)
                    result = app.clear_tags(names, 'page')
                    self.assertEqual(result['changed'], count)
                    for name, record in app.records.items():
                        self.assertEqual(record.tags, [] if name in names else before[name].tags)
                    app.undo()
                    self.assertEqual(app.records, before)

    def test_all_clear_includes_unreviewed_and_skips_failed_and_empty_records(self):
        with tempfile.TemporaryDirectory() as folder:
            app = self.project(folder)
            app.records['002.png'].error = 'Unreadable image'
            app.records['003.png'].reviewed = False
            app.records['004.png'].tags = []
            before = copy.deepcopy(app.records)
            with patch.object(app, '_thumbnail', return_value=''):
                selectable = app.page()['selectable_files']
            self.assertEqual(selectable, ['001.png', '003.png', '004.png', '005.png', '006.png', '007.png'])
            result = app.clear_tags([], 'all')
            self.assertEqual((result['changed'], result['targets']), (5, len(selectable)))
            for name, record in app.records.items():
                if name in ('002.png', '004.png'):
                    self.assertEqual(record, before[name])
                else:
                    self.assertEqual(record.tags, [])
                    self.assertTrue(record.dirty)
            self.assertEqual(app.undo()['changed'], 5)
            self.assertEqual(app.records, before)

    def test_invalid_or_empty_targets_and_running_jobs_do_not_change_tags(self):
        with tempfile.TemporaryDirectory() as folder:
            app = self.project(folder)
            before = copy.deepcopy(app.records)
            self.assertEqual(app.clear_tags([], 'selected')['changed'], 0)
            self.assertEqual(app.undo_stack, [])
            for files, scope in [(['001.png'], 'invalid'),
                                 (['001.png', '../outside.png'], 'selected'),
                                 ('001.png', 'selected'), ([1], 'selected')]:
                with self.subTest(files=files, scope=scope), self.assertRaises(ValueError):
                    app.clear_tags(files, scope)
                self.assertEqual(app.records, before)
                self.assertEqual(app.undo_stack, [])
            app.job['running'] = True
            with self.assertRaises(ValueError):
                app.clear_tags([], 'all')
            self.assertEqual(app.records, before)

    def test_cleared_caption_is_saved_only_explicitly_and_existing_txt_is_backed_up(self):
        with tempfile.TemporaryDirectory() as folder:
            app = self.project(folder)
            image = app.dataset_dir / '001.png'
            caption = image.with_suffix('.txt')
            original = caption.read_bytes()
            original_digest = app.records['001.png'].caption_digest
            app.clear_tags(['001.png'], 'selected')
            self.assertEqual(caption.read_bytes(), original)
            result = app.write_captions(True)
            self.assertEqual(result['failed'], [])
            self.assertEqual(result['written'], 1)
            self.assertEqual(caption.read_bytes(), b'')
            backup = app.cache_dir / 'backups' / original_digest / caption.name
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(digest(image), app.records['001.png'].fingerprint)
            self.assertFalse(app.records['001.png'].dirty)
            self.assertEqual((app.dataset_dir / '002.txt').read_bytes(), original)


if __name__ == '__main__':
    unittest.main()

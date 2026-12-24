# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
import importlib.util
import shutil
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src/tagger')]
from anima_tagger import AnimaTaggerApp, MAX_CAPTION_BYTES, captioner_view_state, select_captioner_session
from model import WDEVA02Large, TagItem


class CaptionerPrepareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def load_previous_module(name):
            alias = 'previous_captioner_' + name
            spec = importlib.util.spec_from_file_location(alias, ROOT / 'src/tagger' / (name + '.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[alias] = module
            cls.addClassCleanup(sys.modules.pop, alias, None)
            spec.loader.exec_module(module)
            return module

        cls.old_model = load_previous_module('model')
        with patch.dict(sys.modules, model=cls.old_model):
            cls.old_app = load_previous_module('anima_tagger')

    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.previous = self.old_app.AnimaTaggerApp(self.root)
        self.original = self.previous.tagger
        self.assertIsInstance(self.original, self.old_model.WDEVA02Large)

    def test_current_app_does_not_hand_off_an_old_model(self):
        previous = AnimaTaggerApp(self.root, tagger=self.original)
        current = select_captioner_session(self.root / 'other', previous)
        self.assertIsInstance(current.tagger, WDEVA02Large)
        self.assertIsNot(current.tagger, self.original)
        self.assertIsNone(previous.tagger)

    def test_new_app_at_same_root_passes_character_threshold_to_wd(self):
        with patch('builtins.input', side_effect=AssertionError):
            current = select_captioner_session(self.root, self.previous)
        self.assertIsNot(current, self.previous)
        self.assertEqual(current.root, self.previous.root)
        self.assertIsNone(self.previous.tagger)
        tagger = current.tagger
        self.assertIsInstance(tagger, WDEVA02Large)
        current.create_project('sample')
        image = current.dataset_dir / 'sample.png'
        image.write_bytes(b'sample')
        tagger.image_size = 1
        tagger.id_to_tag = dict(enumerate(['blue_eyes', 'other_character', 'sample_character', 'rating']))
        tagger.categories = np.asarray([0, 4, 4, 9])
        tagger.input_name, tagger.output_name = 'image', 'scores'
        scores = np.asarray([[.85, .90, .95, 1.]], dtype=np.float32)
        tagger.session = SimpleNamespace(run=Mock(return_value=[scores]))
        with patch('anima_tagger.captioner_images', return_value=[dict(width=32, height=32, data='sample', error='')]), \
                patch('model.captioner_images', return_value=[dict(error='', pixels=b'\0\0\0')]), \
                patch.object(tagger, 'download', side_effect=AssertionError):
            result = current.run_tagger('sample', threshold=.42, character_threshold=.93)
        self.assertEqual(result['success'], 1)
        tagger.session.run.assert_called_once()
        self.assertEqual([t.name for t in current.records[image.name].tags],
                         ['sample', 'sample character', 'blue eyes'])

    def test_old_app_at_different_root_gets_fresh_model(self):
        destination = self.root / 'other'
        current = select_captioner_session(destination, self.previous)
        self.assertEqual(current.root, destination)
        self.assertIsInstance(current.tagger, WDEVA02Large)
        self.assertIsNot(current.tagger, self.original)
        self.assertIsNone(self.previous.tagger)

    def test_accepting_discard_replaces_old_app_at_same_root(self):
        with patch.object(self.previous, 'unsaved_edits', return_value={'pending': True}), \
                patch('builtins.input', return_value='y') as prompt:
            current = select_captioner_session(self.root, self.previous)
        prompt.assert_called_once()
        self.assertIsInstance(current, AnimaTaggerApp)
        self.assertIsInstance(current.tagger, WDEVA02Large)
        self.assertIsNone(self.previous.tagger)

    def test_declining_discard_keeps_edits_available_to_save(self):
        previous = self.previous
        previous.create_project('sample')
        (previous.dataset_dir / 'sample.png').write_bytes(b'image')
        caption = previous.dataset_dir / 'sample.txt'
        caption.write_bytes(b'original')
        with patch.object(self.old_app, 'captioner_images', return_value=[
                dict(width=32, height=32, data='sample', error='')]):
            previous.scan_images()
            previous.load_existing_captions()
        previous.add_tags('sample.png', 'hat')
        show = Mock()
        with patch('builtins.input', return_value='n'), patch('builtins.print') as notice:
            self.assertIs(select_captioner_session(self.root, previous, show), previous)
        show.assert_called_once_with(previous)
        notice.assert_called_once()
        self.assertEqual(notice.call_args.args[0].translations['en'],
                         'This screen was opened before ① Prepare was run again. Save your tags, then run ② again.')
        self.assertIsNone(previous.tagger)
        self.assertEqual(previous.status()['providers'], [])
        with self.assertRaises(ValueError):
            previous.start_tagger()
        self.assertEqual(previous.write_captions(overwrite=True)['written'], 1)
        self.assertEqual(caption.read_text(), 'original, hat')
        self.assertIsInstance(select_captioner_session(self.root, previous).tagger, WDEVA02Large)

    def test_running_old_app_blocks_replacement_before_prompt(self):
        self.previous.job['running'] = True
        with patch('builtins.input', side_effect=AssertionError), self.assertRaises(ValueError):
            select_captioner_session(self.root, self.previous)
        self.assertIs(self.previous.tagger, self.original)

    def test_failed_display_preserves_old_model_after_either_answer(self):
        for answer in ('y', 'n'):
            show = Mock(side_effect=RuntimeError('display failed'))
            with self.subTest(answer=answer), \
                    patch.object(self.previous, 'unsaved_edits', return_value={'pending': True}), \
                    patch('builtins.input', return_value=answer), patch('builtins.print') as notice, \
                    self.assertRaisesRegex(RuntimeError, 'display failed'):
                select_captioner_session(self.root, self.previous, show)
            self.assertIs(self.previous.tagger, self.original)
            displayed = show.call_args.args[0]
            if answer == 'y':
                self.assertIsNot(displayed, self.previous)
                self.assertIsNone(displayed.tagger)
            else:
                self.assertIs(displayed, self.previous)
            notice.assert_not_called()


class CaptionFileTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.app = AnimaTaggerApp(workspace.name, tagger=SimpleNamespace())
        self.app.create_project('sample')
        self.image = self.app.dataset_dir / 'sample.png'
        self.image.write_bytes(b'dummy image')
        self.txt = self.image.with_suffix('.TXT')
        worker = patch('anima_tagger.captioner_images', side_effect=lambda paths, *args: [
            dict(width=32, height=32, data='sample', error='') for path in paths])
        worker.start()
        self.addCleanup(worker.stop)

    def test_switch_hands_model_to_new_screen_only_after_successful_display(self):
        model = self.app.tagger = WDEVA02Large()
        self.assertIs(select_captioner_session(self.app.root, self.app), self.app)
        self.assertIs(self.app.tagger, model)
        destination = self.app.root / 'other'
        with patch.object(self.app, 'unsaved_edits', return_value={'pending': True}), \
                patch('builtins.input', return_value=''):
            self.assertIs(select_captioner_session(destination, self.app), self.app)
        self.assertIs(self.app.tagger, model)
        attempted = []
        def failed_display(app):
            attempted.append(app)
            raise RuntimeError('display failed')
        with self.assertRaisesRegex(RuntimeError, 'display failed'):
            select_captioner_session(destination, self.app, failed_display)
        self.assertIs(self.app.tagger, model)
        self.assertIsNone(attempted[0].tagger)

        def show(app):
            self.assertIs(self.app.tagger, model)
            self.assertIs(app.tagger, model)

        with patch.object(self.app, 'unsaved_edits', return_value={'pending': True}), \
                patch('builtins.input', return_value='y'):
            new_app = select_captioner_session(destination, self.app, show)
        self.assertEqual(new_app.root, destination)
        self.assertIs(new_app.tagger, model)
        self.assertIsNone(self.app.tagger)
        self.assertEqual(self.app.status()['providers'], [])
        with self.assertRaises(ValueError):
            self.app.start_tagger()

        fresh_app = select_captioner_session(destination, self.app)
        self.assertIsInstance(fresh_app.tagger, WDEVA02Large)
        self.assertIsNot(fresh_app.tagger, model)

    def test_running_worker_prevents_storage_switch(self):
        loading, finish = threading.Event(), threading.Event()
        def wait_for_release(cache_dir):
            loading.set()
            if not finish.wait(10):
                raise TimeoutError('test worker was not released')
        self.app.tagger = SimpleNamespace(providers=[], load=wait_for_release,
                                          predict_batch=lambda paths, threshold: [[] for _ in paths])
        self.app.start_tagger()
        try:
            self.assertTrue(loading.wait(5))
            with self.assertRaises(ValueError), patch('builtins.input', side_effect=AssertionError):
                select_captioner_session(self.app.root / 'other', self.app)
        finally:
            finish.set()
            self.app.worker.join(10)
        self.assertEqual(self.app.status()['success'], 1)
        with patch('builtins.input', return_value='y'):
            self.assertIsNot(select_captioner_session(self.app.root / 'other', self.app), self.app)

    def test_interrupted_worker_reports_its_request_and_preserves_existing_txt(self):
        self.txt.write_bytes(b'original')
        self.app.tagger.providers = []
        with patch.object(self.app.tagger, 'load', create=True, side_effect=KeyboardInterrupt):
            result = self.app.run_tagger(request_id='offline_1')
        self.assertTrue(result['cancelled'])
        self.assertFalse(result['running'])
        self.assertEqual(result['request_id'], 'offline_1')
        self.assertEqual(result['success'], 0)
        self.assertEqual(self.txt.read_bytes(), b'original')

    def test_restored_review_opens_after_import_and_closes_on_rescan(self):
        self.txt.write_text('original', encoding='utf-8')
        self.assertEqual(self.app.scan_images()['existing_txt'], 1)
        self.assertFalse(captioner_view_state(self.app)['review'])
        self.app.load_existing_captions()
        self.assertTrue(captioner_view_state(self.app)['review'])
        self.app.scan_images()
        self.assertFalse(captioner_view_state(self.app)['review'])
        self.assertEqual(self.txt.read_text(encoding='utf-8'), 'original')

    def test_save_that_skips_existing_txt_preserves_undo(self):
        self.txt.write_text('original', encoding='utf-8')
        self.app.scan_images()
        self.app.load_existing_captions()
        self.app.replace_tags(self.image.name, ['edited'])
        self.assertTrue(self.app.unsaved_edits()['pending'])
        self.assertEqual(self.app.create_missing_captions()['written'], 0)
        self.assertEqual(self.app.undo()['changed'], 1)
        self.assertEqual(self.app.records[self.image.name].tags[0].name, 'original')
        self.assertFalse(self.app.unsaved_edits()['pending'])
        self.assertEqual(self.txt.read_text(encoding='utf-8'), 'original')

    def test_import_then_save_writes_only_edited_captions(self):
        untouched = b'\xef\xbb\xbf1girl,solo,\r\nsolo\r\n'
        self.txt.write_bytes(untouched)
        modified_at = self.txt.stat().st_mtime_ns
        other = self.app.dataset_dir / 'other.png'
        other.write_bytes(b'another image')
        caption = other.with_suffix('.txt')
        caption.write_bytes(b'blue eyes')
        self.app.scan_images()
        self.app.load_existing_captions('sample_trigger')
        self.assertFalse(self.app.unsaved_edits()['pending'])
        tags = [tag.name for tag in self.app.records[self.image.name].tags]
        self.app.replace_tags(self.image.name, tags)
        self.assertEqual(self.app.write_captions(overwrite=True)['written'], 0)
        self.app.add_tags(other.name, 'hat')
        result = self.app.write_captions(overwrite=True)
        self.assertEqual(result['failed'], [])
        self.assertEqual(result['files'], [caption.name])
        self.assertIn('hat', caption.read_text(encoding='utf-8').split(', '))
        self.assertEqual(self.txt.read_bytes(), untouched)
        self.assertEqual(self.txt.stat().st_mtime_ns, modified_at)

    def test_numeric_tag_names_survive_import_individual_and_batch_edits(self):
        original = '1girl, :3, 7:08, code:074'
        self.txt.write_text(original, encoding='utf-8')
        self.app.scan_images()
        self.app.load_existing_captions()
        self.assertEqual(self.app.write_captions(overwrite=True)['written'], 0)
        self.app.add_tags(self.image.name, 'hat')
        self.assertEqual(self.app.write_captions(overwrite=True)['written'], 1)
        self.assertEqual(self.txt.read_text(encoding='utf-8'), original + ', hat')

        self.app.batch_edit([self.image.name], 'T::3, 7:24, (soft_shading:1.3)', '7:08')
        self.assertEqual(self.app.write_captions(overwrite=True)['written'], 1)
        self.assertEqual(self.txt.read_text(encoding='utf-8'),
                         ':3, 1girl, code:074, hat, 7:24, soft shading')

    def test_bulk_edit_missing_txt_after_import(self):
        other = self.app.dataset_dir / 'other.png'
        other.write_bytes(b'another image')
        self.txt.write_text('original', encoding='utf-8')
        self.app.scan_images()
        self.assertEqual(self.app.load_existing_captions()['loaded'], 1)
        self.assertIn(other.name, self.app.page()['selectable_files'])
        self.app.batch_edit([other.name], 'hat')
        self.assertEqual(self.app.create_missing_captions()['written'], 1)
        self.assertEqual(other.with_suffix('.txt').read_text(), 'hat')
        self.assertEqual(self.txt.read_text(), 'original')

    def test_retry_after_partial_copy_uses_complete_image(self):
        copyfile = shutil.copyfile
        expected = self.image.read_bytes()
        attempts = []
        inputs = []

        def copy_with_interruption(source, destination):
            attempts.append(source)
            if len(attempts) == 1:
                Path(destination).write_bytes(expected[:1])
                raise OSError('interrupted copy')
            return copyfile(source, destination)

        def predict(paths, threshold):
            inputs.extend(path.read_bytes() for path in paths)
            return [[TagItem('sample')] for path in paths]

        self.app.tagger = SimpleNamespace(providers=[], load=lambda **kwargs: None, predict_batch=predict)
        with patch('anima_tagger.shutil.copyfile', side_effect=copy_with_interruption):
            result = self.app.run_tagger()
        self.assertEqual(result['success'], 1)
        self.assertEqual(attempts, [self.image, self.image])
        self.assertEqual(inputs, [expected])

    def test_folder_change_stops_saving_and_open_existing_resumes_work(self):
        self.txt.write_bytes(b'sample')
        self.app.scan_images()
        self.app.load_existing_captions()
        self.app.replace_tags(self.image.name, ['edited'])
        resolve = Path.resolve
        for folder in (self.app.project_dir, self.app.dataset_dir, self.app.cache_dir):
            def redirected(path, *args, **kwargs):
                return folder.parent / 'other' if path == folder else resolve(path, *args, **kwargs)
            with self.subTest(folder=folder.name), patch.object(Path, 'resolve', redirected):
                with self.assertRaisesRegex(ValueError, '既存フォルダーを開く'):
                    self.app.write_captions(overwrite=True)
                with self.assertRaisesRegex(ValueError, '既存フォルダーを開く'):
                    self.app.scan_images()
                self.assertEqual(self.txt.read_bytes(), b'sample')
                self.assertTrue(self.app.records[self.image.name].dirty)
        self.app.set_existing_project('sample')
        self.app.scan_images()
        self.app.load_existing_captions()
        self.app.replace_tags(self.image.name, ['reopened'])
        self.assertEqual(self.app.write_captions(overwrite=True)['written'], 1)
        self.assertEqual(self.txt.read_bytes(), b'reopened')

    def test_existing_caption_must_be_regular_at_scan_and_save(self):
        self.txt.write_bytes(b'sample')
        self.app.scan_images()
        self.app.load_existing_captions()
        self.app.replace_tags(self.image.name, ['edited'])
        lstat = Path.lstat
        def linked(path):
            return SimpleNamespace(st_mode=stat.S_IFLNK) if path == self.txt else lstat(path)
        with patch.object(Path, 'lstat', linked):
            self.assertEqual(len(self.app.write_captions(overwrite=True)['failed']), 1)
            self.assertEqual(self.app.scan_images()['count'], 0)
        self.assertEqual(self.txt.read_bytes(), b'sample')
        self.assertEqual(self.image.read_bytes(), b'dummy image')

    def test_existing_caption_size_checked_on_cached_scan(self):
        self.txt.write_bytes(b'a' * MAX_CAPTION_BYTES)
        self.assertEqual(self.app.scan_images()['count'], 1)
        with self.txt.open('ab') as handle:
            handle.write(b'b')
        with patch('anima_tagger.read_caption_bytes', side_effect=AssertionError('unexpected read')):
            result = self.app.scan_images()
        self.assertEqual(result['count'], 0)
        self.assertIn('1MiB', result['failed'][0]['error'])

    def test_failed_new_caption_can_be_retried(self):
        self.app.scan_images()
        record = self.app.records[self.image.name]
        record.reviewed = record.dirty = True
        record.tags = [TagItem('edited')]
        target = self.image.with_suffix('.txt')
        with patch('anima_tagger.os.fsync', side_effect=OSError('write failed')):
            result = self.app.create_missing_captions()
        self.assertEqual(result['written'], 0)
        self.assertEqual(len(result['failed']), 1)
        self.assertFalse(target.exists())
        self.assertTrue(record.dirty)
        self.assertEqual(self.app.create_missing_captions()['written'], 1)
        self.assertEqual(target.read_bytes(), b'edited')

    def test_new_caption_keeps_file_created_before_exclusive_open(self):
        self.app.scan_images()
        record = self.app.records[self.image.name]
        record.reviewed = record.dirty = True
        record.tags = [TagItem('edited')]
        target = self.image.with_suffix('.txt')
        original_open = Path.open

        def concurrent_open(path, mode='r', *args, **kwargs):
            if path == target and mode == 'xb':
                with original_open(path, 'xb') as other:
                    other.write(b'other caption')
            return original_open(path, mode, *args, **kwargs)

        with patch.object(Path, 'open', concurrent_open):
            result = self.app.create_missing_captions()
        self.assertEqual(result['written'], 0)
        self.assertEqual(len(result['failed']), 1)
        self.assertEqual(target.read_bytes(), b'other caption')

    def test_utf8_save_boundary_for_new_and_existing_captions(self):
        self.app.scan_images()
        record = self.app.records[self.image.name]
        record.reviewed = record.dirty = True
        exact = 'é' * (MAX_CAPTION_BYTES // 2)
        record.tags = [TagItem(exact + 'a')]
        target = self.image.with_suffix('.txt')
        self.assertEqual(len(self.app.create_missing_captions()['failed']), 1)
        self.assertFalse(target.exists())
        record.tags = [TagItem(exact)]
        self.assertEqual(self.app.create_missing_captions()['written'], 1)
        self.assertEqual(target.stat().st_size, MAX_CAPTION_BYTES)
        record.dirty, record.tags = True, [TagItem(exact + 'a')]
        self.assertEqual(len(self.app.write_captions(overwrite=True)['failed']), 1)
        self.assertTrue(record.dirty)
        self.assertEqual(target.read_bytes(), exact.encode('utf-8'))
        self.assertFalse((self.app.cache_dir / 'backups').exists())
        record.tags = [TagItem('edited')]
        self.assertEqual(self.app.write_captions(overwrite=True)['written'], 1)
        self.assertEqual(target.read_bytes(), b'edited')
        self.assertEqual(self.app.load_existing_captions()['loaded'], 1)

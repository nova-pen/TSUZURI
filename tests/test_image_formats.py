# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Check supported images and reject disguised formats before decoding."""
import importlib.util
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image, PpmImagePlugin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'tagger'))
from anima_tagger import AnimaTaggerApp
from model import WDEVA02Large
import image_worker

spec = importlib.util.spec_from_file_location('image_format_trainer', ROOT / 'src' / 'trainer' / 'trainer.py')
trainer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = trainer
spec.loader.exec_module(trainer)

PPM = b'P6\n1 1\n255\n\xff\x00\x00'


class ImageFormatTests(unittest.TestCase):
    def setUp(self):
        for mocked in (patch.object(trainer, 'prepare_image_environment'),
                       patch.object(trainer, 'training_python', return_value=Path(sys.executable)),
                       patch.object(image_worker, 'captioner_image_python', return_value=Path(sys.executable))):
            mocked.start()
            self.addCleanup(mocked.stop)

    def make_project(self, folder):
        app = AnimaTaggerApp(folder, tagger=SimpleNamespace())
        app.create_project('sample')
        return app, {'dataset': app.dataset_dir, 'root': app.project_dir}

    def test_both_tools_use_training_folder_and_reopen_older_projects(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            app = AnimaTaggerApp(folder, tagger=SimpleNamespace())
            app.create_project('first')
            self.assertIn('Training', [p.name for p in root.iterdir()])
            self.assertEqual(trainer.prepare_project(trainer.Settings(project_name='first'), root)['dataset'],
                             app.dataset_dir)
            paths = trainer.prepare_project(trainer.Settings(project_name='second'), root, create_folders=True)
            app.set_existing_project('second')
            self.assertEqual(app.dataset_dir, paths['dataset'])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            app = AnimaTaggerApp(folder, tagger=SimpleNamespace())
            old = root / 'training' / 'previous' / 'dataset'
            old.mkdir(parents=True)
            settings = trainer.Settings(project_name='previous')
            for create, open_project in ((False, app.set_existing_project), (True, app.create_project)):
                open_project('previous')
                self.assertTrue(old.samefile(app.dataset_dir))
                self.assertTrue(old.samefile(trainer.prepare_project(settings, root, create_folders=create)['dataset']))
            if not (root / 'Training').exists():
                app.create_project('fresh')
                self.assertTrue((root / 'Training' / 'fresh' / 'dataset').is_dir())
                (root / 'Training' / 'previous' / 'dataset').mkdir(parents=True)
                with self.assertRaises(ValueError):
                    app.set_existing_project('previous')
                with self.assertRaises(ValueError):
                    trainer.project_paths(settings, root)

    def test_trainer_uses_the_caption_recognized_by_captioner(self):
        with tempfile.TemporaryDirectory() as folder:
            app, paths = self.make_project(folder)
            image = app.dataset_dir / 'sample.png'
            Image.new('RGB', (16, 16)).save(image)
            txt = app.dataset_dir / 'SAMPLE.TXT'
            txt.write_text('long hair', encoding='utf-8')
            index = trainer.index_dataset_captions(app.dataset_dir)
            self.assertEqual(trainer.matching_caption(image, index).name, txt.name)
            self.assertEqual(app.scan_images()['existing_txt'], 1)
            self.assertEqual(trainer.scan_project_images(paths)['count'], 1)
            with patch.object(trainer, 'model_selections', return_value={}):
                report = trainer.inspect_dataset(trainer.Settings(project_name='sample'), paths)
            self.assertEqual(report['captions'][image.name], 'long hair')
            self.assertEqual(report['missing_captions'], 0)
            with self.assertRaises(ValueError):
                trainer.matching_caption(image, {'sample': [txt, image.with_suffix('.txt')]})

    def test_supported_contents_with_png_names_keep_original_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            app, paths = self.make_project(folder)
            for fmt in ('PNG', 'JPEG', 'WEBP'):
                Image.new('RGB', (32, 32), 'red').save(app.dataset_dir / (fmt + '.png'), format=fmt)
            before = {p.name: p.read_bytes() for p in app.dataset_dir.iterdir()}
            self.assertEqual(app.scan_images()['count'], 3)
            self.assertEqual(trainer.scan_project_images(paths)['count'], 3)
            for name in before:
                self.assertTrue(app._thumbnail(name).startswith('data:image/jpeg;base64,'))
            settings = trainer.Settings(project_name='sample')
            with patch.object(trainer, 'model_selections', return_value={}):
                report = trainer.inspect_dataset(settings, paths)
            staged = trainer.stage_dataset(settings, report, Path(folder) / 'staged')
            for name, content in before.items():
                self.assertEqual((app.dataset_dir / name).read_bytes(), content)
                self.assertEqual((staged / name).read_bytes(), content)
            self.assertEqual(sorted(p.name for p in app.dataset_dir.iterdir()), sorted(before))

    def test_disguised_ppm_is_rejected_by_captioner_and_isolated_trainer(self):
        with tempfile.TemporaryDirectory() as folder:
            app, paths = self.make_project(folder)
            path = app.dataset_dir / 'sample.png'
            path.write_bytes(PPM)
            with patch.object(PpmImagePlugin.PpmImageFile, '_open', side_effect=AssertionError('unsupported decoder')) as decoder:
                scan = app.scan_images()
                self.assertEqual(scan['count'], 0)
                self.assertEqual(len(scan['failed']), 1)
                scan = trainer.scan_project_images(paths)
                self.assertEqual(scan['count'], 0)
                self.assertEqual(scan['failed'], ['sample.png'])
                with self.assertRaisesRegex(ValueError, 'UnidentifiedImageError'):
                    app._thumbnail(path.name)
                with patch.object(trainer, 'model_selections', return_value={}):
                    with self.assertRaises(ValueError):
                        trainer.inspect_dataset(trainer.Settings(project_name='sample'), paths)
                tagger = WDEVA02Large()
                with patch.object(tagger, 'load'):
                    with self.assertRaisesRegex(ValueError, 'UnidentifiedImageError'):
                        tagger.predict_batch([path])
                decoder.assert_not_called()

    def test_training_copy_rechecks_contents_changed_after_inspection(self):
        with tempfile.TemporaryDirectory() as folder:
            app, paths = self.make_project(folder)
            path = app.dataset_dir / 'sample.png'
            Image.new('RGB', (32, 32)).save(path)
            settings = trainer.Settings(project_name='sample')
            with patch.object(trainer, 'model_selections', return_value={}):
                report = trainer.inspect_dataset(settings, paths)
            path.write_bytes(PPM)
            with self.assertRaisesRegex(ValueError, '学習用コピーに読み込めない画像'):
                trainer.stage_dataset(settings, report, Path(folder) / 'staged')

    def test_trainer_decodes_with_old_kernel_pillow_and_keeps_full_batch_results(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sample.png'
            Image.new('RGB', (32, 24)).save(path)
            old_decoder = SimpleNamespace(__version__='12.3.0')
            with patch.dict(sys.modules, {'PIL': old_decoder}), \
                    patch.object(Image, 'open', side_effect=AssertionError('kernel decoder used')):
                results = trainer.probe_image_files([path] * 300, decode=True)
                self.assertIs(sys.modules['PIL'], old_decoder)
                self.assertEqual(old_decoder.__version__, '12.3.0')
            self.assertEqual(results, [dict(width=32, height=24, error='')] * 300)

    def test_captioner_checks_thumbnails_and_duplicates_with_old_kernel_pillow(self):
        with tempfile.TemporaryDirectory() as folder:
            app, paths = self.make_project(folder)
            for name in ('one.png', 'two.png'):
                Image.new('RGB', (32, 24), 'red').save(paths['dataset'] / name)
                (paths['dataset'] / name).with_suffix('.txt').write_text('sample, 1girl', encoding='utf-8')
            before = {p.name: p.read_bytes() for p in paths['dataset'].iterdir()}
            old_decoder = SimpleNamespace(__version__='12.3.0')
            with patch.dict(sys.modules, {'PIL': old_decoder}), \
                    patch.object(Image, 'open', side_effect=AssertionError('kernel decoder used')):
                scan = app.scan_images()
                self.assertEqual((scan['count'], scan['existing_txt']), (2, 2))
                self.assertTrue(app._thumbnail('one.png').startswith('data:image/jpeg;base64,'))
                self.assertEqual(app.duplicate_images()['groups'], [['one.png', 'two.png']])
                records = image_worker.captioner_images([paths['dataset'] / 'one.png'] * 300)
                self.assertEqual(len(records), 300)
                self.assertTrue(all((item['width'], item['height'], item['error']) == (32, 24, '') for item in records))
                self.assertIs(sys.modules['PIL'], old_decoder)
            self.assertEqual(before, {p.name: p.read_bytes() for p in paths['dataset'].iterdir()})

    def test_worker_refuses_wrong_pillow_version_before_decoding(self):
        import json
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            request = Path(folder) / 'request.json'
            result = Path(folder) / 'result.json'
            request.write_text(json.dumps(dict(paths=[], decode=True)), encoding='utf-8')
            for script in (trainer.IMAGE_PROBE_SCRIPT, image_worker.CAPTIONER_IMAGE_SCRIPT):
                with self.subTest(script='Trainer' if script is trainer.IMAGE_PROBE_SCRIPT else 'Captioner'):
                    process = subprocess.run([sys.executable, '-I', '-B', '-c', script,
                                              str(request), str(result), '12.3.0'],
                                             capture_output=True, text=True, timeout=30)
                    self.assertNotEqual(process.returncode, 0)
                    self.assertIn('isolated Pillow version', process.stderr)
                    self.assertFalse(result.exists())

    def test_trainer_keeps_bmp_support(self):
        with tempfile.TemporaryDirectory() as folder:
            app, paths = self.make_project(folder)
            Image.new('RGB', (32, 32)).save(app.dataset_dir / 'sample.bmp')
            self.assertEqual(trainer.scan_project_images(paths)['count'], 1)
            with patch.object(trainer, 'model_selections', return_value={}):
                report = trainer.inspect_dataset(trainer.Settings(project_name='sample'), paths)
            self.assertEqual(len(report['images']), 1)


if __name__ == '__main__':
    unittest.main()

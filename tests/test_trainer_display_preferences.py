# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Keep applied display preferences separate from automatically saved drafts."""
import importlib.util
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


trainer = load('display_preferences_trainer', 'src/trainer/trainer.py')
adapter = load('display_preferences_adapter', 'src/trainer/dark_ui.py')


class TrainerDisplayPreferencesTests(unittest.TestCase):
    def tearDown(self):
        trainer.ui_set_language('ja')

    def callbacks(self, folder):
        settings = trainer.Settings(project_name='sample')
        paths = trainer.prepare_project(settings, folder, create_folders=True)
        callbacks = {}
        colab = SimpleNamespace(output=SimpleNamespace(
            register_callback=lambda name, fn: callbacks.update({name.split('.')[-1]: fn})))
        preferences = adapter.TrainerPreferences(Path(folder) / 'ui_settings.json')
        namespace = dict(vars(trainer), drive_ready=True, _trainer_preferences_path=preferences.path)
        with patch.dict(sys.modules, {'google': SimpleNamespace(colab=colab), 'google.colab': colab}):
            adapter.register_trainer_ui(namespace, 'display')
        values = {key: value for key, value in asdict(settings).items()
                  if key in trainer.ColabSession.TRAINING_FIELDS}
        values.update(project_name='sample', trigger_word='', loras_storage_path=folder,
                      Checkpoint='', qwen3_path='', vae_path='', unet_lr='5e-5')
        report = dict(images=[Path('sample.png')], resolution=1024, total_steps=30, missing_captions=0)
        return callbacks, namespace, preferences, values, report

    def test_temporary_model_callback_invalidates_settings_and_blocks_training_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            callbacks, namespace, _, _, _ = self.callbacks(folder)
            runner = object()
            download = Mock(return_value=dict(path='/content/anima_temporary_models/Checkpoint/model.safetensors'))
            namespace.update(download_temporary_model=download, CommandRunner=Mock(return_value=runner),
                             _trainer_ui_dirty=False)
            result = callbacks['download_temporary_model']('dit').data
            self.assertTrue(result['ok'])
            download.assert_called_once_with('dit', runner)
            self.assertTrue(namespace['_trainer_ui_dirty'])
            download.reset_mock()
            namespace['anima_session'] = SimpleNamespace(running=True)
            result = callbacks['download_temporary_model']('dit').data
            self.assertFalse(result['ok'])
            download.assert_not_called()

    def test_apply_persists_pair_and_autosave_keeps_last_applied_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            callbacks, namespace, preferences, values, report = self.callbacks(folder)
            self.assertTrue(callbacks['save_settings'](values).data['ok'])
            display = dict(ui_language='fr', ui_theme='dark')
            with patch.object(trainer, 'inspect_dataset', return_value=report):
                result = callbacks['apply'](values | display).data
            self.assertTrue(result['ok'], result)
            self.assertFalse(namespace['_trainer_ui_dirty'])
            self.assertEqual(preferences.load(), values | display)
            draft = values | dict(repeats=4, ui_language='de', ui_theme='light')
            self.assertTrue(callbacks['save_settings'](draft).data['ok'])
            self.assertEqual(preferences.load(), (values | dict(repeats=4)) | display)
            reopened, _, _, _, _ = self.callbacks(folder)
            self.assertEqual(reopened['load_settings']().data['values'], preferences.load())

    def test_failed_apply_does_not_persist_display_or_mark_training_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            callbacks, namespace, preferences, values, report = self.callbacks(folder)
            previous = values | dict(ui_language='ko', ui_theme='dark')
            preferences.save(previous)
            with patch.object(trainer, 'inspect_dataset', side_effect=ValueError('invalid dataset')):
                result = callbacks['apply'](values | dict(ui_language='en', ui_theme='light')).data
            self.assertFalse(result['ok'])
            self.assertTrue(namespace['_trainer_ui_dirty'])
            self.assertEqual(preferences.load(), previous)
            self.assertNotIn('anima_session', namespace)
            with patch.object(trainer, 'inspect_dataset', return_value=report), \
                    patch.object(adapter.TrainerPreferences, 'save', side_effect=OSError('write failed')):
                result = callbacks['apply'](values | dict(ui_language='en', ui_theme='light')).data
            self.assertFalse(result['ok'])
            self.assertTrue(namespace['_trainer_ui_dirty'])
            self.assertNotIn('anima_session', namespace)
            self.assertEqual(preferences.load(), previous)

    def test_redirected_settings_cannot_be_loaded_or_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            drive = Path(folder).resolve()
            path = drive / 'loras_storage' / '.anima_lora_trainer' / 'ui_settings.json'
            preferences = adapter.TrainerPreferences(path, drive_root=drive)
            redirect = drive / 'other' / 'ui_settings.json'
            resolve = Path.resolve
            with patch.object(Path, 'resolve', lambda p: redirect if p == path else resolve(p)):
                with self.assertRaises(ValueError):
                    preferences.load()
                with self.assertRaises(ValueError):
                    preferences.save({'ui_theme': 'dark', 'ui_language': 'en'})
            self.assertFalse(path.parent.exists())
            self.assertFalse(redirect.parent.exists())

    def test_oversize_save_preserves_readable_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            preferences = adapter.TrainerPreferences(Path(folder) / 'ui_settings.json')
            preferences.save({'project_name': 'sample'})
            with patch.object(preferences, 'MAX_BYTES', 128):
                with self.assertRaises(ValueError):
                    preferences.save({'project_name': 'あ' * 128})
                self.assertEqual(preferences.load(), {'project_name': 'sample'})
            self.assertEqual(list(Path(folder).glob('.settings-*.tmp')), [])

    def test_legacy_values_and_invalid_display_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            callbacks, namespace, preferences, values, _ = self.callbacks(folder)
            preferences.save(values)
            self.assertEqual(callbacks['load_settings']().data['values'], values)
            invalid = [dict(ui_language='unsupported', ui_theme='light'),
                       dict(ui_language='en', ui_theme='system'),
                       dict(ui_language='en'), dict(ui_theme='dark'),
                       dict(ui_language=False, ui_theme='light')]
            for display in invalid:
                with self.subTest(display=display):
                    response = callbacks['apply'](values | display).data
                    self.assertFalse(response['ok'])
                    self.assertTrue(namespace['_trainer_ui_dirty'])
                    self.assertEqual(preferences.load(), values)
                    with self.assertRaises(ValueError):
                        adapter.TrainerPreferences.validate(values | display)


if __name__ == '__main__':
    unittest.main()

# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Check conditional options from saved UI values through engine configuration."""
import importlib.util
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

t = load('training_options_backend', 'src/trainer/trainer.py')
ui = load('training_options_adapter', 'src/trainer/dark_ui.py')


class TrainingOptionsTests(unittest.TestCase):
    def tearDown(self):
        t.ui_set_language('ja')

    def config(self, settings, folder):
        paths = t.project_paths(settings, folder)
        models = {kind: Path(folder) / (kind + '.safetensors') for kind in t.ASSET_FILES}
        precision = t.choose_precision(settings.precision, dict(available=True, bf16=True))
        config, _ = t.build_configs(settings, dict(resolution=1024), paths, models, paths['dataset'], precision)
        return config

    def test_legacy_encoder_settings_restore_as_dit_only(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ui_settings.json'
            for shuffle in (False, True):
                old = dict(project_name='sample', shuffle_tags=shuffle, train_text_encoder=True, text_encoder_lr='1e-5')
                path.write_text(json.dumps(dict(version=1, values=old)), encoding='utf-8')
                restored = ui.TrainerPreferences(path).load()
                self.assertEqual(restored, dict(project_name='sample', shuffle_tags=shuffle))
                config = self.config(t.Settings(**restored), folder)
                self.assertTrue(config['network_train_unet_only'])
                self.assertNotIn('text_encoder_lr', config)
                self.assertEqual(config['cache_text_encoder_outputs'], not shuffle)
                self.assertEqual(config['cache_text_encoder_outputs_to_disk'], not shuffle)

    def test_only_active_scheduler_parameters_reach_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            for scheduler in t.SCHEDULERS:
                with self.subTest(scheduler=scheduler):
                    settings = t.Settings(project_name='sample', lr_scheduler=scheduler,
                        lr_warmup_percent=7.5, lr_scheduler_num_cycles=4, lr_scheduler_power=2.5,
                        optimizer='AdamW', precision='fp16')
                    config = self.config(settings, folder)
                    self.assertEqual(config['lr_warmup_steps'], 0 if scheduler == 'constant' else .075)
                    self.assertEqual(config.get('lr_scheduler_num_cycles'), 4 if scheduler == 'cosine_with_restarts' else None)
                    self.assertEqual(config.get('lr_scheduler_power'), 2.5 if scheduler == 'polynomial' else None)
                    self.assertEqual(config['optimizer_type'], 'AdamW')
                    self.assertEqual(config['mixed_precision'], 'fp16')
                    self.assertEqual(config['save_precision'], 'fp16')
            config = self.config(t.Settings(project_name='sample'), folder)
            self.assertEqual(config['optimizer_type'], 'AdamW8bit')
            self.assertEqual(config['lr_warmup_steps'], 0)
            self.assertEqual(config['mixed_precision'], 'fp16')

    def test_precision_selection_rejects_unsupported_bf16(self):
        for supported in (False, True):
            gpu = dict(available=True, bf16=supported)
            with self.assertRaises(ValueError):
                t.choose_precision('auto', gpu)
            self.assertEqual(t.choose_precision('fp16', gpu), 'fp16')
            if supported:
                self.assertEqual(t.choose_precision('bf16', gpu), 'bf16')
                self.assertEqual(t.choose_precision('full_bf16', gpu), 'full_bf16')
            else:
                for precision in ('bf16', 'full_bf16'):
                    with self.assertRaisesRegex(ValueError, 'bf16'):
                        t.choose_precision(precision, gpu)

    def test_precision_modes_and_optimizer_arguments_generate_expected_engine_config(self):
        import ast
        with tempfile.TemporaryDirectory() as folder:
            for optimizer in t.OPTIMIZERS:
                for precision in t.PRECISIONS:
                    with self.subTest(optimizer=optimizer, precision=precision):
                        settings = t.Settings(project_name='sample', optimizer=optimizer,
                                              precision=precision, optimizer_momentum=.85)
                        config = self.config(settings, folder)
                        mixed = {'fp16':'fp16','bf16':'bf16','fp32':'no',
                                 'full_fp16':'fp16','full_bf16':'bf16'}[precision]
                        self.assertEqual(config['mixed_precision'], mixed)
                        self.assertEqual(config['save_precision'], 'bf16' if mixed=='bf16' else 'fp16')
                        for flag in ('full_fp16', 'full_bf16'):
                            self.assertEqual(flag in config, precision == flag)
                            if precision == flag: self.assertIs(config[flag], True)
                        arguments = dict((key, ast.literal_eval(value))
                                         for key,value in (item.split('=',1) for item in config['optimizer_args']))
                        if optimizer.startswith('SGD'):
                            self.assertEqual(arguments, dict(momentum=.85, weight_decay=.1))
                        elif optimizer == 'Adafactor':
                            self.assertEqual(arguments, dict(scale_parameter=False,relative_step=False,warmup_init=False,weight_decay=.1))
                            self.assertEqual(config['max_grad_norm'], 0)
                        else:
                            self.assertEqual(arguments, dict(weight_decay=.1,betas=[.9,.99]))
                            self.assertEqual(config['max_grad_norm'], 1)

    def test_step_estimate_preserves_requested_epochs(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder)
            (dataset / 'sample.png').touch()
            paths = dict(root=dataset, dataset=dataset)
            with patch.object(t, 'model_selections', return_value={}), \
                    patch.object(t, 'probe_image_files', return_value=[dict(error=None)]):
                for repeats, epochs, batch, expected in (
                    (4, 5000, 1, 20_000),
                    (3, 6667, 1, 20_001),
                    (5, 10000, 2, 30_000),
                    (50, 10000, 1, 500_000),
                ):
                    with self.subTest(repeats=repeats, epochs=epochs, batch_size=batch):
                        settings = t.Settings(project_name='sample', repeats=repeats,
                                              epochs=epochs, batch_size=batch)
                        report = t.inspect_dataset(settings, paths)
                        self.assertEqual(report['total_steps'], expected)
                        config = self.config(settings, folder)
                        self.assertEqual(config['max_train_epochs'], epochs)
                        self.assertNotIn('max_train_steps', config)

    def test_invalid_options_are_rejected_before_training(self):
        invalid = {'repeats': [0, 51], 'epochs': [0, 10001], 'batch_size': [0, 17],
                   'lr_warmup_percent': [-1, 101, float('nan'), float('inf'), True, '5'],
                   'lr_scheduler_num_cycles': [0, 101, 1.5, True],
                   'lr_scheduler_power': [0, -1, 101, float('nan'), False],
                   'precision': ['full fp16', 'unsupported'], 'optimizer': ['Prodigy', 'module.Class'],
                   'optimizer_momentum': [0, 1, -.1, float('nan'), True, '0.9']}
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    replace(t.Settings(project_name='sample'), **{key: value}).validate()

    def test_preferences_callbacks_and_config_preserve_selected_options(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = t.Settings(project_name='sample', lr_scheduler='cosine_with_restarts',
                lr_warmup_percent=7.5, lr_scheduler_num_cycles=4, lr_scheduler_power=2.5,
                optimizer='AdamW', precision='fp16')
            t.prepare_project(settings, folder, create_folders=True)
            callbacks = {}
            colab = SimpleNamespace(output=SimpleNamespace(register_callback=lambda name, fn: callbacks.update({name: fn})))
            preference_path = Path(folder) / 'preferences.json'
            namespace = dict(vars(t), drive_ready=True, _trainer_preferences_path=preference_path)
            with patch.dict(sys.modules, {'google': SimpleNamespace(colab=colab), 'google.colab': colab}):
                ui.register_trainer_ui(namespace, 'options')
            values = {key: value for key, value in asdict(settings).items() if key in t.ColabSession.TRAINING_FIELDS}
            values.update(project_name='sample', trigger_word='', loras_storage_path=folder,
                          Checkpoint='', qwen3_path='', vae_path='', unet_lr='5e-5')
            saved = callbacks['options.save_settings'](values).data
            self.assertTrue(saved['ok'], saved)
            self.assertEqual(callbacks['options.load_settings']().data['values'], values)
            report = dict(images=[Path('sample.png')], resolution=1024, total_steps=30, missing_captions=0)
            for scheduler in t.SCHEDULERS:
                applied = values | dict(lr_scheduler=scheduler)
                if scheduler == 'constant': applied.pop('lr_warmup_percent')
                if scheduler != 'cosine_with_restarts': applied.pop('lr_scheduler_num_cycles')
                if scheduler != 'polynomial': applied.pop('lr_scheduler_power')
                with self.subTest(scheduler=scheduler), patch.object(t, 'inspect_dataset', return_value=report):
                    response = callbacks['options.apply'](applied).data
                    self.assertTrue(response['ok'], response)
                    self.assertFalse(namespace['_trainer_ui_dirty'])
                    current = namespace['anima_session'].settings()
                    self.assertEqual(current.optimizer, 'AdamW')
                    self.assertEqual(current.precision, 'fp16')
                    config = self.config(current, folder)
                    self.assertEqual(config['lr_warmup_steps'], 0 if scheduler == 'constant' else .075)
                    self.assertEqual(config['optimizer_type'], 'AdamW')
            for optimizer in t.OPTIMIZERS:
                chosen = values | dict(optimizer=optimizer,precision='full_bf16',optimizer_momentum=.85)
                saved = callbacks['options.save_settings'](chosen).data
                self.assertTrue(saved['ok'], saved)
                self.assertEqual(callbacks['options.load_settings']().data['values'], chosen)
                if not optimizer.startswith('SGD'): chosen.pop('optimizer_momentum')
                with self.subTest(optimizer=optimizer), patch.object(t, 'inspect_dataset', return_value=report):
                    response = callbacks['options.apply'](chosen).data
                    self.assertTrue(response['ok'], response)
                    current = namespace['anima_session'].settings()
                    self.assertEqual(current.precision, 'full_bf16')
                    self.assertEqual(current.optimizer, optimizer)
                    self.assertEqual(current.optimizer_momentum, .85 if optimizer.startswith('SGD') else .9)
                    self.assertIs(self.config(current,folder)['full_bf16'],True)
            ui.TrainerPreferences(preference_path).save(dict(project_name='sample', lr_scheduler='cosine'))
            self.assertEqual(callbacks['options.load_settings']().data['values']['lr_warmup_percent'], 0)
            ui.TrainerPreferences(preference_path).save(dict(project_name='sample', lr_scheduler='constant_with_warmup'))
            self.assertEqual(callbacks['options.load_settings']().data['values'].get('lr_warmup_percent', 5), 5)


    def test_preferences_use_standard_storage_and_restore_custom_dataset_path(self):
        with tempfile.TemporaryDirectory() as folder:
            storage = Path(folder) / 'loras_storage'
            settings_path = storage / '.anima_lora_trainer' / 'ui_settings.json'
            values = dict(project_name='sample',
                          loras_storage_path=str(Path(folder) / 'custom_storage'),
                          unet_lr='5e-5')
            callbacks = {}
            colab = SimpleNamespace(output=SimpleNamespace(
                register_callback=lambda name, fn: callbacks.update({name: fn})))
            with patch.dict(sys.modules, {'google': SimpleNamespace(colab=colab), 'google.colab': colab}):
                ui.register_trainer_ui(dict(vars(t), drive_ready=True, STORAGE_ROOT=storage), 'storage')
                initial = callbacks['storage.load_settings']().data
                self.assertTrue(initial['ok'], initial)
                self.assertEqual(initial['values'], {})
                self.assertFalse(storage.exists())
                saved = callbacks['storage.save_settings'](values).data
                self.assertTrue(saved['ok'], saved)
                self.assertEqual(ui.TrainerPreferences(settings_path).load(), values)
                self.assertFalse((Path(folder) / '.anima_lora_trainer').exists())
                self.assertEqual(list(storage.rglob('*.tmp')), [])
                ui.register_trainer_ui(dict(vars(t), drive_ready=True, STORAGE_ROOT=storage), 'reopened')
                restored = callbacks['reopened.load_settings']().data
                self.assertTrue(restored['ok'], restored)
                self.assertEqual(restored['values'], values)


if __name__ == '__main__':
    unittest.main()

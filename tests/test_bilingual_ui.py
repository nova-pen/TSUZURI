# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
import importlib.util
import shutil
import subprocess
import unittest
import sys
import ast
import json
import re
from html.parser import HTMLParser
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('bilingual_trainer', ROOT / 'src/trainer/trainer.py')
trainer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = trainer
spec.loader.exec_module(trainer)


class BilingualUITests(unittest.TestCase):
    def tearDown(self):
        trainer.ui_set_language("ja")

    def test_backend_messages_switch_without_translating_user_data(self):
        import ui_i18n as ui
        message = ui.ui_text('先に画像を確認してください。', 'Check images first.')
        response = ui.ui_response(dict(ok=False, error=message,
            values=dict(project_name='衣装 / Outfit', trigger_word='日本語のタグ'),
            items=[dict(file='衣装.png', tags=[dict(name='日本語のタグ')])]))
        self.assertEqual(response['_ui_text']['error']['en'], 'Check images first.')
        self.assertEqual(response['values']['trigger_word'], '日本語のタグ')
        self.assertEqual(response['items'][0]['tags'][0]['name'], '日本語のタグ')
        for language in ('ja', 'en'):
            ui.ui_set_language(language)
            with self.assertRaises(ValueError) as context:
                trainer.Settings(project_name='').validate()
            self.assertIn('LoRA' if language == 'ja' else 'Enter a LoRA name', str(context.exception))
            private = '/content/drive/MyDrive/private_example/file.txt'
            token = 'hf_' + 'x' * 32
            masked = trainer.redact_log_text(private + '\n' + token)
            self.assertNotIn(private, masked)
            self.assertNotIn(token, masked)
        with self.assertRaises(ValueError):
            ui.ui_set_language('unsupported')

    def test_captioner_setup_defaults_to_japanese_before_runtime_dependencies(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch
        sys.path.insert(0, str(ROOT / 'src/tagger'))
        try:
            spec = importlib.util.spec_from_file_location('captioner_builder_under_test', ROOT / 'src/tagger/build_notebook.py')
            builder = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(builder)
        finally:
            sys.path.pop(0)
        namespace = {}
        exec(compile(builder.setup_helpers([]), '<setup helpers>', 'exec'), namespace)
        self.assertEqual(namespace['ui_get_language'](), 'ja')
        self.assertNotIn('ui_language', namespace)
        output = StringIO()
        with patch.object(namespace['subprocess'], 'run', return_value=SimpleNamespace(returncode=0)), redirect_stdout(output):
            ready, log = namespace['_prepare_tagger_environment']()
        self.assertTrue(ready)
        self.assertEqual(log, '')
        self.assertIn('実行環境を準備しています', output.getvalue())
        self.assertNotIn('Preparing the environment', output.getvalue())

    def test_controllers_keep_english_after_actions_and_preserve_user_values(self):
        import ui_i18n as ui
        node = shutil.which('node')
        if not node:
            self.skipTest('Node.js is required for controller checks')
        for script in ('test_style_ui.cjs', 'test_bilingual_ui.cjs'):
            with self.subTest(script=script):
                result = subprocess.run([node, str(ROOT / 'tests' / script)],
                                        input=json.dumps(ui.ui_config(), ensure_ascii=True),
                                        capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_translations_cover_controls_messages_and_keep_template_fields(self):
        import ui_i18n as ui
        pairs = []
        class Labels(HTMLParser):
            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                for prefix in ('data-i18n-', 'data-i18n-placeholder-', 'data-i18n-aria-'):
                    if prefix+'ja' in attrs and prefix+'en' in attrs:
                        pairs.append((attrs[prefix+'ja'], attrs[prefix+'en']))
        for relative in ('trainer/trainer.py', 'trainer/dark_ui.py', 'tagger/model.py', 'tagger/anima_tagger.py'):
            source = (ROOT / 'src' / relative).read_text(encoding='utf-8')
            for call in ast.walk(ast.parse(source)):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'ui_text':
                    self.assertIsInstance(call.args[0], ast.Constant, relative)
                    self.assertIsInstance(call.args[1], ast.Constant, relative)
                    pairs.append((call.args[0].value, call.args[1].value))
        for relative in ('trainer/dark_ui.html', 'tagger/ui.html'):
            Labels().feed((ROOT / 'src' / relative).read_text(encoding='utf-8'))
        quoted = r'''(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')'''
        for relative in ('trainer/dark_ui.js', 'tagger/app.js'):
            source = (ROOT / 'src' / relative).read_text(encoding='utf-8')
            for pattern in (r'\b(?:tr|label)\(\s*('+quoted+r')\s*,\s*('+quoted+r')',
                            r'\battr\(\s*'+quoted+r'\s*,\s*('+quoted+r')\s*,\s*('+quoted+r')'):
                pairs.extend((ast.literal_eval(a), ast.literal_eval(b)) for a,b in re.findall(pattern, source))
        for ja, en in pairs:
            if ja == en or not en:
                continue
            self.assertIn(en, ui.UI_TRANSLATIONS, en)
        languages = set(ui.UI_LANGUAGES) - {'ja', 'en'}
        for en, translations in ui.UI_TRANSLATIONS.items():
            self.assertEqual(set(translations), languages, en)
            for language, text in translations.items():
                self.assertTrue(text.strip(), (en, language))
                self.assertEqual(set(re.findall(r'\{\d+\}', en)), set(re.findall(r'\{\d+\}', text)), (en, language))

    def test_all_languages_preserve_values_nested_errors_and_redaction(self):
        import ui_i18n as ui
        import copy
        original = 'Style, Other, 日本語, <img>, {0}'
        nested = ui.ui_text('確認済み', 'Found')
        error = ui.ui_text('候補から除外：{0}（{1}）', 'Excluded candidate: {0} ({1})', original, ui.ui_pair(nested))
        for language in ui.UI_LANGUAGES:
            ui.ui_set_language(language)
            result = ui.ui_text('データセット：{0}', 'Dataset: {0}', original)
            self.assertIn(original, result)
            self.assertIn(original, ui.ui_translate(result, language))
            self.assertIn(ui.ui_translate(nested, language), ui.ui_translate(error, language))
            self.assertEqual(ui.ui_pair(copy.deepcopy(error)), ui.ui_pair(error))
            with self.assertRaises(ValueError) as caught:
                trainer.Settings(project_name='').validate()
            actual = ui.ui_translate(str(caught.exception), language)
            self.assertEqual(actual, str(caught.exception))
            if language not in ('ja','en'):
                self.assertEqual(actual, ui.UI_TRANSLATIONS['Enter a LoRA name without leading or trailing spaces.'][language])
                self.assertIn('project_name', ui.ui_text('LoRA名', 'project_name'))
                self.assertNotEqual(ui.ui_text('先頭の固定タグ数（activation_tags）', 'activation_tags'),
                                    ui.ui_text('トリガーワード（activation_tags）', 'activation_tags'))
            path = '/content/drive/MyDrive/private_example/file.txt'
            message = ui.ui_text('データセット：{0}', 'Dataset: {0}', path)
            redacted = ui.ui_redact(message, trainer.redact_log_text)
            for text in ui.ui_pair(redacted).values():
                self.assertNotIn(path, text)
            response = ui.ui_response(dict(message=result, values={'trigger_word':original}, items=[dict(tags=[dict(name=original)])]))
            self.assertEqual(set(response['_ui_text']['message']), set(ui.UI_LANGUAGES))
            self.assertEqual(response['values']['trigger_word'], original)
            self.assertEqual(response['items'][0]['tags'][0]['name'], original)
        rendered = ui.ui_html(result)
        self.assertNotIn('<img>', rendered)
        for language in ui.UI_LANGUAGES:
            self.assertIn('lang="'+language+'"', rendered)

    def test_checkpoint_toggle_survives_callbacks_preferences_and_training_config(self):
        import re
        import tempfile
        from dataclasses import asdict
        from types import SimpleNamespace
        from unittest.mock import patch
        from PIL import Image
        spec = importlib.util.spec_from_file_location('checkpoint_ui_adapter', ROOT / 'src/trainer/dark_ui.py')
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        callbacks = {}
        colab = SimpleNamespace(output=SimpleNamespace(register_callback=lambda name, fn: callbacks.update({name: fn})))
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(trainer, 'prepare_image_environment'), \
                patch.object(trainer, 'training_python', return_value=Path(sys.executable)):
            settings = trainer.Settings(project_name='sample')
            paths = trainer.prepare_project(settings, folder, create_folders=True)
            Image.new('RGB', (32, 32)).save(paths['dataset'] / 'sample.png')
            (paths['dataset'] / 'sample.txt').write_text('sample_trigger, 1girl', encoding='utf-8')
            namespace = dict(vars(trainer), drive_ready=True,
                             _trainer_preferences_path=Path(folder) / 'preferences.json')
            with patch.dict(sys.modules, {'google': SimpleNamespace(colab=colab), 'google.colab': colab}):
                adapter.register_trainer_ui(namespace, 'offline')
            values = {key: value for key, value in asdict(settings).items()
                      if key in trainer.ColabSession.TRAINING_FIELDS}
            values.update(project_name='sample', trigger_word='sample_trigger',
                          loras_storage_path=folder, Checkpoint='', qwen3_path='', vae_path='',
                          unet_lr='5e-5')
            self.assertTrue(settings.gradient_checkpointing)
            legacy = adapter.TrainerPreferences(Path(folder) / 'legacy.json')
            legacy.save({'project_name': 'sample'})
            self.assertNotIn('gradient_checkpointing', legacy.load())
            for enabled in (False, True):
                with self.subTest(enabled=enabled):
                    values['gradient_checkpointing'] = enabled
                    self.assertTrue(callbacks['offline.save_settings'](values).data['ok'])
                    self.assertIs(callbacks['offline.load_settings']().data['values']['gradient_checkpointing'], enabled)
                    self.assertTrue(callbacks['offline.apply'](values).data['ok'])
                    session = namespace['anima_session']
                    actual, actual_paths, report = session.check()
                    config, _ = trainer.build_configs(actual, report, actual_paths,
                        {kind: Path(kind + '.safetensors') for kind in trainer.ASSET_FILES},
                        paths['dataset'], 'fp16')
                    self.assertIs(config['gradient_checkpointing'], enabled)
                    self.assertIs(trainer.speed_diagnostics({}, actual, 'fp16')['gradient_checkpointing'], enabled)
                    summary = trainer.summary_html(session, report)
                    row = next(row for row in re.findall(r'<tr>.*?</tr>', summary) if 'Gradient checkpointing' in row)
                    self.assertIn('Enabled' if enabled else 'Disabled', row)

    def test_checkpoint_flag_rejects_non_boolean_values(self):
        from dataclasses import replace
        spec = importlib.util.spec_from_file_location('checkpoint_validation_adapter', ROOT / 'src/trainer/dark_ui.py')
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        for value in ('false', 0, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    replace(trainer.Settings(project_name='sample'), gradient_checkpointing=value).validate()
                with self.assertRaises(ValueError):
                    adapter.TrainerPreferences.validate({'gradient_checkpointing': value})

    def test_training_readout_is_bilingual_and_details_stay_folded(self):
        panel = trainer.ColabOutput.__new__(trainer.ColabOutput)
        panel.started = 0
        panel.progress_at = 10
        panel.progress = dict(step=50, total=100, eta='1:00', loss=0.05)
        panel.state = 'running'
        panel.message = trainer.ui_text('学習中', 'Training')
        self.assertIn('経過時間', panel.render(20))
        trainer.ui_set_language('en')
        text = panel.render(20)
        for label in ('Elapsed time', 'Estimated time remaining', 'Progress', 'Status', 'avr_loss'):
            self.assertIn(label, text)
        self.assertIn('50.0%', text)
        self.assertNotIn('経過時間', text)
        self.assertNotIn('学習中', text)
        self.assertNotIn('50 / 100', text)
        panel.state = 'complete'
        self.assertIn('Complete', panel.render(30))
        for title in ('学習の詳細 / Training details', '詳細ログ（末尾） / Detailed logs (tail)'):
            html = trainer.training_details_html(title, 'sample')
            self.assertIn('<summary>', html)
            self.assertNotIn('<details open', html)


if __name__ == '__main__':
    unittest.main()

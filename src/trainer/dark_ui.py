# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
"""Colab callback adapter; uses the existing trainer validation and execution."""


from ui_i18n import UI_LANGUAGES, ui_join, ui_config, ui_text, ui_set_language, ui_get_language, ui_pair, ui_response, ui_redact, ui_translate, ui_display_settings


class TrainerPreferences:
    """Private Drive drafts, kept out of notebook sources and saved outputs."""

    MAX_BYTES = 256 * 1024

    def __init__(self, path, *, drive_root=None):
        from pathlib import Path
        self.path = Path(path).absolute()
        self.drive_root = self.path.parent.parent if drive_root is None else Path(drive_root).absolute()

    @staticmethod
    def validate(values):
        import math
        text = {'project_name', 'trigger_word', 'loras_storage_path', 'Checkpoint',
                'qwen3_path', 'vae_path', 'unet_lr', 'lr_scheduler', 'precision', 'optimizer',
                'ui_language', 'ui_theme'}
        flags = {'create_folders', 'shuffle_tags', 'gradient_checkpointing'}
        numbers = {'resolution', 'activation_tags', 'repeats', 'epochs', 'batch_size',
                   'save_every_n_epochs', 'keep_only_last_n_epochs', 'image_count',
                   'network_dim', 'network_alpha', 'lr_warmup_percent', 'lr_scheduler_num_cycles', 'lr_scheduler_power', 'optimizer_momentum'}
        if not isinstance(values, dict) or set(values) - (text | flags | numbers):
            raise ValueError(ui_text('保存設定の形式を確認してください。', 'Check the saved settings format.'))
        for key, value in values.items():
            valid = (isinstance(value, str) and len(value) <= 16384 if key in text else
                     type(value) is bool if key in flags else
                     (value == '' or (type(value) in (int, float) and math.isfinite(value))))
            if not valid:
                raise ValueError(ui_text('保存設定に読み込めない値があります。', 'Saved settings contain unreadable values.'))
        display = {key: values[key] for key in ('ui_language', 'ui_theme') if key in values}
        if display:
            ui_display_settings(display)
        return values

    def load(self):
        import json
        try:
            relative = self.path.relative_to(self.drive_root)
            if self.path.resolve() != self.drive_root.resolve() / relative:
                raise ValueError('redirected settings path')
            if not self.path.exists():
                return {}
            if not self.path.is_file() or self.path.stat().st_size > self.MAX_BYTES:
                raise ValueError('invalid settings file')
            with self.path.open('rb') as handle:
                raw = handle.read(self.MAX_BYTES + 1)
            if len(raw) > self.MAX_BYTES:
                raise ValueError('oversize')
            data = json.loads(raw.decode('utf-8'))
            if not isinstance(data, dict) or data.get('version') != 1:
                raise ValueError('version')
            values = data['values']
            if isinstance(values, dict):
                values.pop('train_text_encoder', None)
                values.pop('text_encoder_lr', None)
            self.validate(values)
            if values.get('resolution') == 0:
                values['resolution'] = 1024
            if values.get('precision') == 'auto':
                values['precision'] = 'fp16'
            return values
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise ValueError(ui_text('Driveの保存設定を読み込めません。設定ファイルを確認してください。既存ファイルは上書きしません。', 'Could not load settings from Drive. Check the settings file; it will not be overwritten.')) from exc

    def save(self, values):
        import json
        import os
        import tempfile
        self.validate(values)
        self.load()  # Do not replace a corrupt or newer settings file.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                             prefix='.settings-', suffix='.tmp', delete=False) as handle:
                temporary = handle.name
                json.dump(dict(version=1, values=values), handle, ensure_ascii=False, allow_nan=False)
                handle.flush()
                if os.fstat(handle.fileno()).st_size > self.MAX_BYTES:
                    raise ValueError(ui_text('保存設定の形式を確認してください。', 'Check the saved settings format.'))
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)


def register_trainer_ui(namespace, prefix):
    from pathlib import Path
    from google.colab import output
    from IPython.display import JSON

    namespace['_trainer_ui_dirty'] = True
    storage = Path(namespace['STORAGE_ROOT'])
    if '_trainer_preferences_path' in namespace:
        preferences = TrainerPreferences(namespace['_trainer_preferences_path'])
    else:
        preferences = TrainerPreferences(storage / '.anima_lora_trainer' / 'ui_settings.json',
                                         drive_root=storage.parent)

    def drive_connected():
        if not namespace.get('drive_ready'):
            raise ValueError(ui_text('先に⓪でDriveを接続してください。', 'Connect Drive in cell ⓪ first.'))

    def load_settings():
        drive_connected()
        values = preferences.load()
        if values.get('lr_scheduler') == 'cosine' and 'lr_warmup_percent' not in values:
            values['lr_warmup_percent'] = 0
        return dict(ok=True, values=values)

    def save_settings(values):
        drive_connected()
        TrainerPreferences.validate(values)
        previous = preferences.load()
        display_keys = ('ui_language', 'ui_theme')
        draft = {key: value for key, value in values.items() if key not in display_keys}
        draft.update({key: previous[key] for key in display_keys if key in previous})
        preferences.save(draft)
        return dict(ok=True)

    def search_models(storage_root):
        drive_connected()
        idle()
        if not isinstance(storage_root, str):
            raise ValueError(ui_text('保存先はパスで指定してください。', 'Specify the storage folder as a path.'))
        return dict(ok=True, **namespace['discover_model_paths'](storage_root.strip() or namespace['STORAGE_ROOT']))

    def download_model(kind, storage_root):
        import threading
        drive_connected()
        idle()
        if not isinstance(storage_root, str):
            raise ValueError(ui_text('保存先はパスで指定してください。', 'Specify the storage folder as a path.'))
        invalidate()
        runner = namespace['CommandRunner'](threading.Event(), lambda text: None)
        return dict(ok=True, **namespace['download_official_model'](
            kind, storage_root.strip() or namespace['STORAGE_ROOT'], runner))

    def download_temporary_model(kind):
        import threading
        drive_connected()
        idle()
        invalidate()
        runner = namespace['CommandRunner'](threading.Event(), lambda text: None)
        return dict(ok=True, **namespace['download_temporary_model'](kind, runner))

    def idle():
        if getattr(namespace.get('anima_session'), 'running', False):
            raise RuntimeError(ui_text('学習中は設定を変更できません。', 'Settings cannot be changed during training.'))

    def candidate(values):
        if not namespace.get('drive_ready'):
            raise ValueError(ui_text('先に⓪でDriveを接続してください。', 'Connect Drive in cell ⓪ first.'))
        return namespace['ColabSession'](values['project_name'], storage_root=values['loras_storage_path'], trigger_word=values['trigger_word'])

    def invalidate():
        idle()
        namespace['_trainer_ui_dirty'] = True
        return dict(ok=True)

    def set_language(language):
        result = ui_set_language(language)
        panel = namespace.get('_anima_training_output')
        if panel is not None:
            panel.refresh_language()
        return result

    def prepare(values):
        invalidate()
        session = candidate(values)
        paths = namespace['prepare_project'](session.settings(), session.storage_root, create_folders=values['create_folders'])
        return dict(ok=True, message='dataset：'+str(paths['dataset'])+ui_text('\n画像とtxtを入れ、設定を反映してください。', 'Add images and txt, then click Apply settings.'))

    def check_paths(values):
        idle()
        session = candidate(values)
        paths = namespace['project_paths'](session.settings(), session.storage_root)
        lines = []
        for name in ('dataset', 'output', 'logs'):
            path = paths[name]
            state = ui_text('確認済み', 'Found') if path.is_dir() else ui_text('未作成', 'Not created') if not path.exists() else ui_text('フォルダーではありません', 'Not a folder')
            lines.append(ui_text('{0}: {1} ({2})', '{0}: {1} ({2})', name, path, ui_pair(state)))
        return dict(ok=True, message=ui_join(lines, '\n'))

    def create_project(values):
        invalidate()
        session = candidate(values)
        paths = namespace['prepare_project'](session.settings(), session.storage_root, create_folders=True)
        return dict(ok=True, message=ui_text('保存フォルダーを準備しました（既存のフォルダー・ファイルは保持）。\ndataset：{0}\n画像とtxtを入れて「画像を確認」を押してください。', 'Folders are ready. Existing folders and files were preserved.\nDataset: {0}\nAdd images and txt, then click Check images.', paths['dataset']))

    def scan_images(values):
        idle()
        session = candidate(values)
        paths = namespace['prepare_project'](session.settings(), session.storage_root, create_folders=False)
        return dict(ok=True, **namespace['scan_project_images'](paths))

    def apply(values):
        invalidate()
        display = {key: values[key] for key in ('ui_language', 'ui_theme') if key in values}
        if display:
            display = ui_display_settings(display)
        session = candidate(values)
        session.apply_models(dit_path=values['Checkpoint'], qwen3_path=values['qwen3_path'], vae_path=values['vae_path'])
        session.apply_data_settings(**{key: values[key] for key in session.DATA_FIELDS})
        session.apply_training(**{key: values.get(key, getattr(session.settings(), key))
                                  for key in session.TRAINING_FIELDS - session.DATA_FIELDS})
        namespace['prepare_project'](session.settings(), session.storage_root, create_folders=False)
        settings, paths, report = session.check()
        if display:
            preferences.save(preferences.load() | display)
        namespace['anima_session'] = session
        namespace['_trainer_ui_dirty'] = False
        return dict(ok=True, message=ui_text('反映済み：{0}\n画像 {1}枚 / {2}px / 約{3} steps\n空のキャプション {4}枚\n保存先：{5}\n②の▶で学習を開始できます。', 'Applied: {0}\nImages: {1} / {2}px / approx. {3} steps\nEmpty captions: {4}\nOutput: {5}\nRun cell ② to start training.', settings.project_name, len(report['images']), report['resolution'], format(report['total_steps'], ','), report['missing_captions'], paths['output']))

    def wrap(fn):
        def callback(*args):
            try:
                return JSON(ui_response(fn(*args)))
            except Exception as exc:
                import re
                private_paths = [preferences.path]
                for arg in args:
                    if isinstance(arg, dict):
                        private_paths.extend(arg[key] for key in (
                            'loras_storage_path', 'Checkpoint', 'qwen3_path', 'vae_path')
                            if isinstance(arg.get(key), str) and arg[key])
                    elif isinstance(arg, str) and re.match(r'^(?:/|[A-Za-z]:[\\/]|\\\\)', arg):
                        private_paths.append(arg)
                session = namespace.get('anima_session')
                if getattr(session, 'storage_root', None) is not None:
                    private_paths.append(session.storage_root)
                error = ui_redact(exc, lambda text: namespace['redact_log_text'](text, private_paths))
                return JSON(ui_response(dict(ok=False, error=error)))
        return callback
    for name, fn in {'set_language':set_language, 'prepare':prepare, 'apply':apply, 'invalidate':invalidate,
                     'load_settings':load_settings, 'save_settings':save_settings,
                     'search_models':search_models, 'download_model':download_model,
                     'download_temporary_model':download_temporary_model, 'check_paths':check_paths,
                     'create_project':create_project, 'scan_images':scan_images}.items():
        output.register_callback(prefix+'.'+name, wrap(fn))

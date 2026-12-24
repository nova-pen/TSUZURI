# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
from ui_i18n import ui_text


def training_folder(root, project_name):
    current = root / 'Training'
    previous = root / 'training'
    for folder in (current, previous):
        resolved = folder.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError(ui_text('Trainingが保存先の外部を参照しています。', 'The training folder points outside the storage folder.'))
    if (previous / project_name).exists():
        if not (current / project_name).exists():
            return previous
        if not current.samefile(previous):
            raise ValueError(ui_text('新旧両方の構成に同名のdatasetがあります。LoRA名を分けてください。', 'Both legacy and current layouts contain this dataset. Use distinct LoRA names.'))
    return current

"""Desktop actions for local profile recovery and portable backups."""

from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtWidgets import QFileDialog, QMenu, QMessageBox, QPushButton

from src.robot.workbench_backup import export_backup, imported_backup, validated_settings


class ProfileMenu(QPushButton):
    def __init__(self, window):
        super().__init__("Профиль")
        self._app = window
        self.setToolTip("Сохранение и перенос калибровок. Для замены профиля завершите игру, "
                        "остановите просмотр камеры и отключите руку.")
        menu = QMenu(self)
        self.save = menu.addAction("Сохранить настройки", window._save_profile_button)
        self.backup = menu.addAction("Создать копию с калибровками…", self._export)
        self.load = menu.addAction("Открыть копию…", self._import)
        self.previous = menu.addAction("Вернуть предыдущие настройки…", self._previous)
        menu.aboutToShow.connect(self._available)
        self.setMenu(menu)

    def _previous_path(self):
        path = self._app.profile_path
        return path.with_name(path.name + ".bak.local") if path else None

    def _available(self):
        app = self._app
        previous = self._previous_path()
        self.save.setEnabled(app.settings_save.isEnabled())
        self.backup.setEnabled(app.pending is None and app.game is None)
        self.load.setEnabled(self._can_replace())
        self.previous.setEnabled(self._can_replace() and previous is not None and previous.is_file())

    def _can_replace(self):
        app = self._app
        return (app.arm is None and app.game is None and app.pending is None and not app.closing
                and app.camera.source is None and not app.camera.busy)

    def _export(self):
        app = self._app
        if app._map_dirty or app.camera.dirty or app.camera.busy:
            app.status.setText("Перед копированием сохраните или отмените правки карты и камеры.")
            return
        path, _ = QFileDialog.getSaveFileName(
            app, "Копия настроек, карты и снимка пустой доски", f"SCARA-{datetime.now():%Y-%m-%d-%H%M}.zip",
            "Архив SCARA (*.zip)", options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path:
            return
        output = Path(path)
        if not output.suffix:
            output = output.with_suffix(".zip")
        try:
            profile = app.current_profile()
            if profile.camera.corners:
                app.camera.ensure_ready()
            export_backup(profile, output)
        except FileExistsError:
            app.status.setText("Файл уже существует. Выберите другое имя для копии.")
        except (ValueError, OSError, cv2.error) as error:
            app.status.setText(f"Не удалось сохранить копию. {error}")
        else:
            app.status.setText(f"Копия создана в {output}")

    def _confirm(self, profile):
        app = self._app
        arm = profile.arm
        includes = ["настройки"]
        if profile.map_path:
            includes.append("карта руки")
        if profile.camera.corners:
            includes.append("калибровка камеры")
        note = ("Текущая версия останется в резервной копии."
                if app.profile_path else "Автосохранение выключено. Замена действует только до закрытия.")
        if app._map_dirty or app.camera.dirty:
            note += " Несохранённые замеры и правки камеры будут сброшены."
        answer = QMessageBox.question(
            app, "Заменить рабочий профиль?",
            f"Будут загружены {', '.join(includes)}.\n"
            f"Звенья {arm.link1:g} / {arm.link2:g} мм, подъём {'Z+' if arm.z_positive_up else 'Z−'}, "
            f"перенос {arm.travel_z:g} мм.\n{note}\nПроверьте соответствие своей установке перед подключением.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok and self._can_replace()

    def _import(self):
        app = self._app
        if not self._can_replace():
            return
        path, _ = QFileDialog.getOpenFileName(app, "Открыть копию SCARA", "", "Архив SCARA (*.zip)")
        if not path:
            return
        try:
            with imported_backup(path, app.camera.directory, app.current_profile()) as (profile, accept):
                if self._confirm(profile):
                    app.restore_profile(accept())
        except (OSError, ValueError, cv2.error) as error:
            app.status.setText(f"Не удалось открыть копию. {error}")

    def _previous(self):
        app = self._app
        if not self._can_replace() or app.profile_path is None:
            return
        try:
            profile = validated_settings(self._previous_path())
            if self._confirm(profile):
                app.restore_profile(profile)
        except (OSError, ValueError, cv2.error) as error:
            app.status.setText(f"Не удалось вернуть предыдущий профиль. {error}")

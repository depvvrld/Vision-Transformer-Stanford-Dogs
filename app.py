import sys, traceback, threading, multiprocessing, os, csv
from pathlib import Path
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QUrl
from PyQt6.QtGui import QFont, QPixmap, QDesktopServices, QCloseEvent
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QFileDialog,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QProgressBar,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QStackedWidget,
    QFrame,
    QMessageBox,
    QScrollArea,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from data import prepare, read, load_manifest
from engine import DEFAULT, RUNS, train_suite, evaluate_suite, predict, group_path, hardware
from reports import history_plot, confusion_plot, export_report
ROOT = Path(__file__).resolve().parent
STYLE = """
QWidget {
    background: #f3f6fb;
    color: #17233b;
    font-family: Segoe UI;
    font-size: 13px;
}

QFrame#sidebar {
    background: #14223b;
}

QFrame#sidebar QLabel {
    background: transparent;
    color: #e5edfc;
}

QPushButton {
    background: #fff;
    border: 1px solid #d5deed;
    border-radius: 8px;
    padding: 10px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background: #e8efff;
    border-color: #789bf5;
}

QPushButton:disabled {
    color: #99a7ba;
    background: #e6ebf3;
}

QPushButton#primary {
    background: #2559db;
    color: white;
    border: 1px solid #2559db;
}

QPushButton#primary:hover {
    background: #1b48ba;
}

QPushButton#nav {
    background: transparent;
    color: #d4dff4;
    border: none;
    text-align: left;
    padding: 13px;
}

QPushButton#nav:checked {
    background: #31538b;
    color: white;
}

QFrame#card {
    background: white;
    border: 1px solid #e0e6f0;
    border-radius: 12px;
}

QFrame#card QLabel {
    background: transparent;
}

QLabel#heading {
    font-size: 27px;
    font-weight: 700;
    color: #17233b;
}

QLabel#muted {
    color: #66758d;
    font-size: 12px;
}

QLabel#big {
    font-size: 24px;
    font-weight: 700;
    color: #2257d1;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTableWidget {
    background: white;
    border: 1px solid #d5deed;
    border-radius: 7px;
    padding: 7px;
    selection-background-color: #dbe8ff;
    selection-color: #18233b;
}

QHeaderView::section {
    background: #e8eef9;
    border: 0;
    padding: 9px;
    font-weight: 600;
}

QProgressBar {
    border: 0;
    background: #dfe7f4;
    border-radius: 7px;
    height: 15px;
    text-align: center;
    color: #14223b;
}

QProgressBar::chunk {
    background: #4279ed;
    border-radius: 7px;
}

QScrollArea {
    border: 0;
}
"""

class Worker(QThread):
    log = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)
    update = pyqtSignal(str, str, object)
    result = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.cancel = threading.Event()

    def run(self):
        try:
            self.result.emit(self.fn(self))
        except InterruptedError as e:
            self.log.emit(str(e))
            self.result.emit(None)
        except Exception:
            self.error.emit(traceback.format_exc())

def label(text, kind=None):
    w = QLabel(text)
    w.setWordWrap(True)
    if kind:
        w.setObjectName(kind)
    return w

def button(text, fn, primary=False):
    b = QPushButton(text)
    b.clicked.connect(fn)
    if primary:
        b.setObjectName('primary')
    return b

def card(layout):
    f = QFrame()
    f.setObjectName('card')
    f.setLayout(layout)
    return f

def line_picker(edit, fn):
    r = QHBoxLayout()
    r.addWidget(edit, 1)
    r.addWidget(button('Обзор…', fn))
    return r

def spin(lo, hi, value):
    x = QSpinBox()
    x.setRange(lo, hi)
    x.setValue(value)
    return x

def decimal(lo, hi, value, dec=6):
    x = QDoubleSpinBox()
    x.setDecimals(dec)
    x.setRange(lo, hi)
    x.setValue(value)
    x.setSingleStep(1e-05 if dec >= 5 else 1)
    return x

def table(headers):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setAlternatingRowColors(True)
    return t

def fill(t, rows):
    t.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            t.setItem(i, j, QTableWidgetItem(str(v)))

class Window(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle('DogVision Lab · Вариант 13')
        self.resize(1340, 900)
        self.setMinimumSize(980, 740)
        self.worker = None
        self.active_group = None
        self.controls = []
        self.callback = None
        main = QWidget()
        self.setCentralWidget(main)
        outer = QHBoxLayout(main)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName('sidebar')
        sidebar.setFixedWidth(230)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(17, 24, 17, 20)
        side.setSpacing(8)
        brand = label('DOGVISION / 13')
        brand.setStyleSheet('font-size:21px;font-weight:800;color:white')
        side.addWidget(brand)
        side.addWidget(label('AI LAB 01  ·  ViT / SPAM'))
        side.addSpacing(25)
        self.stack = QStackedWidget()
        self.nav = []
        for i, name in enumerate([
            '01   Датасет',
            '02   Эксперименты',
            '03   Результаты',
            '04   Распознавание',
            '05   Журнал',
        ]):
            b = button(name, lambda _, i=i: self.navigate(i))
            b.setObjectName('nav')
            b.setCheckable(True)
            side.addWidget(b)
            self.nav.append(b)
        side.addStretch()
        side.addWidget(label('STANFORD DOGS\n120 классов · 224 × 224'))
        outer.addWidget(sidebar)
        right = QWidget()
        v = QVBoxLayout(right)
        v.setContentsMargins(24, 18, 24, 18)
        v.setSpacing(12)
        v.addWidget(self.stack, 1)
        status = QHBoxLayout()
        self.status = label('Готово к работе', 'muted')
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setFixedWidth(210)
        self.stop = button('Остановить', self.request_stop)
        self.stop.setEnabled(False)
        status.addWidget(self.status, 1)
        status.addWidget(self.bar)
        status.addWidget(self.stop)
        v.addLayout(status)
        outer.addWidget(right, 1)
        self.dataset_page()
        self.train_page()
        self.results_page()
        self.predict_page()
        self.log_page()
        self.navigate(0)
        self.refresh_manifest()
        self.refresh_groups()

    def navigate(self, i):
        self.stack.setCurrentIndex(i)
        for j, b in enumerate(self.nav):
            b.setChecked(i == j)

    def page(self, title, sub):
        content = QWidget()
        l = QVBoxLayout(content)
        l.setContentsMargins(2, 2, 2, 2)
        l.setSpacing(12)
        l.addWidget(label(title, 'heading'))
        l.addWidget(label(sub, 'muted'))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        self.stack.addWidget(scroll)
        return l

    def action(self, text, fn, primary=False):
        b = button(text, fn, primary)
        self.controls.append(b)
        return b

    def choose_dir(self, edit):
        x = QFileDialog.getExistingDirectory(self, 'Выберите папку', edit.text())
        if x:
            edit.setText(x)

    def dataset_page(self):
        l = self.page(
            'Подготовка данных',
            'Stanford Dogs Dataset · проверка, дедупликация и фиксированное разбиение',
        )
        grid = QGridLayout()
        self.data_path = QLineEdit(str(ROOT / 'dataset'))
        self.manifest = QLineEdit(str(ROOT / 'workspace' / 'manifest.json'))
        self.split_seed = spin(0, 999999, 42)
        grid.addWidget(label('Папка датасета'), 0, 0)
        grid.addLayout(line_picker(self.data_path, lambda: self.choose_dir(self.data_path)), 0, 1)
        grid.addWidget(label('Манифест JSON'), 1, 0)
        grid.addWidget(self.manifest, 1, 1)
        grid.addWidget(label('Seed разбиения'), 2, 0)
        grid.addWidget(self.split_seed, 2, 1)
        grid.setContentsMargins(18, 18, 18, 18)
        l.addWidget(card(grid))
        r = QHBoxLayout()
        r.addWidget(self.action('Скачать с Kaggle', self.download))
        r.addWidget(self.action('Проверить и разделить 70/15/15', self.prepare_data, True))
        r.addWidget(self.action('Загрузить манифест', self.refresh_manifest))
        l.addLayout(r)
        g = QHBoxLayout()
        self.counts = {}
        for name, title in [
            ('train', 'TRAIN · 70%'),
            ('val', 'VALIDATION · 15%'),
            ('test', 'TEST · 15%'),
        ]:
            c = QVBoxLayout()
            c.setContentsMargins(18, 18, 18, 18)
            c.addWidget(label(title, 'muted'))
            self.counts[name] = label('—', 'big')
            c.addWidget(self.counts[name])
            g.addWidget(card(c))
        l.addLayout(g)
        self.audit = label(
            'Выберите папку Images с 120 подпапками пород или скачайте архив.',
            'muted',
        )
        l.addWidget(self.audit)
        self.class_table = table(['Порода', 'Train', 'Val', 'Test'])
        self.class_table.setMinimumHeight(300)
        l.addWidget(self.class_table, 1)

    def train_page(self):
        l = self.page(
            'Обучение моделей',
            'Одна архитектура, одно разбиение, сопоставимые параметры. Test не используется.',
        )
        g = QGridLayout()
        g.setContentsMargins(18, 18, 18, 18)
        self.fields = {}
        for i, (key, title, w) in enumerate([
            ('epochs', 'Эпохи', spin(1, 500, 20)),
            ('batch', 'Batch size', spin(1, 128, 16)),
            ('lr', 'Learning rate', decimal(0.000001, 0.1, 0.0001)),
            ('workers', 'DataLoader workers', spin(0, 12, 2)),
            ('seed', 'Seed обучения', spin(0, 999999, 42)),
            ('reset_interval', 'SPAM reset (шаги)', spin(2, 100000, 500)),
            ('warmup_steps', 'SPAM warmup (шаги)', spin(0, 99999, 150)),
            ('grace_steps', 'SPAM grace (шаги)', spin(1, 99999, 20)),
            ('threshold', 'SPAM threshold', decimal(1, 1000000, 5000, 1)),
        ]):
            self.fields[key] = w
            rr = i // 3 * 2
            cc = i % 3
            g.addWidget(label(title), rr, cc)
            g.addWidget(w, rr + 1, cc)
        self.device = QComboBox()
        self.device.addItems(['auto', 'cuda', 'cpu'])
        self.scheduler = QComboBox()
        self.scheduler.addItems(['cosine', 'none'])
        self.amp = QCheckBox('BF16 на совместимой GPU')
        self.amp.setChecked(True)
        g.addWidget(label('Устройство'), 6, 0)
        g.addWidget(self.device, 7, 0)
        g.addWidget(label('Scheduler'), 6, 1)
        g.addWidget(self.scheduler, 7, 1)
        g.addWidget(self.amp, 7, 2)
        l.addWidget(card(g))
        self.hardware_label = label('Устройство проверяется при запуске.', 'muted')
        l.addWidget(self.hardware_label)
        self.output = QLineEdit(str(ROOT / 'workspace' / 'runs'))
        l.addWidget(label('Каталог экспериментов'))
        l.addLayout(line_picker(self.output, lambda: self.choose_dir(self.output)))
        self.which = QComboBox()
        self.which.addItem('Все три эксперимента (рекомендуется)', 'all')
        for k, t in RUNS.items():
            self.which.addItem(t, k)
        r = QHBoxLayout()
        r.addWidget(self.which, 1)
        r.addWidget(self.action('Начать обучение', self.start_train, True))
        l.addLayout(r)
        self.train_note = label(
            'ViT-B/16 · 224 × 224 · CrossEntropyLoss · все слои обучаются. '
            'Лучшие веса по val Accuracy. Остановка сохраняет завершённые эпохи; '
            'незавершённый запуск начинается заново.',
            'muted',
        )
        l.addWidget(self.train_note)
        self.live = table([
            'Эпоха', 'Train loss', 'Val loss', 'Train acc', 'Val acc', 'Val P', 'Val R',
        ])
        self.live.setMinimumHeight(230)
        l.addWidget(self.live, 1)

    def results_page(self):
        l = self.page(
            'Результаты исследования',
            'Графики, сравнение моделей, тестовая оценка и экспорт отчёта',
        )
        r = QHBoxLayout()
        self.groups = QComboBox()
        self.groups.currentIndexChanged.connect(self.show_results)
        r.addWidget(self.groups, 1)
        r.addWidget(button('Обновить', self.refresh_groups))
        r.addWidget(self.action('Итоговый Test', self.start_test, True))
        r.addWidget(self.action('Экспорт отчёта', self.export))
        l.addLayout(r)
        self.compare = table([
            'Эксперимент', 'Статус', 'Accuracy', 'Precision μ', 'Recall μ', 'F1 μ',
        ])
        self.compare.setMinimumHeight(156)
        self.compare.setMaximumHeight(180)
        l.addWidget(self.compare)
        row = QHBoxLayout()
        self.chart_mode = QComboBox()
        self.chart_mode.addItems(['Кривые обучения', 'Матрица ошибок'])
        self.chart_mode.currentIndexChanged.connect(self.show_results)
        self.chart_run = QComboBox()
        self.chart_run.addItem('Все модели', 'all')
        for k, t in RUNS.items():
            self.chart_run.addItem(t, k)
        self.chart_run.currentIndexChanged.connect(self.show_results)
        row.addWidget(self.chart_mode)
        row.addWidget(self.chart_run, 1)
        l.addLayout(row)
        self.fig = Figure(figsize=(9, 5), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(420)
        l.addWidget(self.canvas, 1)
        self.result_note = label(
            'Macro-усреднение по 120 классам. '
            'Матрица ошибок: строки — истинный класс, столбцы — прогноз.',
            'muted',
        )
        l.addWidget(self.result_note)

    def predict_page(self):
        l = self.page(
            'Распознавание породы',
            'Проверка собственных фотографий по сохранённой модели · Top-5 softmax',
        )
        self.checkpoint = QLineEdit()
        self.photo = QLineEdit()
        l.addWidget(label('Файл весов best.pt'))
        l.addLayout(line_picker(
            self.checkpoint,
            lambda: self.pick_file(self.checkpoint, 'PyTorch (*.pt)'),
        ))
        l.addWidget(label('Фотография'))
        l.addLayout(line_picker(self.photo, self.pick_photo))
        l.addWidget(self.action('Распознать породу', self.start_predict, True))
        self.preview = QLabel('Предпросмотр изображения')
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(260)
        self.preview.setStyleSheet('background:white;border:1px solid #d5deed;border-radius:10px;')
        l.addWidget(self.preview)
        self.top = table(['Порода', 'Вероятность softmax'])
        self.top.setMinimumHeight(210)
        l.addWidget(self.top, 1)

    def log_page(self):
        l = self.page('Журнал операций', 'Сообщения обучения, прогресс и диагностика ошибок')
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setMaximumBlockCount(4000)
        l.addWidget(self.logs, 1)
        l.addWidget(button('Сохранить журнал', self.save_log))

    def save_log(self):
        p, _ = QFileDialog.getSaveFileName(
            self, 'Сохранить журнал', 'training.log', 'Text (*.log *.txt)',
        )
        if p:
            Path(p).write_text(self.logs.toPlainText(), encoding='utf-8')

    def log(self, t):
        self.logs.appendPlainText(t)

    def on_progress(self, n, total, text):
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(n)
        self.status.setText(text)

    def request_stop(self):
        if self.worker:
            self.worker.cancel.set()
            self.status.setText('Запрошена остановка…')

    def start(self, fn, callback=None):
        if self.worker:
            return
        self.callback = callback
        self.worker = Worker(fn)
        self.worker.log.connect(self.log)
        self.worker.progress.connect(self.on_progress)
        self.worker.update.connect(self.live_update)
        self.worker.result.connect(self.on_result)
        self.worker.error.connect(self.on_error)
        self.worker.finished.connect(self.done)
        self.worker.finished.connect(self.worker.deleteLater)
        for b in self.controls:
            b.setEnabled(False)
        self.stop.setEnabled(True)
        self.status.setText('Выполняется…')
        self.bar.setRange(0, 0)
        self.worker.start()

    def on_result(self, value):
        if value is not None and self.callback:
            try:
                self.callback(value)
            except Exception:
                self.on_error(traceback.format_exc())
        self.status.setText('Операция завершена' if value is not None else 'Операция остановлена')
        self.bar.setRange(0, 100)
        self.bar.setValue(100 if value is not None else 0)

    def on_error(self, t):
        self.log(t)
        self.status.setText('Ошибка · подробности в журнале')
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        QMessageBox.warning(self, 'Ошибка', t.splitlines()[-1] if t else 'Неизвестная ошибка')

    def done(self):
        self.worker = None
        self.callback = None
        for b in self.controls:
            b.setEnabled(True)
        self.stop.setEnabled(False)
        self.refresh_groups()

    def download(self):

        def fn(w):
            import kagglehub
            w.log.emit(
                'Загрузка Stanford Dogs с KaggleHub. '
                'При необходимости скачайте архив вручную.'
            )
            return kagglehub.dataset_download('jessicali9530/stanford-dogs-dataset')
        self.start(fn, lambda p: self.data_path.setText(p))

    def prepare_data(self):
        root = self.data_path.text()
        out = self.manifest.text()
        seed = self.split_seed.value()
        if (
            Path(out).exists()
            and QMessageBox.question(
                self,
                'Разбиение',
                'Перезаписать манифест? Старые эксперименты будут доступны только с прежним ID.',
            ) != QMessageBox.StandardButton.Yes
        ):
            return
        self.start(
            lambda w: prepare(root, out, seed, w.log.emit, w.progress.emit, w.cancel.is_set),
            lambda _: self.refresh_manifest(),
        )

    def refresh_manifest(self):
        p = Path(self.manifest.text())
        if not p.is_file():
            return
        try:
            m = load_manifest(p)
            self.data_path.setText(m['root'])
            self.split_seed.setValue(m['seed'])
            counts = m['counts']
            total = sum(counts.values())
            for k, v in self.counts.items():
                v.setText(f'{counts[k]:,}  /  {counts[k] / total:.1%}'.replace(',', ' '))
            self.audit.setText(
                f"Классов: {len(m['classes'])} · Проверено: {m['scanned']} · "
                f"Повреждено: {len(m['invalid'])} · Дубликаты: {len(m['duplicates'])} · "
                f"ID: {m['id'][:12]}"
            )
            from collections import Counter
            c = Counter(((r['label'], r['split']) for r in m['items']))
            fill(
                self.class_table,
                [[name, *[c[i, s] for s in ('train', 'val', 'test')]]
                 for i, name in enumerate(m['classes'])],
            )
        except Exception as e:
            self.on_error(str(e))

    def config(self):
        return dict(
            DEFAULT,
            **{k: w.value() for k, w in self.fields.items()},
            device=self.device.currentText(),
            scheduler=self.scheduler.currentText(),
            amp=self.amp.isChecked(),
        )

    def start_train(self):
        c = self.config()
        manifest = self.manifest.text()
        out = self.output.text()
        selected = self.which.currentData()
        runs = list(RUNS) if selected == 'all' else [selected]
        try:
            m = load_manifest(manifest)
            h = hardware(c)
            self.hardware_label.setText(
                f"{h['name']} · PyTorch {h['torch']} · "
                f"{('BF16' if h['bf16'] else 'FP32')}"
            )
            self.active_group = group_path(out, m, c)
            if max(c['grace_steps'], c['warmup_steps']) >= c['reset_interval']:
                raise ValueError('SPAM warmup и grace должны быть меньше reset_interval')
        except Exception as e:
            self.on_error(str(e))
            return
        self.start(
            lambda w: train_suite(
                manifest, out, c, runs, w.log.emit, w.progress.emit,
                w.cancel.is_set, w.update.emit,
            ),
            lambda p: self.set_group(p),
        )

    def live_update(self, group, run, h):
        self.active_group = Path(group)
        fill(
            self.live,
            [
                [
                    r['epoch'],
                    f"{r['train_loss']:.4f}",
                    f"{r['val_loss']:.4f}",
                    *[f'{r[k]:.2%}' for k in (
                        'train_accuracy', 'val_accuracy', 'val_precision', 'val_recall',
                    )],
                ]
                for r in h
            ],
        )
        self.live.scrollToBottom()
        self.refresh_groups()

    def set_group(self, p):
        self.active_group = Path(p)
        self.refresh_groups()

    def refresh_groups(self):
        base = Path(self.output.text())
        old = self.groups.currentData()
        self.groups.blockSignals(True)
        self.groups.clear()
        if base.is_dir():
            for p in sorted(base.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if (p / 'config.json').is_file():
                    self.groups.addItem(p.name, str(p))
        pref = str(self.active_group) if self.active_group else old
        idx = self.groups.findData(pref)
        self.groups.setCurrentIndex(max(0, idx))
        self.groups.blockSignals(False)
        self.show_results()

    def show_results(self, *_):
        p = self.groups.currentData()
        if not p:
            self.fig.clear()
            self.canvas.draw_idle()
            fill(self.compare, [])
            return
        group = Path(p)
        result = read(group / 'comparison.json') if (group / 'comparison.json').exists() else {}
        rows = []
        for k, name in RUNS.items():
            r = result.get(k)
            status = (
                'Test готов' if r
                else 'Обучена' if (group / k / 'complete.json').exists()
                else 'В процессе / нет' if (group / k / 'history.json').exists()
                else 'Не запущена'
            )
            rows.append([
                name,
                status,
                *([f'{r[t]:.2%}' for t in ('accuracy', 'precision', 'recall', 'f1')]
                  if r else ['—'] * 4),
            ])
        fill(self.compare, rows)
        run = self.chart_run.currentData()
        if self.chart_mode.currentIndex() == 0:
            history_plot(self.fig, group, None if run == 'all' else run)
        else:
            confusion_plot(self.fig, group, 'pre_adam' if run == 'all' else run)
        self.canvas.draw_idle()

    def start_test(self):
        p = self.groups.currentData()
        manifest = self.manifest.text()
        if not p:
            return
        if QMessageBox.question(
            self,
            'Итоговая оценка',
            'Все гиперпараметры зафиксированы? Test следует использовать только для финальной оценки.',
        ) != QMessageBox.StandardButton.Yes:
            return
        self.start(
            lambda w: evaluate_suite(manifest, p, w.log.emit, w.progress.emit, w.cancel.is_set),
            lambda _: self.show_results(),
        )

    def export(self):
        p = self.groups.currentData()
        manifest = self.manifest.text()
        if not p or not (Path(p) / 'comparison.json').is_file():
            QMessageBox.information(
                self, 'Экспорт', 'Сначала завершите три эксперимента и итоговый Test.',
            )
            return
        out = QFileDialog.getExistingDirectory(self, 'Папка для результатов', str(ROOT))
        if out:
            self.start(
                lambda w: export_report(p, manifest, Path(out) / ('results_' + Path(p).name)),
                lambda f: QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(f).parent))),
            )

    def pick_file(self, edit, kind):
        p, _ = QFileDialog.getOpenFileName(self, 'Выберите файл', str(ROOT), kind)
        if p:
            edit.setText(p)

    def pick_photo(self):
        self.pick_file(self.photo, 'Images (*.jpg *.jpeg *.png *.bmp *.webp)')
        px = QPixmap(self.photo.text())
        self.preview.setPixmap(px.scaled(
            530, 290, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def start_predict(self):
        cp = self.checkpoint.text()
        photo = self.photo.text()
        if not Path(cp).is_file() or not Path(photo).is_file():
            QMessageBox.warning(self, 'Файлы', 'Выберите веса и фотографию.')
            return
        self.start(
            lambda w: predict(cp, photo),
            lambda rows: fill(self.top, [[a, f'{b:.2%}'] for a, b in rows]),
        )

    def closeEvent(self, e):
        if self.worker and self.worker.isRunning():
            self.request_stop()
            QMessageBox.information(
                self, 'Остановка',
                'Дождитесь завершения текущего шага, затем закройте приложение.',
            )
            e.ignore()
        else:
            e.accept()
if __name__ == '__main__':
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    win = Window()
    win.show()
    sys.exit(app.exec())

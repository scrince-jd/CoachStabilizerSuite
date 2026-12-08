DARK_QSS = """
QMainWindow, QWidget {
    background-color: #16181d;
    color: #e4e7ee;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #2b2f3a;
    border-radius: 6px;
    margin-top: 10px;
    padding: 8px 6px 6px 6px;
    font-weight: bold;
    color: #9fb2cc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #262b36;
    border: 1px solid #384052;
    border-radius: 5px;
    padding: 6px 10px;
    color: #e8ecf4;
}
QPushButton:hover {
    background-color: #323949;
    border-color: #4f607d;
}
QPushButton:pressed {
    background-color: #1e232d;
}
QPushButton:disabled {
    background-color: #1c1f27;
    color: #636b7a;
    border-color: #252933;
}
QPushButton#PrimaryBtn {
    background-color: #1f6feb;
    border: 1px solid #388bfd;
    font-weight: bold;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #2f81f7;
}
QPushButton#SuccessBtn {
    background-color: #1b7f4d;
    border: 1px solid #2ea066;
    font-weight: bold;
    color: #ffffff;
}
QPushButton#SuccessBtn:hover {
    background-color: #23995e;
}
QPushButton#DangerBtn {
    background-color: #8f2a2a;
    border: 1px solid #b53b3b;
    color: #ffffff;
}
QPushButton#DangerBtn:hover {
    background-color: #aa3434;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit, QListWidget, QTableWidget {
    background-color: #101216;
    border: 1px solid #2d323e;
    border-radius: 4px;
    padding: 4px 6px;
    color: #e4e7ee;
    selection-background-color: #1f6feb;
}
QComboBox::drop-down {
    border: none;
    width: 18px;
}
QTabWidget::pane {
    border: 1px solid #2b2f3a;
    border-radius: 5px;
    background-color: #16181d;
}
QTabBar::tab {
    background-color: #1e222b;
    border: 1px solid #2b2f3a;
    padding: 6px 12px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    color: #9ba4b5;
}
QTabBar::tab:selected {
    background-color: #282e3b;
    color: #ffffff;
    font-weight: bold;
}
QProgressBar {
    border: 1px solid #2d323e;
    border-radius: 4px;
    text-align: center;
    background-color: #101216;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #1f6feb;
    border-radius: 3px;
}
QScrollArea {
    border: none;
}
QSlider::groove:horizontal {
    height: 5px;
    background: #2b303d;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #388bfd;
    width: 13px;
    margin: -4px 0;
    border-radius: 6px;
}
QHeaderView::section {
    background-color: #20242e;
    color: #aeb7c6;
    padding: 4px;
    border: 1px solid #2b2f3a;
}
"""

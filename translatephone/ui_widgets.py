"""Transcript widgets update individual turns and preserve the reader's scroll position."""

from datetime import datetime
from html import escape
from time import perf_counter

from PySide6.QtCore import QPoint, QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QContextMenuEvent, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QScrollArea, QSizePolicy,
    QVBoxLayout, QWidget,
)

from .storage import Turn, role_label, timestamp


def voice_icon(size=48):
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 48, size / 48)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#0b6859"))
    painter.drawRoundedRect(1, 1, 46, 46, 13, 13)
    painter.setPen(QPen(QColor("#d5f4d4"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for x, h in ((10, 4), (17, 12), (24, 8), (31, 15), (38, 5)):
        painter.drawLine(QPointF(x, 24 - h / 2), QPointF(x, 24 + h / 2))
    painter.end()
    return QIcon(pixmap)


def label(text="", name=None, wrap=False):
    widget = QLabel()
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setText(text)
    widget.setWordWrap(wrap)
    if name:
        widget.setObjectName(name)
    return widget


def button(text, slot, name=None):
    widget = QPushButton(text)
    if name:
        widget.setObjectName(name)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    widget.clicked.connect(slot)
    return widget


class HistoryList(QListWidget):
    menu_requested = Signal(str, QPoint)

    def add_chat(self, chat):
        stamp = datetime.fromisoformat(chat.updated).strftime("%d.%m.%Y  %H:%M")
        item = QListWidgetItem(chat.title)
        item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        item.setData(Qt.ItemDataRole.UserRole, chat.id)
        item.setData(Qt.ItemDataRole.AccessibleTextRole, f"{chat.title}, {stamp}")
        item.setToolTip(chat.title)
        date = label(stamp, "historyDate")
        date.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        date.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        date.setContentsMargins(3, 0, 0, 0)
        item.setSizeHint(QSize(0, self.fontMetrics().height() + date.fontMetrics().height() + 14))
        self.addItem(item)
        self.setItemWidget(item, date)
        return item

    def mousePressEvent(self, event):
        # Opening the menu for another chat should leave the reader's place intact.
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        if event.reason() == QContextMenuEvent.Reason.Keyboard:
            item = self.currentItem()
            point = self.viewport().mapToGlobal(self.visualItemRect(item).center()) if item else None
        else:
            item, point = self.itemAt(event.pos()), event.globalPos()
        if item is not None:
            self.menu_requested.emit(item.data(Qt.ItemDataRole.UserRole), point)
        event.accept()


class TurnCard(QFrame):
    painted = Signal(str, str, str, bool, float)

    def __init__(self, turn: Turn):
        super().__init__()
        self.setObjectName("turnCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(16, 10, 16, 12)
        self.body.setSpacing(3)
        header = QHBoxLayout()
        self.speaker = label(name="speaker")
        self.time = label(name="turnTime")
        header.addWidget(self.speaker)
        header.addStretch()
        header.addWidget(self.time)
        self.body.addLayout(header)
        self.original = label(name="original", wrap=True)
        self.translation = label(name="translation", wrap=True)
        for field in (self.original, self.translation):
            field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.body.addWidget(field)
        self.set_turn(turn)

    def set_turn(self, turn):
        previous_ru = self.turn.ru if hasattr(self, "turn") else None
        self.turn = turn
        self.needs_timestamp = True
        self.speaker.setText(role_label(turn.role))
        self.time.setText(timestamp(turn.start) if turn.final else f"Предварительно  ·  {timestamp(turn.start)}")
        self.original.setText(turn.original)
        if turn.final or not turn.ru:
            self.translation.setTextFormat(Qt.TextFormat.PlainText)
            self.translation.setText(turn.ru)
        elif turn.ru != previous_ru:
            words = turn.ru.split()
            common = 0
            for old, new in zip((previous_ru or "").split(), words):
                if old != new:
                    break
                common += 1
            prefix = escape(" ".join(words[:common]))
            tail = escape(" ".join(words[common:]))
            self.translation.setTextFormat(Qt.TextFormat.RichText)
            self.translation.setText(f'{prefix} <span style="color:#60716a">{tail}</span>'.strip())
        self.translation.setVisible(bool(turn.ru))
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.needs_timestamp:
            self.needs_timestamp = False
            turn = self.turn
            self.painted.emit(turn.key, turn.original, turn.ru, turn.final, perf_counter())


class Timeline(QWidget):
    painted = Signal(str, str, str, bool, float)

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll)
        self.latest = button("↓   К последней реплике", self.to_bottom, "quiet")
        outer.addWidget(self.latest, alignment=Qt.AlignmentFlag.AlignCenter)
        self.latest.hide()
        bar = self.scroll.verticalScrollBar()
        bar.valueChanged.connect(self._scrolled)
        bar.rangeChanged.connect(self._changed_range)
        self.reset()

    def reset(self):
        self.follow = False
        self.cards = {}
        self.latest.hide()
        self.pane = QWidget()
        self.entries = QVBoxLayout(self.pane)
        self.entries.setContentsMargins(22, 12, 22, 8)
        self.entries.setSpacing(8)
        self.entries.addStretch(1)
        self.scroll.setWidget(self.pane)
        # Replacing the pane resets the old scrollbar and can emit valueChanged(0).
        self.to_bottom()

    def _changed_range(self, _minimum, maximum):
        if self.follow:
            self.scroll.verticalScrollBar().setValue(maximum)

    def _scrolled(self, value):
        self.follow = value >= self.scroll.verticalScrollBar().maximum() - 3
        self.latest.setVisible(not self.follow)

    def to_bottom(self):
        self.follow = True
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())
        self.latest.hide()

    def empty(self, title, description):
        block = QWidget()
        layout = QVBoxLayout(block)
        layout.setContentsMargins(20, 34, 20, 12)
        layout.setSpacing(7)
        mark = QLabel()
        mark.setPixmap(voice_icon(56).pixmap(56, 56))
        layout.addWidget(mark, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(4)
        for text, kind in ((title, "emptyTitle"), (description, "emptyText")):
            caption = label(text, kind, wrap=True)
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(caption)
        self.entries.addWidget(block)
        self.entries.addStretch(1)

    def begin_group(self, text):
        caption = label(text, "callDate")
        self.entries.addWidget(caption)
        return caption

    def put(self, call_id, turn):
        key = (call_id, turn.key)
        card = self.cards.get(key)
        if card is not None:
            card.set_turn(turn)
            return
        card = TurnCard(turn)
        card.painted.connect(self.painted)
        self.cards[key] = card
        index = self.entries.count()
        for (other_call, _), other_card in self.cards.items():
            if call_id == other_call and turn.start < other_card.turn.start:
                index = min(index, self.entries.indexOf(other_card))
        self.entries.insertWidget(index, card)

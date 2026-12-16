#!/usr/bin/env python3
"""Ensure hidden assistant text never reaches either chat transcript."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cpp = (ROOT / "src/assistantpopup.cpp").read_text()
header = (ROOT / "src/assistantpopup.h").read_text()
dbus_cpp = (ROOT / "src/assistantdbus.cpp").read_text()
dbus_h = (ROOT / "src/assistantdbus.h").read_text()
bridge_cpp = (ROOT / "src/plasmoid/lamerbridge.cpp").read_text()
bridge_h = (ROOT / "src/plasmoid/lamerbridge.h").read_text()
qml = (ROOT / "src/plasmoid/main.qml").read_text()

append_start = cpp.index("void AssistantPopup::appendMessage(")
append_end = cpp.index("void AssistantPopup::setTaskStatusTooltipEnabled(", append_start)
append = cpp[append_start:append_end]

checks = {
    "Show Text is persisted and defaults on": (
        'settings.value(QStringLiteral("ui/showAssistantText"), true).toBool()' in cpp
        and 'QSettings().setValue(QStringLiteral("ui/showAssistantText"), showAssistantText_)' in cpp
    ),
    "hidden Gemma replies use a neutral placeholder": (
        'speaker == QStringLiteral("GEMMA")' in append
        and "Text hidden" in append
        and "htmlText(visibleText)" in append
        and "htmlText(text)" not in append
    ),
    "reply text remains internally available for Listen and Story Mode": (
        "speechReplyTexts_.insert(replyId, text)" in append
        and "href='lamer-speak://%1'" in append
        and "href='lamer-queue://%1'" in append
    ),
    "tool result payloads are hidden when Show Text is off": (
        'speaker == QStringLiteral("LAMER AI · TOOL")' in append
        and "Tool result received" in append
    ),
    "assistant reply remains in conversation memory": (
        'conversation_.append(QJsonObject{{QStringLiteral("role"), QStringLiteral("assistant")}' in cpp
        and 'appendMessage(QStringLiteral("GEMMA"), answer, false)' in cpp
    ),
    "desktop Show Text checkbox is wired": (
        'new QCheckBox(QStringLiteral("Show Text")' in cpp
        and "&AssistantPopup::setShowAssistantText" in cpp
        and "QCheckBox *showAssistantTextCheckBox_" in header
    ),
    "Plasma widget Show Text checkbox is wired": (
        'Q_PROPERTY(bool showAssistantText READ showAssistantText NOTIFY snapshotChanged)' in bridge_h
        and 'checked: bridge.showAssistantText' in qml
        and 'bridge.setShowAssistantText(checked)' in qml
        and 'showAssistantText_ = snapshot.value(QStringLiteral("showAssistantText"), true).toBool()' in bridge_cpp
    ),
    "D-Bus carries the visibility setting": (
        "SetShowAssistantText" in dbus_h
        and "AssistantDBusAdaptor::SetShowAssistantText" in dbus_cpp
        and 'methodCall(QStringLiteral("SetShowAssistantText"))' in bridge_cpp
    ),
    "visibility setting is available from the widget bridge": (
        "setShowAssistantTextFromPlasmoid" in header
        and "setShowAssistantTextFromPlasmoid" in cpp
    ),
}

for label, passed in checks.items():
    if not passed:
        raise SystemExit(f"FAIL {label}")
    print(f"PASS {label}")
print("All Show Text privacy checks passed.")

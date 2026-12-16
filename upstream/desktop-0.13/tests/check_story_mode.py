#!/usr/bin/env python3
"""Regression checks for multi-reply Story Mode and immediate Stop."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "src/assistantpopup.cpp").read_text(encoding="utf-8")
header = (ROOT / "src/assistantpopup.h").read_text(encoding="utf-8")
dbus_h = (ROOT / "src/assistantdbus.h").read_text(encoding="utf-8")
dbus_cpp = (ROOT / "src/assistantdbus.cpp").read_text(encoding="utf-8")
bridge_h = (ROOT / "src/plasmoid/lamerbridge.h").read_text(encoding="utf-8")
bridge_cpp = (ROOT / "src/plasmoid/lamerbridge.cpp").read_text(encoding="utf-8")
qml = (ROOT / "src/plasmoid/main.qml").read_text(encoding="utf-8")
read_aloud_source = source[source.index("void AssistantPopup::speakAssistantReply("):source.index("void AssistantPopup::startNextSpeech()")]
stop_source = source[source.index("void AssistantPopup::stopSpeechPlayback("):source.index("void AssistantPopup::stopStoryPlayback()")]
checks = {
    "each non-empty Gemma reply exposes Add to Story beside Listen":
        "lamer-speak://%1" in source and "lamer-queue://%1" in source
        and "ADD TO STORY</a>" in source,
    "replies are sorted into transcript order with a text snapshot":
        "storyReplyQueue_.insert(insertAt, replyId)" in source
        and "queuedSequence > replySequence" in source
        and "storyReplyTextCache_.insert(replyId, reply.value())" in source,
    "the Story Mode queue is bounded and rejects duplicate replies":
        "kMaximumStoryReplies = 24" in source and "storyReplyQueue_.contains(replyId)" in source,
    "each queued reply is split by the existing Piper chunker":
        "splitSpeechText(cleaned)" in source and "speechQueue_.enqueue(chunks)" in source,
    "the existing low-level FIFO remains responsible for long-reply sections":
        "QQueue<QStringList> speechQueue_" in header and "pendingSpeechChunks_.takeFirst()" in source,
    "reply completion advances to the following queued response":
        "void AssistantPopup::maybeAdvanceStoryQueue()" in source
        and "startStoryReplyAtIndex(nextIndex)" in source
        and "Story Mode complete" in source,
    "Pause and Resume suspend and continue the active audio process":
        "SIGSTOP" in source and "SIGCONT" in source,
    "Stop clears pending text and WAV queues":
        "speechQueue_.clear();" in stop_source and "pendingSpeechChunks_.clear();" in stop_source
        and "removeQueuedSpeechFiles(readySpeechFiles_)" in stop_source,
    "Stop kills both audio playback and Piper synthesis":
        "process.kill();" in stop_source
        and "killProcess(speechPlaybackProcess_);" in stop_source
        and "killProcess(piperProcess_);" in stop_source,
    "Stop preserves the playlist and current reply index":
        "if (!preserveStoryQueue)" in stop_source
        and "storyReplyQueue_.clear();" in stop_source
        and "storyReplyIndex_ = -1;" in stop_source,
    "individual Listen interrupts without deleting the Story Mode queue":
        "stopSpeechPlayback(true);" in read_aloud_source
        and "storyReplyQueue_.clear()" not in read_aloud_source,
    "desktop exposes an ordered queue browser plus Play, Pause, Stop, Previous, Next, and Clear":
        all(name in source for name in ["storyQueueButton_", "storyPlayButton_", "storyPauseButton_",
                                       "storyStopButton_", "storyPreviousButton_", "storyNextButton_",
                                       "storyClearButton_", "showStoryQueueMenu()"])
        and "Play Story Mode from reply" in source,
    "Plasma transcript routes Add to Story through D-Bus":
        'link.startsWith(storyPrefix)' in qml and 'bridge.queueStoryReply' in qml
        and "QueueStoryReply" in dbus_h and "queueStoryReplyFromPlasmoid" in dbus_cpp,
    "Plasma widget exposes Story Mode playback controls":
        "bridge.playStoryQueue()" in qml and "bridge.toggleStoryPause()" in qml
        and "bridge.stopStoryPlayback()" in qml and "bridge.clearStoryQueue()" in qml,
    "Plasma widget controls reflect shared queue and playback state":
        "Q_PROPERTY(int storyQueueCount" in bridge_h
        and "Q_PROPERTY(bool storyPlaybackActive" in bridge_h
        and "Q_PROPERTY(bool speechActive" in bridge_h
        and 'QStringLiteral("storyQueueCount")' in source
        and 'QStringLiteral("speechActive"), storyPlaybackActive_ ||' in source
        and "bridge.speechActive" in qml,
    "installer requires the Story Mode queue and immediate Stop controls":
        "ADD TO STORY</a>" in (ROOT / "install.sh").read_text(encoding="utf-8")
        and "killProcess(piperProcess_)" in (ROOT / "install.sh").read_text(encoding="utf-8"),
    "Plasma bridge declares and implements queue/play/pause/stop/clear actions":
        "Q_INVOKABLE void queueStoryReply" in bridge_h
        and "void LamerBridge::queueStoryReply" in bridge_cpp
        and "void LamerBridge::stopStoryPlayback" in bridge_cpp,
}
for label, passed in checks.items():
    print(("PASS: " if passed else "FAIL: ") + label)
if not all(checks.values()):
    raise SystemExit(1)
print("All Story Mode regression checks passed.")

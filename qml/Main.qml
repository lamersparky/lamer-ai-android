import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    id: window
    visible: true
    width: 440
    height: 860
    minimumWidth: 320
    minimumHeight: 560
    title: "LAMER-AI"
    color: "#101319"

    property color panel: "#1a2029"
    property color panelRaised: "#222b37"
    property color line: "#344152"
    property color textPrimary: "#edf3fa"
    property color textMuted: "#9eacbd"
    property color accent: "#e34c58"
    property color assistantBubble: "#202a36"
    property color userBubble: "#303d4d"

    function submitPrompt() {
        chatController.endpoint = endpointField.text
        chatController.modelName = modelField.text
        if (chatController.sendMessage(promptField.text))
            promptField.clear()
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            spacing: 10

            Image {
                source: "qrc:/android/brand-logo.png"
                sourceSize.width: 520
                sourceSize.height: 180
                Layout.preferredWidth: Math.min(190, window.width * 0.52)
                Layout.preferredHeight: 64
                fillMode: Image.PreserveAspectFit
            }

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Label {
                    text: "ANDROID"
                    color: textPrimary
                    font.pixelSize: 15
                    font.bold: true
                    font.letterSpacing: 1.2
                }
                Label {
                    text: "LOCAL AI STUDIO"
                    color: textMuted
                    font.pixelSize: 10
                    font.letterSpacing: 0.9
                }
            }

            Button {
                text: "CLEAR"
                enabled: !chatController.busy
                onClicked: chatController.clearConversation()
                palette.buttonText: textPrimary
                background: Rectangle {
                    radius: 8
                    color: parent.down ? "#303b49" : panelRaised
                    border.color: line
                }
            }
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 1
            color: line
        }

        Rectangle {
            Layout.fillWidth: true
            radius: 12
            color: panel
            border.color: line
            implicitHeight: settingsColumn.implicitHeight + 20

            ColumnLayout {
                id: settingsColumn
                anchors.fill: parent
                anchors.margins: 10
                spacing: 7

                RowLayout {
                    Layout.fillWidth: true
                    Label {
                        text: "SERVER CONNECTION"
                        color: textMuted
                        font.pixelSize: 10
                        font.bold: true
                        font.letterSpacing: 1
                        Layout.fillWidth: true
                    }
                    Label {
                        text: chatController.connected ? "CONNECTED" : "NOT CONNECTED"
                        color: chatController.connected ? "#7fcea2" : textMuted
                        font.pixelSize: 10
                        font.bold: true
                    }
                }

                TextField {
                    id: endpointField
                    Layout.fillWidth: true
                    text: chatController.endpoint
                    placeholderText: "http://192.168.1.20:8080"
                    color: textPrimary
                    placeholderTextColor: "#738196"
                    selectByMouse: true
                    onEditingFinished: chatController.endpoint = text
                    background: Rectangle {
                        radius: 8
                        color: "#111820"
                        border.color: endpointField.activeFocus ? accent : line
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    TextField {
                        id: modelField
                        Layout.fillWidth: true
                        text: chatController.modelName
                        placeholderText: "Model identifier"
                        color: textPrimary
                        placeholderTextColor: "#738196"
                        selectByMouse: true
                        onEditingFinished: chatController.modelName = text
                        background: Rectangle {
                            radius: 8
                            color: "#111820"
                            border.color: modelField.activeFocus ? accent : line
                        }
                    }
                    Button {
                        text: chatController.busy ? "CHECKING" : "CONNECT"
                        enabled: !chatController.busy
                        onClicked: {
                            chatController.endpoint = endpointField.text
                            chatController.modelName = modelField.text
                            chatController.testConnection()
                        }
                        palette.buttonText: "#ffffff"
                        background: Rectangle {
                            radius: 8
                            color: parent.enabled ? (parent.down ? "#b63843" : accent) : "#59616c"
                        }
                    }
                }

                Label {
                    Layout.fillWidth: true
                    text: chatController.status
                    color: textMuted
                    font.pixelSize: 11
                    wrapMode: Text.Wrap
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Label {
                text: "CHAT"
                color: textPrimary
                font.bold: true
                font.pixelSize: 13
                font.letterSpacing: 1
                Layout.fillWidth: true
            }
            Switch {
                id: showTextSwitch
                text: "SHOW TEXT"
                checked: chatController.showAssistantText
                onToggled: chatController.showAssistantText = checked
                palette.windowText: textMuted
                font.pixelSize: 10
            }
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: 14
            color: "#131a22"
            border.color: line
            clip: true

            ListView {
                id: transcript
                anchors.fill: parent
                anchors.margins: 10
                spacing: 8
                clip: true
                model: chatController.messages
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                delegate: Item {
                    required property var modelData
                    width: transcript.width
                    height: bubble.implicitHeight + 4

                    Rectangle {
                        id: bubble
                        width: Math.min(transcript.width * 0.91, 520)
                        implicitHeight: bubbleText.implicitHeight + 22
                        anchors.left: modelData.role === "assistant" ? parent.left : undefined
                        anchors.right: modelData.role === "user" ? parent.right : undefined
                        radius: 12
                        color: modelData.role === "user" ? userBubble : assistantBubble
                        border.color: modelData.role === "user" ? "#46576b" : "#344657"

                        Text {
                            id: bubbleText
                            anchors.fill: parent
                            anchors.margins: 11
                            text: modelData.text
                            color: textPrimary
                            font.pixelSize: 14
                            wrapMode: Text.Wrap
                            textFormat: Text.PlainText
                        }
                    }
                }

                onCountChanged: Qt.callLater(function() { transcript.positionViewAtEnd() })
            }

            Label {
                anchors.centerIn: parent
                width: parent.width - 44
                visible: chatController.messages.length === 0
                horizontalAlignment: Text.AlignHCenter
                text: "Your conversation starts here.\n\nConnect to a running llama-server, then send a message."
                color: textMuted
                font.pixelSize: 14
                wrapMode: Text.Wrap
            }
        }

        Rectangle {
            Layout.fillWidth: true
            radius: 12
            color: panel
            border.color: line
            implicitHeight: inputRow.implicitHeight + 16

            RowLayout {
                id: inputRow
                anchors.fill: parent
                anchors.margins: 8
                spacing: 8

                TextArea {
                    id: promptField
                    Layout.fillWidth: true
                    Layout.minimumHeight: 46
                    Layout.maximumHeight: 112
                    placeholderText: "Message LAMER-AI…"
                    color: textPrimary
                    placeholderTextColor: "#738196"
                    wrapMode: TextEdit.Wrap
                    selectByMouse: true
                    background: Rectangle {
                        radius: 8
                        color: "#111820"
                        border.color: promptField.activeFocus ? accent : line
                    }
                    Keys.onReturnPressed: function(event) {
                        if (!(event.modifiers & Qt.ShiftModifier)) {
                            event.accepted = true
                            window.submitPrompt()
                        }
                    }
                }

                Button {
                    id: sendButton
                    text: chatController.busy ? "…" : "SEND"
                    Layout.preferredWidth: 72
                    Layout.preferredHeight: 46
                    enabled: !chatController.busy && promptField.text.trim().length > 0
                    onClicked: {
                        window.submitPrompt()
                    }
                    palette.buttonText: "#ffffff"
                    background: Rectangle {
                        radius: 8
                        color: parent.enabled ? (parent.down ? "#b63843" : accent) : "#59616c"
                    }
                }
            }
        }

        Label {
            Layout.fillWidth: true
            text: "LAMER-AI ANDROID 0.0  ·  LOCAL-FIRST  ·  NO MODEL BUNDLED"
            color: "#718093"
            font.pixelSize: 9
            horizontalAlignment: Text.AlignHCenter
        }
    }
}

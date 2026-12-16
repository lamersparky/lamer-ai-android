#include "chatcontroller.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QSettings>
#include <QUrl>
#include <QUrlQuery>

namespace {
constexpr auto HiddenAssistantText = "[Assistant text hidden]";
constexpr int RequestTimeoutMs = 180000;
}

ChatController::ChatController(QObject *parent)
    : QObject(parent)
{
    QSettings settings;
    m_endpoint = settings.value(QStringLiteral("server/endpoint"),
                                QStringLiteral("http://127.0.0.1:8080")).toString();
    m_modelName = settings.value(QStringLiteral("server/model"),
                                 QStringLiteral("local-model")).toString();
    m_showAssistantText = settings.value(QStringLiteral("privacy/showAssistantText"), true).toBool();
    m_status = QStringLiteral("Not connected. Point this app at a running llama-server.");
}

QVariantList ChatController::messages() const { return m_messages; }
QString ChatController::endpoint() const { return m_endpoint; }
QString ChatController::modelName() const { return m_modelName; }
QString ChatController::status() const { return m_status; }
bool ChatController::busy() const { return m_busy; }
bool ChatController::showAssistantText() const { return m_showAssistantText; }
bool ChatController::connected() const { return m_connected; }

void ChatController::setEndpoint(const QString &endpoint)
{
    const QString normalized = endpoint.trimmed();
    if (m_endpoint == normalized)
        return;
    m_endpoint = normalized;
    QSettings().setValue(QStringLiteral("server/endpoint"), m_endpoint);
    emit endpointChanged();
    setConnected(false);
}

void ChatController::setModelName(const QString &modelName)
{
    const QString normalized = modelName.trimmed();
    if (m_modelName == normalized)
        return;
    m_modelName = normalized;
    QSettings().setValue(QStringLiteral("server/model"), m_modelName);
    emit modelNameChanged();
}

void ChatController::setShowAssistantText(bool show)
{
    if (m_showAssistantText == show)
        return;
    m_showAssistantText = show;
    QSettings().setValue(QStringLiteral("privacy/showAssistantText"), show);
    emit showAssistantTextChanged();
}

QUrl ChatController::apiUrl(const QString &route) const
{
    QUrl url(m_endpoint);
    QString path = url.path();
    while (path.endsWith('/'))
        path.chop(1);

    if (!path.endsWith(QStringLiteral("/v1")))
        path += QStringLiteral("/v1");
    path += route;
    url.setPath(path);
    return url;
}

bool ChatController::validateEndpoint()
{
    const QUrl url(m_endpoint);
    if (!url.isValid() || url.host().isEmpty()
        || (url.scheme() != QStringLiteral("http") && url.scheme() != QStringLiteral("https"))) {
        setStatus(QStringLiteral("Enter a valid HTTP or HTTPS server address."));
        setConnected(false);
        return false;
    }
    return true;
}

void ChatController::testConnection()
{
    if (m_busy)
        return;
    if (!validateEndpoint())
        return;

    QNetworkRequest request(apiUrl(QStringLiteral("/models")));
    request.setTransferTimeout(15000);
    setConnected(false);
    setBusy(true);
    setStatus(QStringLiteral("Checking the llama-server endpoint…"));

    QNetworkReply *reply = m_network.get(request);
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        const QByteArray body = reply->readAll();
        const bool ok = reply->error() == QNetworkReply::NoError;
        if (!ok) {
            setConnected(false);
            setStatus(QStringLiteral("Connection failed: %1").arg(reply->errorString()));
        } else {
            const QJsonDocument document = QJsonDocument::fromJson(body);
            const QJsonArray data = document.object().value(QStringLiteral("data")).toArray();
            if (!data.isEmpty()) {
                const QString discovered = data.first().toObject().value(QStringLiteral("id")).toString();
                if (!discovered.isEmpty() && (m_modelName.isEmpty() || m_modelName == QStringLiteral("local-model")))
                    setModelName(discovered);
            }
            setConnected(true);
            setStatus(QStringLiteral("Connected. Ready to chat with the configured local server."));
        }
        setBusy(false);
        reply->deleteLater();
    });
}

bool ChatController::sendMessage(const QString &message)
{
    const QString prompt = message.trimmed();
    if (prompt.isEmpty() || m_busy)
        return false;
    if (!validateEndpoint())
        return false;

    appendVisibleMessage(QStringLiteral("user"), prompt);
    m_conversation.append(QJsonObject{
        {QStringLiteral("role"), QStringLiteral("user")},
        {QStringLiteral("content"), prompt}
    });

    QJsonObject payload{
        {QStringLiteral("model"), m_modelName.isEmpty() ? QStringLiteral("local-model") : m_modelName},
        {QStringLiteral("messages"), m_conversation},
        {QStringLiteral("stream"), false}
    };

    QNetworkRequest request(apiUrl(QStringLiteral("/chat/completions")));
    request.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    request.setTransferTimeout(RequestTimeoutMs);

    setBusy(true);
    setStatus(QStringLiteral("Waiting for the local model…"));
    QNetworkReply *reply = m_network.post(request, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        const QByteArray body = reply->readAll();
        QString error;
        QString answer;

        if (reply->error() != QNetworkReply::NoError) {
            error = reply->errorString();
        } else {
            answer = responseText(body, &error);
        }

        if (!error.isEmpty()) {
            if (!m_conversation.isEmpty()
                && m_conversation.last().toObject().value(QStringLiteral("role")).toString()
                       == QStringLiteral("user")) {
                m_conversation.removeLast();
            }
            appendVisibleMessage(QStringLiteral("assistant"),
                                 QStringLiteral("Request failed: %1").arg(error));
            setStatus(QStringLiteral("Request failed. Check the server address and llama-server log."));
            setConnected(false);
        } else {
            m_conversation.append(QJsonObject{
                {QStringLiteral("role"), QStringLiteral("assistant")},
                {QStringLiteral("content"), answer}
            });
            appendVisibleMessage(QStringLiteral("assistant"), answer);
            setStatus(QStringLiteral("Reply received from the configured server."));
            setConnected(true);
        }

        setBusy(false);
        reply->deleteLater();
    });
    return true;
}

QString ChatController::responseText(const QByteArray &body, QString *error) const
{
    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(body, &parseError);
    if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
        *error = QStringLiteral("The server returned an unreadable response.");
        return {};
    }

    const QJsonObject root = document.object();
    if (root.contains(QStringLiteral("error"))) {
        const QJsonObject detail = root.value(QStringLiteral("error")).toObject();
        *error = detail.value(QStringLiteral("message")).toString(
            QStringLiteral("The server rejected the request."));
        return {};
    }

    const QJsonArray choices = root.value(QStringLiteral("choices")).toArray();
    if (choices.isEmpty()) {
        *error = QStringLiteral("The server response did not contain a chat completion.");
        return {};
    }

    const QJsonObject message = choices.first().toObject()
                                    .value(QStringLiteral("message")).toObject();
    const QJsonValue content = message.value(QStringLiteral("content"));
    if (content.isString())
        return content.toString();

    if (content.isArray()) {
        QString combined;
        for (const QJsonValue &part : content.toArray()) {
            if (part.isObject())
                combined += part.toObject().value(QStringLiteral("text")).toString();
        }
        if (!combined.isEmpty())
            return combined;
    }

    *error = QStringLiteral("The server returned an empty assistant response.");
    return {};
}

void ChatController::appendVisibleMessage(const QString &role, const QString &text)
{
    const QString visibleText = (role == QStringLiteral("assistant") && !m_showAssistantText)
                                    ? QString::fromLatin1(HiddenAssistantText)
                                    : text;
    m_messages.append(QVariantMap{
        {QStringLiteral("role"), role},
        {QStringLiteral("text"), visibleText}
    });
    emit messagesChanged();
}

void ChatController::clearConversation()
{
    if (m_busy)
        return;
    m_messages.clear();
    m_conversation = QJsonArray{};
    emit messagesChanged();
    setStatus(QStringLiteral("Conversation cleared."));
}

void ChatController::setStatus(const QString &status)
{
    if (m_status == status)
        return;
    m_status = status;
    emit statusChanged();
}

void ChatController::setBusy(bool busy)
{
    if (m_busy == busy)
        return;
    m_busy = busy;
    emit busyChanged();
}

void ChatController::setConnected(bool connected)
{
    if (m_connected == connected)
        return;
    m_connected = connected;
    emit connectedChanged();
}

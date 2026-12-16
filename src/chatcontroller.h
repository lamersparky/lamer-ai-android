#pragma once

#include <QObject>
#include <QJsonArray>
#include <QNetworkAccessManager>
#include <QVariantList>

class ChatController final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantList messages READ messages NOTIFY messagesChanged)
    Q_PROPERTY(QString endpoint READ endpoint WRITE setEndpoint NOTIFY endpointChanged)
    Q_PROPERTY(QString modelName READ modelName WRITE setModelName NOTIFY modelNameChanged)
    Q_PROPERTY(QString status READ status NOTIFY statusChanged)
    Q_PROPERTY(bool busy READ busy NOTIFY busyChanged)
    Q_PROPERTY(bool showAssistantText READ showAssistantText
               WRITE setShowAssistantText NOTIFY showAssistantTextChanged)
    Q_PROPERTY(bool connected READ connected NOTIFY connectedChanged)

public:
    explicit ChatController(QObject *parent = nullptr);

    QVariantList messages() const;
    QString endpoint() const;
    QString modelName() const;
    QString status() const;
    bool busy() const;
    bool showAssistantText() const;
    bool connected() const;

    void setEndpoint(const QString &endpoint);
    void setModelName(const QString &modelName);
    void setShowAssistantText(bool show);

    Q_INVOKABLE void testConnection();
    Q_INVOKABLE bool sendMessage(const QString &message);
    Q_INVOKABLE void clearConversation();

signals:
    void messagesChanged();
    void endpointChanged();
    void modelNameChanged();
    void statusChanged();
    void busyChanged();
    void showAssistantTextChanged();
    void connectedChanged();

private:
    QUrl apiUrl(const QString &route) const;
    bool validateEndpoint();
    void appendVisibleMessage(const QString &role, const QString &text);
    void setStatus(const QString &status);
    void setBusy(bool busy);
    void setConnected(bool connected);
    QString responseText(const QByteArray &body, QString *error) const;

    QNetworkAccessManager m_network;
    QVariantList m_messages;
    QJsonArray m_conversation;
    QString m_endpoint;
    QString m_modelName;
    QString m_status;
    bool m_busy = false;
    bool m_showAssistantText = true;
    bool m_connected = false;
};

#include "chatcontroller.h"

#include <QCoreApplication>
#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QUrl>

int main(int argc, char *argv[])
{
    QGuiApplication app(argc, argv);
    QCoreApplication::setOrganizationName(QStringLiteral("LamerSparky"));
    QCoreApplication::setOrganizationDomain(QStringLiteral("lamersparky.github.io"));
    QCoreApplication::setApplicationName(QStringLiteral("LAMER-AI"));
    QCoreApplication::setApplicationVersion(QStringLiteral(LAMER_AI_VERSION));

    ChatController chatController;
    QQmlApplicationEngine engine;
    engine.rootContext()->setContextProperty(QStringLiteral("chatController"),
                                             &chatController);
    engine.loadFromModule(QStringLiteral("LamerAI.Android"), QStringLiteral("Main"));

    if (engine.rootObjects().isEmpty())
        return 1;

    return app.exec();
}

pluginManagement {
    repositories {
        google()
        // Google-hosted Maven Central mirror avoids intermittent HTTP 429s
        // from repo.maven.apache.org in hosted Android CI.
        maven("https://maven-central.storage-download.googleapis.com/maven2/")
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        maven("https://maven-central.storage-download.googleapis.com/maven2/")
        mavenCentral()
    }
}
rootProject.name = "lamer-ai-android"
include(":app")

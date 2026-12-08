package com.lamersparky.lamerai.core

/** JNI boundary. Calls that can perform inference must run off the UI thread. */
class NativeEngine {
    external fun nativeBackendStatus(): String
    external fun nativeIsModelLoaded(): Boolean
    external fun nativeLoadModel(modelPath: String, contextTokens: Int): String
    external fun nativeUnloadModel()
    external fun nativeCancel()
    external fun nativeGenerate(roles: Array<String>, contents: Array<String>, tokenListener: TokenListener): String

    fun interface TokenListener { fun onToken(piece: String) }

    companion object {
        init { System.loadLibrary("lamerai-native") }
    }
}

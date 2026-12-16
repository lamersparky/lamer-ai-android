package com.lamersparky.lamerai.core

/** JNI bridge to the in-tree LAMER engine and the APK-embedded GGUF runtime. Run load/generate/unload off the UI thread. */
class NativeEngine {
    external fun nativeBackendStatus(): String
    external fun nativeLastPerformance(): String
    external fun nativeIsModelLoaded(): Boolean
    /** Loads a .gguf model or a LAMER-LM v1 .lmodel package from app-private storage. */
    external fun nativeLoadModel(modelPath: String, contextTokens: Int): String
    external fun nativeUnloadModel()
    external fun nativeCancel()
    external fun nativeGenerate(roles: Array<String>, contents: Array<String>, tokenListener: TokenListener): String

    fun interface TokenListener { fun onToken(piece: String) }

    companion object {
        init { System.loadLibrary("lamerai-native") }
    }
}

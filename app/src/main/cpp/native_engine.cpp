#include "lamer_engine.hpp"
#include <jni.h>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>
namespace {
std::mutex g_mutex;
lamer::InferenceEngine g_engine;
std::string fromJava(JNIEnv*e,jstring s){
 if(!s)return{};
 jsize n=e->GetStringLength(s);const jchar*p=e->GetStringChars(s,nullptr);if(!p)return{};
 std::string o;o.reserve(size_t(n)*3);
 for(jsize i=0;i<n;++i){uint32_t c=p[i];if(c>=0xD800&&c<=0xDBFF&&i+1<n&&p[i+1]>=0xDC00&&p[i+1]<=0xDFFF)c=0x10000+((c-0xD800)<<10)+(p[++i]-0xDC00);
 if(c<=0x7F)o+=char(c);else if(c<=0x7FF){o+=char(0xC0|(c>>6));o+=char(0x80|(c&63));}else if(c<=0xFFFF){o+=char(0xE0|(c>>12));o+=char(0x80|((c>>6)&63));o+=char(0x80|(c&63));}else{o+=char(0xF0|(c>>18));o+=char(0x80|((c>>12)&63));o+=char(0x80|((c>>6)&63));o+=char(0x80|(c&63));}}
 e->ReleaseStringChars(s,p);return o;
}
jstring toJava(JNIEnv*e,const std::string&s){
 std::vector<jchar>o;o.reserve(s.size());for(size_t i=0;i<s.size();){uint8_t c=uint8_t(s[i++]);uint32_t cp=0xFFFD;
 if(c<128)cp=c;else if((c&0xE0)==0xC0&&i<s.size())cp=((c&31)<<6)|(uint8_t(s[i++])&63);else if((c&0xF0)==0xE0&&i+1<s.size()){cp=((c&15)<<12)|((uint8_t(s[i++])&63)<<6);cp|=uint8_t(s[i++])&63;}else if((c&0xF8)==0xF0&&i+2<s.size()){cp=((c&7)<<18)|((uint8_t(s[i++])&63)<<12);cp|=(uint8_t(s[i++])&63)<<6;cp|=uint8_t(s[i++])&63;}
 if(cp<=0xFFFF)o.push_back(jchar(cp));else{cp-=0x10000;o.push_back(jchar(0xD800+(cp>>10)));o.push_back(jchar(0xDC00+(cp&1023)));}}
 return e->NewString(o.data(),jsize(o.size()));
}
bool emit(JNIEnv*e,jobject listener,jmethodID method,const std::string&piece){jstring s=toJava(e,piece);if(!s)return false;e->CallVoidMethod(listener,method,s);e->DeleteLocalRef(s);return !e->ExceptionCheck();}
}
extern "C" JNIEXPORT jstring JNICALL Java_com_lamersparky_lamerai_core_NativeEngine_nativeBackendStatus(JNIEnv*e,jobject){return toJava(e,g_engine.backendStatus());}
extern "C" JNIEXPORT jstring JNICALL Java_com_lamersparky_lamerai_core_NativeEngine_nativeLastPerformance(JNIEnv*e,jobject){
 std::lock_guard<std::mutex>l(g_mutex);return toJava(e,g_engine.lastPerformance());
}
extern "C" JNIEXPORT jboolean JNICALL Java_com_lamersparky_lamerai_core_NativeEngine_nativeIsModelLoaded(JNIEnv*,jobject){std::lock_guard<std::mutex>l(g_mutex);return g_engine.isModelLoaded()?JNI_TRUE:JNI_FALSE;}
extern "C" JNIEXPORT jstring JNICALL Java_com_lamersparky_lamerai_core_NativeEngine_nativeLoadModel(JNIEnv*e,jobject,jstring path,jint ctx){
 std::string p=fromJava(e,path);if(p.empty())return toJava(e,"Model path is empty.");std::lock_guard<std::mutex>l(g_mutex);std::string error;return toJava(e,g_engine.loadModel(p,ctx,error)?"OK":error);
}
extern "C" JNIEXPORT void JNICALL Java_com_lamersparky_lamerai_core_NativeEngine_nativeUnloadModel(JNIEnv*,jobject){std::lock_guard<std::mutex>l(g_mutex);g_engine.unloadModel();}
extern "C" JNIEXPORT void JNICALL Java_com_lamersparky_lamerai_core_NativeEngine_nativeCancel(JNIEnv*,jobject){g_engine.cancel();}
extern "C" JNIEXPORT jstring JNICALL Java_com_lamersparky_lamerai_core_NativeEngine_nativeGenerate(JNIEnv*e,jobject,jobjectArray ra,jobjectArray ca,jobject listener){
 if(!ra||!ca||!listener)return toJava(e,"Chat input or token listener is missing.");
 jsize n=e->GetArrayLength(ra);if(n<=0||n>25||e->GetArrayLength(ca)!=n)return toJava(e,"Invalid chat history.");
 std::vector<std::string> r(static_cast<size_t>(n));std::vector<std::string> c(static_cast<size_t>(n));
 for(jsize i=0;i<n;++i){auto a=(jstring)e->GetObjectArrayElement(ra,i);auto b=(jstring)e->GetObjectArrayElement(ca,i);r[size_t(i)]=fromJava(e,a);c[size_t(i)]=fromJava(e,b);if(a)e->DeleteLocalRef(a);if(b)e->DeleteLocalRef(b);}
 jclass cls=e->GetObjectClass(listener);if(!cls)return toJava(e,"Could not access token listener.");
 jmethodID cb=e->GetMethodID(cls,"onToken","(Ljava/lang/String;)V");e->DeleteLocalRef(cls);if(!cb)return toJava(e,"Token listener callback unavailable.");
 std::lock_guard<std::mutex>l(g_mutex);std::string error;bool ok=g_engine.generate(r,c,[&](const std::string&s){return emit(e,listener,cb,s);},error);
 if (e->ExceptionCheck()) return nullptr;
 return toJava(e, ok ? "OK" : error);
}
package com.lamersparky.lamerai.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

 data class ChatMessage(val id: Long, val role: String, val body: String, val createdAt: Long)

class ChatStore(context: Context) : SQLiteOpenHelper(context, "lamer_ai.db", null, 1) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, body TEXT NOT NULL, created_at INTEGER NOT NULL)")
    }
    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = Unit

    @Synchronized fun add(role: String, body: String): Long {
        val values = ContentValues().apply {
            put("role", role); put("body", body); put("created_at", System.currentTimeMillis())
        }
        return writableDatabase.insertOrThrow("messages", null, values)
    }

    @Synchronized fun all(): List<ChatMessage> {
        val result = mutableListOf<ChatMessage>()
        readableDatabase.rawQuery("SELECT id,role,body,created_at FROM messages ORDER BY id", null).use { c ->
            while (c.moveToNext()) result += ChatMessage(c.getLong(0), c.getString(1), c.getString(2), c.getLong(3))
        }
        return result
    }

    @Synchronized fun clear() { writableDatabase.delete("messages", null, null) }
}

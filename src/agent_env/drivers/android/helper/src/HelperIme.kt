package dev.agentenv.helper

import android.inputmethodservice.InputMethodService
import android.net.LocalServerSocket
import android.net.LocalSocket
import android.net.LocalSocketAddress
import android.os.SystemClock
import android.text.InputType
import android.util.Log
import android.view.KeyCharacterMap
import android.view.KeyEvent
import java.io.DataInputStream
import java.io.DataOutputStream

private const val SOCKET = "agentenv-helper"
private const val MAX_TEXT_BYTES = 1 shl 20
private const val READ_TIMEOUT_MS = 10_000
private val TRUSTED_UIDS = setOf(0, 2000)

class HelperIme : InputMethodService() {
    private val keys = KeyCharacterMap.load(KeyCharacterMap.VIRTUAL_KEYBOARD)
    private lateinit var server: LocalServerSocket
    @Volatile private var closed = false
    @Volatile private var active: LocalSocket? = null

    override fun onCreate() {
        super.onCreate()
        server = LocalServerSocket(SOCKET)
        Thread(::serve, SOCKET).start()
    }

    override fun onDestroy() {
        closed = true
        runCatching { LocalSocket().use { it.connect(LocalSocketAddress(SOCKET)) } }
        active?.let { runCatching { it.shutdownInput(); it.close() } }
        server.close()
        super.onDestroy()
    }

    override fun onEvaluateInputViewShown() = false

    private fun serve() {
        while (!closed) {
            val client = runCatching { server.accept() }.getOrNull() ?: return
            client.use {
                active = it
                it.soTimeout = READ_TIMEOUT_MS
                if (!closed && it.peerCredentials.uid in TRUSTED_UIDS) {
                    runCatching { answer(it) }.onFailure { e -> Log.w(SOCKET, "request failed", e) }
                }
                active = null
            }
        }
    }

    private fun answer(client: LocalSocket) {
        val input = DataInputStream(client.inputStream)
        val holdMs = input.readInt().toLong()
        val delayMs = input.readInt().toLong()
        val length = input.readInt()
        require(length in 0..MAX_TEXT_BYTES) { "text of $length bytes" }
        val text = ByteArray(length).also(input::readFully).decodeToString()
        DataOutputStream(client.outputStream).writeInt(if (type(text, holdMs, delayMs)) 0 else 1)
    }

    private fun type(text: String, holdMs: Long, delayMs: Long): Boolean {
        if ((currentInputEditorInfo?.inputType ?: InputType.TYPE_NULL) == InputType.TYPE_NULL) return false
        var i = 0
        while (i < text.length) {
            val connection = currentInputConnection ?: return false
            val end = text.offsetByCodePoints(i, 1)
            val events = if (end == i + 1) keys.getEvents(charArrayOf(text[i])) else null
            if (events == null) {
                connection.commitText(text.substring(i, end), 1)
            } else {
                for (event in events) {
                    connection.sendKeyEvent(KeyEvent.changeTimeRepeat(event, SystemClock.uptimeMillis(), 0))
                    if (event.action == KeyEvent.ACTION_DOWN) SystemClock.sleep(holdMs)
                }
                SystemClock.sleep(delayMs)
            }
            i = end
        }
        return true
    }
}

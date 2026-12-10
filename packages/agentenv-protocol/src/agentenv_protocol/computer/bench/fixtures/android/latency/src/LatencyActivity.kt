package dev.agentenv.latency

import android.app.Activity
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import kotlin.math.cos
import kotlin.math.sin

private const val TAG = "agentenv-latency"
private const val SPIN_PERIOD_MS = 1000.0
private const val SPINNER_RADIUS = 120f
private const val SPINNER_WIDTH = 24f

class LatencyActivity : Activity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        setContentView(Patch(this).apply { isFocusableInTouchMode = true })
    }
}

private class Patch(context: Context) : View(context) {
    private var lit = false
    private val spinner = Paint().apply { color = Color.GRAY; strokeWidth = SPINNER_WIDTH }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        requestFocus()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.actionMasked == MotionEvent.ACTION_DOWN) flip("touch", event.eventTime)
        return true
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        flip("key", event.eventTime)
        return super.onKeyDown(keyCode, event)
    }

    private fun flip(kind: String, eventMs: Long) {
        lit = !lit
        Log.i(TAG, "$kind event_ms=$eventMs received_ns=${System.nanoTime()} lit=$lit")
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(if (lit) Color.GREEN else Color.BLACK)
        val angle = SystemClock.uptimeMillis() % SPIN_PERIOD_MS / SPIN_PERIOD_MS * 2 * Math.PI
        val cx = width / 2f
        val cy = height / 2f
        canvas.drawLine(cx, cy, cx + SPINNER_RADIUS * cos(angle).toFloat(), cy + SPINNER_RADIUS * sin(angle).toFloat(), spinner)
        postInvalidateOnAnimation()
    }
}

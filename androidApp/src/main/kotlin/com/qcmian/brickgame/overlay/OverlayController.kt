package com.qcmian.brickgame.overlay

import android.content.Context
import android.graphics.PixelFormat
import android.os.Build
import android.provider.Settings
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowManager

/**
 * 两个悬浮窗的载体：
 *  - 提示层（[HintOverlayView]）：整屏、`FLAG_NOT_TOUCHABLE`，触摸全穿透；
 *  - 控制条（[ControlBarView]）：贴底、可触摸，承载按钮与状态文字。
 *
 * 窗口类型走降级链：先用 `TYPE_ACCESSIBILITY_OVERLAY`（不需要 SYSTEM_ALERT_WINDOW），
 * 真机实测它会抛 BadTokenException，此时若已授权"显示在其他应用上层"就改用 `TYPE_APPLICATION_OVERLAY`。
 *
 * 必须用 Service 自己的 Context：`applicationContext` 拿不到合法窗口 token。
 */
class OverlayController(context: Context) {

    private val context = context
    private val windowManager = context.getSystemService(WindowManager::class.java)

    private val hintView = HintOverlayView(context)
    private val barView = ControlBarView(context)

    private var hintAttached = false
    private var barAttached = false

    /** 锁屏期间整体收起（见 [suspendForLock]）。 */
    private var suspended = false

    /** 锁屏前哪几层是挂着的，解锁后按这个挂回。 */
    private var hintWasAttached = false
    private var barWasAttached = false

    /** 实际生效的窗口类型；null = 没挂上。 */
    var activeType: Int? = null
        private set

    /** 两路都没挂上（一般是缺"显示在其他应用上层"授权）时回调，界面据此引导。 */
    var onOverlayUnavailable: (() -> Unit)? = null

    var onRefresh: (() -> Unit)?
        get() = barView.onRefresh
        set(value) {
            barView.onRefresh = value
        }

    var onToggleInfo: ((Boolean) -> Unit)?
        get() = barView.onToggleInfo
        set(value) {
            barView.onToggleInfo = value
        }

    /** 快速模式开关：自动通关时连续出手，连续 10 步才识别一次校准。 */
    var onToggleFast: ((Boolean) -> Unit)?
        get() = barView.onToggleFast
        set(value) {
            barView.onToggleFast = value
        }

    /** 无解继续开关。 */
    var onToggleContinue: ((Boolean) -> Unit)?
        get() = barView.onToggleContinue
        set(value) {
            barView.onToggleContinue = value
        }

    /** 自动通关开关：点一下回调期望的新状态（true = 开始自动）。 */
    var onToggleAuto: ((Boolean) -> Unit)?
        get() = barView.onToggleAuto
        set(value) {
            barView.onToggleAuto = value
        }

    /** 同步"自动"开关：自动可能自己停下（通关/无解），必须由会话回写而不是按按钮状态。 */
    fun setBarAuto(on: Boolean) {
        barView.autoOn = on
    }

    /** 把信息开关的当前状态同步到控制条（会话开始与每帧各一次，避免两边显示不一致）。 */
    fun setBarInfo(on: Boolean) {
        barView.infoOn = on
    }

    /** 把快速模式同步到控制条（会话开始 / 开关变化时）。 */
    fun setBarFast(on: Boolean) {
        barView.fastOn = on
    }

    /** 把本帧分段耗时写到控制条右上角。 */
    fun setBarTiming(text: String) {
        barView.timingText = text
    }

    /** 把"无解继续"同步到控制条。 */
    fun setBarContinue(on: Boolean) {
        barView.continueOn = on
    }

    /** 提示层 + 控制条一起挂。@return 是否挂上。 */
    fun show(): Boolean {
        if (hintAttached && barAttached) return true
        if (deferredWhileLocked()) return true
        for (type in candidates()) {
            if (attachHint(type) && attachBar(type)) {
                activeType = type
                Log.i(TAG, "两个悬浮窗就位，窗口类型 $type")
                return true
            }
            detachHint()
        }
        onOverlayUnavailable?.invoke()
        return false
    }

    /** 摘掉两个窗口。 */
    fun hide() {
        detachHint()
        detachBar()
        hintView.frame = null
        activeType = null
        suspended = false
        hintWasAttached = false
        barWasAttached = false
    }

    /**
     * 锁屏时摘掉两个窗口（窗口层级在锁屏之上），解锁后 [resumeAfterUnlock] 原样挂回。
     * 只动窗口：会话与上一帧都留着。
     */
    fun suspendForLock() {
        if (suspended) return
        suspended = true
        hintWasAttached = hintAttached
        barWasAttached = barAttached
        detachHint()
        detachBar()
    }

    /** 解锁后按锁屏前的样子挂回（原来的类型挂不上就走降级链）。 */
    fun resumeAfterUnlock() {
        if (!suspended) return
        suspended = false
        if (hintWasAttached && !hintAttached) {
            val type = reattach(::attachHint)
            if (type == null) onOverlayUnavailable?.invoke() else activeType = type
        }
        if (barWasAttached && !barAttached) {
            reattach(::attachBar)?.let { activeType = it }
        }
    }

    /** 锁屏中：先只记下"这两层要在"，等解锁回来再挂（锁屏上不该出现任何东西）。 */
    private fun deferredWhileLocked(): Boolean {
        if (!suspended) return false
        hintWasAttached = true
        barWasAttached = true
        return true
    }

    /** 先试锁屏前生效的那个类型，挂不上再走降级链。@return 挂上的类型，都没挂上返回 null。 */
    private fun reattach(attach: (Int) -> Boolean): Int? {
        activeType?.let { if (attach(it)) return it }
        for (type in candidates()) if (attach(type)) return type
        return null
    }

    fun updateHint(frame: HintOverlayView.Frame?) {
        hintView.frame = frame
    }

    /**
     * 刷新期间藏起提示层（只改可见性）：提示框会污染截图——强边缘带偏标定、红色改变砖色。
     * 控制条不藏（在棋盘外，用户还要点它）。可见性由调用方管。
     *
     * 注意是异步生效的：`setVisibility(GONE)` 只排了一次重绘，调用方要等一两帧再截
     * （见 `HintSession.HINT_HIDE_SETTLE_MS`）。
     */
    fun setHintLayerVisible(visible: Boolean) {
        hintView.visibility = if (visible) View.VISIBLE else View.GONE
    }

    fun updateBar(state: ControlBarView.State?) {
        barView.state = state
    }

    private fun attachHint(type: Int): Boolean {
        if (hintAttached) return true
        hintAttached = add(hintView, params(type, fullScreen = true), type)
        return hintAttached
    }

    private fun attachBar(type: Int): Boolean {
        if (barAttached) return true
        // 控制条在提示层之后 attach，保证它在上面接得到触摸
        barAttached = add(barView, params(type, fullScreen = false), type)
        return barAttached
    }

    private fun detachHint() {
        if (!hintAttached) return
        remove(hintView)
        hintAttached = false
    }

    private fun detachBar() {
        if (!barAttached) return
        remove(barView)
        barAttached = false
    }

    /** 降级链：先免权限的无障碍类型；不行再看有没有"上层显示"授权走 APPLICATION_OVERLAY。 */
    private fun candidates(): List<Int> = buildList {
        add(WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY)
        if (Settings.canDrawOverlays(context)) {
            add(WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY)
        }
    }

    private fun add(view: View, params: WindowManager.LayoutParams, type: Int): Boolean {
        val wm = windowManager ?: return false
        return try {
            wm.addView(view, params)
            Log.i(TAG, "悬浮窗已挂上：${view.javaClass.simpleName} type=$type")
            true
        } catch (e: Throwable) {
            Log.w(TAG, "悬浮窗挂不上：${view.javaClass.simpleName} type=$type", e)
            false
        }
    }

    private fun remove(view: View) {
        try {
            windowManager?.removeViewImmediate(view)
        } catch (e: Throwable) {
            Log.w(TAG, "悬浮窗移除失败：${view.javaClass.simpleName}", e)
        }
    }

    private fun params(type: Int, fullScreen: Boolean): WindowManager.LayoutParams {
        if (!fullScreen) return barParams(type)

        // 提示层：整屏 + 不吃触摸（触摸全穿透给游戏），所以要铺到最边上
        val flags = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS
        return WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            type,
            flags,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                layoutInDisplayCutoutMode =
                    WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
    }

    /**
     * 控制条窗口：可触摸，必须避开系统手势区——不加 `FLAG_LAYOUT_NO_LIMITS`、高度只算内容，
     * 再用 [navBarHeight] 整体上移；压到手势条上会把"上滑回桌面"吃掉。
     */
    private fun barParams(type: Int): WindowManager.LayoutParams =
        WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            type,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.BOTTOM or Gravity.START
            // Gravity.BOTTOM 下 y 是"离底边多远"：导航栏高度 + 空隙，整条落在手势条上方
            y = navBarHeight + barGap
        }

    private val navBarHeight: Int by lazy {
        val id = context.resources.getIdentifier("navigation_bar_height", "dimen", "android")
        if (id > 0) context.resources.getDimensionPixelSize(id) else 0
    }

    /** 控制条与导航栏上沿之间的空隙（px）。 */
    private val barGap: Int by lazy {
        (BAR_GAP_DP * context.resources.displayMetrics.density).toInt()
    }

    private companion object {
        const val TAG = "OverlayController"

        /** 控制条自导航栏上沿再往下压的距离（dp）。 */
        const val BAR_GAP_DP = 8f
    }
}

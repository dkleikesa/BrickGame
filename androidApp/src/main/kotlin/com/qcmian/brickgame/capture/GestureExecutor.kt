package com.qcmian.brickgame.capture

/**
 * 派发手势 —— 自动运行唯一的"出手"通道。
 *
 * 抽成接口是为了能离线驱动，并且成败必须有回调：系统吃掉手势时循环要知道，
 * 否则会拿着没变的盘面反复求解、原地打转。
 *
 * 三种手势：[tapPair] 同线直消；[swipe] 滑到落点对齐消除；
 * [swipeThenTap] 滑完同时对齐两块同款时补点一下消歧义。
 */
interface GestureExecutor {

    /**
     * 依次点两块砖。必须点两下：一块砖可能同时和左右两块同款同线且中间无砖，
     * 只点它一下游戏不知道消哪一对（唯一配对时第二下落在空位上，无副作用）。
     *
     * @param gapMs 两次点击间隔：太短会被当成双击/连点。
     * @param onDone 只代表手势派出去了，不代表消了牌（那是下一帧复检的事）。
     */
    fun tapPair(
        x1: Float, y1: Float, x2: Float, y2: Float,
        tapMs: Long, gapMs: Long, onDone: (Boolean) -> Unit,
    )

    /**
     * 从 (x1,y1) 滑到 (x2,y2)，到落点后按住 [holdMs] 再抬手。
     * @param durationMs 太短会被当成 fling/滚动丢掉。
     * @param holdMs 游戏的跟手插值要追上才认"到位"，抬手太早会"砖动了但没消"。
     */
    fun swipe(
        x1: Float, y1: Float, x2: Float, y2: Float,
        durationMs: Long, holdMs: Long, onDone: (Boolean) -> Unit,
    )

    /**
     * 先滑到落点（同样按住 [holdMs]），再点一下指定的配对砖。
     * @param gapMs 滑动结束到点击的间隔：太短会被当成滑动的一部分。
     */
    fun swipeThenTap(
        x1: Float, y1: Float, x2: Float, y2: Float,
        tapX: Float, tapY: Float,
        durationMs: Long, holdMs: Long, tapMs: Long, gapMs: Long, onDone: (Boolean) -> Unit,
    )
}

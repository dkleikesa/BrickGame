package com.qcmian.brickgame.capture

import android.content.Context
import android.graphics.Bitmap
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import com.qcmian.brickgame.HintUiBus
import com.qcmian.brickgame.HintUiState
import com.qcmian.brickgame.algorithm.AutoSolver
import com.qcmian.brickgame.algorithm.BrickGameTipHelper
import com.qcmian.brickgame.ml.YoloBoardDetector
import com.qcmian.brickgame.ml.ModelVariant
import com.qcmian.brickgame.overlay.ControlBarView
import com.qcmian.brickgame.overlay.HintOverlayView
import com.qcmian.brickgame.overlay.OverlayController
import com.qcmian.brickgame.vision.BoardScan
import com.qcmian.brickgame.vision.CellPoint
import com.qcmian.brickgame.vision.HintEngine
import com.qcmian.brickgame.vision.BoardState
import com.qcmian.brickgame.vision.HintPipeline
import com.qcmian.brickgame.vision.TileClassifier
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToLong
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicIntegerArray
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/** 取一帧屏幕；无障碍服务（takeScreenshot）与调试用的"喂图片"都实现它。 */
fun interface ScreenshotProvider {
    /** @param onResult (截图, 失败原因)；成功时原因必须为 null。 */
    fun capture(onResult: (Bitmap?, String?) -> Unit)
}

/**
 * 提示会话：手动一帧一帧（点「刷新」才跑），或自动通关闭环（先整盘算一次，再逐步执行）。
 *
 * 每帧结尾交给 [autoAdvance]：复检上一步的配对格空了没 → 有计划就下一步 → 没计划才求解。
 *
 * 线程：截屏与悬浮窗在主线程，YOLO 定位 + 推理在 `brick-hint-worker`。
 * 分析不设超时（一帧本就 7~8s），只兜 [CAPTURE_TIMEOUT_MS]：截屏回调可能永不回来。
 */
class HintSession(
    private val context: Context,
    private val screenshots: ScreenshotProvider,
    /** 自动运行"出手"用的手势通道（无障碍服务实现）。 */
    private val gestures: GestureExecutor,
    private val overlay: OverlayController,
    /** 按变体造一份识别器。**只在 worker 线程调用**（见 [acquireClassifier]）。 */
    private val classifierProvider: (ModelVariant) -> TileClassifier,
) {

    /** 识别器/定位器：只在 worker 线程构造与关闭（模型加载会卡主线程；同线程排队才不会关掉正在推理的解释器）。 */
    private var loaded: TileClassifier? = null
    private var yolo: YoloBoardDetector? = null

    private val main = Handler(Looper.getMainLooper())
    private val workerThread = HandlerThread("brick-hint-worker").apply { start() }
    private val worker = Handler(workerThread.looper)

    /** 留档写盘单独一条线程：一张整屏 PNG 压缩要 1.6s，排在 worker 上会挡住下一帧识别。 */
    private val dumpExecutor: ExecutorService =
        Executors.newSingleThreadExecutor { r -> Thread(r, "brick-lowconf-dump") }

    /** 并行求解池，常驻（一秒内可能连续求解多帧，现开线程比搜索本身还贵）。 */
    private val solvePool: ExecutorService =
        Executors.newFixedThreadPool(PARALLEL_SHARDS) { r -> Thread(r, "brick-solve") }

    /**
     * 最近一帧原图（单槽）：求解要跑几十秒，失败落盘时得用截图那一刻的图。
     * 读写只在 [dumpExecutor] 上，不会边压缩边被回收；代价是常驻一张整屏位图（约 10MB）。
     */
    private val heldFrame = AtomicReference<Bitmap?>(null)

    private fun holdLastFrame(bitmap: Bitmap) {
        heldFrame.getAndSet(bitmap)?.let { if (!it.isRecycled) it.recycle() }
    }

    private fun releaseLastFrame() {
        heldFrame.getAndSet(null)?.let { if (!it.isRecycled) it.recycle() }
    }

    /**
     * 帧代号。会话被停掉时，"还在跑"的那条旧线程算完还是会往主线程丢结果 ——
     * 靠它把过期的结果丢掉，不然会把已经作废的一帧画上去。
     */
    private val generation = AtomicInteger(0)

    /** 会话开着（悬浮窗在、按钮显示"停止提示"）。 */
    private val running = AtomicBoolean(false)

    /** 当前是否允许跑一帧（手动模式下只在"这一帧在飞"期间为 true）。 */
    private val active = AtomicBoolean(false)

    /** 一帧是否正在飞（截屏 + 分析）；防止连点"刷新"叠出多个并发帧。 */
    private val capturing = AtomicBoolean(false)

    /** 端到端计时（含异步截屏那段，[HintPipeline] 只量分析段）；只在主线程读写。 */
    private var frameStartMs = 0L
    private var captureMs = 0L

    private val captureTimeout = Runnable {
        if (capturing.compareAndSet(true, false)) {
            active.set(false)
            Log.w(TAG, "截屏回调超时：${CAPTURE_TIMEOUT_MS}ms 内既没成功也没失败")
            updateBar("截屏超时", "", "takeScreenshot 回调超时，点「刷新」重试")
        }
    }

    private var frames = 0

    /** 自动通关开关：与手动共用同一条链路，差别只在 [handle] 结尾交给 [autoAdvance]。 */
    private val auto = AtomicBoolean(false)

    /** 快速模式：连点不截屏，每 [FAST_STEPS_PER_CALIBRATION] 步才截一帧校准（见 [FastMode]）。 */
    private val fast = AtomicBoolean(false)

    /** 本轮连点已走的步数，到 [FAST_STEPS_PER_CALIBRATION] 就停下来校准。 */
    private var fastSinceCalibration = 0

    /** 连点期间推演出来的盘面：不截图时靠它判断"落点后是不是二选一"，校准帧一到就丢。 */
    private var fastState: BoardState? = null

    /** 快速连点用的棋盘几何（来自出计划的那一帧）。 */
    private var planScan: BoardScan? = null

    /** 自动运行已确认消掉的对数。 */
    private var autoSteps = 0

    /** 已探索节点数：求解不设挂钟，这个数每秒在变就是"还活着"的证据。 */
    private val solveNodes = AtomicLong(0)

    /** 求解进度心跳的状态（只在主线程读写）。 */
    private var solving = false
    private var solveHint = ""
    private var solveRemaining = 0
    private var solveStartMs = 0L
    private var solveBudgetMs = 0L

    /** 每秒把进度写进控制条；求解结束时由 [stopSolveProgress] 摘掉。 */
    private val solveProgressTick = object : Runnable {
        override fun run() {
            if (!solving || !running.get() || !auto.get()) return
            val elapsedS = (SystemClock.elapsedRealtime() - solveStartMs) / 1000
            updateBar(
                solveHint,
                "已尝试 ${formatSteps(solveNodes.get())} 步 · 剩 $solveRemaining 块",
            )
            // 右上角的"总耗时"临时换成求解计时；无挂钟时只显示已用时长
            overlay.setBarTiming(
                if (solveBudgetMs > 0) "${elapsedS}s/${solveBudgetMs / 1000}s"
                else "${elapsedS}s（手动停止）",
            )
            main.postDelayed(this, SOLVE_PROGRESS_MS)
        }
    }

    /**
     * 整盘计划：一次 [AutoSolver.solve] 出的完整解，之后逐步执行。
     * 不每帧重算 —— 要连着成功几十步，识别抖一帧就会得到"无解"把整局打断。
     */
    private var plan: List<AutoSolver.Step> = emptyList()

    /** 当前执行到 [plan] 的第几步。 */
    private var planIndex = 0

    /** 计划是按几行几列算的；和当前 scan 不一致说明网格换了坐标系。 */
    private var planRows = 0
    private var planCols = 0

    /** 因网格尺寸变化作废计划的次数，防止"每帧都在变"时空转。 */
    private var gridMismatch = 0

    /** 上一步配对砖的格子：下一帧只看它空没空（判空比分类可靠，且滑动前必定占着）。 */
    private var pendingPair: CellPoint? = null

    /** 连续几次复检不符（上一步没落地）。 */
    private var badChecks = 0

    /** 重新求解了几次；一直涨说明盘面/识别在飘。 */
    private var planRounds = 0

    /** 上次求解的盘面 key 与结论：搜索是确定性的，盘面没变就不再算一遍。 */
    private var lastSolveKey: String? = null
    private var lastSolveMessage: String? = null

    /** 当前计划基于哪张盘面；复检不符时用它区分"手势没生效"和"盘面真的变了"。 */
    private var planKey: String? = null

    /** 自动模式下连续几帧没定位到棋盘。 */
    private var missStreak = 0

    /** "无解且一对都消不掉"的重试次数：游戏是静止的，不设上限就是每 3 秒空转一次。 */
    private var unsolvableRetries = 0

    /** 上一次手势是否还没收到回调：回调可能永远不来，配看门狗用 CAS 只走一条路。 */
    private val gesturePending = AtomicBoolean(false)

    /** 手势序号：快速模式下上一步的看门狗可能还挂在队列里，靠它只认当前这次手势。 */
    private var gestureSeq = 0

    /** 当前这次手势的看门狗；回调先到就摘掉。 */
    private var gestureWatchdog: Runnable? = null

    /** 上一帧已画出的调试图层：信息开关点一下直接重画这一帧，不用重新截屏分析。 */
    private var lastFrame: HintOverlayView.Frame? = null

    init {
        overlay.onRefresh = { refreshNow() }
        overlay.onToggleAuto = { on -> if (on) startAuto() else stopAuto() }
        // 只改执行节奏，不动当前计划
        overlay.onToggleFast = { on ->
            fast.set(on)
            FastMode.save(context, on)
            overlay.setBarFast(on)
            updateBar(if (on) "快速模式：开" else "快速模式：关", "")
        }
        fast.set(FastMode.enabled(context))
        overlay.onToggleInfo = { on ->
            HintUiBus.showGrid = on
            HintUiBus.showLabels = on
            redrawHints()
        }
        // 只改落盘开关，下一帧自动流程自己读
        overlay.onToggleContinue = { on ->
            AutoContinue.save(context, on)
            updateBar(if (on) "无解时继续自动玩：开" else "无解时继续自动玩：关",
                "点「刷新」重跑一帧")
        }
    }

    /**
     * 开始提示：只挂悬浮窗，不跑帧。
     * 此刻前台通常还是本 App，截到的不是游戏，跑了必然定位失败；手动模式由用户切到游戏后点「刷新」。
     */
    fun start() {
        if (!running.compareAndSet(false, true)) return
        overlay.show()
        HintUiBus.overlayWindowType = overlay.activeType
        HintUiBus.state = HintUiBus.state.copy(running = true, autoMessage = null)
        // 控制条与 App 界面的开关共用 HintUiBus，进来先同步一次
        overlay.setBarAuto(auto.get())
        overlay.setBarFast(fast.get())
        overlay.setBarInfo(infoOn())
        overlay.setBarContinue(AutoContinue.enabled(context))
        updateBar("点「刷新」分析", "")
        Log.i(TAG, "会话开始：${Diagnostics.header(context)}")
        // 两个模型首次加载约 12 秒，提前在 worker 上热起来，别压在第一帧
        warmUpModels()
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) return
        Log.i(TAG, "会话停止：帧数=$frames 已消=$autoSteps 对 未决帧=$planIndex/${plan.size}")
        auto.set(false)
        active.set(false)
        capturing.set(false)
        main.removeCallbacks(captureTimeout)
        main.removeCallbacks(autoTick)
        stopSolveProgress()
        generation.incrementAndGet()          // 让还在跑的那一帧的结果失效
        overlay.hide()
        overlay.setBarAuto(false)
        lastFrame = null
        HintUiBus.state = HintUiBus.state.copy(running = false, auto = false)
    }

    /** 开始自动通关：[auto] 必须在起帧前置位，否则第一帧 [handle] 不会往下走。 */
    fun startAuto() {
        if (!auto.getAndSet(true)) {
            autoSteps = 0
            plan = emptyList()
            planIndex = 0
            planRows = 0
            planCols = 0
            gridMismatch = 0
            pendingPair = null
            badChecks = 0
            planRounds = 0
            missStreak = 0
            unsolvableRetries = 0
            lastSolveKey = null
            lastSolveMessage = null
            planKey = null
            resetFastBurst()
            HintUiBus.state = HintUiBus.state.copy(auto = true, autoSteps = 0, autoMessage = null)
            overlay.setBarAuto(true)
            overlay.setBarFast(fast.get())
            Log.i(TAG, "自动开始")
        }
        if (!running.get()) {
            start()
        }
        // start() 不再代为起帧；自动模式必须自己跑第一帧
        if (!capturing.get()) refreshNow()
        updateBar("识别中…", "")
    }

    /** 停止自动，回到手动提示（会话与悬浮窗都留着）。 */
    fun stopAuto() {
        if (!auto.getAndSet(false)) return
        main.removeCallbacks(autoTick)
        stopSolveProgress()
        overlay.setBarAuto(false)
        HintUiBus.state = HintUiBus.state.copy(auto = false)
        updateBar("已停止", "已消 $autoSteps 对")
        Log.i(TAG, "自动停止（手动）：已消 $autoSteps 对，未决帧=$planIndex/${plan.size}")
    }

    /** 跑一帧（控制条「刷新」走这里）。会话没开、上一帧还在飞、正在截屏都直接跳过。 */
    fun refreshNow() {
        if (!running.get()) return
        if (!active.compareAndSet(false, true)) return
        if (capturing.get()) {
            active.set(false)
            return
        }
        if (auto.get()) {
            updateBar("识别中…", "")
        } else {
            updateBar("正在分析…", "")
        }
        captureFrame()
    }

    fun release() {
        stop()
        // 排队关：主线程直接关会打断正在跑的那一帧；quitSafely 会把这条消息做完
        worker.post { closeClassifier() }
        workerThread.quitSafely()
        runCatching { dumpExecutor.execute { releaseLastFrame() } }
        // shutdown 而不是 shutdownNow：让手上那张图写完，别留半个文件
        dumpExecutor.shutdown()
        // solvePool 不关：release 后可能马上又开会话，而关掉的池会抛 RejectedExecution
    }

    /** 取识别器（只有一个变体，加载过就用缓存）。 */
    private fun acquireClassifier(): TileClassifier {
        loaded?.let { return it }
        closeClassifier()
        val want = ModelVariant.DEFAULT
        Log.i(TAG, "加载识别模型：${want.label}（${want.graphAsset}）")
        val t0 = SystemClock.elapsedRealtime()
        return classifierProvider(want).also {
            loaded = it
            Log.i(TAG, "识别模型加载完成：${it.name}，耗时 ${SystemClock.elapsedRealtime() - t0}ms")
        }
    }

    /** 预加载两个模型（首次构造解释器约 12 秒，压在第一帧上就是"首帧 13 秒"）。重复调用安全。 */
    fun warmUpModels() {
        worker.post {
            val t0 = SystemClock.elapsedRealtime()
            val warm = loaded != null && yolo != null
            runCatching { acquireClassifier() }
                .onFailure { Log.w(TAG, "预加载识别模型失败", it) }
            runCatching { if (yolo == null) yolo = YoloBoardDetector(context) }
                .onFailure { Log.w(TAG, "预加载 YOLO 失败", it) }
            if (!warm) Log.i(TAG, "模型预加载完成，耗时 ${SystemClock.elapsedRealtime() - t0}ms")
        }
    }

    /** 只走 YOLO：模型加载失败或判不出可信网格就返回 null，这一帧直接跳过。 */
    private fun localize(frame: Bitmap): BoardScan? {
        val detector = yolo ?: runCatching {
            val t0 = SystemClock.elapsedRealtime()
            YoloBoardDetector(context).also {
                yolo = it
                Log.i(TAG, "YOLO 定位器加载完成，耗时 ${SystemClock.elapsedRealtime() - t0}ms")
            }
        }
            .onFailure { Log.w(TAG, "YOLO 模型加载失败", it) }
            .getOrNull()
            ?: return null
        return runCatching { detector.scan(frame) }
            .onFailure { Log.w(TAG, "YOLO 定位异常", it) }
            .getOrNull()
    }

    private fun closeClassifier() {
        (loaded as? java.io.Closeable)?.let { runCatching { it.close() } }
        yolo?.let { runCatching { it.close() } }
        yolo = null
        loaded = null
    }

    private fun captureFrame() {
        if (!active.get()) return
        if (!capturing.compareAndSet(false, true)) return
        val gen = generation.get()
        // 整帧期间藏掉提示层：截图必须干净（红框会带偏标定，还会被当训练图存下来），
        // 而且分析几秒里挂着旧提示只会误导。控制条不藏，用户还要点它。
        overlay.setHintLayerVisible(false)
        // setVisibility 只是排重绘，当帧画面上还留着红框，必须等它真消失再截
        main.postDelayed({ beginCapture(gen) }, HINT_HIDE_SETTLE_MS)
    }

    /** 提示层已经藏好之后才真正发起截屏（时序原因见 [captureFrame]）。 */
    private fun beginCapture(gen: Int) {
        // 等待期间会话被停掉/被新一代取代：这张图不要了，把在飞标记放掉
        if (!active.get() || gen != generation.get()) {
            capturing.set(false)
            return
        }
        main.removeCallbacks(captureTimeout)
        main.postDelayed(captureTimeout, CAPTURE_TIMEOUT_MS)
        frameStartMs = SystemClock.elapsedRealtime()
        screenshots.capture { bitmap, reason ->
            captureMs = SystemClock.elapsedRealtime() - frameStartMs
            main.removeCallbacks(captureTimeout)
            if (bitmap == null) {
                val message = reason ?: "截屏失败"
                Log.w(TAG, message)
                updateBar("截屏失败", "", "$message（点「刷新」重试）")
                finishFrame()
                return@capture
            }
            worker.post {
                // analyze 自己吞异常；这里兜识别器懒加载（GPU delegate 等）抛的那类，工作线程上没人接会崩进程
                val analysis = runCatching {
                    HintPipeline.analyze(bitmap, acquireClassifier()) { localize(it) }
                }
                val result = analysis.getOrNull()
                // 留档只有 png 的话，"没找到 board"和"网格判不出"事后分不清
                val scanFailReason = if (result == null) yolo?.lastFailure else null

                main.post {
                    if (gen != generation.get()) {
                        // 过期帧：结果丢掉，位图不在这里回收（会和写盘线程抢同一张）
                        Log.w(TAG, "丢弃过期帧的结果（gen=$gen）")
                        return@post
                    }
                    val failure = analysis.exceptionOrNull()
                    if (failure != null) {
                        val message = "识别器不可用：${failure.message ?: failure.javaClass.simpleName}"
                        Log.w(TAG, message, failure)
                        updateBar("识别器不可用", "", "$message（点「刷新」重试）")
                    } else {
                        handle(result)
                    }
                    finishFrame()
                }

                // 写盘走独立线程（一张整屏 PNG 要 1.6s，串在识别队列里会挡住下一帧）。
                // 位图所有权移交到这里：谁最后用谁回收。
                if (result != null) {
                    dumpExecutor.execute {
                        runCatching { LowConfStore.save(context, bitmap, result, result.scanSuspect) }
                            .onFailure { Log.w(TAG, "留档失败", it) }
                        holdLastFrame(bitmap)
                    }
                } else {
                    dumpExecutor.execute {
                        runCatching { LowConfStore.saveScanFail(context, bitmap, scanFailReason) }
                            .onFailure { Log.w(TAG, "失败帧留档失败", it) }
                        if (!bitmap.isRecycled) bitmap.recycle()
                    }
                }
            }
        }
    }

    /** 控制条"信息"开关的显示状态：网格与类别号都开才算开（App 里两者是分开的）。 */
    private fun infoOn(): Boolean = HintUiBus.showGrid && HintUiBus.showLabels

    /** 拿上一帧重画（点信息开关时用）；没有上一帧就什么也不做，下一帧自然带上新开关。 */
    private fun redrawHints() {
        val frame = lastFrame ?: return
        overlay.updateHint(
            frame.copy(showGrid = HintUiBus.showGrid, showLabels = HintUiBus.showLabels),
        )
    }

    /** 一帧结束。手动模式：**不排下一帧**，等用户点「刷新」。 */
    private fun finishFrame() {
        capturing.set(false)
        active.set(false)
    }

    private fun handle(result: HintPipeline.Result?) {
        if (result == null) {
            val message = "定位失败：没找到成排的格子（确认目标游戏是全屏、截图没有黑边）"
            updateBar("未识别到棋盘", "", message)
            Log.w(TAG, "未识别到棋盘：$message（auto=${auto.get()}，已消 $autoSteps 对）")
            // 手动失败也落日志：没 adb 权限时只能靠分享 ZIP 带出来
            if (!auto.get()) saveLogAsync("定位失败")
            if (auto.get()) {
                missStreak++
                if (missStreak >= MISS_LIMIT) {
                    finishAuto("连续 $MISS_LIMIT 帧没识别到棋盘：$message")
                } else {
                    main.postDelayed(autoTick, STEP_SETTLE_MS)
                }
            }
            return
        }
        missStreak = 0
        frames++

        val scan = result.scan
        val hints = result.hints
        val bricks = scan.empty.count { !it }
        val direct = hints.count { it.direct }
        val hintText = when {
            result.cleared -> "盘面已清空"
            direct > 0 -> "$direct 对可消"
            hints.isNotEmpty() -> "${hints.size} 对同款，都被挡住（要先挪开挡路的砖）"
            else -> "没有同款可消的砖"
        }
        // 必须 copy：新建会把 auto/autoSteps/autoMessage 冲回默认值，界面上的自动状态就没了
        HintUiBus.state = HintUiBus.state.copy(running = running.get(), frames = frames)

        val frame = HintOverlayView.Frame(
            scan = scan,
            state = result.state,
            hints = hints,
            showGrid = HintUiBus.showGrid,
            showLabels = HintUiBus.showLabels,
        )
        overlay.updateHint(frame)
        lastFrame = frame
        // 先换好新提示再放出来，避免"旧提示一闪 → 新提示"
        overlay.setHintLayerVisible(true)
        overlay.setBarInfo(infoOn())
        // 总耗时单独放右侧：自动模式的状态行会被"求解中/第 k 步"反复改写
        val totalMs = SystemClock.elapsedRealtime() - frameStartMs
        lastTiming = "总耗时 ${totalMs}ms"
        overlay.setBarTiming(lastTiming)
        if (!auto.get()) {
            updateBar(hintText, "剩 $bricks 块")
        }

        Log.i(
            TAG,
            "第 $frames 帧[${result.modelLabel}]：${scan.rows}x${scan.cols} 砖块 $bricks " +
                "空位 ${scan.cellCount - bricks} 可消对=${hints.size}" +
                (result.scanSuspect?.let { " ⚠$it" } ?: "") +
                (if (result.lowConfidence.isNotEmpty()) " 可疑格=${result.lowConfidence.size}" else "") +
                (if (result.stuck) "（识别疑似有误：有砖块但无解）" else "") +
                " | 截屏 ${captureMs}ms " + result.timingText() + " | 端到端 ${totalMs}ms",
        )

        // 展示做完了，自动模式接着走计划：复检上一步 →（有计划就）点下一步 →（没计划才）求解
        if (auto.get()) autoAdvance(result)
    }

    // ------------------------------------------------------------------
    // 自动通关闭环
    // ------------------------------------------------------------------

    /**
     * 一帧的自动决策：通关收工 → 复检上一步 → 有计划就走下一步 → 没计划才求解。
     */
    private fun autoAdvance(result: HintPipeline.Result) {
        val state = result.state

        if (HintEngine.isCleared(state)) {
            finishAuto("已通关：盘面清空")
            return
        }

        // 快速模式刚连点完一轮：这一帧是校准帧
        if (fastSinceCalibration > 0 && !checkFastCalibration(state)) return

        pendingPair?.let { pair ->
            pendingPair = null
            if (state.labels[pair.row * state.cols + pair.col] == 0) {
                badChecks = 0
                // 有进展就清零重算配额：它拦的是"反复重算却没进展"，不是零星错几步
                planRounds = 0
                autoSteps++
                planIndex++
                gridMismatch = 0
                HintUiBus.state = HintUiBus.state.copy(autoSteps = autoSteps)
            } else {
                badChecks++
                Log.w(
                    TAG,
                    "复检不符：配对格 (${pair.row},${pair.col}) 仍未消，计划作废" +
                        "（badChecks=$badChecks/${BAD_CHECK_LIMIT}）",
                )
                plan = emptyList()
                planIndex = 0
                if (badChecks >= BAD_CHECK_LIMIT) {
                    finishAuto("连续 $BAD_CHECK_LIMIT 次复检不符：滑动没生效（手势被吞，或落点不对）")
                    return
                }
            }
        }

        if (planIndex < plan.size) {
            if (fast.get()) {
                // 连点期间不截图：盘面自己推演，几何沿用这一帧（网格变了由 playAction 兜住）
                if (fastState == null) fastState = state
                planScan = result.scan
                playFastStep()
            } else {
                playStep(result, plan[planIndex])
            }
            return
        }

        // 没计划（首次 / 走完）才求解；但盘面没变就别再算一遍（搜索是确定性的）
        val boardKey = state.labels.joinToString(",")
        if (boardKey == lastSolveKey) {
            finishAuto(lastSolveMessage ?: "这盘刚算过，结论不会变", state.asGrid())
            return
        }
        if (planRounds >= PLAN_ROUND_LIMIT) {
            finishAuto("重新求解 $PLAN_ROUND_LIMIT 次仍没走完：盘面或识别一直对不上")
            return
        }
        planRounds++
        solveAndPlan(result)
    }

    /**
     * 分片并行求解：根节点的候选动作摊给几个线程，各自从子盘往下搜。
     *
     * 不改结论：各分片第一手互不相同、解集不相交；所有第一手都穷举完才敢判无解。
     */
    private fun solveSharded(
        grid: Array<IntArray>,
        config: AutoSolver.Config,
        abort: () -> Boolean,
        reportNodes: (Long) -> Unit,
    ): AutoSolver.Outcome {
        val roots = BrickGameTipHelper.findActions(grid)

        class Node(val steps: List<IntArray>, val board: Array<IntArray>, val root: Int)

        val rootTotal = IntArray(roots.size)              // 每个第一手最终切出几个任务
        val rootDead = AtomicIntegerArray(roots.size)      // 其中已证无解的任务数
        val rootBroken = BooleanArray(roots.size)          // 第一手本身就走不了（保守：不据此判无解）
        var immediate: AutoSolver.Outcome.Solved? = null

        // 第一层：落第一手
        var frontier = ArrayList<Node>()
        for ((ri, first) in roots.withIndex()) {
            val child = Array(grid.size) { grid[it].copyOf() }
            if (BrickGameTipHelper.actionStep(child, first, checkTerminal = false) <= 0) {
                rootBroken[ri] = true
                continue
            }
            if (child.all { row -> row.all { it == 0 } }) {
                immediate = solvedOf(listOf(first))
                break
            }
            frontier.add(Node(listOf(first), child, ri))
        }
        immediate?.let { return it }

        // 按需往下切到任务够多：第一手子树大小能差几万倍，切浅了摊不平
        var depth = 1
        while (frontier.size < TARGET_TASKS && depth < MAX_SPLIT_DEPTH) {
            val next = ArrayList<Node>(frontier.size * 2)
            for (node in frontier) {
                val moves = BrickGameTipHelper.findActions(node.board)
                if (moves.isEmpty()) {
                    // 死胡同：这条前缀本身就是死路
                    rootTotal[node.root]++
                    rootDead.incrementAndGet(node.root)
                    continue
                }
                for (move in moves) {
                    // 必须从父节点的盘往下落（steps 是完整前缀，盘也必须是完整前缀的盘）；
                    // copy 根盘会导致计划里重复消掉前缀已消的砖
                    val child = Array(grid.size) { node.board[it].copyOf() }
                    if (BrickGameTipHelper.actionStep(child, move, checkTerminal = false) <= 0) continue
                    if (child.all { row -> row.all { it == 0 } }) {
                        immediate = solvedOf(node.steps + move)
                        break
                    }
                    next.add(Node(node.steps + move, child, node.root))
                }
                if (immediate != null) break
            }
            frontier = next
            depth++
            immediate?.let { return it }
            if (frontier.isEmpty()) break
        }
        for (node in frontier) rootTotal[node.root]++

        if (frontier.isEmpty()) {
            // 一条活路都没有：有第一手就走不了时保守返回 Unknown，不判无解
            return if (rootBroken.any { it }) AutoSolver.Outcome.Unknown(0)
            else AutoSolver.Outcome.Unsolvable
        }

        val shards = minOf(frontier.size, PARALLEL_SHARDS, Runtime.getRuntime().availableProcessors())
        if (shards <= 1) return AutoSolver.solve(grid, config, abort, reportNodes)

        // 共用一张死表：不同前缀的后继盘面会重合，各持一张等于重复搜且内存翻倍
        val shared = if (config.deadSlots > 0) AutoSolver.SharedDeadTable(config.deadSlots) else null
        Log.i(
            TAG,
            "并行求解：${shards} 个分片，任务 ${frontier.size} 个（切到第 $depth 手），" +
                (if (shared != null) "共享死表 ${shared.slots * 8L / 1048576}MB" else "死表按节点预算自动"),
        )

        val tasks = frontier
        val next = AtomicInteger(0)
        val solved = AtomicReference<AutoSolver.Outcome.Solved?>()
        val inconsistent = AtomicReference<AutoSolver.Outcome.Inconsistent?>()
        val totalNodes = AtomicLong(0)
        val latch = CountDownLatch(shards)

        repeat(shards) {
            solvePool.execute {
                try {
                    while (true) {
                        val i = next.getAndIncrement()
                        if (i >= tasks.size) break
                        if (solved.get() != null || inconsistent.get() != null || abort()) break
                        val task = tasks[i]
                        // 每个子搜索的节点数从 0 重新计，这里累加进总量，进度只增不减
                        var last = 0L
                        val outcome = AutoSolver.solve(
                            task.board,
                            config,
                            { solved.get() != null || inconsistent.get() != null || abort() },
                            onProgress = { nodes ->
                                totalNodes.addAndGet(nodes - last)
                                last = nodes
                                reportNodes(totalNodes.get())
                            },
                            sharedDead = shared,
                        )
                        when (outcome) {
                            is AutoSolver.Outcome.Solved -> solved.compareAndSet(
                                null,
                                AutoSolver.Outcome.Solved(task.steps.map { it.toStep() } + outcome.steps),
                            )
                            AutoSolver.Outcome.Unsolvable -> rootDead.incrementAndGet(task.root)
                            is AutoSolver.Outcome.Inconsistent ->
                                inconsistent.compareAndSet(null, outcome)
                            else -> Unit   // 没算完：这个任务不算"已证无解"
                        }
                    }
                } finally {
                    latch.countDown()
                }
            }
        }
        latch.await()

        solved.get()?.let { return it }
        inconsistent.get()?.let { return it }
        // 每个第一手的**所有**分支都被穷举完，才敢说整盘无解
        val allProven = roots.indices.all { ri ->
            !rootBroken[ri] && rootDead.get(ri) == rootTotal[ri]
        }
        if (allProven) return AutoSolver.Outcome.Unsolvable
        return AutoSolver.Outcome.Unknown(totalNodes.get())
    }

    /** 求一次整盘，成功就把它当成后续要执行的计划；无解/超预算各有明确出场。 */
    private fun solveAndPlan(result: HintPipeline.Result) {
        val grid = result.state.asGrid()
        val gen = generation.get()
        // 首帧和重算同一套深配置：两者都必须给出结论，慢可以、错不行
        val config = SOLVE_CONFIG
        val budgetMs = SOLVE_TIME_BUDGET_MS
        val nodesText = if (config.nodesPerAttempt == Long.MAX_VALUE) "无上限" else "${config.nodesPerAttempt}"
        Log.i(
            TAG,
            "求解开始（第 $planRounds 轮），节点 ${nodesText}×${config.maxAttempts}，" +
                "挂钟 ${if (budgetMs > 0) "${budgetMs}ms" else "无（手动停止）"}",
        )
        // 先立起进度：几分钟不动的一句话分不清是卡死还是还在算
        startSolveProgress(
            hint = "求解中…",
            remaining = countBricks(result.state),
            budgetMs = budgetMs,
        )

        worker.post {
            val solveStart = SystemClock.elapsedRealtime()
            // budgetMs=0：不设挂钟，唯一停止条件是关自动/关悬浮窗
            val deadline = if (budgetMs > 0) solveStart + budgetMs else Long.MAX_VALUE
            val abort = {
                !auto.get() || (budgetMs > 0 && SystemClock.elapsedRealtime() > deadline)
            }
            // solver 每 256 节点回调一次，这里只写原子量，UI 由主线程每秒取
            val reportNodes: (Long) -> Unit = { nodes -> solveNodes.set(nodes) }
            val outcome = try {
                // 死表 256MB 分配失败时按 10MB 梯度降级，不让 OOM 崩进程
                solveSharded(grid, config, abort, reportNodes)
            } catch (t: Throwable) {
                if (t !is OutOfMemoryError) {
                    Log.e(TAG, "求解异常", t)
                    main.post {
                        if (gen == generation.get() && auto.get()) {
                            finishAuto("求解异常：${t.message ?: t.javaClass.simpleName}")
                        }
                    }
                    return@post
                }
                var last: Throwable = t
                var retried: AutoSolver.Outcome? = null
                for (slots in SOLVE_DEAD_SLOTS_FALLBACK) {
                    if (slots == config.deadSlots) continue
                    val mb = slots * 16 / (1024 * 1024)
                    try {
                        Log.w(TAG, "死表分配失败，降到 ${mb}MB（${slots} 槽）重试", last)
                        // 降级是重新开一次搜索，进度从 0 重新计数
                        solveNodes.set(0)
                        retried = AutoSolver.solve(grid, config.copy(deadSlots = slots), abort, reportNodes)
                        break
                    } catch (t2: Throwable) {
                        last = t2
                        if (t2 !is OutOfMemoryError) {
                            Log.e(TAG, "求解异常（降级重试）", t2)
                            main.post {
                                if (gen == generation.get() && auto.get()) {
                                    finishAuto("求解异常：${t2.message ?: t2.javaClass.simpleName}")
                                }
                            }
                            return@post
                        }
                    }
                }
                if (retried == null) {
                    Log.e(TAG, "求解内存不足：10MB 梯度全部失败", last)
                    main.post {
                        if (gen == generation.get() && auto.get()) {
                            finishAuto("求解内存不足：256MB→64MB 全部失败，请关闭其他应用或洗牌")
                        }
                    }
                    return@post
                }
                retried
            }
            val solveMs = SystemClock.elapsedRealtime() - solveStart
            main.post {
                // 先摘掉每秒心跳，再把控制条交还给各结局的文案
                stopSolveProgress()
                val tried = solveNodes.get()
                val rate = if (solveMs > 0) tried * 1000 / solveMs else 0
                Log.i(TAG, "求解结束：已尝试 $tried 步，${solveMs}ms，约 $rate 步/秒")
                if (gen != generation.get() || !auto.get()) return@post
                when (outcome) {
                    is AutoSolver.Outcome.Inconsistent -> {
                        Log.w(
                            TAG,
                            "盘面不一致：奇数类 ${outcome.oddClasses}（砖块不可能是单个，识别/重复框有误）",
                        )
                        rememberSolve(
                            result.state,
                            "识别可能出错：${outcome.oddClasses.size} 类砖块数为奇数（常见于重复框/误检），请刷新",
                        )
                        finishAuto(
                            "识别可能出错：${outcome.oddClasses.size} 类砖块数为奇数（常见于重复框/误检），请刷新",
                        )
                    }

                    is AutoSolver.Outcome.Solved -> {
                        if (outcome.steps.isEmpty()) {
                            finishAuto("已通关：盘面清空")
                            return@post
                        }
                        plan = outcome.steps
                        planIndex = 0
                        planKey = result.state.labels.joinToString(",")
                        planRows = result.scan.rows
                        planCols = result.scan.cols
                        // 快速模式从这张盘开始推演；校准帧会重置
                        planScan = result.scan
                        fastState = result.state
                        fastSinceCalibration = 0
                        // 这帧有解：清掉"这盘算过"的记账
                        lastSolveKey = null
                        lastSolveMessage = null
                        Log.i(TAG, "自动计划就绪：${plan.size} 步（第 $planRounds 次求解，${solveMs}ms）")
                        // 先把总步数亮一下，否则紧接着的 playStep 直接覆盖成"第 1/N 步"
                        updateBar(
                            "共 ${plan.size} 步",
                            "剩 ${countBricks(result.state)} 块",
                        )
                        main.postDelayed({
                            if (gen == generation.get() && auto.get() && planIndex < plan.size) {
                                if (fast.get()) playFastStep() else playStep(result, plan[planIndex])
                            }
                        }, PLAN_ANNOUNCE_MS)
                    }

                    AutoSolver.Outcome.Unsolvable -> {
                        Log.w(TAG, "求解结论：无解（${solveMs}ms，剩 ${countBricks(result.state)} 块）")
                        if (!AutoContinue.enabled(context)) {
                            // 结论就是无解，直接报：盘面还是不是这盘由 lastSolveKey 在下一帧比较
                            rememberSolve(result.state, UNSOLVABLE_MESSAGE)
                            finishAuto(UNSOLVABLE_MESSAGE, grid)
                            return@post
                        }
                        // 补数据模式：无解多半是识别错了，继续走一步让盘面变，顺便每帧留档
                        val action = BrickGameTipHelper.autoHint(grid)
                        if (action != null) {
                            unsolvableRetries = 0
                            playAction(result.scan, result.state, action, "无解，继续消")
                        } else {
                            // 诊断：把"配对存在但落点不通"记下来
                            val moves = BrickGameTipHelper.findMoves(grid)
                            Log.w(TAG, "autoHint=null：找到 ${moves.size} 对同款，逐对检查落点")
                            moves.take(6).forEach { m ->
                                val cA = grid[m[0]][m[3]]   // 落点 (fromRow, pairCol)
                                val cB = grid[m[2]][m[1]]   // 落点 (pairRow, fromCol)
                                val ok = BrickGameTipHelper.resolveAction(grid, m) != null
                                Log.w(TAG, "  (${m[0]},${m[1]})+(${m[2]},${m[3]}) " +
                                    "落点值=$cA/$cB 可执行=$ok")
                            }
                            unsolvableRetries++
                            if (unsolvableRetries >= UNSOLVABLE_RETRY_LIMIT) {
                                rememberSolve(result.state, UNSOLVABLE_MESSAGE)
                                finishAuto(UNSOLVABLE_MESSAGE, grid)
                                return@post
                            }
                            updateBar(
                                "无解，重试中 $unsolvableRetries/$UNSOLVABLE_RETRY_LIMIT",
                                "剩 ${countBricks(result.state)} 块",
                            )
                            finishFrame()
                            main.postDelayed(autoTick, UNSOLVABLE_RETRY_MS)
                        }
                    }

                    is AutoSolver.Outcome.MemoryLimited -> {
                        // 表满清空继续搜时走不到这里；留着给 abortWhenFull=true 的配置用
                        Log.w(TAG, "求解死表满：${outcome.nodes} 节点")
                        val message = "求解中止：死表已满（${outcome.nodes} 节点），未落子"
                        rememberSolve(result.state, message)
                        finishAuto(message, grid)
                    }

                    is AutoSolver.Outcome.Unknown -> {
                        // 没算出结论就不落子：贪心一步可能把有解盘走成真无解，也不能当成无解
                        Log.w(TAG, "求解未完成：${outcome.nodes} 节点，${solveMs}ms，剩 ${countBricks(result.state)} 块")
                        val message = "求解未完成（已 ${outcome.nodes} 步 / ${solveMs / 1000}s），未落子。" +
                            "这盘还没算出结论，可以先手动消几步破局"
                        rememberSolve(result.state, message)
                        finishAuto(message, grid)
                    }
                }
            }
        }
    }

    /** 走计划里的下一步。总数 = 已确认消掉的对数 + 计划剩余步数，中途重算也不跳号。 */
    private fun playStep(result: HintPipeline.Result, step: AutoSolver.Step, note: String? = null) {
        val remaining = (plan.size - planIndex).coerceAtLeast(1)
        val total = autoSteps + remaining
        val current = autoSteps + 1
        playAction(result.scan, result.state, step.toAction(), note ?: "第 $current/$total 步")
    }

    /**
     * 快速模式的一步：不截屏不识别，手势一完成就接下一步。
     * 步数是乐观计数（没落地也先记），靠每 [FAST_STEPS_PER_CALIBRATION] 步的校准帧纠正。
     */
    private fun playFastStep() {
        val scan = planScan
        val state = fastState
        val step = plan.getOrNull(planIndex)
        if (scan == null || state == null || step == null) {
            // 没有可推演的盘面（刚开快 / 计划走完）：交给校准帧重新识别
            main.postDelayed(autoTick, STEP_SETTLE_MS)
            return
        }
        val action = step.toAction()
        // 推演下一步盘面只为判断"二选一"，推不动就作废重算
        val after = state.asGrid()
        if (BrickGameTipHelper.actionStep(after, action) < 0) {
            Log.w(TAG, "快速模式推演失败（第 ${planIndex + 1}/${plan.size} 步）→ 作废计划，改走校准帧")
            discardPlan()
            main.postDelayed(autoTick, STEP_SETTLE_MS)
            return
        }
        val remaining = (plan.size - planIndex).coerceAtLeast(1)
        val total = autoSteps + remaining
        val current = autoSteps + 1

        planIndex++
        autoSteps++
        fastSinceCalibration++
        val next = BoardState(
            state.rows,
            state.cols,
            IntArray(state.labels.size) { after[it / state.cols][it % state.cols] },
        )
        fastState = next
        HintUiBus.state = HintUiBus.state.copy(autoSteps = autoSteps)
        // 剩余块数按这一步之后的推演盘面算，否则连点期间会一直多算 2 块
        playAction(scan, state, action, "快速 $current/$total 步", countBricks(next)) { fastNext() }
    }

    /** 快速模式下一条手势完成后：还有额度就接着点，否则排一次校准帧。 */
    private fun fastNext() {
        if (!auto.get()) return
        if (!fast.get() ||
            fastSinceCalibration >= FAST_STEPS_PER_CALIBRATION ||
            planIndex >= plan.size
        ) {
            // 校准帧：等消除动画播完再截，否则会截到"半消"的中间态
            main.postDelayed(autoTick, STEP_SETTLE_MS)
            return
        }
        playFastStep()
    }

    /**
     * 校准帧：拿整盘空位矩阵跟推演结果比对（判空比分类可靠；比整盘是因为后面的滑动会推砖）。
     * @return false = 已报错停机，调用方直接返回。
     */
    private fun checkFastCalibration(state: BoardState): Boolean {
        val expected = fastState
        fastSinceCalibration = 0
        fastState = null
        planScan = null
        if (expected == null) return true
        if (expected.rows != state.rows || expected.cols != state.cols) {
            Log.w(
                TAG,
                "快速校准：网格 ${state.rows}x${state.cols} 与计划 ${planRows}x${planCols} 不一致，作废计划重算",
            )
            discardPlan()
            gridMismatch++
            if (gridMismatch >= GRID_MISMATCH_LIMIT) {
                finishAuto("识别网格反复变化（当前 ${state.rows}x${state.cols}），没法稳定执行")
                return false
            }
            return true
        }
        val diff = (0 until state.labels.size).firstOrNull {
            (expected.labels[it] != 0) != (state.labels[it] != 0)
        }
        if (diff == null) {
            badChecks = 0
            return true
        }
        badChecks++
        val row = diff / state.cols
        val col = diff % state.cols
        Log.w(
            TAG,
            "快速校准不符：($row,$col) 推演为" +
                (if (expected.labels[diff] == 0) "空" else "有砖") +
                "、实际为" + (if (state.labels[diff] == 0) "空" else "有砖") +
                " → 连点有一步没落地，计划作废（badChecks=$badChecks/$BAD_CHECK_LIMIT）",
        )
        discardPlan()
        if (badChecks >= BAD_CHECK_LIMIT) {
            finishAuto("连续 $BAD_CHECK_LIMIT 次校准不符：连点没生效（手势被吞，或消除动画期间不响应点击）")
            return false
        }
        return true
    }

    /** 作废整盘计划，回到"下一帧重新识别再求一次解"。 */
    private fun discardPlan() {
        plan = emptyList()
        planIndex = 0
        planScan = null
        fastState = null
        pendingPair = null
    }

    /** 清掉快速连点的临时状态（开始/停止自动时）。 */
    private fun resetFastBurst() {
        fastSinceCalibration = 0
        fastState = null
    }

    /**
     * 把一步 6 元动作翻成屏幕手势。
     *
     * - `to != from`：从 from 格滑到落点格；
     * - `to == from`：两块已经同线且中间无砖，点两下直消（第二下指定配对砖，见 [GestureExecutor.tapPair]）。
     *
     * @param remainingBricks 状态行"剩 N 块"用的数字：快速模式要传推演后的盘面，否则多算 2 块。
     * @param onDone 非空 = 快速模式：手势完就接着点下一步，有没有落地交给校准帧复检。
     */
    private fun playAction(
        scan: BoardScan,
        state: BoardState,
        action: IntArray,
        note: String? = null,
        remainingBricks: Int = countBricks(state),
        onDone: (() -> Unit)? = null,
    ) {
        val fr = action[0]
        val fc = action[1]
        val tr = action[2]
        val tc = action[3]
        val pr = action[4]
        val pc = action[5]
        if (fr !in 0 until scan.rows || fc !in 0 until scan.cols ||
            tr !in 0 until scan.rows || tc !in 0 until scan.cols ||
            pr !in 0 until scan.rows || pc !in 0 until scan.cols
        ) {
            // 残局时 YOLO 会裁掉空的首行/列（14x10 → 13x10），旧计划套不上新坐标系；作废重算即可
            Log.w(
                TAG,
                "计划坐标越界（计划 ${planRows}x${planCols} / 当前 ${scan.rows}x${scan.cols}）" +
                    "→ 作废计划，按当前网格重算",
            )
            discardPlan()
            resetFastBurst()
            gridMismatch++
            if (gridMismatch >= GRID_MISMATCH_LIMIT) {
                finishAuto("识别网格反复变化（当前 ${scan.rows}x${scan.cols}），没法稳定执行")
                return
            }
            main.postDelayed(autoTick, STEP_SETTLE_MS)
            return
        }

        val inPlace = fr == tr && fc == tc
        val from = scan.rectOf(CellPoint(fr, fc))
        val pairRect = scan.rectOf(CellPoint(pr, pc))
        val toRect = scan.rectOf(CellPoint(tr, tc))
        // 滑完同时对齐两块同款时游戏要玩家二选一，光松手不会消
        val ambiguous = !inPlace && ambiguousAfterMove(state, action)
        val stepTag = if (plan.isNotEmpty()) "第 ${planIndex + 1}/${plan.size} 步" else "贪心"
        Log.i(
            TAG,
            "$stepTag：($fr,$fc)→($tr,$tc) 配($pr,$pc) " +
                when {
                    inPlace -> "原地消"
                    ambiguous -> "滑动+补点"
                    else -> "滑动"
                },
        )
        // 直消点到配对砖；滑动落在目标格中心（不外推）
        val target = if (inPlace) pairRect else toRect
        val x1 = from.centerX.toFloat()
        val y1 = from.centerY.toFloat()
        val x2 = target.centerX.toFloat()
        val y2 = target.centerY.toFloat()
        // 快速模式只压短点击，滑动时长两种模式一致
        val tapMs = if (onDone != null) FAST_TAP_MS else TAP_MS
        val tapGapMs = if (onDone != null) FAST_TAP_GAP_MS else TAP_GAP_MS
        val swipeMs = swipeMsFor(tr - fr, tc - fc)
        val gestureMs = when {
            inPlace -> tapMs * 2 + tapGapMs
            ambiguous -> swipeMs + SWIPE_HOLD_MS + tapGapMs + tapMs
            else -> swipeMs + SWIPE_HOLD_MS
        }

        val gen = generation.get()
        val seq = ++gestureSeq
        // 普通模式记下配对格，下一帧复检；快速模式交给校准帧
        if (onDone == null) pendingPair = CellPoint(pr, pc)
        updateBar(note ?: "执行中", "剩 $remainingBricks 块")

        // 步数不在这里记，要等下一帧复检确认消掉了才算
        val advance = {
            if (gen == generation.get() && auto.get()) {
                // 快速模式不等消除动画；普通模式等动画播完再截，免得截到"半消"
                if (onDone != null) main.postDelayed({ onDone() }, FAST_STEP_GAP_MS)
                else main.postDelayed(autoTick, STEP_SETTLE_MS)
            }
        }
        val settle: (Boolean, String) -> Unit = { done, why ->
            if (seq == gestureSeq && gesturePending.compareAndSet(true, false)) {
                // 回调先到：摘掉看门狗，免得它到点后再推一步
                gestureWatchdog?.let { main.removeCallbacks(it) }
                gestureWatchdog = null
                if (!done) Log.w(TAG, "手势未正常完成（$why）：($x1,$y1)→($x2,$y2)")
                advance()
            }
        }

        gesturePending.set(true)
        if (inPlace) {
            gestures.tapPair(x1, y1, x2, y2, tapMs, tapGapMs) { ok ->
                settle(ok, if (ok) "已点击" else "点击被取消/派发失败")
            }
        } else if (ambiguous) {
            Log.i(TAG, "二选一：滑到 ($tr,$tc) 后多块同款可配，补点配对砖 ($pr,$pc)")
            gestures.swipeThenTap(
                x1, y1, x2, y2,
                pairRect.centerX.toFloat(), pairRect.centerY.toFloat(),
                swipeMs, SWIPE_HOLD_MS, tapMs, tapGapMs,
            ) { ok -> settle(ok, if (ok) "已滑动+补点" else "滑动/补点被取消") }
        } else {
            gestures.swipe(x1, y1, x2, y2, swipeMs, SWIPE_HOLD_MS) { ok ->
                settle(ok, if (ok) "已滑动" else "滑动被取消/派发失败")
            }
        }
        // 回调迟迟不来也别把闭环停死
        val watchdog = Runnable { settle(false, "回调超时") }
        gestureWatchdog = watchdog
        main.postDelayed(watchdog, gestureMs + GESTURE_TIMEOUT_MS)
    }

    /** 滑动时长：每格 [SWIPE_MS_PER_CELL]，短距离保底 [SWIPE_MS_MIN]（MOVE 太少会被当 fling 丢掉）。 */
    private fun swipeMsFor(dRow: Int, dCol: Int): Long {
        val cells = (abs(dRow) + abs(dCol)).toFloat()
        return (cells * SWIPE_MS_PER_CELL).roundToLong().coerceAtLeast(SWIPE_MS_MIN)
    }

    /**
     * 滑完之后落点砖是否同时对齐 ≥2 块同款（≥2 时游戏要求点一下消哪一对）。
     * 推演必须借 [BrickGameTipHelper.actionStep]：拖动会顶着整条砖走，手推的盘面会差好几格。
     */
    private fun ambiguousAfterMove(state: BoardState, action: IntArray): Boolean {
        val fromRow = action[0]
        val fromCol = action[1]
        val toRow = action[2]
        val toCol = action[3]
        val pairRow = action[4]
        val pairCol = action[5]
        val cls = state.labels[fromRow * state.cols + fromCol]
        if (cls <= 0) return false
        val after = state.asGrid()
        when (BrickGameTipHelper.actionStep(after, action)) {
            BrickGameTipHelper.ACTION_SUCCESS,
            BrickGameTipHelper.GAME_SUCCESS,
            BrickGameTipHelper.GAME_FAIL,
            -> Unit

            else -> return false
        }
        // actionStep 顺手把这对消了：放回去就是"刚落位、还没消"的盘面
        after[toRow][toCol] = cls
        after[pairRow][pairCol] = cls
        return linePartners(after, toRow, toCol, cls) >= 2
    }

    /** 同行/同列、中间无砖的第一个非空格如果是同款，就算一个可配对象。 */
    private fun linePartners(grid: Array<IntArray>, row: Int, col: Int, cls: Int): Int {
        val rows = grid.size
        val cols = grid[0].size
        var n = 0
        var c = col - 1
        while (c >= 0) {
            if (grid[row][c] != 0) { if (grid[row][c] == cls) n++; break }
            c--
        }
        c = col + 1
        while (c < cols) {
            if (grid[row][c] != 0) { if (grid[row][c] == cls) n++; break }
            c++
        }
        var r = row - 1
        while (r >= 0) {
            if (grid[r][col] != 0) { if (grid[r][col] == cls) n++; break }
            r--
        }
        r = row + 1
        while (r < rows) {
            if (grid[r][col] != 0) { if (grid[r][col] == cls) n++; break }
            r++
        }
        return n
    }

    /** 自动运行心跳：一步走完再来一帧。 */
    private val autoTick = Runnable {
        if (!auto.get() || !running.get()) return@Runnable
        refreshNow()
    }

    /** 6 元动作数组 → [AutoSolver.Step]。 */
private fun IntArray.toStep(): AutoSolver.Step =
    AutoSolver.Step(
        AutoSolver.Cell(this[0], this[1]),
        AutoSolver.Cell(this[2], this[3]),
        AutoSolver.Cell(this[4], this[5]),
    )

/** 已走完的前缀拼成一个解（前两手就消完的盘用得上）。 */
private fun solvedOf(steps: List<IntArray>): AutoSolver.Outcome.Solved =
    AutoSolver.Outcome.Solved(steps.map { it.toStep() })

/** 记下"这张盘算过、结论是这个"，同一盘面再来不再求解（见 [lastSolveKey]）。 */
    private fun rememberSolve(state: BoardState, message: String) {
        lastSolveKey = state.labels.joinToString(",")
        lastSolveMessage = message
    }

    /**
     * 自动收尾：关开关，把原因写进控制条红字。
     * @param grid 失败时的盘面，会写进落盘日志头部，事后才复现得出是哪一盘点不动。
     */
    private fun finishAuto(message: String, grid: Array<IntArray>? = null) {
        auto.set(false)
        main.removeCallbacks(autoTick)
        stopSolveProgress()
        resetFastBurst()
        overlay.setBarAuto(false)
        HintUiBus.state = HintUiBus.state.copy(auto = false, autoMessage = message, autoSteps = autoSteps)
        // 第一行标题+统计，第二行才是原因（非空时控制条用红字）
        updateBar("已停止 · 已消 $autoSteps 对", "", message)
        Log.i(TAG, "自动结束：$message（已消 $autoSteps 对）")
        // 图和日志分开落：日志说"算了多久"，图说"当时屏幕上是什么"
        if (grid != null) saveSolveFailAsync(message, grid)
        saveLogAsync(message, grid)
    }

    /** 求解没算完时把那一帧原图 + 盘面落一份（debug-frames/solve-fail/）。 */
    private fun saveSolveFailAsync(reason: String, grid: Array<IntArray>) {
        runCatching {
            dumpExecutor.execute {
                LowConfStore.saveSolveFail(context, heldFrame.get(), reason, grid)
            }
        }.onFailure { Log.w(TAG, "求解失败帧留档排队失败", it) }
    }

    /** 把这一轮 logcat 落一份盘（后台写盘）：没 adb 权限的手机靠分享 ZIP 带出来。 */
    private fun saveLogAsync(reason: String, grid: Array<IntArray>? = null) {
        val detail = grid?.let { g ->
            "# 求解失败时的盘面（${g.size}x${g[0].size}，0 = 空位）\n" +
                g.joinToString("\n") { row -> row.joinToString(" ") }
        }
        runCatching {
            dumpExecutor.execute {
                Diagnostics.save(context, reason, detail)
                // 日志份数变了，顺手刷新分享按钮
                LowConfStore.refresh(context)
            }
        }.onFailure { Log.w(TAG, "日志留档排队失败", it) }
    }

    private fun countBricks(state: com.qcmian.brickgame.vision.BoardState): Int =
        state.labels.count { it != 0 }

    /** 本帧端到端耗时，显示在控制条右侧。 */
    private var lastTiming = ""

    private fun updateBar(hintText: String, statusText: String, message: String? = null) {
        overlay.updateBar(ControlBarView.State(hintText = hintText, statusText = statusText, message = message))
    }

    /** 启动求解进度心跳（主线程）；重复调用会先摘掉上一次的。 */
    private fun startSolveProgress(hint: String, remaining: Int, budgetMs: Long) {
        main.removeCallbacks(solveProgressTick)
        solving = true
        solveHint = hint
        solveRemaining = remaining
        solveBudgetMs = budgetMs
        solveStartMs = SystemClock.elapsedRealtime()
        solveNodes.set(0)
        updateBar(hint, "已尝试 0 步 · 剩 $remaining 块")
        overlay.setBarTiming(if (budgetMs > 0) "0s/${budgetMs / 1000}s" else "0s（手动停止）")
        main.postDelayed(solveProgressTick, SOLVE_PROGRESS_MS)
    }

    /** 停心跳并恢复右侧耗时；求解结束/被叫停都要走这里，否则心跳会盖掉结论。 */
    private fun stopSolveProgress() {
        if (!solving) return
        solving = false
        main.removeCallbacks(solveProgressTick)
        overlay.setBarTiming(lastTiming)
    }

    /** 千分位步数：不折成"万"，否则慢盘十几秒才变一次，看着像卡死。 */
    private fun formatSteps(nodes: Long): String = String.format(Locale.US, "%,d", nodes)

    private companion object {
        const val TAG = "HintSession"

        /** 截屏回调迟迟不回来时的兜底时限（分析那一段不设限，见类注释）。 */
        const val CAPTURE_TIMEOUT_MS = 3000L

        /**
         * 藏掉提示层之后、真正发起截屏之前要等的时长。
         *
         * 必须**至少跨一两帧**：`View.setVisibility(GONE)` 只是排了一次重绘，
         * 当帧的显示内容里还留着上一帧画上去的提示框，立刻截就会把红框截进图里
         * （低置信度留档存的就是这张图）。一帧 16ms，这里留足 150ms。
         */
        const val HINT_HIDE_SETTLE_MS = 150L

        /**
         * 求解进度刷新间隔：1 秒一次。
         *
         * 太密会跟状态行其他更新抢重绘，太慢又看不出"还在动"；1 秒正好。
         */
        const val SOLVE_PROGRESS_MS = 1000L

        /** 死表槽数：按堆上限的 40% 取、封顶 256MB（每槽 8B，约 1200 万状态）。 */
        private fun deadSlotBudget(): Int {
            val bytes = minOf(Runtime.getRuntime().maxMemory() * 2 / 5, 256L * 1024 * 1024)
            return (bytes / 8).toInt().coerceIn(1 shl 20, 1 shl 25)
        }

        /** 单次搜索 + 大死表：节点不设限，表满清空继续搜（宁可重复探索也不掐断）。 */
        val SOLVE_CONFIG = AutoSolver.Config(
            nodesPerAttempt = Long.MAX_VALUE,  // 不能用 Int.MAX_VALUE（21.4 亿会被静默截断）
            maxAttempts = 1,
            deadSlots = deadSlotBudget(),
            abortWhenFull = false,
            // 84% 的死状态 64 节点内就能重算，存进表只是稀释内存
            deadMinCost = 64,
            // 终局胜负由最后几块的几何决定，单独排序
            endgameBricks = 20,
            // 尾部盘面重合率极高，一律记下
            tailBricks = 8,
        )

        /**
         * 求解挂钟：0 = 不设上限，一直算到出结论或用户手动停。
         * 掐掉只是把"还没算完"变成一次失败，下次重试还是同一盘同一搜索序。
         */
        const val SOLVE_TIME_BUDGET_MS = 0L

        /** 无解结论文案：报错处与"同盘不再重算"处共用。 */
        const val UNSOLVABLE_MESSAGE = "本关无解，请在游戏里洗牌，然后点「刷新」"

        /** 死表 OOM 的降级梯度：从 256MB 起每次减 10MB，最低 64MB。 */
        val SOLVE_DEAD_SLOTS_FALLBACK: List<Int> = buildList {
            val step = (10 * 1024 * 1024) / 8     // 每槽 8B
            val min = (64 * 1024 * 1024) / 8
            var slots = SOLVE_CONFIG.deadSlots
            while (slots >= min) {
                add(slots)
                slots -= step
            }
        }

        /** 并行分片上限（还会被任务数与 CPU 核数压小）：手机上再多只会挤到小核发热。 */
        const val PARALLEL_SHARDS = 6

        /** 切分目标任务数：不够就继续往下切一手（深度见 [MAX_SPLIT_DEPTH]）。 */
        const val TARGET_TASKS = 32

        /** 切分深度上限：再深只剩冗余（每个任务都要重建棋盘）。 */
        const val MAX_SPLIT_DEPTH = 4

        /** 滑动速度：每格 45ms，短距离按 [SWIPE_MS_MIN] 保底。 */
        const val SWIPE_MS_PER_CELL = 45L

        /** 滑动时长下限：太短则 MOVE 事件太少，会被系统当 fling 丢掉。 */
        const val SWIPE_MS_MIN = 200L

        /** 到落点后原地按住再抬手：抬手太早游戏还没跟到位（砖动了但不消）。 */
        const val SWIPE_HOLD_MS = 100L

        /** 直消时每次点击的按住时长。 */
        const val TAP_MS = 60L

        /** 直消两次点击的间隔：太短会被当成双击/连点。 */
        const val TAP_GAP_MS = 140L

        /** 消掉一对后等动画播完再截下一帧（动画 0.7s，截早了会截到"半消"）。 */
        const val STEP_SETTLE_MS = 1000L

        /** 快速模式每走这么多步截一帧校准（连点期间看不到盘面，偏一步后面全偏）。 */
        const val FAST_STEPS_PER_CALIBRATION = 10

        /** 快速模式的点击更短（滑动时长共用 [SWIPE_MS_PER_CELL]）。 */
        const val FAST_TAP_MS = 45L
        const val FAST_TAP_GAP_MS = 90L

        /** 快速模式两条手势之间的间隔：给游戏时间处理上一步的消除，别整串点全被吞。 */
        const val FAST_STEP_GAP_MS = 200L

        /** 无解继续模式下，一步都走不动时的重试间隔。 */
        const val UNSOLVABLE_RETRY_MS = 3000L

        /** 无解且一对都消不掉时最多重试几次（10 次 ≈ 30 秒），超过就停下来让人洗牌。 */
        const val UNSOLVABLE_RETRY_LIMIT = 10

        /** 亮一下"共 N 步"再动手，否则立刻被下一步覆盖。 */
        const val PLAN_ANNOUNCE_MS = 600L

        /** 复检连续这么多次不符就停下报错。 */
        const val BAD_CHECK_LIMIT = 3

        /** 网格反复变这么多次就不硬撑了（残局正常只会 14x10 → 13x10 一次）。 */
        const val GRID_MISMATCH_LIMIT = 3

        /** 重新求解的次数上限：一直重算说明盘面/识别在飘。 */
        const val PLAN_ROUND_LIMIT = 12

        /** 自动模式下连续这么多帧定位不到棋盘，就停下来报错（多半是切走了应用）。 */
        const val MISS_LIMIT = 3

        /** 手势回调的看门狗时限：超过它没收到回调，就自己去排下一帧。 */
        const val GESTURE_TIMEOUT_MS = 1500L
    }
}

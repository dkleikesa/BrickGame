package com.qcmian.brickgame.ml

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.qcmian.brickgame.vision.BoardScan
import com.qcmian.brickgame.vision.TileClassifier
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

/**
 * 身份识别：每格裁图 → MobileNetV2 出 2369 类相似度（检索已融合）→ 取最大。
 *
 * - 优先 GPU：`CompatibilityList` 在部分机型会误判不支持，所以不看它、照样尝试挂载，失败回退 CPU；
 * - 空位格子直接给 0，不送模型（`class_ids[0]` 就是背景）；
 * - 置信度只用来留档，不改判：低于 [ModelMeta.dumpSimilarity] 的格子由 [lowConfidenceCells] 上报；
 * - 模型形状是硬约定（固定 batch、NHWC），GPU delegate 不支持 resize，换 shape 就重导模型。
 */
class TfliteTileClassifier private constructor(
    private val interpreter: Interpreter,
    private val prototypes: FloatArray,
    private val meta: ModelMeta,
    private val threads: Int,
    /** 非空表示这次真的挂在 GPU 上；空 = 退回 CPU（XNNPACK）。 */
    private val gpuDelegate: GpuDelegate?,
    /** 挂在哪个变体上：名字里要写出来，否则两个模型的语言日志分不清。 */
    private var variant: ModelVariant,
) : TileClassifier, Closeable {

    private val dim = meta.embedDim
    private val nClass = meta.nClass
    private val img = meta.inputSize

    /** 检索是否已并进模型（见 [ModelMeta.fusedSearch]）：决定了输出宽度与要不要跑点积。 */
    private val fused = meta.fusedSearch

    /** 模型输出宽度：融合时是类数（每行就是各类相似度），否则是身份向量维度。 */
    private val outDim = meta.outDim

    private val cropper = CellCropper(img)

    /** 裁格线程：GPU 推理时 CPU 空着，按核心数铺满（上限 8）；裁格器每线程各一份。 */
    private val cropThreads = minOf(8, Runtime.getRuntime().availableProcessors())
    private val cropPool = java.util.concurrent.Executors.newFixedThreadPool(cropThreads) { r ->
        Thread(r, "brick-crop").apply { isDaemon = true }
    }
    private val threadCropper = ThreadLocal.withInitial { CellCropper(img) }
    private val per = cropper.floatsPerTile

    val usingGpu: Boolean get() = gpuDelegate != null

    override val name: String =
        "TFLite ${variant.label}（$nClass 类，${if (fused) "检索已融合" else "$dim 维"}，" +
            "${if (usingGpu) "GPU" else "CPU ${threads} 线程"}）"

    override val label: String = variant.label

    /** 留档阈值：这个模型契约里的 `thresholds.dist_wrong_p5` 换算出来的相似度下限。 */
    private val dumpSimilarity = meta.dumpSimilarity

    /** 整帧 ARGB：每帧只 getPixels 一次，裁格按 stride 直接取（原来每格一次 JNI）。 */
    private var framePixels = IntArray(0)

    /** 一批的输入（HWC 交错）。复用同一块，避免每批 9.8MB 的新分配。 */
    private val batchInput = FloatArray(BATCH * per)

    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(BATCH * per * 4).order(ByteOrder.nativeOrder())

    private val output = Array(BATCH) { FloatArray(outDim) }

    /** 上一帧没把握的格子（序号 → 相似度），见 [lowConfidenceCells]。 */
    private var lastLowConfidence: List<Pair<Int, Int>> = emptyList()

    /** 上一次分类的耗时分解，见 [phaseTimings]。 */
    private var lastPhases: List<Pair<String, Long>> = emptyList()

    override fun classify(frame: Bitmap, scan: BoardScan): IntArray {
        val labels = IntArray(scan.cellCount)
        val similarity = IntArray(scan.cellCount)
        val targets = (0 until scan.cellCount).filter { !scan.empty[it] }
        if (targets.isEmpty()) {
            lastLowConfidence = emptyList()
            lastPhases = emptyList()
            return labels
        }

        val n = targets.size
        val bestClass = IntArray(n)

        val tConvert = System.nanoTime()
        val side = cropper.cropSide(scan)
        val fw = frame.width
        val fh = frame.height
        if (framePixels.size < fw * fh) framePixels = IntArray(fw * fh)
        frame.getPixels(framePixels, 0, fw, 0, 0, fw, fh)
        val convertNs = System.nanoTime() - tConvert

        var cropNs = 0L
        var inferNs = 0L
        var searchNs = 0L
        var slot = 0
        for (chunk in targets.chunked(BATCH)) {
            val tCrop = System.nanoTime()
            val jobs = chunk.mapIndexed { s, index ->
                cropPool.submit { threadCropper.get()!!.fill(framePixels, fw, fh, scan, index, side, batchInput, s * per) }
            }
            jobs.forEach { it.get() }
            // 补满：直接复制最后一张的有效段，比重新裁一次便宜；多出来的结果反正要丢掉
            if (chunk.size < BATCH) {
                val src = (chunk.size - 1) * per
                for (s in chunk.size until BATCH) {
                    System.arraycopy(batchInput, src, batchInput, s * per, per)
                }
            }
            inputBuffer.rewind()
            inputBuffer.asFloatBuffer().put(batchInput)
            inputBuffer.rewind()
            cropNs += System.nanoTime() - tCrop

            val tInfer = System.nanoTime()
            interpreter.run(inputBuffer, output)
            inferNs += System.nanoTime() - tInfer

            val tSearch = System.nanoTime()
            for (k in chunk.indices) {
                val vec = output[k]
                // 与原型比余弦（两边都已 L2 归一化 → 点积即余弦），取最大。
                // 融合后这一步在模型里已经做完了，这里只是在一行 2369 个分数里取 argmax。
                var best = 0
                var bestScore = Float.NEGATIVE_INFINITY
                if (fused) {
                    for (c in 0 until nClass) {
                        val s = vec[c]
                        if (s > bestScore) {
                            bestScore = s
                            best = c
                        }
                    }
                } else {
                    for (c in 0 until nClass) {
                        val protoBase = c * dim
                        var dot = 0f
                        for (d in 0 until dim) dot += vec[d] * prototypes[protoBase + d]
                        if (dot > bestScore) {
                            bestScore = dot
                            best = c
                        }
                    }
                }
                bestClass[slot] = meta.classIds[best]
                similarity[targets[slot]] = (bestScore * 100).roundToInt()
                slot++
            }
            searchNs += System.nanoTime() - tSearch
        }
        writeLabels(labels, targets, bestClass)
        // 阈值取各自模型契约里的（两个模型相似度分布不同，共用常量会让留档量跑偏）
        lastLowConfidence = targets.filter { similarity[it] < dumpSimilarity }.map { it to similarity[it] }
        val searchName = if (fused) "取最大" else "检索"
        lastPhases = listOf(
            "准备" to convertNs / 1_000_000,
            "裁格" to cropNs / 1_000_000,
            "推理" to inferNs / 1_000_000,
            searchName to searchNs / 1_000_000,
        )
        return labels
    }

    override fun phaseTimings(): List<Pair<String, Long>> = lastPhases

    /** 一律采信 top-1，运行时不按置信度改判（低分只由 [lowConfidenceCells] 报给上层留档）。 */
    private fun writeLabels(labels: IntArray, targets: List<Int>, bestClass: IntArray) {
        for (i in targets.indices) labels[targets[i]] = bestClass[i]
    }

    /**
     * 上一帧模型没把握的格子（行优先序号 → 相似度百分制）。
     * 阈值取各自模型契约里的 `dumpSimilarity`；只决定这一帧要不要留档，运行时不改判。
     */
    override fun lowConfidenceCells(): List<Pair<Int, Int>> = lastLowConfidence

    override fun close() {
        cropPool.shutdownNow()
        interpreter.close()
        // delegate 要晚于 interpreter 释放：Interpreter 还引用着它
        gpuDelegate?.let { runCatching { it.close() } }
    }

    companion object {
        private const val TAG = "TfliteTileClassifier"

        /** 固定批大小，与 `export_tflite.py --batch` 的默认值必须一致。 */
        private const val BATCH = 32

        /** 退回 CPU 时的线程数。 */
        private const val DEFAULT_THREADS = 4

        /**
         * 是否优先挂 GPU delegate。真机实测（Redmi K30 Pro，160x160 batch32）GPU 只吃下 24% 算子，
         * 图被切成 3 个 GPU + 25 个 CPU 分区，推理 8.1s/帧；纯 CPU 更慢（9.5s）——两者都慢的根因是
         * "图被切碎"，要换 GPU 友好的图（升级 LiteRT / 换骨干），不是调这里。
         */
        private const val PREFER_GPU = true

        /** 本机能不能用 GPU delegate。 */
        fun gpuSupported(): Boolean = try {
            CompatibilityList().isDelegateSupportedOnThisDevice
        } catch (t: Throwable) {
            Log.w(TAG, "查询 GPU delegate 支持失败", t)
            false
        }

        /** 界面显示用：实际会跑在哪条后端上。 */
        fun backendDescription(): String =
            if (PREFER_GPU) "GPU delegate（不支持时回退 CPU $DEFAULT_THREADS 线程）"
            else "CPU（XNNPACK $DEFAULT_THREADS 线程）"

        /** 加载一个变体：每次新建解释器与缓冲，切换前必须先把旧的 close 掉。 */
        fun load(context: Context, variant: ModelVariant = ModelVariant.DEFAULT): TfliteTileClassifier {
            val meta = ModelAssets.readMeta(context, variant)
            // 融合了检索的模型不需要单独的原型库（省 2.4MB 的读盘与解析）
            val prototypes = if (meta.fusedSearch) FloatArray(0)
            else ModelAssets.readPrototypes(context, variant, meta.nClass, meta.embedDim)

            val bytes = context.assets.open(variant.graphAsset).use { it.readBytes() }

            var gpu = createGpuDelegate()
            val interpreter = try {
                Interpreter(modelBufferOf(bytes), optionsFor(gpu))
            } catch (t: Throwable) {
                if (gpu == null) throw t
                // "本机支持"只管设备，不管这个模型：真机上出现过兼容列表说支持、挂上去却
                // 抛 IllegalArgumentException: Error applying delegate（驱动/算子不支持）。
                // 这种情况必须退回 CPU，否则每帧都在识别器初始化上崩。
                Log.w(TAG, "GPU delegate 挂载失败 → 退回 CPU $DEFAULT_THREADS 线程", t)
                runCatching { gpu.close() }
                gpu = null
                // 缓冲要重新建：失败的 Interpreter 可能已经动过它
                Interpreter(modelBufferOf(bytes), optionsFor(null))
            }

            try {
                val shape = interpreter.getInputTensor(0).shape()
                require(
                    shape.size == 4 && shape[0] == BATCH &&
                        shape[1] == meta.inputSize && shape[2] == meta.inputSize && shape[3] == 3,
                ) {
                    "TFLite 输入 shape ${shape.toList()} 不是固定 " +
                        "[$BATCH, ${meta.inputSize}, ${meta.inputSize}, 3]（用 export_tflite.py 重导）"
                }
                val outShape = interpreter.getOutputTensor(0).shape()
                require(outShape.size == 2 && outShape[1] == meta.outDim) {
                    "TFLite 输出 shape ${outShape.toList()} 与契约里的 out_dim=${meta.outDim} 不符"
                }
            } catch (t: Throwable) {
                runCatching { interpreter.close() }
                gpu?.let { runCatching { it.close() } }
                throw t
            }

            Log.i(
                TAG,
                "加载完成（${variant.label}，${variant.graphAsset}）：" +
                    "输入 ${interpreter.getInputTensor(0).shape().toList()} " +
                    "输出 ${interpreter.getOutputTensor(0).shape().toList()} " +
                    (if (gpu != null) "GPU delegate" else "CPU $DEFAULT_THREADS 线程") +
                    "，留档阈值 ${meta.dumpSimilarity}",
            )
            return TfliteTileClassifier(interpreter, prototypes, meta, DEFAULT_THREADS, gpu, variant)
        }

        /** 每次 `Interpreter` 构造都用一块新的直接缓冲：构造失败时旧缓冲可能已被 native 动过。 */
        private fun modelBufferOf(bytes: ByteArray): ByteBuffer =
            ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
                put(bytes)
                rewind()
            }

        private fun optionsFor(gpu: GpuDelegate?): Interpreter.Options = Interpreter.Options().apply {
            setNumThreads(DEFAULT_THREADS)
            gpu?.let { addDelegate(it) }
        }

        /** @return null = 本机不支持或创建失败，照 CPU 跑（这是唯一的兜底，别再往下退）。 */
        private fun createGpuDelegate(): GpuDelegate? = try {
            if (!PREFER_GPU) {
                Log.i(TAG, "按 PREFER_GPU=false 走纯 CPU（XNNPACK $DEFAULT_THREADS 线程）")
                null
            } else {
                val compat = CompatibilityList()
                if (!compat.isDelegateSupportedOnThisDevice) {
                    // 不能拿它当硬门槛：Adreno 830 + HyperOS 实测这里返回 false（缺 OpenCL 探测），
                    // 但 GLES 后端是好的。挂载失败会在 Interpreter 构造时抛异常、回退 CPU。
                    Log.w(TAG, "CompatibilityList 说本机不支持 GPU，仍尝试挂载（失败自动回退）")
                }
                val opts = compat.bestOptionsForThisDevice ?: GpuDelegate.Options()
                // 允许 fp16：MobileNet 这类模型掉精度可忽略，显存带宽省一半
                opts.setPrecisionLossAllowed(true)
                GpuDelegate(opts)
            }
        } catch (t: Throwable) {
            Log.w(TAG, "GPU delegate 创建失败 → 用 CPU", t)
            null
        }
    }
}

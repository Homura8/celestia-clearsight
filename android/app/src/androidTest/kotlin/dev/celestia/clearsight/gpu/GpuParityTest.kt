package dev.celestia.clearsight.gpu

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import org.junit.After
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/** Instrumented wrapper around [GpuParityCheck] (GPU executors vs the TypeScript reference fixtures). */
@RunWith(AndroidJUnit4::class)
class GpuParityTest {
    private lateinit var egl: EglCore
    private lateinit var check: GpuParityCheck

    @Before fun setUp() {
        egl = EglCore()
        val ctx = InstrumentationRegistry.getInstrumentation().context
        check = GpuParityCheck(Json.parseToJsonElement(ctx.assets.open("legibility.json").bufferedReader().readText()).jsonObject)
    }
    @After fun tearDown() { egl.release() }

    @Test fun admmMatchesReferenceWithinFp32Tolerance() = check.admmMatchesReferenceWithinFp32Tolerance()
    @Test fun realtimeFirMatchesReference() = check.realtimeFirMatchesReference()
    @Test fun greyContentStaysExactlyAchromaticOnGpu() = check.greyContentStaysExactlyAchromaticOnGpu()
}

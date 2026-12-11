package dev.celestia.clearsight.engine

import dev.celestia.clearsight.engine.optics.AccommodationMode
import dev.celestia.clearsight.engine.optics.DisplayPolarity
import dev.celestia.clearsight.engine.optics.EyePrescription
import dev.celestia.clearsight.engine.optics.HigherOrderAberrations
import dev.celestia.clearsight.engine.optics.OpticalConfig
import dev.celestia.clearsight.engine.optics.PsfModelType
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File

/** Loads golden fixtures exported by scripts/android/export_parity_fixtures.ts (TypeScript reference engine). */
object Fixtures {
    private val dir = File(System.getProperty("clearsight.fixtures") ?: "src/test/resources/parity")
    fun load(name: String): JsonObject = Json.parseToJsonElement(File(dir, name).readText()).jsonObject

    val JsonElement.obj get() = jsonObject
    val JsonElement.d get() = jsonPrimitive.double
    val JsonElement.i get() = jsonPrimitive.int
    val JsonElement.b get() = jsonPrimitive.boolean
    val JsonElement.s get() = jsonPrimitive.content
    fun JsonElement.doubles(): DoubleArray = jsonArray.map { it.jsonPrimitive.double }.toDoubleArray()
    fun JsonElement.floats(): FloatArray = jsonArray.map { it.jsonPrimitive.double.toFloat() }.toFloatArray()
    fun JsonObject.opt(k: String): JsonElement? = this[k]?.takeIf { it !is JsonNull }

    private fun eye(o: JsonObject) = EyePrescription(
        sphereD = o["sphereD"]!!.d, cylinderD = o["cylinderD"]!!.d, axisDeg = o["axisDeg"]!!.d,
        addD = o.opt("addD")?.d, vertexDistanceMm = o["vertexDistanceMm"]!!.d,
    )

    fun config(o: JsonObject): OpticalConfig {
        val h = o["hoa"]!!.obj
        return OpticalConfig(
            eye = eye(o["eye"]!!.obj),
            otherEye = o.opt("otherEye")?.let { eye(it.obj) },
            ageYears = o["ageYears"]!!.d,
            useManualAccommodationMax = o["useManualAccommodationMax"]!!.b,
            manualAccommodationMaxD = o["manualAccommodationMaxD"]!!.d,
            accommodationMode = AccommodationMode.of(o["accommodationMode"]!!.s),
            manualAccommodationD = o["manualAccommodationD"]!!.d,
            viewingDistanceCm = o["viewingDistanceCm"]!!.d,
            displayPpi = o["displayPpi"]!!.d,
            displayLuminanceCdM2 = o["displayLuminanceCdM2"]!!.d,
            polarity = DisplayPolarity.of(o["polarity"]!!.s),
            autoPupilFromLuminance = o["autoPupilFromLuminance"]!!.b,
            pupilDiameterMm = o["pupilDiameterMm"]!!.d,
            psfModel = PsfModelType.of(o["psfModel"]!!.s),
            enableStilesCrawford = o["enableStilesCrawford"]!!.b,
            hoa = HigherOrderAberrations(h["c3m3"]!!.d, h["c3m1"]!!.d, h["c3p1"]!!.d, h["c3p3"]!!.d, h["c40"]!!.d, h["c4m2"]!!.d, h["c4p2"]!!.d),
        )
    }

    fun maxAbsDiff(a: FloatArray, b: FloatArray): Double {
        require(a.size == b.size) { "size ${a.size} != ${b.size}" }
        var m = 0.0
        for (i in a.indices) m = maxOf(m, Math.abs(a[i].toDouble() - b[i].toDouble()))
        return m
    }

    @Suppress("unused") fun JsonArray.sizeOf() = size
}

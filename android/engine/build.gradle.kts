plugins {
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.serialization)
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.serialization.json)
}

tasks.test {
    // Golden fixtures exported from the TypeScript reference engine (scripts/android/export_parity_fixtures.ts)
    for (k in listOf("clearsight.preview", "clearsight.invert", "clearsight.profiles")) System.getProperty(k)?.let { systemProperty(k, it) }
    systemProperty("clearsight.fixtures", rootProject.projectDir.resolve("engine/src/test/resources/parity").absolutePath)
    maxHeapSize = "2g"
}

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "dev.celestia.clearsight"
    compileSdk {
        version = release(37) { minorApiLevel = 2 }
    }

    defaultConfig {
        applicationId = "dev.celestia.clearsight"
        minSdk = 34
        targetSdk = 37
        versionCode = 1
        versionName = "0.1.0-poc"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            // R8 shrinking: Compose + Material 3 drop from ~25 MB to a few MB. The app uses no reflection
            // (kotlinx.serialization is debug/test only); manifest components are kept automatically.
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
            // CI-distributed proof-of-concept APKs are signed with the debug key (documented in docs/ANDROID.md).
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures { compose = true }
    packaging { resources.excludes += "/META-INF/{AL2.0,LGPL2.1}" }
    // On-device GPU parity tests read the same golden fixtures as the engine's JVM parity tests.
    sourceSets.getByName("androidTest").assets.directories.add("../engine/src/test/resources/parity")
    // Debug builds carry the fixtures too, for the in-process GPU self-test broadcast (never in release).
    sourceSets.getByName("debug").assets.directories.add("../engine/src/test/resources/parity")
}

kotlin { jvmToolchain(17) }

dependencies {
    implementation(project(":engine"))
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.foundation)
    implementation(libs.compose.material3)
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.androidx.test.ext)
    androidTestImplementation(libs.junit)
    androidTestImplementation(libs.kotlinx.serialization.json)
    debugImplementation(libs.kotlinx.serialization.json)
}

plugins {
    id("com.eignex.kmp")
    kotlin("plugin.serialization")
}

eignexBuild { jvmToolchain.set(25) }

eignexPublish {
    description.set("Streaming bandits and history-based Bayesian optimization over constrained decision spaces.")
    githubRepo.set("Eignex/combo")
}

repositories {
    maven("https://central.sonatype.com/repository/maven-snapshots/") {
        mavenContent { snapshotsOnly() }
    }
}

// Record existing findings from Kbuild's newer documentation and style checks.
detekt {
    baseline.set(file("detekt-baseline.xml"))
}

tasks.withType<Test>().configureEach {
    workingDir(rootDir)
    jvmArgs("--enable-native-access=ALL-UNNAMED", "--add-modules=jdk.incubator.vector")
}

val klausePin = "0.0.1-ci.50661096406.1-20261220.180952-1"
val kumulantPin = "0.3.4-ci.50669543317.1-20261220.192743-1"
val koblasPin = "0.1.1-ci.50547083846.1-20261219.222040-1"
val skemaPin = "0.4.1-20261215.102552-4"
val utilPin = "0.0.1-ci.50544410255.1-20261219.215402-1"
val kpermutePin = "1.3.1-20261215.102541-9"

// Match Klause's default test targets; releases include both ARM64 compute hosts.
val fullTargets = providers.gradleProperty("targets.full").isPresent

@OptIn(org.jetbrains.kotlin.gradle.dsl.abi.ExperimentalAbiValidation::class)
kotlin {
    // Conditional target sets need matching ABI references in both build modes.
    abiValidation {
        referenceDumpDir.set(layout.projectDirectory.dir(if (fullTargets) "api-full" else "api"))
    }
    applyDefaultHierarchyTemplate()
    compilerOptions {
        freeCompilerArgs.add("-Xexpect-actual-classes")
    }
    jvm()
    linuxX64()
    if (fullTargets) {
        linuxArm64()
        macosArm64()
    }

    sourceSets {
        commonMain.dependencies {
            api("com.eignex:klause:$klausePin") {
                version { strictly(klausePin) }
                exclude(group = "com.eignex", module = "kumulant")
                exclude(group = "com.eignex", module = "koblas")
                exclude(group = "com.eignex", module = "skema")
            }
            api("com.eignex:kumulant:$kumulantPin") {
                version { strictly(kumulantPin) }
                exclude(group = "com.eignex", module = "koblas")
                exclude(group = "com.eignex", module = "skema")
            }
            api("com.eignex:koblas:$koblasPin") {
                version { strictly(koblasPin) }
            }
            api("com.eignex:skema:$skemaPin") {
                version { strictly(skemaPin) }
            }
            compileOnly("org.jetbrains.kotlinx:kotlinx-serialization-core:1.12.0")
            api("org.jetbrains.kotlinx:kotlinx-serialization-json:1.12.0")
        }
        commonTest.dependencies {
            implementation(kotlin("test"))
            implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.12.0")
            implementation("org.jetbrains.kotlinx:kotlinx-serialization-cbor:1.12.0")
        }
    }
}

// A timestamped KMP root redirects to mutable platform snapshots. Export constraints so
// downstream consumers use the same numerical binaries as this build.
dependencies {
    constraints {
        val pins = mapOf(
            "klause" to klausePin,
            "kumulant" to kumulantPin,
            "koblas" to koblasPin,
            "skema" to skemaPin,
            "util" to utilPin,
            "kpermute" to kpermutePin,
        )
        for ((library, pinned) in pins) {
            for (platform in listOf("", "jvm", "linuxx64", "linuxarm64", "macosarm64")) {
                val module = if (platform.isEmpty()) library else "$library-$platform"
                add("commonMainApi", "com.eignex:$module:$pinned") {
                    version { strictly(pinned) }
                }
            }
        }
    }
}

dokka {
    dokkaSourceSets.configureEach {
        sourceLink {
            localDirectory.set(projectDir.resolve("src"))
            val sub = projectDir.relativeTo(rootDir).invariantSeparatorsPath
            val prefix = if (sub.isEmpty()) "src" else "$sub/src"
            remoteUrl("https://github.com/Eignex/${rootProject.name}/blob/main/$prefix")
            remoteLineSuffix.set("#L")
        }
    }
}

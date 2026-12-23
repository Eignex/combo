plugins {
    id("com.eignex.kmp")
    kotlin("plugin.serialization")
}

eignexBuild { jvmToolchain.set(25) }

eignexPublish {
    // Kotlin omits the root KMP publication on Linux ARM64. Keep JVM benchmarks buildable there.
    if (System.getProperty("os.name").startsWith("Linux") && System.getProperty("os.arch") in setOf("aarch64", "arm64")) {
        publish.set(false)
    }
    description.set("Streaming bandits and history-based Bayesian optimization over constrained decision spaces.")
    githubRepo.set("Eignex/combo")
    dokkaSourceLinkRef.set("main")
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

val klausePin = "0.0.1-ci.51118310283.1-20261222.170727-1"
val kumulantPin = "0.3.4-ci.50798346679.1-20261221.121605-1"
val koblasPin = "0.1.1-ci.50914168608.1-20261221.222653-1"
val skemaPin = "0.4.1-ci.50741204791.1-20261221.061428-1"
val utilPin = "0.0.1-ci.51061822401.1-20261222.125446-1"
val kpermutePin = "1.3.1-ci.50740500129.1-20261221.061009-1"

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
            api("com.eignex:util:$utilPin") {
                version { strictly(utilPin) }
            }
            implementation("com.eignex:koblas:$koblasPin") {
                version { strictly(koblasPin) }
            }
            api("com.eignex:skema:$skemaPin") {
                version { strictly(skemaPin) }
            }
            api("org.jetbrains.kotlinx:kotlinx-serialization-core:1.13.0")
            implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
        }
        commonTest.dependencies {
            implementation(kotlin("test"))
            implementation("org.jetbrains.kotlinx:kotlinx-serialization-cbor:1.13.0")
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

tasks.register<JavaExec>("benchmarkCovariance") {
    group = "benchmark"
    description = "Compare direct GP kernel construction with Koblas Gram products on identical points."
    val tests = kotlin.targets.getByName("jvm").compilations.getByName("test")
    classpath(tests.output.allOutputs, tests.runtimeDependencyFiles)
    mainClass.set("com.eignex.combo.bo.model.CovarianceBenchmark")
    javaLauncher.set(javaToolchains.launcherFor { languageVersion.set(JavaLanguageVersion.of(25)) })
    jvmArgs("--enable-native-access=ALL-UNNAMED", "--add-modules=jdk.incubator.vector", "-Xbatch", "-XX:ActiveProcessorCount=1")
}

// Compile historical comparison arms against internal helpers without shipping them in Combo.
val jvmCompilations = kotlin.targets.getByName("jvm").compilations
val searchReference = jvmCompilations.create("searchReference") {
    associateWith(jvmCompilations.getByName("main"))
    defaultSourceSet.kotlin.srcDir(rootProject.file("combo-bench/src/reference/kotlin"))
}
val searchReferenceJar = tasks.register<Jar>("searchReferenceJar") {
    archiveClassifier.set("search-reference")
    from(searchReference.output.allOutputs)
}
val searchReferenceElements = configurations.create("searchReferenceElements") {
    isCanBeResolved = false
    isCanBeConsumed = true
}
artifacts.add(searchReferenceElements.name, searchReferenceJar)

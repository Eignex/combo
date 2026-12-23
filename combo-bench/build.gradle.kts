import java.net.URI
import java.security.MessageDigest

plugins {
    kotlin("jvm")
    application
}

repositories {
    mavenCentral()
    maven("https://central.sonatype.com/repository/maven-snapshots/") {
        mavenContent { snapshotsOnly() }
    }
    exclusiveContent {
        forRepository {
            ivy {
                name = "labBenchReleases"
                url = uri(providers.gradleProperty("labBenchRepository")
                    .getOrElse("https://github.com/Eignex/eignex-lab/releases/download"))
                patternLayout { artifact("lab-bench-v[revision]/[artifact]-[revision](-[classifier]).[ext]") }
                metadataSources { gradleMetadata() }
            }
        }
        filter { includeModule("com.eignex", "lab-bench") }
    }
}

kotlin { jvmToolchain(25) }

dependencies {
    implementation(project(":combo"))
    implementation(project(path = ":combo", configuration = "searchReferenceElements"))
    // Combo exports the platform pins for its numerical dependencies.
    implementation("com.eignex:koblas")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
    implementation("com.eignex:lab-bench:${providers.gradleProperty("labBenchVersion").getOrElse("0.1.1")}")
    testImplementation(kotlin("test-junit5"))
    testRuntimeOnly("org.junit.platform:junit-platform-launcher:6.1.3")
}

val numericalJvmArgs = listOf("--enable-native-access=ALL-UNNAMED", "--add-modules=jdk.incubator.vector")

application {
    mainClass.set("com.eignex.combo.bench.LabAdapterKt")
    applicationDefaultJvmArgs = listOf("-Xmx1g") + numericalJvmArgs
}

tasks.test {
    useJUnitPlatform()
    jvmArgs(numericalJvmArgs)
}

tasks.register<Exec>("smoke") {
    val benchJava = javaToolchains.launcherFor { languageVersion.set(JavaLanguageVersion.of(25)) }
    group = "verification"
    description = "Check paired requests and run a small case through the installed Lab adapter."
    dependsOn("installDist")
    commandLine("bash", "smoke.sh")
    doFirst { environment("JAVA_HOME", benchJava.get().metadata.installationPath.asFile) }
}

// Historical measurements are inputs to a frozen-history audit, never checked-in result archives.
tasks.register("prepareDiagnosticFixtures") {
    val destination = layout.buildDirectory.file("fixtures/gp-fitting-validation.csv.gz")
    val expected = "e51cc99f441a616c1f24272555026ec93383e6aef1fef118fde6c2bf28e29d09"
    outputs.file(destination)
    doLast {
        val file = destination.get().asFile
        fun digest(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it) }
        if (file.isFile && digest(file.readBytes()) == expected) return@doLast
        val url = URI("https://raw.githubusercontent.com/Eignex/combo/" +
            "3b1b1316c962ea0fd2593482f0ceb79b9aad1fac/benchmarks/gp-fitting/validation-traces.csv.gz").toURL()
        val bytes = url.openConnection().apply { connectTimeout = 30_000; readTimeout = 60_000 }.getInputStream().use { it.readBytes() }
        require(digest(bytes) == expected) { "Historical fixture checksum mismatch" }
        file.parentFile.mkdirs()
        file.writeBytes(bytes)
    }
}

// This experiment needs the real-valued search API from Klause's local development build.
if (providers.gradleProperty("klause.local").isPresent) {
    val klauseBox = sourceSets.create("klauseBox")
    val packed = providers.gradleProperty("klause.packed").isPresent
    if (packed) kotlin.sourceSets.named("klauseBox") { kotlin.srcDir("src/klausePacked/kotlin") }
    configurations[klauseBox.implementationConfigurationName].extendsFrom(configurations.implementation.get())
    tasks.register<JavaExec>("replayKlauseBox") {
        group = "benchmark"
        description = "Compare Klause CBLS and Combo search on identical unit-box scores."
        classpath(klauseBox.runtimeClasspath, tasks.processResources)
        mainClass.set("com.eignex.combo.bench." + if (packed) "PackedReplay" else "BoxReplayKt")
        javaLauncher.set(javaToolchains.launcherFor { languageVersion.set(JavaLanguageVersion.of(25)) })
        jvmArgs(numericalJvmArgs + listOf("-Xmx1g", "-Xbatch", "-XX:CompileThresholdScaling=0.1", "-XX:ActiveProcessorCount=1"))
    }
}

tasks.register<Exec>("prepareVizier") {
    description = "Package the Linux x86-64 CPU reference for mixed BO lab runs"
    dependsOn("installDist")
    inputs.files("search/prepare-vizier.sh", "search/vizier-linux.lock", "search/categorical.py", "search/vizier_loop.py", "search/yahpo.py")
    val wheel = layout.buildDirectory.file("vizier/uv.zip")
    outputs.file(layout.buildDirectory.file("vizier/runtime.tar.gz"))
    doFirst {
        val target = wheel.get().asFile
        target.parentFile.mkdirs()
        URI("https://files.pythonhosted.org/packages/3a/ad/3c2a81d66d1839063662e5b6c0002ec31f8ee987dbc5295747627ca6160a/uv-0.13.5-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl").toURL().openStream().use { src ->
            target.outputStream().use { dest -> src.copyTo(dest) }
        }
    }
    commandLine("bash", "search/prepare-vizier.sh")
}

tasks.register("prepareRefinement") {
    description = "Fetch the pinned YAHPO Gym 1.0.2 rbv2 models for mixed BO comparisons"
    dependsOn("prepareVizier")
    val manifest = layout.projectDirectory.file("search/yahpo.sha256")
    val directory = layout.buildDirectory.dir("yahpo")
    inputs.file(manifest)
    outputs.dir(directory)
    doLast {
        val revision = "e1a472a061fec6df2e090b3c72fe560d858c2062"
        for (line in manifest.asFile.readLines()) {
            val (digest, name) = line.split("  ")
            val target = directory.get().file(name).asFile
            target.parentFile.mkdirs()
            URI("https://raw.githubusercontent.com/slds-lmu/yahpo_data/$revision/$name").toURL().openStream().use { src ->
                target.outputStream().use { dest -> src.copyTo(dest) }
            }
            val actual = MessageDigest.getInstance("SHA-256").digest(target.readBytes()).joinToString("") { "%02x".format(it) }
            check(actual == digest) { "YAHPO checksum mismatch for $name" }
        }
    }
}

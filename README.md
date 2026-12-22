<p align="center">
  <a href="https://eignex.com/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Eignex/.github/refs/heads/main/profile/banner-white.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Eignex/.github/refs/heads/main/profile/banner.svg">
      <img alt="Eignex" src="https://raw.githubusercontent.com/Eignex/.github/refs/heads/main/profile/banner.svg" style="max-width: 100%; width: 22em;">
    </picture>
  </a>
</p>

# Combo

Combo is a Kotlin Multiplatform library for learning which decisions to make
under constraints. Define the choices, the context you know at decision time,
and the rules every choice must satisfy. Combo proposes feasible decisions and
learns from the outcomes you report.

- **Contextual bandits** update a linear model or an online forest as rewards arrive.
- **Bayesian optimization** uses the history of expensive experiments to choose
  what to try next, with support for noise and parallel evaluations.

Both use the same decision space. [Klause](https://github.com/Eignex/klause)
handles feasibility and [Kumulant](https://github.com/Eignex/kumulant) supplies
streaming models and statistics.

## Quick start

[Add Combo to your Kotlin project](docs/guide.md#setup). This example tunes a
worker pool. It must have at least one worker per unit of load. Extra workers
can reduce latency, but too many add overhead.

```kotlin
import com.eignex.combo.bandit.dt.RandomForestBandit
import com.eignex.combo.decisions.DecisionSpace
import com.eignex.combo.decisions.context
import com.eignex.klause.schema.ge

class WorkerPool : DecisionSpace() {
    val workers by intVar(1, 8)
    val load by contextInt(1, 8)
    val capacity by constraint { workers ge load }
}

fun main() {
    val pool = WorkerPool()
    val space = pool.compileSpace()
    val bandit = RandomForestBandit.build(space, randomSeed = 42)
    val given = context { set(pool.load, 3) }

    repeat(200) {
        val choice = bandit.chooseOrThrow(given)
        val workers = space.coordinates.decode(pool.workers, choice.sample)
        check(workers >= 3)
        val latencyMs = 120.0 / workers + 4.0 * workers
        bandit.update(choice, given, reward = -latencyMs)
    }

    val best = bandit.optimalOrThrow(given)
    println(space.coordinates.decode(pool.workers, best.sample))
}
```

Replace the simulated latency with a measurement from your service. The bandit
maximizes reward, so lower latency earns a higher reward. Each choice respects
the capacity constraint, even during exploration. The final recommendation uses
the learned model and can change as more measurements arrive.

## Learn more

- [Kotlin library guide](docs/guide.md) covers setup, decision spaces, learner selection and checkpoints.
- [Benchmarks](combo-bench/README.md) compare Bayesian optimizers and contextual bandits on synthetic workloads.
- [Eignex HTTP API](https://github.com/Eignex/eignex/blob/main/docs/api.md) provides a separate server for applications that use HTTP.

Combo targets the JVM, Linux x64, Linux ARM64 and macOS ARM64.

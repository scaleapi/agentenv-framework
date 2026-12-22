pluginManagement {
    repositories {
        google()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "agentenv-android"
include(":helper", ":latency")
project(":helper").projectDir = file("../../src/agent_env/drivers/envs/android/helper")
project(":latency").projectDir =
    file("../../packages/agentenv-protocol/src/agentenv_protocol/computer/bench/fixtures/android/latency")

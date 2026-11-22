// swift-tools-version: 6.0
import PackageDescription

// Зависимостей от сторонних пакетов нет намеренно: нативный рантайм собирается без сети.
// Используйте `make build` / `make test` из корня репозитория (подставляет Xcode DEVELOPER_DIR
// и локальный scratch-path на APFS SSD).

let package = Package(
    name: "Fovea",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "FoveaCore", targets: ["FoveaCore"]),
        .library(name: "FoveaGeometry", targets: ["FoveaGeometry"]),
        .library(name: "FoveaCapture", targets: ["FoveaCapture"]),
        .library(name: "FoveaVision", targets: ["FoveaVision"]),
        .library(name: "FoveaCalibration", targets: ["FoveaCalibration"]),
        .library(name: "FoveaFilter", targets: ["FoveaFilter"]),
        .library(name: "FoveaControl", targets: ["FoveaControl"]),
        .library(name: "FoveaIPC", targets: ["FoveaIPC"]),
        .library(name: "FoveaTestKit", targets: ["FoveaTestKit"]),
        .library(name: "FoveaEngine", targets: ["FoveaEngine"]),
        .executable(name: "foveacli", targets: ["foveacli"]),
        .executable(name: "FoveaApp", targets: ["FoveaApp"]),
    ],
    targets: [
        .target(name: "FoveaCore"),
        .target(name: "FoveaGeometry", dependencies: ["FoveaCore"]),
        .target(name: "FoveaCapture", dependencies: ["FoveaCore", "FoveaGeometry"]),
        .target(name: "FoveaVision", dependencies: ["FoveaCore", "FoveaGeometry"]),
        .target(name: "FoveaCalibration", dependencies: ["FoveaCore", "FoveaGeometry"]),
        .target(name: "FoveaFilter", dependencies: ["FoveaCore"]),
        .target(name: "FoveaControl", dependencies: ["FoveaCore"]),
        .target(name: "FoveaIPC", dependencies: ["FoveaCore", "FoveaGeometry"]),
        .target(name: "FoveaTestKit", dependencies: ["FoveaCore", "FoveaGeometry", "FoveaControl"]),
        .target(
            name: "FoveaEngine",
            dependencies: [
                "FoveaCore", "FoveaGeometry", "FoveaCapture", "FoveaVision",
                "FoveaCalibration", "FoveaFilter", "FoveaControl", "FoveaIPC", "FoveaTestKit"
            ]
        ),

        .executableTarget(
            name: "foveacli",
            dependencies: [
                "FoveaCore", "FoveaGeometry", "FoveaCapture",
                "FoveaVision", "FoveaCalibration", "FoveaFilter",
                "FoveaControl", "FoveaIPC", "FoveaTestKit", "FoveaEngine"
            ]
        ),

        .executableTarget(
            name: "FoveaApp",
            dependencies: [
                "FoveaCore", "FoveaGeometry", "FoveaCapture",
                "FoveaVision", "FoveaCalibration", "FoveaFilter",
                "FoveaControl", "FoveaIPC", "FoveaEngine"
            ]
        ),

        .testTarget(
            name: "FoveaTests",
            dependencies: [
                "FoveaCore", "FoveaGeometry", "FoveaCapture",
                "FoveaVision", "FoveaCalibration", "FoveaFilter",
                "FoveaControl", "FoveaIPC", "FoveaTestKit", "FoveaEngine"
            ]
        ),
    ]
)

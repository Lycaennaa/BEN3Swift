// swift-tools-version: 5.9
import PackageDescription

let arm64Only: [SwiftSetting] = [.unsafeFlags(["-target", "arm64-apple-macosx14.0"])]

let package = Package(
    name: "BEN3Native",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "BEN3Kit", targets: ["BEN3Kit"]),
        .executable(name: "ben3-native", targets: ["BEN3Native"])
    ],
    targets: [
        .target(name: "BEN3Kit", swiftSettings: arm64Only),
        .executableTarget(
            name: "BEN3Native",
            dependencies: ["BEN3Kit"],
            swiftSettings: arm64Only
        ),
        .testTarget(
            name: "BEN3NativeTests",
            dependencies: ["BEN3Kit"],
            swiftSettings: arm64Only
        )
    ]
)

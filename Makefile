# Fovea — сборка и проверки.
#
# Полный Xcode обязателен: swift-testing и Core ML tooling (coremlcompiler) живут в нём,
# а не в Command Line Tools. Если `xcode-select -p` указывает на CLT, Makefile сам
# подставит DEVELOPER_DIR — глобально это чинится один раз:
#     sudo xcode-select -s /Applications/Xcode.app/Contents/Developer

XCODE_DIR := /Applications/Xcode.app/Contents/Developer
ifneq ($(wildcard $(XCODE_DIR)),)
export DEVELOPER_DIR := $(XCODE_DIR)
endif

PKG := --package-path Fovea
# Kraken Disk (mounted virtual/external volume) fails atomic renames in SwiftPM index store.
# Store build artifacts on local APFS SSD for reliable, fast builds.
SCRATCH := --scratch-path $(HOME)/Library/Caches/fovea-build
BUILD_DIR := $(HOME)/Library/Caches/fovea-build

.PHONY: all build release test probe capture bench clean toolchain app

all: build test

build:
	swift build $(PKG) $(SCRATCH)

release:
	swift build $(PKG) $(SCRATCH) -c release

test:
	swift test $(PKG) $(SCRATCH)

probe:
	swift run $(PKG) $(SCRATCH) foveacli probe

capture:
	swift run $(PKG) $(SCRATCH) foveacli capture --seconds 6

bench:
	swift run $(PKG) $(SCRATCH) -c release foveacli bench

app:
	./scripts/build-app.sh release

clean:
	rm -rf Fovea/.build $(BUILD_DIR) build/Fovea.app

toolchain:
	@echo "DEVELOPER_DIR = $(DEVELOPER_DIR)"
	@swift --version
	@xcrun --find coremlcompiler || echo "coremlcompiler не найден"

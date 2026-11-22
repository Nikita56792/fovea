#!/usr/bin/env bash
set -euo pipefail

# Build a self-contained native macOS Fovea.app bundle without requiring an Xcode project file.
ROOT_DIR="$(cd -- "$(dirname -- "$0")/.." && pwd)"
XCODE_DIR="/Applications/Xcode.app/Contents/Developer"
if [[ -d "$XCODE_DIR" ]]; then
    export DEVELOPER_DIR="$XCODE_DIR"
fi

CONFIG="${1:-release}"
SCRATCH_DIR="${HOME}/Library/Caches/fovea-build"
APP_OUT="${ROOT_DIR}/build/Fovea.app"
CONTENTS="${APP_OUT}/Contents"
MACOS_DIR="${CONTENTS}/MacOS"
RES_DIR="${CONTENTS}/Resources"
MODELS_RES="${RES_DIR}/models"

echo "==> Building FoveaApp & foveacli (${CONFIG}) using scratch path ${SCRATCH_DIR}..."
swift build --package-path "${ROOT_DIR}/Fovea" --scratch-path "${SCRATCH_DIR}" -c "${CONFIG}" --product FoveaApp
swift build --package-path "${ROOT_DIR}/Fovea" --scratch-path "${SCRATCH_DIR}" -c "${CONFIG}" --product foveacli

BIN_DIR="$(swift build --package-path "${ROOT_DIR}/Fovea" --scratch-path "${SCRATCH_DIR}" -c "${CONFIG}" --show-bin-path)"

echo "==> Assembling ${APP_OUT}..."
rm -rf "${APP_OUT}"
mkdir -p "${MACOS_DIR}" "${RES_DIR}" "${MODELS_RES}"

cp "${BIN_DIR}/FoveaApp" "${MACOS_DIR}/Fovea"
cp "${BIN_DIR}/foveacli" "${MACOS_DIR}/foveacli"
chmod +x "${MACOS_DIR}/Fovea" "${MACOS_DIR}/foveacli"

# Bundle Core ML models and manifest if present
if [[ -f "${ROOT_DIR}/models/manifest.json" ]]; then
    cp "${ROOT_DIR}/models/manifest.json" "${MODELS_RES}/manifest.json"
fi
for pkg in "${ROOT_DIR}/models"/*.mlpackage; do
    if [[ -d "$pkg" ]]; then
        echo "    Bundling model: $(basename "$pkg")"
        cp -R "$pkg" "${MODELS_RES}/"
    fi
done

cat > "${CONTENTS}/Info.plist" << 'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>Fovea</string>
    <key>CFBundleIdentifier</key>
    <string>dev.fovea.Fovea</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Fovea</string>
    <key>CFBundleDisplayName</key>
    <string>Fovea Eye Tracker</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSCameraUsageDescription</key>
    <string>Fovea uses the camera locally on your Mac to track eye gaze and intentional eyelid gestures at high speed. Video never leaves your device.</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>Fovea uses Accessibility and media key events to perform intentional gaze clicks and media playback control.</string>
</dict>
</plist>
PLIST

ENTITLEMENTS="${ROOT_DIR}/scripts/Fovea.entitlements"
cat > "${ENTITLEMENTS}" << 'ENT'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.device.camera</key>
    <true/>
    <key>com.apple.security.cs.allow-unsigned-executable-memory</key>
    <true/>
</dict>
</plist>
ENT

SIGN_IDENTITY="${FOVEA_SIGN_IDENTITY:--}"
echo "==> Signing ${APP_OUT} with identity '${SIGN_IDENTITY}'..."
codesign --force --deep --entitlements "${ENTITLEMENTS}" --sign "${SIGN_IDENTITY}" "${APP_OUT}"
codesign --verify --deep --strict "${APP_OUT}"

echo "==> Done: ${APP_OUT}"

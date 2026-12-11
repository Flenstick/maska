#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
sdk="${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}"
tools="$sdk/build-tools/36.0.0"
platform="$sdk/platforms/android-36/android.jar"
keystore="${ANDROID_KEYSTORE:-$HOME/.android/debug.keystore}"
output="${1:-$PWD/../Maska-Remote.apk}"
build="$(mktemp -d "${TMPDIR:-/tmp}/maska-remote.XXXXXX")"
trap 'rm -r -- "$build"' EXIT
mkdir "$build/classes" "$build/dex"
"$tools/aapt2" compile --dir res -o "$build/resources.zip"
"$tools/aapt2" link -I "$platform" --manifest AndroidManifest.xml -o "$build/base.apk" "$build/resources.zip"
javac --release 8 -classpath "$platform" -d "$build/classes" MainActivity.java
"$tools/d8" --min-api 26 --lib "$platform" --output "$build/dex" "$build/classes"/net/flen/maskaremote/*.class
(cd "$build/dex" && zip -q "$build/base.apk" classes.dex)
"$tools/zipalign" -f 4 "$build/base.apk" "$build/aligned.apk"
"$tools/apksigner" sign --ks "$keystore" --ks-pass pass:android --out "$output" "$build/aligned.apk"
"$tools/apksigner" verify --verbose "$output"
echo "APK built: $output"

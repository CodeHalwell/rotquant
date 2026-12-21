#!/bin/bash
# Build a local Finder app backed by this checkout and its uv environment.
set -euo pipefail

usage() {
    echo "Usage: $0 [--no-sign] [ICON.png|ICON.icns]"
}

app_dir=$(cd "$(dirname "$0")" && pwd -P)
root=$(dirname "$app_dir")
icon=
sign=yes
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --no-sign) sign=no ;;
        -*) usage >&2; exit 2 ;;
        *)
            if [[ -n "$icon" ]]; then usage >&2; exit 2; fi
            icon=$arg
            ;;
    esac
done
icon=${icon:-"$app_dir/assets/05-bitshift.png"}
if [[ $(uname -s) != Darwin || ! -f "$icon" ]]; then
    echo "Packaging requires macOS and a readable icon file ($icon)." >&2
    exit 1
fi

# Finder doesn't read interactive shell profiles. Preserve the actual uv
# installation directory and common macOS tool locations without sourcing a shell.
export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin"
uv_path=$(type -P uv) || { echo "Install uv before packaging." >&2; exit 1; }
finder_path="$(dirname "$uv_path"):$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

dist="$app_dir/dist"
destination="$dist/RotQuant.app"
mkdir -p "$dist"
stage=$(mktemp -d "$dist/.package.XXXXXXXX")
cleanup() {
    if [[ -d "$stage/previous.app" && ! -e "$destination" ]]; then
        mv "$stage/previous.app" "$destination"
    fi
    rm -rf "$stage"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
bundle="$stage/RotQuant.app"
contents="$bundle/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources"

icns="$contents/Resources/RotQuant.icns"
runtime_icon="$contents/Resources/RotQuant.png"
case "$icon" in
    *.icns|*.ICNS)
        cp "$icon" "$icns"
        sips -s format png -z 512 512 "$icns" --out "$runtime_icon" >/dev/null
        ;;
    *)
        iconset="$stage/RotQuant.iconset"
        mkdir "$iconset"
        xcrun swift "$app_dir/mac-icon.swift" "$icon" "$iconset"
        iconutil -c icns -o "$icns" "$iconset"
        cp "$iconset/icon_512x512.png" "$runtime_icon"
        ;;
esac

binary=rotquant-studio
cargo build --release --locked --manifest-path "$app_dir/Cargo.toml" \
    --bin "$binary" --target-dir "$app_dir/target"
install -m 755 "$app_dir/target/release/$binary" "$contents/MacOS/$binary"

version=$(awk -F'"' '/^version *=/ {print $2; exit}' "$app_dir/Cargo.toml")
plist="$contents/Info.plist"
plutil -create xml1 "$plist"
plutil -insert CFBundleIdentifier -string com.codehalwell.rotquant-studio "$plist"
plutil -insert CFBundleName -string RotQuant "$plist"
plutil -insert CFBundleExecutable -string "$binary" "$plist"
plutil -insert CFBundleIconFile -string RotQuant.icns "$plist"
plutil -insert CFBundlePackageType -string APPL "$plist"
plutil -insert CFBundleInfoDictionaryVersion -string 6.0 "$plist"
plutil -insert CFBundleShortVersionString -string "$version" "$plist"
plutil -insert CFBundleVersion -string "$version" "$plist"
plutil -insert NSHighResolutionCapable -bool YES "$plist"
plutil -insert LSEnvironment -dictionary "$plist"
plutil -insert LSEnvironment.ROTQUANT_ROOT -string "$root" "$plist"
plutil -insert LSEnvironment.PATH -string "$finder_path" "$plist"
plutil -lint "$plist"
if [[ "$sign" == yes ]]; then
    codesign --force --sign - "$bundle"
    codesign --verify --strict "$bundle"
fi

# Leave a previous build in place until conversion, build and signing all succeed.
if [[ -e "$destination" ]]; then
    mv "$destination" "$stage/previous.app"
fi
mv "$bundle" "$destination"
echo "$destination"

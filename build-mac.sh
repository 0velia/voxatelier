#!/bin/sh
# Builds voxatelier for a Mac with Apple silicon, using its GPU (Metal), and
# puts voxatelier.app in the folder above this one. Models and data are read
# from that folder too (models/, voxatelier-data/ or an older voicestudio-data/), and never from elsewhere.
#   ./build-mac.sh          makes voxatelier.app
#   ./build-mac.sh next     makes voxatelier-next.app, to try beside it
#   ./build-mac.sh share    makes target/share/voxatelier.app for other people:
#                           it knows nothing of this computer's folders
#   ./build-mac.sh dmg      the same, as an installer in target/dmg (or in
#                           $RELEASE_DIR), with its SHA-256 beside it
set -e
cd "$(dirname "$0")"
SHARE=; case "$1" in share | dmg) SHARE=1 ;; esac
NAME=$(sed -n 's/^pub const NAME: &str = "\(.*\)";/\1/p' crates/vs-app/src/brand.rs)
case "$1" in
  next) APP=$NAME-next ID=local.$NAME.next ;;
  share | dmg | "") APP=$NAME ID=local.$NAME ;;
  *) echo "Use: $0 [next|share|dmg]" >&2; exit 1 ;;
esac
HOME_DIR="$(cd .. && pwd -P)"
[ -f ../toolchain/env.sh ] && . ../toolchain/env.sh
# leave this computer's folder names out of the program
# candle's Metal code uses MTLResidencySet, which is new in macOS 15
export MACOSX_DEPLOYMENT_TARGET=15.0
export RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo --remap-path-prefix=$PWD=$NAME"
cargo build --release --locked -p vs-app --features metal
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
NEW="target/bundle/$APP.app"
rm -rf target/bundle
mkdir -p "$NEW/Contents/MacOS" "$NEW/Contents/Resources" target/bundle/icon.iconset
for s in 16 32 128 256 512; do
  sips -z $s $s crates/vs-app/assets/icon.png --out target/bundle/icon.iconset/icon_${s}x$s.png >/dev/null
  sips -z $((s * 2)) $((s * 2)) crates/vs-app/assets/icon.png --out target/bundle/icon.iconset/icon_${s}x$s@2x.png >/dev/null
done
iconutil -c icns -o "$NEW/Contents/Resources/icon.icns" target/bundle/icon.iconset
cp LICENSE NOTICE.md LICENSE-omnivoice.cpp-MIT crates/vs-app/assets/Inter-LICENSE.txt "$NEW/Contents/Resources/"
chmod -R a+rX "$NEW"
if [ "$SHARE" ]; then
  LOCAL=
else
  # data from before the app was renamed stays where it is
  DATA="$HOME_DIR/$NAME-data"
  [ -d "$HOME_DIR/voicestudio-data" ] && [ ! -d "$DATA" ] && DATA="$HOME_DIR/voicestudio-data"
  mkdir -p "$DATA"
  LOCAL="<key>LSEnvironment</key><dict>
    <key>VSRS_HOME</key><string>$HOME_DIR</string>
    <key>VSRS_DATA_DIR</key><string>$DATA</string>
    <key>VSRS_MODELS_DIR</key><string>$HOME_DIR/models</string>
  </dict>"
fi
cp "${CARGO_TARGET_DIR:-target}/release/$NAME" "$NEW/Contents/MacOS/$NAME"
cat > "$NEW/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>$APP</string>
  <key>CFBundleDisplayName</key><string>$APP</string>
  <key>CFBundleIdentifier</key><string>$ID</string>
  <key>CFBundleExecutable</key><string>$NAME</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>$MACOSX_DEPLOYMENT_TARGET</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>$NAME records your voice when you make a new voice from the microphone.</string>
  <key>NSRemovableVolumesUsageDescription</key><string>$NAME keeps its models, voices and recordings on this drive.</string>
  $LOCAL
</dict></plist>
PLIST
plutil -lint "$NEW/Contents/Info.plist"
codesign --force --sign - "$NEW"
codesign --verify --deep --strict "$NEW"
if [ "$1" = share ]; then
  rm -rf target/share && mkdir -p target/share && mv "$NEW" target/share/
  echo "Done: $PWD/target/share/$APP.app"
  exit
fi
if [ "$1" = dmg ]; then
  STAGE=target/bundle/dmg
  OUT="${RELEASE_DIR:-target/dmg}"
  FILE="$NAME-$VERSION-mac-arm64.dmg"
  SOURCE=$(sed -n 's/^pub const SOURCE_URL.*= "\(.*\)";/\1/p' crates/vs-app/src/brand.rs)
  mkdir -p "$STAGE/Licences" "$OUT"
  mv "$NEW" "$STAGE/"
  ln -s /Applications "$STAGE/Applications"
  cp LICENSE "$STAGE/Licences/LICENSE.txt"
  cp NOTICE.md "$STAGE/Licences/NOTICE.txt"
  cp LICENSE-omnivoice.cpp-MIT "$STAGE/Licences/omnivoice.cpp-LICENSE.txt"
  cp tools/acestep_ref/LICENSE-ACE-Step "$STAGE/Licences/ACE-Step-LICENSE.txt"
  cp tools/moss_sfx_ref/LICENSE-MOSS-TTS "$STAGE/Licences/MOSS-TTS-LICENSE.txt"
  cp tools/voxcpm_ref/LICENSE-VoxCPM "$STAGE/Licences/VoxCPM-LICENSE.txt"
  cp crates/vs-app/assets/Inter-LICENSE.txt "$STAGE/Licences/"
  sed -e "s|@VERSION@|$VERSION|" -e "s|@SOURCE@|$SOURCE|" docs/read-me-first.txt > "$STAGE/Read me first.txt"
  chmod -R a+rX "$STAGE"
  hdiutil create -quiet -volname "$NAME" -srcfolder "$STAGE" -fs HFS+ -format UDZO -ov "$OUT/$FILE"
  hdiutil verify -quiet "$OUT/$FILE"
  (cd "$OUT" && shasum -a 256 "$FILE" | tee "$FILE.sha256")
  echo "Done: $OUT/$FILE"
  exit
fi
# keep the app this one replaces
if [ -d "$HOME_DIR/$APP.app" ]; then
  mkdir -p "$HOME_DIR/old-builds"
  mv "$HOME_DIR/$APP.app" "$HOME_DIR/old-builds/$APP-$(date -r "$HOME_DIR/$APP.app/Contents/MacOS/$NAME" +%Y-%m-%d-%H%M%S).app"
fi
mv "$NEW" "$HOME_DIR/$APP.app"
echo "Done: $HOME_DIR/$APP.app"

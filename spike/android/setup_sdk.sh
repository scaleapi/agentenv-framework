#!/usr/bin/env bash
# lay out the three pinned SDK pieces under /opt/android-sdk and write a Pixel 6 AVD by hand.
set -euo pipefail

SDK=/opt/android-sdk
AVD_HOME=/opt/android-home/avd
DL=/opt/a0a/downloads
BASE=https://dl.google.com/android/repository
mkdir -p "$SDK" "$AVD_HOME" "$DL" /opt/a0a/results

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends unzip zstd python3-venv socat \
  libpulse0 libgl1 libnss3 libxcomposite1 libxcursor1 libxi6 libxtst6 libasound2t64 \
  libxdamage1 libxrandr2 libdbus-1-3 libxkbfile1 libbsd0 \
  libpng16-16t64 libfontconfig1 libfreetype6 libx11-6 libx11-xcb1 libxext6 libxfixes3 libxrender1 \
  libxcb1 libxkbcommon0 libglib2.0-0t64 libegl1 libdrm2 libgbm1 libexpat1 zlib1g iproute2 >/dev/null

# name|url|size|sha1 (Google's manifest, stable channel)
PINS=(
  "platform-tools|$BASE/platform-tools_r37.0.3-linux.zip|9571024|e1579b288a7ae4e9bc28dedec6a154d78b3c04ed"
  "emulator|$BASE/emulator-linux_x64-16970787.zip|350068887|5f7314368fc6c05c937f6991bb4106214dc389e7"
  "sysimg|$BASE/sys-img/google_apis/x86_64-33_r17.zip|1707857511|2b96f5bd5c79bfe1cc645e70b3e630b5755d9711"
)
: > /opt/a0a/results/pins.tsv
for pin in "${PINS[@]}"; do
  IFS='|' read -r name url size sha1 <<<"$pin"
  file="$DL/$(basename "$url")"
  [ -f "$file" ] || curl -fsSL --retry 3 -o "$file" "$url"
  got_size=$(stat -c %s "$file")
  got_sha1=$(sha1sum "$file" | cut -d' ' -f1)
  [ "$got_size" = "$size" ] || { echo "FATAL $name size $got_size != $size" >&2; exit 1; }
  [ "$got_sha1" = "$sha1" ] || { echo "FATAL $name sha1 $got_sha1 != $sha1" >&2; exit 1; }
  printf '%s\t%s\t%s\t%s\n' "$name" "$(basename "$url")" "$size" "$(sha256sum "$file" | cut -d' ' -f1)" >> /opt/a0a/results/pins.tsv
done

rm -rf "$SDK/platform-tools" "$SDK/emulator" "$SDK/system-images"
unzip -q "$DL/platform-tools_r37.0.3-linux.zip" -d "$SDK"
unzip -q "$DL/emulator-linux_x64-16970787.zip" -d "$SDK"
mkdir -p "$SDK/system-images/android-33/google_apis"
unzip -q "$DL/x86_64-33_r17.zip" -d "$SDK/system-images/android-33/google_apis"

AVD="$AVD_HOME/device.avd"
mkdir -p "$AVD"
cat > "$AVD_HOME/device.ini" <<EOF
avd.ini.encoding=UTF-8
path=$AVD
path.rel=avd/device.avd
target=android-33
EOF
cat > "$AVD/config.ini" <<'EOF'
AvdId=device
PlayStore.enabled=false
abi.type=x86_64
avd.ini.displayname=device
hw.cpu.arch=x86_64
hw.device.manufacturer=Google
hw.device.name=pixel_6
hw.lcd.width=1080
hw.lcd.height=2400
hw.lcd.density=420
hw.keyboard=yes
hw.gpu.enabled=yes
hw.ramSize=4096
hw.audioInput=no
hw.audioOutput=no
disk.dataPartition.size=6G
image.sysdir.1=system-images/android-33/google_apis/x86_64/
tag.display=Google APIs
tag.id=google_apis
EOF

cat /opt/a0a/results/pins.tsv
missing=$(LD_LIBRARY_PATH="$SDK/emulator/lib64:$SDK/emulator/lib64/qt/lib" \
  ldd "$SDK/emulator/qemu/linux-x86_64/qemu-system-x86_64" 2>&1 | grep 'not found' || true)
[ -z "$missing" ] || { echo "FATAL missing libraries:"; echo "$missing"; exit 1; }
"$SDK/emulator/emulator" -version | head -1
"$SDK/platform-tools/adb" version | head -2

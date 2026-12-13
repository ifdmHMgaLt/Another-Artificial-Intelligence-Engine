#!/usr/bin/env bash
# AAIE Linux setup helper: detects the distro family and prints (or, with --install,
# runs) the package commands needed to build and run. It never installs a GPU driver
# or ROCm by itself — those require root, a reboot, and a distro support check first;
# the script prints the exact commands for that too.
#
# Usage:
#   scripts/setup_linux.sh              # print what to run
#   scripts/setup_linux.sh --install    # run package installs via sudo
#   scripts/setup_linux.sh --hip        # also print the ROCm/HIP install lines
set -euo pipefail

install=0
hip=0
for arg in "$@"; do
  case "$arg" in
    --install) install=1 ;;
    --hip) hip=1 ;;
    *) echo "unknown flag: $arg" >&2; exit 2 ;;
  esac
done

if [ -r /etc/os-release ]; then . /etc/os-release; fi
ID_LIKE="${ID_LIKE:-${ID:-}}"
echo "distro: ${PRETTY_NAME:-unknown} (ID_LIKE=$ID_LIKE)"

run() {
  if [ "$install" = 1 ]; then
    echo "+ $*"; sudo "$@"
  else
    echo "  $*"
  fi
}

case "$ID_LIKE" in
  *debian*|*ubuntu*)
    echo "Debian/Ubuntu family:"
    run apt-get update
    run apt-get install -y build-essential pkg-config curl rustc cargo
    if [ "$hip" = 1 ]; then
      cat <<'EOF'
  ROCm (GPU builds) — pick ONE of these, then re-run with HIP_PATH set:
  * AMDGPU install script (Ubuntu/Debian, recommended by AMD):
      wget https://repo.radeon.com/amdgpu-install/6.4/ubuntu24.04/amdgpu-install_6.4.60400-1_all.deb
      sudo apt install ./amdgpu-install_6.4.60400-1_all.deb
      sudo amdgpu-install --usecase=rocm --no-dkms
      sudo usermod -aG render,video "$USER"   # then log out/in
  * Or the distro repos if your release ships ROCm:  sudo apt install rocm-dev hipcc
  Build afterwards:
      HIP_PATH=/opt/rocm cargo build --release --features hip --bin aaie
EOF
    fi
    ;;
  *arch*)
    echo "Arch family:"
    run pacman -Syu --needed base-devel rustup
    echo "  rustup default stable"
    if [ "$hip" = 1 ]; then
      cat <<'EOF'
  ROCm (GPU builds) — Arch ships ROCm in the official repos:
      sudo pacman -S rocm-hip-runtime rocm-device-libs
      sudo usermod -aG render,video "$USER"   # then log out/in
  Build afterwards:
      HIP_PATH=/opt/rocm cargo build --release --features hip --bin aaie
EOF
    fi
    ;;
  *)
    echo "Unknown distro family. AAIE needs: cargo/rustc, a C++ toolchain, and (for GPU"
    echo "builds) ROCm with hipcc. Install those with your package manager, then:"
    echo "  cargo build --release --bin aaie"
    echo "  HIP_PATH=/opt/rocm cargo build --release --features hip --bin aaie"
    ;;
esac

echo "Done. Build check: cargo build --release --bin aaie && ./target/release/aaie info"

#!/usr/bin/env bash
# run_vta_pynq.sh
# Apache TVM v0.8.0 + VTA on a PYNQ-Z2, from a fresh Ubuntu 20.04 laptop to
# ResNet-18 inference on the FPGA, using the pre-built VTA bitstream.
# Run it on the laptop (host). The board is assumed to be on the same router
# as the laptop; the script finds its address by itself. Board steps run over SSH.
#
#   ./run_vta_pynq.sh            # EVERYTHING: asks once to confirm, then runs
#                                # all stages + your images (or double-click it)
#   ./run_vta_pynq.sh all        # every stage up to the ResNet-18 cat inference
#   ./run_vta_pynq.sh custom     # ResNet-18 on your own images (custom_images/)
#   ./run_vta_pynq.sh <stage>... # any stages, in the order given
#   ./run_vta_pynq.sh help       # this text
#
# Stages: host-deps host-tvm host-env sim board-setup board-rpc fpga custom
#         board-rpc-stop find-board

# Safety switches for the whole script:
#   -e          stop as soon as any command fails
#   -u          stop if the script uses a variable that was never set (catches typos)
#   -o pipefail in "a | b", count the pipe as failed if ANY part fails, not just
#               the last one (needed because test output is piped through "tee")
set -euo pipefail

# ---------------------------------------------------------------------------
# 1. Settings (override any of these from the environment)
# ---------------------------------------------------------------------------
# "${NAME:-default}" means: use $NAME if it is already set, otherwise use the
# default. So you can change a setting without editing this file, e.g.
#   JOBS=1 ./run_vta_pynq.sh host-tvm

# Folder this script lives in (so custom_images/ is found next to it no matter
# which folder you run it from), and the script's own full path.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"

# --- Laptop side ---
TVM_TAG="${TVM_TAG:-v0.8.0}"                # TVM release to download
TVM_REPO="${TVM_REPO:-https://github.com/apache/tvm}"
TVM_PATH="${TVM_PATH:-$HOME/tvm}"           # TVM source tree on the laptop
VENV="${VENV:-$HOME/tvmenv}"                # Python virtual environment
JOBS="${JOBS:-2}"                           # parallel make jobs on the laptop

# --- Board side ---
BOARD_IP="${BOARD_IP:-}"                    # empty = find the board on the network
BOARD_NAMES="${BOARD_NAMES:-pynq pynq.local}" # host names the PYNQ image announces
BOARD_USER="${BOARD_USER:-xilinx}"          # PYNQ image default user
# The board password is always asked for (hidden) when needed; it is never read
# from the environment, so it can't end up in shell history or be inherited by
# the programs this script starts.
unset BOARD_PASS; BOARD_PASS=""
BOARD_TVM="${BOARD_TVM:-/home/$BOARD_USER/tvm}"  # TVM source tree on the board
BOARD_JOBS="${BOARD_JOBS:-2}"               # parallel make jobs on the board
RPC_PORT="${RPC_PORT:-9091}"                # port the VTA RPC server listens on
JUPYTER_PORT=9090                           # every PYNQ image serves Jupyter here
BOARD_SCAN="${BOARD_SCAN:-1}"               # 0 = never scan the network (set BOARD_IP instead)
KEEP_RPC="${KEEP_RPC:-0}"                   # 1 = leave the RPC server running when done
SSH_KEY="${SSH_KEY:-$HOME/.ssh/vta_pynq_ed25519}"  # SSH key used only for the board

# --- Outputs and options ---
# Everything the script generates about YOUR setup (board address, board host
# key, paths, test logs) is kept in STATE_DIR in your home folder, OUTSIDE the
# repository, so it can never be committed to git or included if the repository
# folder is zipped.
STATE_DIR="${STATE_DIR:-$HOME/.vta_pynq}"
LOG_DIR="${LOG_DIR:-$STATE_DIR/logs}"       # one sub-folder of test logs per run goes here
BOARD_IP_FILE="$STATE_DIR/board_ip"         # last address the board was found at
BOARD_HOSTKEY_FILE="$STATE_DIR/board_hostkey"  # fingerprint of YOUR board (see find_board)
ENV_FILE="$STATE_DIR/vta_env.sh"            # environment file for manual runs
IMAGES_DIR="${IMAGES_DIR:-$SCRIPT_DIR/custom_images}"
FORCE="${FORCE:-0}"                         # 1 = rebuild even if outputs exist

# Values built from the settings above
PY="$VENV/bin/python3"                      # the tvmenv Python (no "activate" needed)
CFG_DIR="$TVM_PATH/3rdparty/vta-hw/config"  # where the VTA config .json files live

# SSH options for board commands. One shared connection (the "master") is
# opened in the background and later commands reuse it, which is faster and
# avoids logging in again for every command. ControlPath is where that shared
# connection's socket lives (in ~/.ssh, private to you).
SSH_OPTS=(-o "ControlPath=$HOME/.ssh/vta-%r@%h:%p" -o ConnectTimeout=10)

SUMMARY="$LOG_DIR/summary.txt"              # PASS/FAIL list of every run
RUN_DIR="$LOG_DIR/$(date +%Y%m%d-%H%M%S)"   # this run's logs (earlier runs are kept)
[ ! -e "$RUN_DIR" ] || RUN_DIR="$RUN_DIR-$$" # two runs in the same second get separate folders

# ---------------------------------------------------------------------------
# 2. Helpers (small functions used by the stages below)
# ---------------------------------------------------------------------------
# In bash, a function's arguments are $1, $2, ...; "$@" means all of them and
# "$*" means all of them joined into one string.

# say "text": print a cyan "==> text" heading. The \033[...m parts are
# terminal color codes.
say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

# die "text": print a red error message and stop the script.
# ">&2" sends the message to the error stream instead of normal output.
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# tilde PATH: the path with your home folder shown as "~", so your Linux user
# name doesn't appear on screen (e.g. in a screen recording of a run).
tilde() { printf '%s' "${1/#$HOME/\~}"; }

# need_cmd PROGRAM...: stop with a clear message if a program is missing.
need_cmd() {
  local c
  for c in "$@"; do
    command -v "$c" >/dev/null || die "'$c' is not installed. Run './run_vta_pynq.sh host-deps' (or the full run) first."
  done
}

# board "command": run a command on the PYNQ over SSH, e.g. board 'uname -a'
# Uses the board-only key SSH_KEY once it exists. IdentitiesOnly=yes makes SSH
# offer ONLY that key, not your other public keys (e.g. the one on your GitHub
# account, which a server could use to tell who you are).
board(){
  local key_opt=()
  if [ -f "$SSH_KEY" ]; then key_opt=(-i "$SSH_KEY" -o IdentitiesOnly=yes); fi
  # Open the shared connection first if it isn't open yet: -f = go to the
  # background after logging in, -N = run no command. Its input and output go
  # to /dev/null, so it can never hold on to this script's output and make a
  # command wait forever. (Password or host-key questions, if any, still
  # appear: SSH asks those on the terminal directly.) If it can't be opened,
  # the command below simply makes its own connection.
  if ! ssh "${SSH_OPTS[@]}" -O check "$BOARD_USER@$BOARD_IP" >/dev/null 2>&1; then
    ssh "${SSH_OPTS[@]}" "${key_opt[@]}" -o ControlMaster=yes -o ControlPersist=15m \
      -f -N "$BOARD_USER@$BOARD_IP" </dev/null >/dev/null 2>&1 || true
  fi
  # ControlMaster=no: use the shared connection if it's there, but never become it
  ssh "${SSH_OPTS[@]}" -o ControlMaster=no "${key_opt[@]}" "$BOARD_USER@$BOARD_IP" "$@"
}

# Environment every TVM/VTA Python run on the laptop needs.
# "export" makes a variable visible to programs the script starts (Python here).
tvm_env() {
  export TVM_PATH
  export VTA_HW_PATH="$TVM_PATH/3rdparty/vta-hw"
  # PYTHONPATH tells Python where to find the tvm and vta packages in the
  # source tree. ${PYTHONPATH:+:$PYTHONPATH} keeps any old value, if one exists.
  export PYTHONPATH="$TVM_PATH/python:$TVM_PATH/vta/python${PYTHONPATH:+:$PYTHONPATH}"
  # LD_LIBRARY_PATH tells Python where to find libtvm.so (the compiled TVM)
  export LD_LIBRARY_PATH="$TVM_PATH/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  # The tutorial scripts read these to know where the board's RPC server is.
  # "[ A ] || B" means: if A is false, do B (only set it once the IP is known).
  [ -z "$BOARD_IP" ] || export VTA_RPC_HOST="$BOARD_IP"
  export VTA_RPC_PORT="$RPC_PORT"
  export MPLBACKEND=Agg   # keeps plt.show() in the ResNet-18 script from blocking
}

# set_cmake_opt FILE KEY VALUE: set (or add) one "set(KEY VALUE)" line in a
# CMake config file. This replaces editing build/config.cmake by hand.
set_cmake_opt() {
  local file=$1 key=$2 val=$3               # "local" = variables only for this function
  if grep -q "^set($key " "$file"; then     # grep -q: search quietly, just yes/no
    sed -i "s|^set($key .*)|set($key $val)|" "$file"   # line exists: replace it in place
  else
    echo "set($key $val)" >> "$file"        # line missing: ">>" appends it to the file
  fi
}

# run_test ID NAME COMMAND...: run one test, show its output, save it to
# <this run's log folder>/ID_NAME.txt, and record PASS/FAIL. A failed test does
# NOT stop the script.
run_test() {
  local id=$1 name=$2; shift 2              # shift 2: drop ID and NAME, the rest is the command
  local log="$RUN_DIR/${id}_${name}.txt"
  say "$id: $name  (log: $(tilde "$log"))"
  # ( ... ) runs in a sub-shell, so the "cd" doesn't affect the rest of the script.
  # 2>&1 merges error output into normal output; "tee" shows it AND saves it.
  # Putting it inside "if" means a failure is handled here instead of stopping
  # the script (set -e doesn't apply to commands tested by "if").
  if (cd "$TVM_PATH" && "$@") 2>&1 | tee "$log"; then
    echo "PASS  $id  $name" | tee -a "$SUMMARY"   # tee -a: append to the summary
  else
    echo "FAIL  $id  $name  (see $(tilde "$log"))" | tee -a "$SUMMARY"
  fi
}

# use_vta_config sim|pynq: choose which hardware TVM compiles for by copying
# the matching file over vta_config.json, then print its TARGET line.
use_vta_config() {
  if [ "$1" = sim ]; then
    # The simulator config is the one shipped in the vta-hw submodule. Save a
    # copy as vta_config.sim.json the first time (tutorial Ch. 5); "git show"
    # takes the original from git, so it's correct even if the file was changed.
    # It's written to a temporary name first and only renamed once complete, so
    # a failure can never leave an empty file behind.
    # (In a TVM folder that isn't a git clone, the current vta_config.json is
    # used instead, as long as it is the simulator config.)
    if [ ! -s "$CFG_DIR/vta_config.sim.json" ]; then
      if git -C "$TVM_PATH/3rdparty/vta-hw" show HEAD:config/vta_config.json > "$CFG_DIR/vta_config.sim.json.tmp" 2>/dev/null ||
         cp "$CFG_DIR/vta_config.json" "$CFG_DIR/vta_config.sim.json.tmp"; then :; fi
      grep -q '"TARGET" *: *"sim"' "$CFG_DIR/vta_config.sim.json.tmp" 2>/dev/null ||
        { rm -f "$CFG_DIR/vta_config.sim.json.tmp"; die "Could not find the original simulator config (vta_config.json with TARGET \"sim\")"; }
      mv "$CFG_DIR/vta_config.sim.json.tmp" "$CFG_DIR/vta_config.sim.json"
    fi
    cp "$CFG_DIR/vta_config.sim.json" "$CFG_DIR/vta_config.json"
  else
    cp "$CFG_DIR/pynq_sample.json" "$CFG_DIR/vta_config.json"
  fi
  grep '"TARGET"' "$CFG_DIR/vta_config.json"
}

# Is the RPC server answering on the board? (nc -z only checks that the port is open)
rpc_listening() { nc -z -w 3 "$BOARD_IP" "$RPC_PORT" 2>/dev/null; }

# ---------------------------------------------------------------------------
# Finding the board on the router (no address is written into this file)
# ---------------------------------------------------------------------------
# looks_like_pynq IP: true if IP answers SSH on port 22 AND serves a Jupyter
# page on port 9090. Every PYNQ image runs Jupyter on 9090, so this picks out
# the board without logging in to anything.
looks_like_pynq() {
  nc -z -w 2 "$1" 22 2>/dev/null &&
    curl -s -m 4 -L --max-redirs 3 "http://$1:$JUPYTER_PORT/" 2>/dev/null | grep -qi jupyter
}

# scan_local_network: print every address on the laptop's local network that
# has port 9090 open. Home routers use a "/24" network, i.e. addresses that
# differ only in the last number (x.x.x.1 to x.x.x.254).
scan_local_network() {
  local src prefix base i
  # The laptop's own address: ask which source address it would use to reach
  # the internet (nothing is actually sent), then cut it out of the output.
  src="$(ip -o -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' || true)"
  [ -n "$src" ] || die "The laptop has no network connection"
  # The network size (the number after "/", usually 24)
  prefix="$(ip -o -4 addr show | awk -v a="$src" '$4 ~ "^"a"/" {split($4,p,"/"); print p[2]}')"
  [ "${prefix:-24}" -ge 24 ] || echo "  (large network: scanning only the laptop's own /24)" >&2
  base="${src%.*}"                          # drop the last number: 192.0.2.44 -> 192.0.2
  echo "  scanning $base.1-254 for port $JUPYTER_PORT ..." >&2
  for i in $(seq 1 254); do
    [ "$base.$i" = "$src" ] && continue     # skip the laptop itself
    # The trailing "&" runs each check in the background, so all 254 checks
    # happen at once (about a second in total instead of minutes).
    ( nc -z -w 1 "$base.$i" "$JUPYTER_PORT" 2>/dev/null && echo "$base.$i" ) &
  done
  wait                                      # wait for all background checks to finish
}

# valid_ipv4 TEXT: true if TEXT looks like an IPv4 address (a.b.c.d). Used so
# that only an address, never other text, is put into an ssh command.
valid_ipv4() { [[ $1 =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; }

# host_key_of IP: fingerprints of the SSH host keys the device at IP presents.
# A board's host keys are created when its SD card is flashed, so they identify
# one particular board (unlike its address, which the router can change).
host_key_of() {
  ssh-keyscan -T 5 "$1" 2>/dev/null | ssh-keygen -lf - 2>/dev/null | awk '{print $2}' | sort | tr '\n' ' ' || true
}

# is_my_board IP: true if IP presents the host keys of the board this laptop set
# up before (saved in BOARD_HOSTKEY_FILE). True for any board on the first run.
is_my_board() {
  [ -f "$BOARD_HOSTKEY_FILE" ] || return 0
  [ "$(host_key_of "$1")" = "$(cat "$BOARD_HOSTKEY_FILE")" ]
}

# find_board: set BOARD_IP. Tries, in order:
#   1. BOARD_IP given on the command line
#   2. the address found last time (saved in ~/.vta_pynq/board_ip)
#   3. the board's host name (pynq / pynq.local), if the router knows it
#   4. a scan of the local network
find_board() {
  [ -n "$BOARD_FOUND" ] && return           # already found earlier in this run
  # 1. Given by the user: check the format, that it answers SSH, and that it is
  #    the same board as before
  if [ -n "$BOARD_IP" ]; then
    valid_ipv4 "$BOARD_IP" || die "BOARD_IP is not an IPv4 address"
    need_cmd nc ssh-keyscan ssh-keygen
    nc -z -w 3 "$BOARD_IP" 22 2>/dev/null || die "No SSH server at the BOARD_IP you gave"
    is_my_board "$BOARD_IP" || die "The device at BOARD_IP is not the board set up before (different SSH host key). If you re-flashed the SD card, delete $(tilde "$BOARD_HOSTKEY_FILE") and run again."
    pin_board
    BOARD_FOUND=1; return
  fi
  say "Looking for the PYNQ board on the local network"
  need_cmd nc curl ip ssh-keyscan ssh-keygen
  local ip cands=() name
  # 2. Cached address, used only if it still looks like a PYNQ (the router may
  #    have given the board a new address since last time)
  if [ -f "$BOARD_IP_FILE" ]; then
    ip="$(cat "$BOARD_IP_FILE")"
    if valid_ipv4 "$ip" && looks_like_pynq "$ip" && is_my_board "$ip"; then BOARD_IP="$ip"; fi
  fi
  # 3. Host names: ask the router's DNS for the address of "pynq".
  #    "|| true" keeps set -e from stopping the script when the name is unknown.
  if [ -z "$BOARD_IP" ]; then
    for name in $BOARD_NAMES; do
      ip="$(getent ahostsv4 "$name" 2>/dev/null | awk 'NR==1{print $1}' || true)"
      if [ -n "$ip" ] && valid_ipv4 "$ip" && looks_like_pynq "$ip" && is_my_board "$ip"; then BOARD_IP="$ip"; break; fi
    done
  fi
  # 4. Scan: every address with port 9090 open gets the full PYNQ check, and
  #    (after the first run) must also be the same board as before
  if [ -z "$BOARD_IP" ]; then
    [ "$BOARD_SCAN" = 1 ] || die "Board not found without scanning (BOARD_SCAN=0); set BOARD_IP"
    local others=0
    for ip in $(scan_local_network | sort -t. -k4 -n); do
      looks_like_pynq "$ip" || continue
      if is_my_board "$ip"; then cands+=("$ip"); else others=$((others + 1)); fi
    done
    case ${#cands[@]} in                    # ${#cands[@]} = number of candidates
      0) [ "$others" -eq 0 ] || die "Found $others PYNQ board(s), but not the one this laptop set up before (different SSH host key). If you re-flashed its SD card, delete $(tilde "$BOARD_HOSTKEY_FILE") and run again."
         die "No PYNQ board found. Check that it is powered on and plugged into the same router, or set BOARD_IP." ;;
      1) BOARD_IP="${cands[0]}" ;;
      # More than one board: show a numbered menu if someone is at the keyboard
      # ([ -t 0 ] checks for a terminal), otherwise stop and ask for BOARD_IP.
      *) [ -t 0 ] || die "Several PYNQ boards found (${cands[*]}); set BOARD_IP"
         echo "Several PYNQ boards found. Pick one:"
         select ip in "${cands[@]}"; do [ -n "$ip" ] && { BOARD_IP="$ip"; break; }; done ;;
    esac
  fi
  echo "Board found at $BOARD_IP"
  pin_board
  # Remember the address for next time. umask 077: readable only by you.
  ( umask 077; echo "$BOARD_IP" > "$BOARD_IP_FILE" )
  BOARD_FOUND=1
}
BOARD_FOUND=""

# pin_board: the first time a board is used, show its host key fingerprint, ask
# you to confirm it, and save it. After that, only that board is ever used, so
# the password and SSH key are never sent to some other device that happens to
# look like a PYNQ (e.g. another student's board on a shared network).
pin_board() {
  [ -f "$BOARD_HOSTKEY_FILE" ] && return
  local fp
  fp="$(host_key_of "$BOARD_IP")"
  [ -n "$fp" ] || die "Could not read the board's SSH host key"
  echo "First use of this board. Its SSH host key fingerprint(s): $fp"
  # The first time, a person must confirm; without a terminal, refuse rather
  # than trust the board automatically.
  { : < /dev/tty; } 2>/dev/null || die "Run the script in a terminal the first time, to confirm the board"
  local ok
  read -rp "Use this board? [y/N] " ok < /dev/tty
  [[ $ok =~ ^[Yy] ]] || die "Not confirmed; nothing was sent to the board"
  ( umask 077; echo "$fp" > "$BOARD_HOSTKEY_FILE" )
}

# ask_board_pass: ask once per run for the board password. read -s hides what
# you type; "< /dev/tty" reads from the keyboard. The password is kept only in
# this (non-exported) variable, in memory, for this run.
ask_board_pass() {
  if [ -n "$BOARD_PASS" ]; then return; fi  # already asked this run
  # First check that there is a keyboard/terminal to ask on (": < /dev/tty"
  # just tries to open it), so a run without one stops with a clear message.
  { : < /dev/tty; } 2>/dev/null ||
    die "The board password is needed (for sudo on the board), but there is no terminal to type it in"
  read -rsp "Board password for $BOARD_USER (sudo on the board): " BOARD_PASS < /dev/tty
  echo
}

# board_sudo "command": run a command with sudo on the board. The password is
# piped into SSH, and "sudo -S" on the board reads it from there, so it never
# appears on a command line, on screen, or in a file. printf is a bash
# built-in, so the password doesn't show up in the laptop's process list either.
board_sudo() {
  # If someone runs the script with "bash -x" (which prints every command),
  # switch that off here so the password isn't printed, and back on after.
  local xt=0 rc=0
  case $- in *x*) xt=1; set +x ;; esac
  ask_board_pass
  if printf '%s\n' "$BOARD_PASS" | board "sudo -S -p '' $1"; then rc=0; else rc=$?; fi
  if [ "$xt" = 1 ]; then set -x; fi
  return "$rc"
}

# ---------------------------------------------------------------------------
# 3. Laptop: system packages (Tutorial Ch. 2-3)
# ---------------------------------------------------------------------------
stage_host_deps() {
  say "Installing laptop packages (sudo)"
  sudo apt-get update                       # refresh Ubuntu's package list
  # -y answers "yes" automatically. The "\" at a line end continues the command.
  #   compilers/build tools: git gcc g++ build-essential cmake
  #   llvm: TVM uses it to generate CPU code (LLVM 10 on Ubuntu 20.04)
  #   python3-*: headers, pip and venv for the tvmenv environment
  #   lib*-dev: libraries TVM's build links against
  #   netcat/curl/iproute2: used by this script's network checks
  sudo apt-get install -y git gcc g++ build-essential cmake llvm \
    python3 python3-dev python3-pip python3-setuptools python3-venv \
    libtinfo-dev zlib1g-dev libedit-dev libxml2-dev \
    netcat-openbsd openssh-client curl iproute2
  # Confirm LLVM is installed (llvm-config, or llvm-config-10 on some systems)
  "$(command -v llvm-config || command -v llvm-config-10)" --version
}

# ---------------------------------------------------------------------------
# 4. Laptop: get and build TVM v0.8.0 with LLVM and the VTA simulator (Ch. 2-3, 6)
# ---------------------------------------------------------------------------
stage_host_tvm() {
  # Download TVM only if it isn't there yet. --recursive also downloads the
  # submodules, including 3rdparty/vta-hw (VTA configs and simulator source).
  if [ -d "$TVM_PATH/.git" ]; then
    # Already cloned: fetch any submodule that is missing (e.g. after an
    # interrupted clone); does nothing if they're all there.
    git -C "$TVM_PATH" submodule update --init --recursive
  elif [ -f "$CFG_DIR/pynq_sample.json" ]; then
    echo "Using the existing TVM source in $(tilde "$TVM_PATH") (not a git clone)"
  elif [ -e "$TVM_PATH" ]; then
    die "$(tilde "$TVM_PATH") exists but is not a complete TVM source tree; move it away or set TVM_PATH"
  else
    say "Cloning TVM $TVM_TAG (with submodules) into $(tilde "$TVM_PATH")"
    git clone --recursive --branch "$TVM_TAG" "$TVM_REPO" "$TVM_PATH"
  fi
  cd "$TVM_PATH"
  test -f "$CFG_DIR/pynq_sample.json" || die "3rdparty/vta-hw is missing from $(tilde "$TVM_PATH")"

  use_vta_config sim   # also saves vta_config.sim.json (Ch. 5)

  # Build settings: copy the template (cp -n = don't overwrite an existing
  # one), then switch on the five features the tutorial asks for.
  mkdir -p build
  cp -n cmake/config.cmake build/config.cmake
  local llvm_cfg
  # Full path of llvm-config, so CMake can find LLVM for sure
  llvm_cfg="$(command -v llvm-config || command -v llvm-config-10)" || die "llvm-config not found"
  set_cmake_opt build/config.cmake USE_LLVM "$llvm_cfg"   # CPU code generation
  set_cmake_opt build/config.cmake USE_RPC ON             # talk to the board
  set_cmake_opt build/config.cmake USE_GRAPH_EXECUTOR ON  # run whole networks
  set_cmake_opt build/config.cmake USE_PROFILER ON        # timing/debug tools
  set_cmake_opt build/config.cmake USE_VTA_FSIM ON        # VTA functional simulator
  grep -E '^set\((USE_LLVM|USE_RPC|USE_GRAPH_EXECUTOR|USE_PROFILER|USE_VTA_FSIM) ' build/config.cmake

  # Compile TVM, unless it's already built (FORCE=1 rebuilds anyway).
  # If "make -j2" runs out of memory, "|| make -j1" retries with one job.
  # (Both libraries are checked, so a build that was interrupted is finished.)
  if [ "$FORCE" = 1 ] || [ ! -f build/libtvm.so ] || [ ! -f build/libtvm_runtime.so ]; then
    say "Building TVM on the laptop (this takes a while)"
    (cd build && cmake .. && { make -j"$JOBS" || make -j1; })
  fi
  ls -lh build/libtvm.so build/libtvm_runtime.so   # confirm both libraries exist
}

# ---------------------------------------------------------------------------
# 5. Laptop: tvmenv Python environment (Ch. 4, 15)
# ---------------------------------------------------------------------------
stage_host_env() {
  # Create the virtual environment if it doesn't exist yet ([ -x ] = "is executable")
  [ -x "$PY" ] || { say "Creating virtual environment $(tilde "$VENV")"; python3 -m venv "$VENV"; }
  # Upgrading pip is optional, so a failure here (e.g. no internet on a re-run)
  # doesn't stop the script.
  "$PY" -m pip install --upgrade pip || echo "(could not upgrade pip; continuing)"
  # Packages TVM v0.8.0 needs (numpy ... tornado), plus what the ResNet-18
  # script needs (mxnet requests matplotlib Pillow). They go into tvmenv only.
  "$PY" -m pip install "numpy==1.23.5" decorator attrs cloudpickle psutil scipy \
    "synr==0.5.0" tornado mxnet requests matplotlib "Pillow<7"

  # Write vta_env.sh (in STATE_DIR, outside the repo), a file you can
  # "source ~/.vta_pynq/vta_env.sh" to get the same environment for running
  # commands by hand. Everything between <<EOF and EOF goes into the file;
  # "\$" keeps a "$" literal so it expands when sourced.
  ( umask 077; : > "$ENV_FILE" )            # create it readable only by you
  chmod 600 "$ENV_FILE"                     # (also if an older copy existed)
  cat > "$ENV_FILE" <<EOF
source "$VENV/bin/activate"
export TVM_PATH="$TVM_PATH"
export VTA_HW_PATH="\$TVM_PATH/3rdparty/vta-hw"
export PYTHONPATH="\$TVM_PATH/python:\$TVM_PATH/vta/python\${PYTHONPATH:+:\$PYTHONPATH}"
export LD_LIBRARY_PATH="\$TVM_PATH/build\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export VTA_RPC_HOST="\$(cat "$BOARD_IP_FILE" 2>/dev/null)"   # address found by the script
export VTA_RPC_PORT="$RPC_PORT"
EOF

  # Check that Python can import TVM and VTA, and that LLVM and RPC are on.
  # The lines between <<'PY' and PY are a small Python program fed to python3.
  tvm_env
  say "Checking the TVM and VTA Python imports"
  "$PY" - <<'PY'
import numpy, tvm, vta
print("numpy:", numpy.__version__)
print("TVM version:", tvm.__version__)
print("LLVM enabled:", tvm.runtime.enabled("llvm"))
print("RPC enabled:", tvm.runtime.enabled("rpc"))
assert tvm.runtime.enabled("llvm") and tvm.runtime.enabled("rpc")
PY
}

# ---------------------------------------------------------------------------
# 6. Milestone 1: functional simulator, all on the laptop (Ch. 5-6)
# ---------------------------------------------------------------------------
stage_sim() {
  tvm_env
  use_vta_config sim                        # TARGET = "sim": no board needed
  # -u: Python prints output immediately, so the log fills in live
  run_test m1a sim_vector_add       "$PY" -u vta/tutorials/vta_get_started.py
  run_test m1b sim_conv2d_benchmark "$PY" -u vta/tests/python/integration/test_benchmark_topi_conv2d.py
}

# ---------------------------------------------------------------------------
# 7. Board: copy TVM to the PYNQ and build the runtime with VTA FPGA support (Ch. 7-8)
# ---------------------------------------------------------------------------
stage_board_setup() {
  find_board
  say "Connecting to the board"
  # Set up password-free SSH login with a key used ONLY for the board:
  #   - ssh-keygen makes it if it doesn't exist. -C "vta-pynq" replaces the
  #     default comment (your user@hostname) that would otherwise be copied
  #     to the board. -N "" = no passphrase, so the script can log in by
  #     itself; the key only grants access to the board, and its private half
  #     never leaves ~/.ssh on this laptop.
  #   - BatchMode=yes tries to log in WITHOUT a password. If that fails,
  #     ssh-copy-id copies the PUBLIC key to the board, asking for the board
  #     password this one time. On the very first connection SSH also asks you
  #     to accept the board's host key (it is never accepted automatically).
  if [ ! -f "$SSH_KEY" ]; then
    ( umask 077; ssh-keygen -q -t ed25519 -N "" -C "vta-pynq" -f "$SSH_KEY" )
  fi
  if ! ssh -o BatchMode=yes -o ConnectTimeout=10 -i "$SSH_KEY" -o IdentitiesOnly=yes "$BOARD_USER@$BOARD_IP" true 2>/dev/null; then
    echo "Copying the board SSH key to the board; enter the board password when asked"
    ssh-copy-id -i "$SSH_KEY.pub" -o IdentitiesOnly=yes "$BOARD_USER@$BOARD_IP"
  fi
  board 'uname -a'                          # quick check that the login works

  # Download TVM onto the board (the board reaches GitHub through the router).
  # If a previous clone was interrupted after the main download, "submodule
  # update" fetches whatever submodules are still missing (and does nothing if
  # they're all there).
  if board "test -d '$BOARD_TVM/.git'"; then
    echo "TVM source already on the board"
    board "cd '$BOARD_TVM' && git submodule update --init --recursive"
  elif board "test -f '$BOARD_TVM/3rdparty/vta-hw/config/pynq_sample.json'"; then
    echo "TVM source already on the board (not a git clone)"
  elif board "test -e '$BOARD_TVM'"; then
    die "$BOARD_TVM exists on the board but is not a complete TVM source tree"
  else
    say "Cloning TVM directly on the board"
    board "git clone --recursive --branch '$TVM_TAG' '$TVM_REPO' '$BOARD_TVM'"
  fi
  board "test -f '$BOARD_TVM/3rdparty/vta-hw/config/pynq_sample.json'" || die "TVM on the board is incomplete (3rdparty/vta-hw missing)"

  # Build the TVM runtime + VTA driver on the board, unless already built.
  if [ "$FORCE" != 1 ] && board "test -f '$BOARD_TVM/build/libvta.so' -a -f '$BOARD_TVM/build/libtvm_runtime.so'"; then
    echo "Board runtime already built (FORCE=1 to rebuild)"
  else
    say "Building the TVM runtime + VTA on the board (two passes, slow)"
    # The lines between <<'EOF' and EOF are sent to the board as a small bash
    # script. Inside it, $1 = TVM folder on the board, $2 = number of jobs.
    # The quotes in 'EOF' stop the laptop from expanding anything inside.
    board "bash -s -- '$BOARD_TVM' '$BOARD_JOBS'" <<'EOF'
set -e
cd "$1"
mkdir -p build
cp -n cmake/config.cmake build/config.cmake
# USE_VTA_FPGA builds the driver that talks to the FPGA
grep -q '^set(USE_VTA_FPGA ON)' build/config.cmake || echo 'set(USE_VTA_FPGA ON)' >> build/config.cmake
# The board always uses the PYNQ config
cp 3rdparty/vta-hw/config/pynq_sample.json 3rdparty/vta-hw/config/vta_config.json
cd build
cmake ..
# The tutorial requires two build passes for this TVM release
make runtime vta -j"$2" || true      # first pass (errors here are expected)
make clean
make runtime vta -j"$2" || make runtime vta -j1
ls -lh libtvm_runtime.so libvta.so
EOF
  fi
}

# ---------------------------------------------------------------------------
# 8. Board: start the VTA RPC server in the background (Ch. 9)
# ---------------------------------------------------------------------------
# The RPC server lets the laptop program the FPGA and run compiled code on the
# board. It needs sudo (FPGA access), so the board password is asked here.
# SECURITY: the server runs as root and has no login, so anyone on the same
# network can send it code while it runs. That's why the clean-up at the end
# of the script stops it again (unless KEEP_RPC=1 or board-rpc was the last
# stage you asked for).
stage_board_rpc() {
  find_board
  if rpc_listening; then echo "RPC server already listening on port $RPC_PORT"; return; fi
  say "Starting the VTA RPC server on the board (log: ~/vta_rpc_server.log on the board)"
  # Only the server itself goes to the background ("cd" runs first, separately),
  # detached from the SSH session (setsid) and with all its input and output
  # redirected, so the SSH command returns right away and the server keeps
  # running after SSH disconnects (nohup). Its output goes to
  # ~/vta_rpc_server.log on the board.
  board_sudo "bash -c 'cd $BOARD_TVM || exit 1; setsid nohup ./apps/vta_rpc/start_rpc_server.sh > ~$BOARD_USER/vta_rpc_server.log 2>&1 < /dev/null &'" ||
    die "Could not start the RPC server with sudo on the board (wrong board password?)"
  STARTED_RPC=1                             # so the clean-up at the end can stop it
  # The server takes a while to start on the board's slow CPU. Wait up to
  # 2 minutes (60 tries x 2 s) for port 9091 to answer, printing a dot each try.
  printf 'Waiting for the RPC server to start (can take up to a minute)'
  for _ in $(seq 1 60); do
    if rpc_listening; then echo; echo "RPC server is up"; return; fi
    printf '.'; sleep 2
  done
  echo
  echo "Last lines of the server's log on the board:"
  board "tail -n 20 ~/vta_rpc_server.log" || true
  die "RPC server did not start within 2 minutes (see the log lines above)"
}

# Only finds the board and prints its address
stage_find_board() { find_board; }

# Stops the RPC server by killing whatever listens on port 9091 on the board
stage_board_rpc_stop() {
  find_board
  say "Stopping the VTA RPC server on the board"
  board_sudo "fuser -k $RPC_PORT/tcp" || true   # "|| true": fine if nothing was running
}

# ---------------------------------------------------------------------------
# 9. Milestones 2-8: pre-built bitstream and every test on the FPGA (Ch. 10-15)
# ---------------------------------------------------------------------------
stage_fpga() {
  find_board
  tvm_env
  use_vta_config pynq                       # TARGET = "pynq": compile for the board
  rpc_listening || stage_board_rpc         # start the RPC server if it isn't running

  # The laptop's and board's VTA settings (vta_config.json) must match, or the
  # code the laptop compiles won't match the hardware. The SETTINGS are
  # compared, not the exact text: TVM's RPC server rewrites the board's copy in
  # its own format (different spacing) whenever it rebuilds the board runtime.
  # This is the same check TVM itself uses (every laptop setting must have the
  # same value on the board). The small Python program prints any differences.
  local board_cfg
  board_cfg="$(board "cat '$BOARD_TVM/3rdparty/vta-hw/config/vta_config.json'")" ||
    die "Could not read vta_config.json on the board"
  if ! printf '%s' "$board_cfg" | "$PY" -c '
import json, sys
laptop = json.load(open(sys.argv[1]))
board = json.load(sys.stdin)
diff = [k for k, v in laptop.items() if board.get(k) != v]
for k in diff:
    print("  %s: laptop %s, board %s" % (k, laptop[k], board.get(k, "(missing)")))
sys.exit(1 if diff else 0)
' "$CFG_DIR/vta_config.json"; then
    die "The VTA settings in vta_config.json differ between laptop and board (listed above)"
  fi
  echo "VTA settings (vta_config.json) match on laptop and board"

  # The tests, in milestone order. Each compiles on the laptop and runs on the
  # board through RPC. M2 downloads the pre-built bitstream and programs the
  # FPGA; M8 downloads the ResNet-18 weights and the cat photo.
  run_test m2 program_fpga_rpc       "$PY" -u vta/tests/python/pynq/test_program_rpc.py
  run_test m3 fpga_conv2d_benchmark  "$PY" -u vta/tests/python/integration/test_benchmark_topi_conv2d.py
  run_test m4 vector_add             "$PY" -u vta/tutorials/vta_get_started.py
  run_test m5 matrix_multiply        "$PY" -u vta/tutorials/matrix_multiply.py
  run_test m6 blocked_matrix_multiply "$PY" -u vta/tutorials/optimize/matrix_multiply_opt.py
  run_test m7 conv2d_layer           "$PY" -u vta/tutorials/optimize/convolution_opt.py
  run_test m8 resnet18_cat           "$PY" -u vta/tutorials/frontend/deploy_classification.py
}

# ---------------------------------------------------------------------------
# 10. Custom images: ResNet-18 on the FPGA for every image in custom_images/
# ---------------------------------------------------------------------------
stage_custom() {
  find_board
  tvm_env
  use_vta_config pynq
  rpc_listening || stage_board_rpc         # start the RPC server if it isn't running

  # Make a copy of the cat tutorial with four edits ("sed -e" = find/replace):
  #   1. read the image path from $IMAGE_PATH instead of using cat.png
  #   2. skip downloading the cat photo
  #   3. convert every image to RGB (PNGs can have a 4th, transparency channel)
  #   4. remove the check that a cat was found in the top 5
  # \(\s*\) captures the line's indentation and \1 puts it back, so the Python
  # stays correctly indented.
  local demo="$TVM_PATH/vta/tutorials/frontend/deploy_classification_demo.py"
  sed -e 's|^\(\s*\)image_fn = "cat.png"|\1image_fn = os.environ["IMAGE_PATH"]|' \
      -e 's|^\(\s*\)download.download(image_url, image_fn)|\1pass|' \
      -e 's|Image.open(image_fn).resize((224, 224))|Image.open(image_fn).convert("RGB").resize((224, 224))|' \
      -e 's|^\(\s*\)assert cat_detected|\1pass|' \
      "$TVM_PATH/vta/tutorials/frontend/deploy_classification.py" > "$demo"

  # Collect the image files. nullglob: a pattern with no matches gives nothing
  # (instead of the pattern itself); nocaseglob: .JPG matches *.jpg too.
  shopt -s nullglob nocaseglob
  local imgs=("$IMAGES_DIR"/*.jpg "$IMAGES_DIR"/*.jpeg "$IMAGES_DIR"/*.png)
  shopt -u nullglob nocaseglob
  if [ ${#imgs[@]} -eq 0 ]; then
    # In the one-command full run, having no images is fine: just skip this part
    if [ "$FULL_RUN" = 1 ]; then echo "No images in $(tilde "$IMAGES_DIR"); skipping custom images"; return; fi
    die "No .jpg/.jpeg/.png images in $(tilde "$IMAGES_DIR")"
  fi

  # Classify each image on the FPGA, one log file per image
  local f name
  for f in "${imgs[@]}"; do
    name="$(basename "${f%.*}")"            # file name without folder or extension
    # IMAGE_PATH="$f" before the command sets that variable just for this run
    IMAGE_PATH="$f" run_test custom "$name" "$PY" -u "$demo"
    # Add the top-1 label next to this image's PASS/FAIL line in the summary
    grep -m1 '#1:' "$RUN_DIR/custom_${name}.txt" | sed "s/^[[:space:]]*/        top-1 /" >> "$SUMMARY" || true
  done
}

# ---------------------------------------------------------------------------
# 11. Dispatcher (this is where the script actually starts doing things)
# ---------------------------------------------------------------------------
# Print lines 2-17 of this file (the usage comments at the top) and exit.
usage() { sed -n '2,17p' "$SELF" | sed 's/^# \{0,1\}//'; exit "${1:-1}"; }

# Started by double-clicking (no terminal attached)? Then reopen this script in
# a terminal window, so you can see what it does and type the passwords it asks
# for. The window stays open at the end until you press Enter.
if [ ! -t 0 ] && [ ! -t 1 ] && [ -z "${VTA_IN_TERMINAL:-}" ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  # What runs in the new window: this script with the same arguments, then a
  # pause. (bash -c '<commands>' <$0> <$@>: inside, "$0" is this script and
  # "$@" its arguments; the single quotes are on purpose.)
  # shellcheck disable=SC2016
  inner='"$0" "$@"; echo; read -rp "Finished. Press Enter to close this window. "'
  if command -v gnome-terminal >/dev/null; then       # Ubuntu's default terminal
    exec gnome-terminal -- env VTA_IN_TERMINAL=1 bash -c "$inner" "$SELF" "$@"
  elif command -v xterm >/dev/null; then
    exec xterm -e env VTA_IN_TERMINAL=1 bash -c "$inner" "$SELF" "$@"
  fi
fi

# No arguments = the one-command full run: every stage, then your images.
# It explains what it will do and asks ONCE for confirmation before changing
# anything; answering no (or anything but yes) exits without changes.
FULL_RUN=0
if [ $# -eq 0 ]; then
  FULL_RUN=1
  cat <<'TXT'
This will set up and test the VTA on your PYNQ-Z2, start to finish:
  1. install build tools and LLVM with apt          (asks for your sudo password)
  2. download and build TVM v0.8.0 in ~/tvm, and the ~/tvmenv Python environment
  3. run the simulator test
  4. find the board on your router                  (asks you to confirm it)
  5. set up the board over SSH and build TVM there  (first time: board password)
  6. run every test on the FPGA, up to ResNet-18 on the cat image
                                                    (board password, for sudo)
  7. classify the images in custom_images/, if there are any
Steps that are already done are skipped. The first run can take a long time
(the build on the board is slow). You can stop it with Ctrl+C and run it again.
TXT
  # Warn (but don't stop) if this isn't the Ubuntu version the script targets
  # (reads ID and VERSION_ID from /etc/os-release as text, without running it)
  osfield() { grep -m1 "^$1=" /etc/os-release 2>/dev/null | cut -d= -f2 | tr -d '"' || true; }
  os="$(osfield ID) $(osfield VERSION_ID)"
  [ "$os" = "ubuntu 20.04" ] || echo "WARNING: this was written for Ubuntu 20.04; this system is: $os"
  { : < /dev/tty; } 2>/dev/null || die "Run this in a terminal so it can ask for confirmation and passwords"
  read -rp "Continue? [y/N] " answer < /dev/tty
  [[ $answer =~ ^[Yy] ]] || { echo "Nothing was changed."; exit 0; }
  set -- all custom
fi

# Turn the command-line words into a list of stages to run
stages=()
for arg in "$@"; do
  case "$arg" in
    all) stages+=(host-deps host-tvm host-env sim board-setup board-rpc fpga) ;;
    host-deps|host-tvm|host-env|sim|board-setup|board-rpc|board-rpc-stop|fpga|custom|find-board) stages+=("$arg") ;;
    help|-h|--help) usage 0 ;;
    *) usage ;;                             # unknown word -> show usage
  esac
done

# Only now (arguments are valid) create the state folder, readable only by you
# (umask 077 = new files and folders get no permissions for other users).
# -p: no error if it already exists. Running with no arguments or a wrong stage
# name therefore changes nothing on the system.
( umask 077; mkdir -p "$STATE_DIR" "$HOME/.ssh" )
chmod 700 "$STATE_DIR"                       # (also if it existed with other permissions)

# Allow only one copy of the script at a time. Two copies running together
# would fight over the same files (vta_config.json, the builds, the board).
# flock takes a lock on a file; -n = give up at once if it's already taken.
# The lock is released automatically when the script ends, even after a crash.
exec 9> "$STATE_DIR/lock"
flock -n 9 || die "Another copy of run_vta_pynq.sh is already running; wait for it to finish"

# This run's log folder; logs/latest always points to the newest run.
( umask 077; mkdir -p "$LOG_DIR" "$RUN_DIR" )
ln -sfn "$RUN_DIR" "$LOG_DIR/latest"

# Clean-up that runs whenever the script ends (normally or with an error):
#   - stop the RPC server if THIS run started it, unless KEEP_RPC=1 or the last
#     stage was board-rpc (then you clearly want it left running)
#   - close the shared SSH connection, so no logged-in connection to the board
#     is left behind
STARTED_RPC=0
cleanup() {
  set +e
  if [ "$STARTED_RPC" = 1 ] && [ "$KEEP_RPC" != 1 ] && [ "${stages[${#stages[@]}-1]}" != board-rpc ]; then
    stage_board_rpc_stop
  fi
  if [ -n "$BOARD_FOUND" ]; then            # only for a board that was found and checked
    ssh "${SSH_OPTS[@]}" -O exit "$BOARD_USER@$BOARD_IP" 2>/dev/null
  fi
}
trap cleanup EXIT

# Mark the start of this run in the summary, remembering where it begins
echo "=== Run started $(date): ${stages[*]}" >> "$SUMMARY"
start_line=$(wc -l < "$SUMMARY")
# Run each stage's function: "board-rpc" becomes stage_board_rpc
# (${s//-/_} replaces every "-" with "_").
for s in "${stages[@]}"; do "stage_${s//-/_}"; done

# Print only this run's PASS/FAIL lines
say "Test results for this run (all runs are kept in $(tilde "$SUMMARY"))"
tail -n +"$start_line" "$SUMMARY"

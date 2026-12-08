# ResNet-18 on the VTA: Apache TVM v0.8.0 on a PYNQ-Z2

EECE 573 class project, Binghamton University, SUNY, Fall 2026. It runs ResNet-18 image classification on the
Versatile Tensor Accelerator (VTA), an open deep-learning accelerator, on a
PYNQ-Z2 FPGA board. The accelerator comes from the pre-built VTA bitstream.
The model is compiled with Apache TVM v0.8.0 on an Ubuntu 20.04 laptop.

`run_vta_pynq.sh` does the whole flow from the laptop:

1. It installs and builds TVM, with LLVM and the VTA functional simulator, on the laptop.
2. It tests the VTA in the simulator.
3. It copies TVM to the board and builds the TVM runtime with VTA FPGA support.
4. It starts the RPC server on the board.
5. It programs the FPGA and runs every tutorial test, up to classifying the cat image with ResNet-18.

A separate stage then classifies your own images.

Building a custom bitstream with Vivado is out of scope for this project, so
the script doesn't do it.

---

## 1. What you need

| | |
|---|---|
| Laptop (host) | Ubuntu 20.04 (Python 3.8), internet access, `sudo` rights. On another version the script warns you before starting |
| Board | PYNQ-Z2 with the **PYNQ v2.5** image on its micro-SD card, booted (jumpers: boot = SD, power = USB) |
| Network | The board plugged into the **same router** as the laptop, with an Ethernet cable, on a network you own or are allowed to scan (see section 8) |
| Board login | The PYNQ image's default user is `xilinx`, and its default password is also `xilinx` (see the PYNQ setup guide to double-check) |

### Before you start (one time, by hand)

These are the only steps the script can't do for you:

1. **Laptop:** Ubuntu 20.04, connected to your router (Wi-Fi or cable) and to the internet.
2. **SD card:** download the **PYNQ-Z2** v2.5 image (the Z2 image, not the Z1)
   from the PYNQ website, and write it to a micro-SD card (8 GB or larger) with
   balenaEtcher, as the PYNQ-Z2 setup guide shows.
3. **Board:** set the boot jumper to **SD** and the power jumper to **USB**,
   insert the SD card, connect the board's Ethernet port to the **same router**
   as the laptop, and power it with a micro-USB cable (PROG-UART port).
   Switch it on and wait about a minute for it to boot.

### How the script finds the board

You don't need to look up or type the board's address. Before any step that
needs the board, the script tries these in order:

1. The address you give with `BOARD_IP=...`, if any.
2. The address it found last time, saved in `~/.vta_pynq/board_ip`.
3. The host name the PYNQ image announces on the network (`pynq` or `pynq.local`), if the router resolves it.
4. A scan of the laptop's local network (its `/24`) for a device that answers
   SSH on port 22 and serves a Jupyter page on port 9090. Every PYNQ image runs
   Jupyter on port 9090, so this picks out PYNQ boards without logging in to
   anything. Set `BOARD_SCAN=0` to never scan.

**The first time**, the script shows the board's SSH host key fingerprint and
asks you to confirm it. It then saves the fingerprint in
`~/.vta_pynq/board_hostkey`. A board's host keys are created when its SD card is
flashed, so they identify that one board, unlike its address, which the router
can change. From then on, the script only uses a device with that fingerprint.
Another PYNQ on the same network, such as a classmate's, is never used, and
your password and SSH key are never sent to it.

If the script finds several boards on the first run, it asks which one to use.
If it finds none, it stops and tells you what to check. You can see what it
finds without running anything else:

```bash
./run_vta_pynq.sh find-board
```

---

## 2. Quick start

Get the files, then start the script **once**. It does everything else, and
the only thing you do is answer its questions.

There are two ways to get the files.

**Option A: with git.** Replace `<this-repo-url>` with this repository's
address, which you can copy from the green **Code** button on its GitHub page.
The first line installs git, which a fresh Ubuntu 20.04 desktop doesn't have;
if git is already installed, it just says so and changes nothing.

```bash
sudo apt install -y git
git clone <this-repo-url> vta-pynq-z2
cd vta-pynq-z2
./run_vta_pynq.sh
```

**Option B: without git.** On this repository's GitHub page, click
**Code → Download ZIP**, and unzip it. The folder is named after the repository
and its branch, for example `vta-pynq-z2-main`.
Then start the script from that folder in either of these ways:

* without typing a command (below), or
* in a terminal: open the folder in the Files app, right-click an empty spot,
  choose **Open in Terminal**, and type `./run_vta_pynq.sh`.

**Starting it without typing a command:** in Ubuntu's Files app, right-click
`run_vta_pynq.sh` and choose **Run as a Program**. The script opens a terminal
window for itself, and the window stays open at the end until you press Enter.

By default, a plain double-click opens the script in a text editor instead.
To make a double-click run it, change this once: in the Files app, open
**Preferences → Behavior → Executable Text Files** and choose **Ask what to do**
(then click **Run** when asked) or **Run them**.

With no arguments, the script first lists what it's about to do and asks
**Continue? [y/N]**. Answering anything but `y` exits without changing
anything. After that, it runs every stage up to the ResNet-18 cat inference,
then classifies the images in `custom_images/`. If that folder is empty, that
part is skipped. To include your own photos, put `.jpg`/`.png` files in
`custom_images/` before you start.

The questions it asks, in order:

1. **Continue?** Your one confirmation.
2. Your laptop **`sudo` password**, to install packages with `apt`.
3. On first use of the board, **Use this board?** with the board's fingerprint. Type `y`.
4. SSH's own question **Are you sure you want to continue connecting (yes/no)?**, only if
   this laptop has never connected to the board before. Type the whole word `yes`; SSH
   never accepts a new board on its own.
5. On first use, the **board password**, so it can copy an SSH key to the board. After that it logs in with that key.
6. The **board password** again, typed hidden, when it starts the RPC server, which needs `sudo` on the board.

On later runs, at most questions 1, 2 and 6 come up (`sudo` doesn't ask again
if you typed your password a few minutes earlier). Passwords aren't shown as you
type them; that's normal.

If the script has lost its "executable" permission (for example after copying
it from somewhere), run `bash run_vta_pynq.sh` instead, or `chmod +x run_vta_pynq.sh` once.

Building takes a long time, especially the runtime build on the board's ARM
CPU. You can stop the script with Ctrl+C and run the same command again later:
it skips what's already done (see "Running it again" in section 5).

---

## 3. Stages

Instead of the full run, you can run any stage by name. Several stage names
run in the order you give them, and these runs don't ask for the extra
confirmation. `./run_vta_pynq.sh help` prints the list.

```bash
./run_vta_pynq.sh board-setup fpga     # board setup, then the FPGA tests
```

| Stage | Runs on | What it does | Tutorial PDF |
|---|---|---|---|
| `host-deps` | laptop | `apt` packages: git, build tools, CMake, LLVM, Python 3 dev and venv, netcat, curl | Ch. 2–3 |
| `host-tvm` | laptop | Clones TVM v0.8.0 with submodules into `~/tvm`. Turns on LLVM, RPC, the graph executor, the profiler and the VTA simulator in `build/config.cmake`, then builds `libtvm.so` | Ch. 2–3, 6 |
| `host-env` | laptop | Creates the `~/tvmenv` virtual environment, installs the Python packages (numpy 1.23.5, MXNet, Pillow < 7, …), writes `~/.vta_pynq/vta_env.sh`, and checks that `import tvm, vta` works with LLVM and RPC enabled | Ch. 4, 15 |
| `sim` | laptop | **Milestone 1:** vector add and the conv2d benchmark on the functional simulator (`TARGET = "sim"`) | Ch. 5–6 |
| `board-setup` | board (SSH) | Sets up key login with a board-only SSH key, clones TVM v0.8.0 to `~xilinx/tvm`, and builds the runtime with `USE_VTA_FPGA ON` in the two passes the tutorial requires | Ch. 7–8 |
| `board-rpc` | board (SSH) | Starts the VTA RPC server in the background on port 9091 and waits until it answers | Ch. 9 |
| `fpga` | laptop → board | Switches to the board config (`pynq_sample.json`) and checks that it matches the board's copy. Then runs **Milestones 2–8**: program the FPGA over RPC, conv2d benchmark, vector add, matrix multiply, blocked matrix multiply, one optimized conv layer, and ResNet-18 on the cat image. Starts the RPC server first if it isn't running | Ch. 10–15 |
| `custom` | laptop → board | ResNet-18 on the FPGA for every image in `custom_images/`. Starts the RPC server first if it isn't running | Ch. 15 (modified) |
| `find-board` | laptop | Only finds the board and prints its address | — |
| `board-rpc-stop` | board (SSH) | Stops the RPC server | Ch. 9 |

`all` runs `host-deps host-tvm host-env sim board-setup board-rpc fpga`.
Running the script with no arguments runs `all` and then `custom`.

**The RPC server is stopped automatically at the end of a run that started
it**, because it accepts commands from anyone on the network while it runs
(see section 8). It's left running only if you set `KEEP_RPC=1`, or if
`board-rpc` was the last stage you asked for. To keep it running for a live
demo:

```bash
./run_vta_pynq.sh board-rpc            # starts it and leaves it running
./run_vta_pynq.sh custom               # uses it (and leaves it, since this run didn't start it)
./run_vta_pynq.sh board-rpc-stop       # stop it when you're done
```

---

## 4. Settings

Set any of these on the command line, for example `JOBS=1 ./run_vta_pynq.sh host-tvm`.

| Variable | Default | Meaning |
|---|---|---|
| `BOARD_IP` | *(found automatically)* | Set it only to skip the search. Must be an IPv4 address |
| `BOARD_NAMES` | `pynq pynq.local` | Host names to try before scanning |
| `BOARD_SCAN` | `1` | `0` = never scan the network |
| `BOARD_USER` | `xilinx` | Board user (PYNQ image default) |
| `SSH_KEY` | `~/.ssh/vta_pynq_ed25519` | The board-only SSH key, created if missing |
| `KEEP_RPC` | `0` | `1` = leave the RPC server running when the script ends |
| `TVM_PATH` | `~/tvm` | TVM source on the laptop |
| `TVM_TAG` / `TVM_REPO` | `v0.8.0` / `https://github.com/apache/tvm` | Which TVM release to download, and from where. Leave these as they are; the tutorial and this project use v0.8.0 |
| `BOARD_TVM` | `~xilinx/tvm` | TVM source on the board |
| `VENV` | `~/tvmenv` | Python virtual environment |
| `JOBS` / `BOARD_JOBS` | `2` / `2` | Parallel `make` jobs. The script retries with 1 job if a build fails |
| `RPC_PORT` | `9091` | RPC server port |
| `IMAGES_DIR` | `./custom_images` | Images for the `custom` stage |
| `STATE_DIR` | `~/.vta_pynq` | Where the script keeps everything it generates (see section 8) |
| `LOG_DIR` | `~/.vta_pynq/logs` | Where test output goes (one folder per run) |
| `FORCE` | `0` | `1` rebuilds TVM even if the libraries already exist |

The board password can't be given as a setting. The script always asks for
it, with hidden input, so it never lands in your shell history.

---

## 5. Results and logs

Each run gets its own log folder, named by date and time, for example
`~/.vta_pynq/logs/20261216-143005/`. Inside it, each test's full output is
saved as `<milestone>_<name>.txt`. `~/.vta_pynq/logs/latest` always points to
the newest run, so the cat result is in
`~/.vta_pynq/logs/latest/m8_resnet18_cat.txt`.

A failed test doesn't stop the run. The script records PASS or FAIL for each
test and prints this run's results at the end. `~/.vta_pynq/logs/summary.txt`
keeps the results of every run.

Results from this project:

| Milestone | Test | Result |
|---|---|---|
| 1 | Simulator: vector add, conv2d benchmark | Pass |
| 2 | Program the FPGA over RPC | Pass |
| 3 | conv2d benchmark on the FPGA | Pass |
| 4 | Vector add on the FPGA | Pass |
| 5 | Matrix multiply on the FPGA | Pass |
| 6 | Blocked matrix multiply on the FPGA | **Fails** (438 of 1024 results wrong; passes on the simulator; cause not found) |
| 7 | Optimized 2D convolution layer on the VTA | Pass |
| 8 | ResNet-18, cat image, top-5 | Pass |

Milestone 6 is an independent script. The later milestones don't depend on it
and still pass.

### Running it again

The script is safe to run any number of times. A second run of the same
command:

* **Skips what's already done.** It doesn't clone TVM again on the laptop or
  the board, doesn't rebuild the laptop or board libraries, doesn't recreate
  `tvmenv`, and doesn't make a new SSH key or ask to copy it again. `apt` and
  `pip` only confirm the packages are installed. Files the tutorial scripts
  downloaded (bitstream, ResNet-18 weights, cat image) come from their caches.
* **Runs all the tests again** and gives the same results, in a new log folder.
  Earlier runs' logs are kept.
* **Picks up after an interruption.** A build that was stopped partway is
  finished, and a missing TVM submodule on the board is fetched. If you stop a
  run with Ctrl+C, it still shuts down the RPC server it started before it exits.
* **Allows one copy at a time.** If the script is already running, a second
  copy stops right away with a message and changes nothing.
* **Answering "no" to the confirmation,** running `help`, or giving a wrong
  stage name changes nothing.

To rebuild anyway, use `FORCE=1`. To start completely fresh, delete
`~/.vta_pynq` (and `~/tvm`, `~/tvmenv` for the laptop builds).

To run commands by hand in the same environment the script uses:

```bash
source ~/.vta_pynq/vta_env.sh      # written by the host-env stage
cd ~/tvm
python3 vta/tutorials/vta_get_started.py
```

---

## 6. Custom images

1. Put `.jpg`, `.jpeg` or `.png` files in `custom_images/`.
2. Run `./run_vta_pynq.sh custom`.

The stage makes a copy of the tutorial's `deploy_classification.py` called
`deploy_classification_demo.py`, inside `~/tvm`. The copy has four changes:

* It reads the image path from `IMAGE_PATH` instead of downloading `cat.png`.
* It skips the cat download.
* It converts every image to RGB, so PNGs with transparency and grayscale images work.
* It removes the check that a cat was found.

It then classifies each image on the FPGA. Each image's top-5 classes are in
`~/.vta_pynq/logs/latest/custom_<image>.txt`, and its top-1 class is added to
the summary.

ResNet-18 knows the 1000 ImageNet classes, so photos of everyday objects and
animals work best.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `Could not start the RPC server ... (wrong board password?)` | Run again and type the board password carefully (it isn't shown as you type) |
| `'curl' is not installed` (or `nc`, `ssh-keyscan`, …) | You ran a single stage on a fresh system. Run the full run, or `./run_vta_pynq.sh host-deps` first |
| `Run the script in a terminal the first time` | The first use of a board needs your confirmation. Start the script by right-clicking **Run as a Program**, or from a terminal |
| `RPC server did not start within 2 minutes` | The script prints the last lines of the server's log (`~/vta_rpc_server.log` on the board) just above this message. If port 9091 is stuck after a crash, run `./run_vta_pynq.sh board-rpc-stop`. If the board doesn't respond at all, power-cycle it |
| `No PYNQ board found` | Check the board is powered on, its Ethernet cable is in the same router as the laptop, and it finished booting (about a minute). The laptop must be on the router's normal network, not a guest Wi-Fi network, which keeps devices apart. Then run `./run_vta_pynq.sh find-board` |
| `... not the board set up before (different SSH host key)` | Either a different device has your board's old address, or you re-flashed the SD card. If you re-flashed it, run `rm ~/.vta_pynq/board_hostkey` and `ssh-keygen -R "$(cat ~/.vta_pynq/board_ip)"`, then run again |
| Board address changed (router gave it a new one) | Nothing to do: the script searches again and recognizes the board by its host key |
| Compiler killed / out of memory | `JOBS=1` (laptop) or `BOARD_JOBS=1` (board) |
| `The VTA settings in vta_config.json differ between laptop and board` | The settings that differ are listed just above the message. (Differences in spacing alone don't count: TVM rewrites the board's copy in its own format.) Both should come from `pynq_sample.json`. Rerun `FORCE=1 ./run_vta_pynq.sh board-setup` to reset the board's copy |
| `git clone` fails on the board | The board can't reach the internet through the router. Check with `ssh -i ~/.ssh/vta_pynq_ed25519 xilinx@"$(cat ~/.vta_pynq/board_ip)" ping -c 2 github.com` |

---

## 8. Privacy and security

### What is in this repository

The repository holds no personal information: no IP addresses, user names,
host names, passwords, keys, or paths from the author's machines. Everything
specific to your setup is found while the script runs.

### What the script keeps on your laptop

The script writes nothing into the repository folder; it only reads your
images from `custom_images/`. Everything it generates goes to `~/.vta_pynq/`,
outside the repository. So none of it can be committed to git, or included if
you zip the repository folder. That folder is created readable only by you
(permissions `700`):

| File | Holds |
|---|---|
| `~/.vta_pynq/board_ip` | The board's address on your network |
| `~/.vta_pynq/board_hostkey` | Your board's SSH host key fingerprint |
| `~/.vta_pynq/vta_env.sh` | Paths on your laptop and the board's address |
| `~/.vta_pynq/logs/` | Test output, one folder per run. It includes your board's address and paths on your laptop |
| `~/.vta_pynq/lock` | An empty file used to allow only one copy of the script at a time |
| `~/.ssh/vta_pynq_ed25519` (+ `.pub`) | The board-only SSH key, readable only by you |

Delete `~/.vta_pynq` and `~/.ssh/vta_pynq_ed25519*` to remove all of it.

Your images in `custom_images/` are the one thing inside the repository folder.
`.gitignore` keeps them out of git, but they would be included if you zipped the
folder yourself. Only commit or share images you have the right to share.

### Passwords and keys

* **The board password** is always typed by you, with hidden input. It's sent
  to the board only through SSH's input, to `sudo`. It never appears on a
  command line, in the laptop's or board's process list, on screen, or in a
  file. That stays true even if the script is run with `bash -x`. It's held in
  memory only for the length of the run, and only after the board's identity
  has been checked (section 1).
* **The SSH key** is used only for the board. Its comment is `vta-pynq`
  instead of the default `user@hostname`, so your user and host name aren't
  copied to the board. It has no passphrase, so the script can log in on its
  own. It grants access only to the board, and its private half never leaves
  `~/.ssh` on your laptop. SSH is told to offer only this key to the board
  (`IdentitiesOnly=yes`), never your other keys. A server could use those to
  tell who you are, for example by matching the key on your GitHub account.
* **Host keys** are never accepted automatically. SSH asks you the first time
  this laptop connects to the board, and the script additionally checks the
  saved fingerprint on every run.
* When the script ends, it closes its shared SSH connection, so no logged-in
  connection to the board is left behind.
* On screen, the script shows your home folder as `~`, so your Linux user name
  doesn't appear in a screen recording of a run. It does show the board's
  address on your local network.

### Network

* **Scanning.** The board search connects once to port 9090 on each address
  in your local `/24`, and fetches the Jupyter page only from devices where
  that port is open. Only use it on a network you own or are allowed to scan.
  On a university or other managed network, network scans can break the rules,
  so set `BOARD_IP` (or `BOARD_SCAN=0`) there.
* **The RPC server** comes from TVM. It runs as root on the board, has no login
  or encryption, and accepts commands from any device on the network while it
  runs. Compiled code and input images cross the local network unencrypted.
  That's why the script stops the server at the end of a run that started it
  (section 3). Keep the board on a private network you trust.
* **Downloads** all come from official sources:
  * Ubuntu's package mirrors, through `apt`, which checks every package's signature.
  * GitHub (`apache/tvm` at tag `v0.8.0`) and PyPI, over HTTPS.
  * The tutorial scripts' own downloads, also over HTTPS: the pre-built
    bitstream and the cat image from the VTA authors, and the ResNet-18 weights
    from MXNet's model store.

### Recommendations for the board itself

These are PYNQ image defaults, not something the script changes:

* Change the board's default password: log in and run `passwd`.
* The PYNQ image's Jupyter server on port 9090 also uses a default password and
  runs code with full rights. Change its password, or keep the board on a
  network only you use.

---

## 9. Repository contents

| File | Purpose |
|---|---|
| `run_vta_pynq.sh` | The setup and test script |
| `README.md` | This file |
| `custom_images/` | Your images for the `custom` stage (only its README is committed) |
| `.gitignore` | Keeps your images, and any stray local files, out of git |

## References

* T. Moreau et al., *A Hardware–Software Blueprint for Flexible Deep Learning Specialization* (VTA), arXiv:1807.04188
* T. Chen et al., *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning*, arXiv:1802.04799
* *TVM-VTA on PYNQ-Z1: Complete Lab Tutorial*, Version 2 (Apache TVM v0.8.0 teaching edition, course material; not included in this repository)
* PYNQ-Z2 setup guide: https://pynq.readthedocs.io
* Apache TVM v0.8.0: https://github.com/apache/tvm/tree/v0.8.0

## AI assistance

Claude Opus 5.5 and Claude Sonnet 5.5 (Anthropic) were used to help develop
this project, including writing and reviewing the script and this README.

Using AI tools was permitted and encouraged by the course instructor.

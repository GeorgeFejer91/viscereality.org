# Atmungsraum Quest 2 APKs

## Developer 47 authored round continuity — 2026-12-03

Apply [developer47-authored-round-continuity.patch](../developer47-authored-round-continuity.patch)
to Developer 41 source `c3d2df89b644189efcf08279783e01d97a83f819`.
The resulting tree is `856df56dd6884d6ee7c0b037efec1e5a5a223552`
from source `0b49ebbb23672bacc36116d81f142fdb7cc41a9c`, based upstream on
`99352620fd79ec5cdcee71b47c2ba4056241af16`. Patch SHA-256
`3ed6a8a335a1ea617da7db313cae69867ddd07111a3da3ff26bfbfab26355444`.

The qualified build uses website inputs `5ecdbeefb53b017b7044d81d5ead1b3054d42272`,
the existing private visual profile and boot helper, SDK 207.0 and the
assembly switches `-Developer -WebRtc -MetaPlatformUpdate -MetaUpdateHelper -MainStudyAudio`.
The authored Hauptstudie includes its 19-second outro. Its completed writer
releases the reservation for a separate outro so the next automatic update
cycle can open. This build also includes the retained Polar fit on reconnect,
signed radius cues and specific calibration failures for small spans, large
spans and fits without a clear axis.

Signed `0.2.42-dev` / 47 is 169,545,035 bytes, SHA-256
`2ed39baab9b9513cb3809e7485f2438104bf2a41a15aec341dde104b5dbbdc73`.
The v3 signer SHA-256 is
`372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e`.
The lab Quest verified the installed bytes over Wi-Fi ADB. The paired Pixel
started a bias-off Polar Volume Hauptstudie, observed its natural completion
at 15:19 and saw the next update check pass automatically. A fresh Volume fit
and a new Probe recording started in the same process.

Meta build `1523186590880352` is active for Quest 2 on the private Developer
channel. The basic malware and detailed security scans passed. The PWA
advertises code 47 with minimum version code 27.

## Developer 41 participant plan binding

Apply [calibration-participant-binding.patch](../calibration-participant-binding.patch)
to Developer 40 native source `70c85fbb1c519b95ca2677c72989288e91f7a826`.
It reconstructs source `c3d2df89b644189efcf08279783e01d97a83f819`, tree
`a9eaa0337974409a7cb32757e99c47e21dc9eb82`. Patch SHA-256
`4e9193a27074a6d578a400135bc793fca29552b4f087cb5c743b49bc69029391`.
Use the same canonical assembly and audio inputs as Developer 40.
Signed `0.2.40-dev` / 41 is 73,678,912 bytes, SHA-256
`c326aa532e3e438b207af35940d17171f7fba29b79d3d6f7d2ef0befe08a9b37`.
The lab Quest confirmed the installed hash and canonical Developer signer.
Meta Developer build `1472952499237095` is active for Quest 2. The
basic malware and detailed security checks passed.

The Android command validates the optional preparation UUID and compares
the remaining plan with the verified package. JNI receives the original
participant record and its preparation ID for matching the fit.
The APK-bound Java regression passed 34 checks, including rejecting
a mutated packaged plan even when it carries a valid preparation ID.
The physical Volume fit completed both guided cycles at zero bias. A
later main-start attempt advanced the run generation, but the Quest
returned to IDLE before opening a writer. End-to-end acceptance remains open.

## Developer 40 calibration storage repair

Apply [calibration-storage-lock.patch](../calibration-storage-lock.patch) to
Developer 39 native source `3af8a77f429703550b1025fe87d59bd0094faaaa`.
It reconstructs source `70c85fbb1c519b95ca2677c72989288e91f7a826`, tree
`65c63764f7aee0bc7124eb5fa287de0eca2a2fea`. Patch SHA-256
`3871bbb2afda44ec68ad36904f5290151cee2aa4af1f8e744c3edc6ec995e1fc`.
Use the canonical Developer assembly and audio inputs at website source
`503316c0b3497278a0876dcb00e0d7dc84125de4` for this lock-only repair.

The Android build uses a nonblocking exclusive `flock` on the existing
attempt file so a live writer and recovery cannot own it at the same time.
Seven host capture tests passed and a Quest platform probe confirmed
lock contention and release on close. Signed `0.2.39-dev` / 40 is
73,678,911 bytes, SHA-256
`16f470ce09f9e7a7d6fdabd265dde33b17457f9bd6859584c327dc4195e83c0f`.
The lab Quest read back those exact installed bytes and completed both
guided Volume cycles at zero bias. The following Arm was rejected
before dispatch because the packaged-plan comparator included the
new preparation ID. Meta Developer build `1472920202573658` became
active for Quest 2 with both scans passed.

## Developer 39 calibrated Volume candidate — 2026-11-20

Canonical Developer package `org.viscereality.atmungsraum.developer`,
version `0.2.38-dev`, code 39, 73,678,911 bytes. APK SHA-256
`b18f54008000f1faba074b802374c331add9b5c601f644a6a031407e37e20811`.
The v3 signer SHA-256 is
`372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e`.

Apply [calibrated-volume-and-capture.patch](../calibrated-volume-and-capture.patch)
to Developer 38 source `5d053dba13b17f37924aba3b0c41d5b04b5348e1`. It
reconstructs tree `26abd1f02ec7e1cf90c0df0571ad427650f6b6c5` from native
source `3af8a77f429703550b1025fe87d59bd0094faaaa`. The patch is 179,484
bytes, SHA-256 `1a033b385118f85cbb958360c73e8ff3daf215dedb0f23002a79115e81d063b8`.
The canonical build uses the Developer signer, SDK207, the retained
private visual profile, and the approved Zen loop from website main
`857b61f`. It passed signed 900-second session closure, ARM64, APK v3
and 16 KiB alignment.

The attended test exposed a recording admission rejection before guided
Polar calibration. Rust 1.96 returns an unsupported error for
`File::try_lock` on Android. Controller State still reaches preview.

The new audio handoff stops the completed session's condition player
before the next Arm prepares its track. Status polling keeps its
preparation message in the panel. Polar Volume and Personal Tilt State
share the guided two-cycle calibration. Personal Volume applies a 600 ms
source-time output filter. Each admitted attempt stores app-private raw
Polar ECG and motion, clock evidence and a result. The native recording
binds the selected fit to an attempt when the phone supplies the matching
preparation ID and the Quest verifies it. The paired phone update plots
intended and actual sphere volume using signed renderer and cue evidence.

The lab Quest 2 accepted the exact signed bytes through File Manager.
It cold-launched through the standard Android launcher and remained
awake. The combined native suite passed 946 tests with six isolated
fixtures kept separate. Meta Developer channel `1529361979246951` shows
Quest 2 build `1472719655927046` active as version `0.2.38-dev` / 39.
The basic malware and detailed security checks passed. The paired Volume
rerun is waiting for the phone release.

## Developer 38 two-session candidate — 2026-11-20

Canonical local Developer package `org.viscereality.atmungsraum.developer`,
version `0.2.37-dev`, code 38, 73,617,469 bytes. APK SHA-256
`a6ed80c7b1c48e05aaa89fcc32658113f8d9a2f219a5b8fb89dc422da3cc3bda`.
The retained v3 signer SHA-256 is
`372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e`.

Apply [two-session-polar.patch](../two-session-polar.patch) to the documented
Developer 35 source `d114c54027995cff5095763ed11fc464cef959fb`.
It reconstructs native commit `5d053dba13b17f37924aba3b0c41d5b04b5348e1`,
tree `706f41dd2ef7c610d9626950a8f35d9b3e7c7181`. The patch is 108,143
bytes, SHA-256 `6143b75afc652c55cc200db1c60f0e9105d29e1ee32c367123c85921a1bf9a8a`.
Use the canonical assembly with the retained private experiment assets,
Developer signer and SDK207. Actual signed 900-second session closure,
ARM64 identity, v3 signature, 16 KiB alignment and exact patch tree
reconstruction passed. The serialized native suite passed 935 tests with
six isolated fixtures ignored.

The overlay includes the next-session coordinator, retained fit across a
verified same-strap reconnect, and zero-bias state tuning. The personal
classifier enters a direction at 0.14 calibrated spans/s and uses a quarter
of motion outside the display limits for slope, with the extra interval
bounded to one calibrated span per side. The 300 ms derivative filter,
0.055 spans/s exit threshold and visible 0–1 tilt remain. The existing Polar
ACC Volume route gains a 150 ms output filter. Its history resets on stale input or
a source or mapping transition and leaves the input to phase and
the fit unchanged. The tuner separately evaluates first-cycle endpoint adjustment.

The signed candidate was installed locally. After a headset reboot, an
attended session paused on a real Polar range disconnect, resumed with
the same fit and saved after 900 seconds. The next participant reached
ARMING with a second writer, where lingering condition-audio ownership
blocked the main timer. The [phone fixes](https://github.com/GeorgeFejer91/viscereality.org/pull/172)
have separate publication and physical acceptance. Developer 38 is a local
test build.

## Round audio rehearsal candidate 55 — 2026-11-20

Package org.viscereality.atmungsraum.rehearsal, version
0.2.54-round-audio / 55, 166,393,993 bytes. APK SHA-256
d47d54d9db5aa80894942c9fe606d3f1f35277f76d8677ad9dbf40ed0ea0fe8c.
The local bench v3 certificate is
da5553bd6b95e1b6fc2d8e15173b7100c332148ba087b39222cbecec45bf0568.
The distribution profile uses the retained signer for release updates.

The [round audio overlay](../round-audio-mix.patch) on the cumulative
native baseline and [full-round recording overlay](../round-polar-recording.patch)
produces native source tree bb776c9c790217ad01045527a3f1cbec850707e4.
Build with BundledAssets and MainStudyAudio. The signed package verifies
ARM64 OpenXR, the exact canonical MP3 and the session/audio catalog closure.
The full Haupt-Runde digital mix at 90% speech and 30% music measures
-24.0 LUFS with a -4.8 dBTP true peak. The local lab transport enumerated no
headset or phone. Installation, listening and Meta release remain pending.

## Authored full-round recording candidate 54 — 2026-11-20

Package `org.viscereality.atmungsraum.rehearsal`, version
`0.2.53-full-round` / 54, 126,265,473 bytes. APK SHA-256
`b86de5f4478e39f810cf62d56ff6a4aaad447baffe959ba5693491ae09943d8a`.
The v3 certificate matches signed authored code 52
(`da1e642f68f2516473269240c7bd325a43eab328878f323358891786cef8eb88`).

Apply [the recording overlay](../round-polar-recording.patch) to native
code-52 source `f6bcfd58b060e6ea21aef7c9152d5adf1b33a11d`. It reconstructs
tree `e95b3bfe6851ee50d2ac3d975c452ce85e434562` (source
`aa7fe24c8a02a6c4a1473e6085c958af1c602659`). Build with `-BundledAssets
-MainStudyAudio` and the retained rehearsal key. The original 900-second
shared-loop profile is still present. The verified authored plans include
the Probe introduction, Freie Erkundung instructions and full Haupt outro.
Full-round plans use the recordings selected in website base `74bd788`.

Actual APK v3, ARM64, 16 KiB alignment, session closure and all 67 contents
bound by the audio catalog pass. Host tests record and export Polar ECG,
motion and derived breathing with the existing writer and reject samples
after the media-ended command is queued. Device qualification and Meta
publication remain pending.

## Developer35 main signal recovery candidate — 2026-11-19

Local replacement candidate `0.2.34-dev`/35 uses native commit
`d114c54027995cff5095763ed11fc464cef959fb`, tree
`6cb5b7e2a07c22e3fcdabe412904ec776f8083f3`. Apply
[main-continuity-recovery.patch](../main-continuity-recovery.patch) after the
Developer34 Start-recovery source. The actual signed APK is73,613,376bytes,
SHA256 `65581cb8cb985e73ffcb15eb2dfcdfd07c5d75b7d5d12d963ea61c14b2d19bec`.
Retained v3 signer
`372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e`,
16KiB alignment, actual Android JNI compilation and signed900000ms session
closure pass. OpenXR/Meta loader and music asset hashes remain unchanged.

Software evidence:926 serialized native tests pass with6 isolated peers kept
separate; the Java/Rust audio owner passes4 host groups including11 native
integration groups; gateway tests cover84 boundary,30 rejection,36 BLE and77
trusted-member controls plus actual serialized Snapshot→PWA readiness checks.
The production Android35 Java projection compile, native boundary scan,
368 zero-skip PWA tests,454 GUI states and20 evidence-checker cases pass.
Real writer/export tests retain73 ECG+36 ACC samples per test packet instead
of applying the short classification window to old raw samples.

The first local35 candidate was rejected at startup verification because its
Wi-Fi adapter omitted the new fields. The replacement above is installed with
exact byte/version/signer readback and a normal MAIN/LAUNCHER launch. Actual
signed phone status now contains the5000ms policy and typed readiness fields;
it confirms IDLE, no writer/pending command, active phone control, Automatic
parked at minimum and audio stopped. At the user's request, calibration and
the main session have not started. Wearer pause/recovery and full-run data
validation remain pending. The final buffered sensor tail after producer cutoff
is separately unqualified. Meta still serves33; no35 upload is claimed.

## Developer34 Start recovery candidate — 2026-11-19

Version `0.2.33-dev`/34 is built locally from clean native commit
`e71ea147fccff9b6712de14a85d634563ad3b7cf`, tree
`5a868ed5cf4a6ce074bdbf8400d3b8e9fd76ce8e`. Reconstruct Developer32,
apply the published background-music overlay, then
[main-start-recovery.patch](../main-start-recovery.patch). The latter's exact
tree reconstruction passes. Use `assemble-apk.ps1 -CanonicalRelease`, the
retained Developer signer/private visual assets, SDK207 and helper3.
The build uses the assembly recipe at website commit `40e8442`; the later
all-profile music recipe is not needed to reproduce this canonical build.
The APK is73,625,661bytes, SHA256
`485f17aedd05bbba1ad8f0adaad8b09878aeeb41ed0844a9f72bb1730c138acd`.
Retained v3 signer
`372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e`,
16KiB alignment, exact OpenXR/Meta loaders, music bytes and actual signed
900000ms session closure all pass. File Manager's selected Quest2 install
confirms exactly those bytes and version34; this is a local install, not Meta delivery.

Compared with33, this includes the already-published background-music source
and repairs shared-loop Start recovery: delayed packets do not expire at the
audio-history deadline; admission still requires fresh input; missed/late
callbacks rearm a future full cycle at most twice. A definitive rejected Start
cancels only its original reservation, preserving still-valid calibration.
Native owner/session/carrier fences, unknown outcomes and duplicate receipts
remain protected. Terminal save/reset behavior is unchanged. The selected
audio owner also compiles against Android's actual boot class path.

Software evidence:912 native host tests pass, with6 isolated fixtures kept
separate; the real Java/Rust audio peer passes9 groups;83 gateway-boundary,
30 native-rejection,65 durable-mapping and134 coordinator/codec controls pass.
The composed gateway/authentication/enrollment suite and boundary scan pass.
All365 PWA/assembly/Java-interoperability tests pass with zero skips.
The older aggregate composition static check has stale pre-existing source
tokens; it is not reported as passing. The normal explicit MAIN/LAUNCHER cold
route activates automatic Polar connection and both streams. Personal calibration
completed and the wearer accepted tracking. The first main request advances
the timer after its next-cycle boundary. The attended main run then entered
ERROR at02:35.647 with its writer still open. Cues/stimulus continued; terminal
audio error cleanup reset the input to Automatic and cleared calibration.
The initiating failure was not retained before cleanup. This candidate is not
hardware-qualified. The published ERROR-writer phone recovery saved the partial
run and native status returned to IDLE with no writer or pending request. Its
11,835,517byte phone CSV matches the native final SHA256
`662f58daf483569956580434600c7910c080d3570efb3e7b8fc4914c1996c96a`;
saved:true/completed:false, writer drops0. Full900-second completion and data
custody remain pending. Meta remains33; no Developer34 upload is claimed here.

## Background music signed profile matrix — 2026-11-19

All candidates use native tree `06e8bf8bb7b23c407bc78474e4177f47aae3c1e9`.
Each signed APK passed v3, ARM64/16 KiB alignment, signed 900-second session
closure and an exact check of the stored `ji3ji3.mp3` asset. Developer 34
uses the established Developer signer. The local variants use the bench
signer. Bench 42 is installed on the USB Quest. Real playback and level
checks are pending a working authenticated link.

| Build profile | Code | Bytes | APK SHA-256 |
| --- | ---: | ---: | --- |
| Canonical Developer | 34 | 73,629,757 | `d32e96729c86c31861e32be414c39daecbf9a1d48af9395863730c219e4c1f49` |
| WebRTC bench | 42 | 73,277,159 | `422efd293402b745ea23db029f67b8e7c6a67194faccda3bdb9f9f7fd76aa72c` |
| Rehearsal, default panel | 50 | 73,055,102 | `3c5a15f5127b4c12ecc178eaa4dd9ad82fe709826c88fb5daa1f01bcc1056afb` |
| Rehearsal, closed panel | 51 | 73,055,103 | `e14ec1ca89bddb79a42434691df3704b83a2de84ea1eb4a1a250e58b38d86380` |
| Authored study audio | 52 | 137,000,857 | `e6f3087ea1d7d212b2c68e814f82e4740f50dbb78ba23f5d822804b432bf4ec2` |
| Local boot opt-in | 53 | 73,055,103 | `333147a7d4097972812483cf3f0f16cd042fda60ea39d9cfffe4a5f721d790ec` |

Use the default assembly, `-PhonePairing`, `-MainStudyAudio`, or
`-BootAutostart` to reproduce the local rehearsal rows with the recorded
version and retained signer. Historical APK candidates retain their prior
files and hashes.

## Background music Developer 34 candidate — 2026-11-19

Canonical package `org.viscereality.atmungsraum.developer`, code 34,
version `0.2.33-dev`, 73,629,757 bytes. APK SHA-256
`d32e96729c86c31861e32be414c39daecbf9a1d48af9395863730c219e4c1f49`.
Native source `f6bcfd58b060e6ea21aef7c9152d5adf1b33a11d`, tree
`06e8bf8bb7b23c407bc78474e4177f47aae3c1e9`. Assembly used
`-CanonicalRelease`, the retained original Experimenter profile and private
provider and Meta SDK207. Exact signed MP3, v3 Developer signer, ARM64 OpenXR,
16 KiB alignment and signed 900-second session closure pass. This is a local
release candidate awaiting paired-device playback qualification. The latest
published Developer channel build is 33.

## Background music bench 42 — 2026-11-19

Bench 42 supersedes the independently signed bench 41 for the lab Quest.
Package `org.viscereality.atmungsraum.webrtcbench`, version
`0.2.41-music-bench`, code 42, 73,277,159 bytes. SHA-256
`422efd293402b745ea23db029f67b8e7c6a67194faccda3bdb9f9f7fd76aa72c`.
It uses bench 37's retained v3 signer
`da1e642f68f2516473269240c7bd325a43eab328878f323358891786cef8eb88`.
Native source and build switches are the same as bench 41, with that signer
and the new version. V3 signature, 16 KiB alignment, signed session closure
and exact music, cue and OpenXR asset comparisons pass.

The USB Quest accepted the same-signer update from the stopped bench 37.
Installed bytes and the retained bench UID match. The existing Developer 27
APK bytes and process were confirmed across the install. The bench was left
stopped. The Quest reports no route to the PWA host and WebRTC signaling, so
a paired playback and listening check remains open.

## Background music bench 41 — 2026-11-19

Package `org.viscereality.atmungsraum.webrtcbench`, version
`0.2.40-music-bench`, code 41, 73,277,159 bytes. SHA-256
`da11546a24b331959560772675eb1f1f8125d83f3289d3c5411f5bf4cb83734f`.
Local v3 bench certificate SHA-256
`a2b77cdb4d784aac3d1a92113a7da63772da07852be5e5597534ff8b4a0e8672`.

Native source `f6bcfd58b060e6ea21aef7c9152d5adf1b33a11d`, tree
`06e8bf8bb7b23c407bc78474e4177f47aae3c1e9`. Reconstruct the Developer 32
tree described below, then apply [background-music.patch](../background-music.patch).
Assemble with `-BundledAssets -PhonePairing -WebRtc` and the version above.
The existing track is stored as `assets/atmungsraum-music/ji3ji3.mp3`, SHA-256
`6c83316b326b105465cb8c4b434a926f789d9aaf3014543ec477d5e6e0e546fa`.
Signature, 16 KiB alignment, original ARM64 OpenXR loader, exact music bytes,
74 unchanged authored guidance entries and signed 900-second session closure
pass. The APK is local. Audible Quest and paired-phone acceptance are pending.
Developer 32 remains the private Meta channel build.
## Developer 33: controlled running-app probe — 2026-11-19

Meta build `1470412299491115` is current in the same private Developer channel
`1529361979246951`, app `1459506690581676`, with Quest2 targeting and processing
`Complete`. Version is `0.2.32-dev`/33, 65,974,254 bytes, SHA256
`28e0b1e5f7eef8f4050ce555b75dfb15cab5deba657d6332884a8e8be9304b53`.
It uses the exact32 production source `fe22d7d4`/tree `a99d4eb8`, SDK207,
helper3 and retained Developer v3 signer. Signature,16KiB alignment and the
actual signed900000ms session closure pass. All98 non-metadata assets and both
OpenXR/Meta loaders match32; the three changed asset JSON files carry generated
paths, identity and binding hashes. The audio descriptor matches after run-path
normalization. No breathing or updater behavior was changed for this probe.

Reproduction uses the pre-music assembly recipe at public commit
`b48a21de144464692c335340310316fef622583c`, with explicit33/0.2.32-dev
version overrides. The later music recipe requires its additional native
overlay and is not the recipe for this intentionally unchanged-source probe.

The existing installed32 actor, PID20269, remained alive while33 was uploaded
and processed. No headset Store visit, restart, PWA update request, host install
or launch was performed during this preparation. The phone is in personal use
and was not accessed. The public latest hint is33; the qualification floor stays27.
PWA detection, a later restart-only comparison if needed, delivery and relaunch
are pending the wearer's return. Publication alone is not update-test success.

Attended delivery subsequently passed: one PWA Update tap at16:17:46UTC
found33 while32 remained open, about55minutes after publication. Meta replaced
the package at16:17:56 and the app relaunched automatically in a new process;
the wearer confirms stimulus return. Installed bytes exactly match the signed33
hash, and installer/initiator are `com.oculus.ocms`. There was no Store visit,
host install/launch or restart before delivery. SDK/helper3 relaunch causality
is not isolated. Propagation delay remains a hypothesis, not an inferred bound.
The phone required selecting the existing Quest again; saved membership and
automatic control recovered without new headset approval. Its live DOM then
confirmed33 and the exact new fingerprint. Automatic post-update phone rejoin
is a separate remaining acceptance item; see [PROJECT](../../for-ai/PROJECT.md).

## Meta Developer 32 publication — 2026-11-19

The user explicitly selected code32 for this private distribution/update test,
superseding the held27-to28 order. Exact signed32 below is now published as
Meta build `1470180652847613` in Developer channel `1529361979246951` for
app `1459506690581676`, targeting Quest2. The current-build table reports
`0.2.31-dev`/32 and processing `Complete`; the existing teen/adult audience
is retained. No helper or APK rebuild changed.

Initial delivery checks: the first actual Pixel PWA `check-and-update` command
completed a fresh native27 SDK check, but Meta still offered27. The package
observer initially confirmed installed27/process continuity. No host installation
or post-install launch substituted for the SDK/Meta/helper transition. The public
latest hint is32; required floor27 remains while this candidate is qualified.
Polar, full recording and relay acceptance gaps remain explicit.

Subsequent delivery is confirmed, with a qualification gap: two PWA checks while
27 stayed open reported latest27 despite32 being published. The wearer verified
Developer/code32 and a Store Update button, without pressing it. After kiosk
escape and a host baseline cold launch, the startup SDK check detected32 and
downloaded/installed it. Package replacement occurred at14:33:47UTC. Installed
SHA256 exactly matches the signed32 artifact; installer and initiator are
`com.oculus.ocms`. Helper3 requested fallback after replacement and the app
reappeared automatically. There was no host install or post-install host launch.
The wearer confirms the stimulus returned; the Pixel automatically rejoined
saved membership, confirmed active control and saved32's exact build identity.

Thus Meta delivery/relaunch/reconnection pass, but this is not a successful
PWA-only update detection test. Store inspection and restart both preceded
success; their individual effects are unknown. Keep32 installed for a controlled
successor test without an intervening Store visit. Required floor27 remains
unchanged while the remaining canonical acceptance is open.

## Startup permission guard: Developer 32 and bench 39 — 2026-11-19

Both local packages bind native commit
`fe22d7d402d2edfa912412777720685c571b4f5b`, tree
`a99d4eb89b05b170e89a10bfb45f11044807ecbb`. Apply the existing WebRTC overlay,
then the updater reconciliation and
[`startup-permission-kiosk.patch`](../startup-permission-kiosk.patch).
The exact current startup owner protects a real pending permission or Location
prompt beyond the generic kiosk timeout; normal escape resumes afterward.
The warm-relaunch retired Polar runtime remains a separate open issue.

| Property | Developer 32 | This-PC bench 39 |
| --- | --- | --- |
| Package | `org.viscereality.atmungsraum.developer` | `org.viscereality.atmungsraum.webrtcbench` |
| Version | `0.2.31-dev`, code 32 | `0.2.38-rtc-test`, code 39 |
| Bytes | 65,974,254 | 65,597,078 |
| SHA256 | `e93da23aa044d1f43b69c31e17c45f4fe456b54ccb71b7abe521c54f603463db` | `701b685c27f6c5a23b5b70023172dc328aa2336ef10d4a20428c5edd17d60c4f` |
| Meta updates | SDK207 / helper3 | Disabled |

Both use the retained Developer v3 signer
`372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e`.
Actual signed 900000ms session closure, signatures, 16 KiB alignment and clean
source capsules pass. All 74 audio entries, ten WebRTC assets, exact release
protocol and applicable LSL/OpenXR/SDK loaders match the qualified predecessor.
The lifecycle/watchdog regressions and independent review pass. Developer32
was initially local and uninstalled; see the subsequent Meta publication above.
Bench39
was installed in place on this-PC Quest2 with exact signed-byte readback after
fresh native38 `IDLE/rec:false/pending:false` confirmation. Its existing runtime
permissions and saved trust were initially retained. For the attended first-run
test, only bench permissions were revoked while stopped. The real Android
permission dialog remained top-resumed after 99 seconds, with the same process
and kiosk service running. The wearer then granted access and the stimulus
returned in that same process; native frames advanced and kiosk was armed again.

The Pixel initially retained build38 and needed fresh Bluetooth discovery before
it could attach39. An empty scan may have been caused by range, as reported by
the user. A subsequent chooser showed Quest2; selecting it reused the saved
membership. The PWA confirmed connection, bridge and active control and saved
39's correct fingerprint. A native status response alone had not established
that earlier. Specific LAN/relay transport qualification remains separate.

Bench39 remains local. The installed Developer baseline remains27;32 is now
published and28 remains held. Bench39 is stopped and normal
Meta27 has been relaunched. Explicit matching-code confirmation restored the
Pixel's Meta27 pairing. Fresh native27 readback confirms `IDLE`, no recording or
pending command, active phone control and kiosk ready-armed. Helper3 is retained.

## Reconciled Developer 31 local candidate — 2026-11-19

Package `org.viscereality.atmungsraum.developer`, version `0.2.30-dev`, code31,
65,974,254bytes. SHA256
`3f318be948cd3cee12570f56ed898d939b38b30fc5c14dfd452d0d98dd9589c6`.
The retained Developer v3 certificate remains
`372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e`.
Native commit `a7289a89d0ab092a0d5a9a89a6ef67f7cb36ff57`, tree
`310ee8870fce0de0108cc05891abdd309d976b09`, reconstructs from fixed27-r2,
the unchanged WebRTC overlay, then
[`updater-reconciliation.patch`](../updater-reconciliation.patch).

This combines Developer30 with the ambiguous duplicate-download repair.
Even with helper3, targetless SDK progress cannot select a queued payload as
the offered version. Require bounded positive cancellation, fresh version
validation and an owned completed download before the original install path.
No helper binary changes. The repair is RED on exact Developer30 and GREEN
with162 duplicate/63 service cases. All16 updater suites, actual production
Java compilation,11-source closure, gateway/pairing controls, independent
review and all361 PWA/assembly tests with zero skips pass.

Canonical assembly, v3 signature,16KiB alignment and actual signed900000ms
session closure pass. All74 baseline audio entries, LSL, OpenXR and SDK207
loaders match signed27. All10 WebRTC files are packaged, including the exact
release protocol. The isolated Windows build needed the retained LSL library
and a shorter source path for the shader compiler; failed attempts are retained
privately and are not APKs. This candidate is local, uninstalled and not on Meta.
The installed and published Developer baseline remains27;28 remains held.

## This-PC reconciliation bench 38

Package `org.viscereality.atmungsraum.webrtcbench`, version
`0.2.37-rtc-test`, code38, SHA256
`5cb50e248c6e39156cb369facb4a816f1cff3eb6b3f34a605bfa92d061c3feb5`.
This local bench uses the retained Developer certificate above, distinct from
the bench37 certificate recorded below. It selects the reconciled native
source with WebRTC and phone pairing, with Meta updates disabled. Signed
session closure passes and the installed Quest2 hash matches. Meta27 was
freshly observed `IDLE`, `rec:false`, `pending:false` before it was temporarily
closed for the side-by-side bench launch. Its package/data and helper3 remain.
The installed Pixel6a PWA reports `20261119-idle-refresh` in standalone mode
and automatically confirmed control of27 before the switch. Bench38 started
and reached Android's first-run permission flow. The wearer confirmed matching
code826276 on the headset, and the phone side confirmed the same digits. After
a cold process restart, saved membership rejoined automatically and recenter
received native confirmation over authenticated LAN HTTP. WebRTC relay is not
qualified by that result. The first pending permission flow exceeded the old
60-second kiosk guard and selected its escape path; a warm Activity relaunch
also retained a retired Polar runtime. Bench39 carries the first repair;
the second remains open. This is not an updater delivery result.

## Canonical Developer 30 candidate

| Build property | Verified value |
| --- | --- |
| Package and target | `org.viscereality.atmungsraum.developer`, Quest 2, `arm64-v8a` |
| Version | `0.2.29-dev`, code `30` |
| Size | 65,974,255 bytes |
| SHA-256 | `2dd8072510e84c512b35f93c2ca2caf375e5b1e143d64a4d87c87a153d92f412` |
| Developer v3 certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `d3548ec77cc2e39b7f5244b56be4fcb6fda0ecd8` / `da94a0c2c7b1acb60fa734fb9ca5cb4c0857c485` |

This is the selected private Developer candidate. It supersedes candidate
29 and carries the button-only Bluetooth-selected WebRTC pairing repair.
The [source overlay](../webrtc-native.patch) reconstructs the recorded
native tree from fixed27-r2. APK v3 signature, 16 KiB alignment and signed
900-second session closure passed. Independent package inspection verified
all 74 baseline audio entries, five particle/profile payloads, three
compiled shaders, five private provider assets, original OpenXR loader,
SDK207 loader, and seven WebRTC runtime and protocol files. The selected
DEX, manifest, Meta SDK closure and helper protocol remain bound to this APK.

Physical confirmation, reconnect, TURN, Polar, collection and Meta delivery
are still open for this candidate. Keep Developer code 27 installed and
retain code 28 for the guarded update test. The public version policy
continues to advertise code 27.

## WebRTC bench 37 with button-only pairing

Package `org.viscereality.atmungsraum.webrtcbench`, version code `37`,
version name `0.2.36-rtc-test`, 65,621,654 bytes. SHA-256 is
`8a2ab8b7bb7d3d85098217edf1b4f149c92f3551d7ef168fd3f12586933754da`.
The retained bench v3 certificate SHA-256 is
`da1e642f68f2516473269240c7bd325a43eab328878f323358891786cef8eb88`.
This bench uses the same native commit and tree as Developer 30. Package
alignment and signed session closure passed. The lab Quest accepted the
same-signer update from bench 36 and read back the exact installed digest.
The bench UID and Meta code 27 APK and process were retained. The Quest
returned to sleep after a bounded wake. Headset confirmation was not
observed on this bench.

## Canonical Developer 29 candidate

Package `org.viscereality.atmungsraum.developer`, version code `29`, version
name `0.2.28-dev`, and 65,974,253 bytes. SHA-256 is
`7cacbe9eff822d6a95e0b92e375b192a02ed76ef6df522e6b51fa811adc374d8`.
The v3 signer is the established Developer certificate
`372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e`.
Native commit `42508b1d0b9908aa18e37a9c5c09d1c899c7848f` binds clean tree
`e7eedd854fd26ab91cb02a0ef56f4eaa25f914e2`.

The canonical profile combines phone enrollment, the latest Bluetooth/LAN
discovery and WebRTC bridge, Meta Platform SDK 207 updates, and helper protocol
3. All ten WebRTC directory entries include the exact
[connectivity and release instructions](../webrtc/release-protocol.md).
The production SDK archive, header inventory and ARM64 loader match their
approved pins. Signed JNI/DEX/manifest closure, ARM64 alignment and the
900-second packaged session closure passed.

The private build inputs were reconstructed from signed fixed27-r2. Its four
particle arrays and visual profile, three compiled particle shaders, five
provider assets and OpenXR loader match the corresponding bytes in this
candidate. Fresh resolution preserves the baseline feature selection,
manifest and runtime settings. The two activation binding hashes reflect
the relocated input paths and provider manifest. Private inputs, signing
material and the APK remain in local release staging.

This build is retained as historical evidence. Candidate 30 supersedes it
for WebRTC hardware qualification. The recorded Developer channel baseline
is code 27, build `1465199570012388`. Code 28 remains reserved for the
staged update test.

## Held Developer 28 update-test candidate

Package `org.viscereality.atmungsraum.developer`, version code `28`, version
name `0.2.27-dev`, and 65,731,717 bytes. SHA-256 is
`111961aeeacf7bc46719ff81c3b9b585950f79570059d21762a64954aabf8295`.
Its v3 signature uses the same Developer certificate as codes 27 and 29.
Local reconstruction commit `4303b4f6f6b3e5fd2fcd0918685be191a8279d4f`
has the recorded fixed27 source tree
`358a0c910ba5d0a84c18ca064492f4978e35a4a4`.

This candidate prepares the existing 27-to-28 Meta update test. It uses the
reconstructed private baseline inputs, phone pairing, SDK 207 updater and
helper protocol 3, with the baseline transport features. Code 30 carries the
unified WebRTC runtime and bundled release protocol. Both APKs remain in
private release staging.

The signed code 28 passes ARM64/16 KiB alignment and the actual 900-second
session closure. All baseline assets apart from regenerated identity,
feature/settings and source-closure metadata are byte-identical. This
includes the runtime configuration, provider assets and audio. Original
particle arrays, visual profile and all three compiled shaders occur exactly
in the native library; OpenXR and both Meta native libraries match code 27.
The complete DEX disassembly is equivalent after accounting for the relocated
provider-manifest digest and its string-table references. The two Polar
source-closure hash differences are verified CRLF/LF differences.

Code 28 is built and held, with hardware and Meta delivery unqualified.
Preserve the actual Meta-installed code 27 baseline. Observe its native
`RUNNING` / `rec:true` before clearing the staged successor hold, then follow
the recorded [update acceptance sequence](../../for-ai/BOOT-KIOSK-UPDATE.md).
No upload, channel assignment or device installation established these build
checks. Meta continues to serve code 27.

## WebRTC bench with listener-aware Bluetooth discovery

Package `org.viscereality.atmungsraum.webrtcbench`, version code `36`,
version name `0.2.35-rtc-test`, 65,621,655 bytes. SHA-256 is
`f489b841e76c29a2e425fe4ce878c052f62c1e1b175dc72d5410e43700a26713`.
The retained bench certificate SHA-256 is
`da1e642f68f2516473269240c7bd325a43eab328878f323358891786cef8eb88`.
Native commit `42508b1d0b9908aa18e37a9c5c09d1c899c7848f` binds tree
`e7eedd854fd26ab91cb02a0ef56f4eaa25f914e2`. The
[native source overlay for code 36](https://github.com/GeorgeFejer91/viscereality.org/blob/0304433cb54e021e2f75da23381f05c87256463b/atmungsraum/quest/webrtc-native.patch) reconstructs that tree
from the signed fixed27 baseline. Assemble the bench with the pinned
bundled assets, `-PhonePairing -WebRtc` and the existing bench signer.

Bluetooth discovery now advertises LAN endpoints only while the native
gateway is listening. A contended bind still permits the trusted WebRTC
offer. LAN endpoints return after the current owner binds successfully.
The gateway host suite, 59 focused phone and WebRTC tests, all eight
assembly checks, APK v3 signing, ARM64 alignment and signed session
closure passed.

The lab Quest accepted the signed in-place update with matching installed
bytes and retained bench UID and grants. Code 36 reached Prepare, reported
valid tracking and advanced native frames from 162 to 314. The baseline
process remained running during the test and the bench listener was
unavailable. An uncached Bluetooth read then confirmed zero LAN endpoints
and a well-formed WebRTC offer in the bench payload. The same Meta code 27
process and the installed Pixel PWA were restored. Physical pairing and the
same-owner physical rebind test remain open.
[Verification](../../for-ai/VERIFICATION.md#listener-aware-bluetooth-discovery--2026-11-18).

## WebRTC bench with bundled connectivity and release protocol

Package `org.viscereality.atmungsraum.webrtcbench`, version code `35`,
version name `0.2.34-rtc-test`, and 65,621,655 bytes. SHA-256 is
`c6883fde2998abb48ca90bf724e744ec39915962b5a3e94a1b9af2be045bdf97`.
Native commit `013f0a4980cd61fd23b99f3d93bd48c69a990382` binds tree
`6e8de26f24fdded1b433348c99eea4ec4eba5be7`. The DEX and six WebRTC runtime
files match bench 34 byte for byte. The [protocol](../webrtc/release-protocol.md)
is included at `assets/atmungsraum-webrtc/release-protocol.md`, SHA-256
`be01f82a215d16ba70587f6da1933f7834636a5d9500992b73d1ed5178d4ef53`.

The retained bench signer, APK v3 signature, ARM64 and 16 KiB alignment,
all ten bundled WebRTC directory entries and signed session closure passed.
The lab Quest 2 upgraded the idle bench app to code 35 with matching
installed bytes, retained UID and grants. It then reached foreground
Prepare with valid tracking and advancing native frames. The original
Meta Developer code 27 process returned to Prepare after the bench exited.
The Pixel resumed the current standalone PWA with its saved pairing.
The [startup evidence](../../for-ai/VERIFICATION.md#signed-webrtc-bench-35-startup--2026-11-18)
records the bench listener state and the pending physical network rerun.
The private Meta channel still serves fixed27-r2. The unified Developer
build needs its retained signing and Meta SDK inputs and the canonical
release checks in the bundled protocol.

## WebRTC bench with durable AudioTrack completion evidence

Package `org.viscereality.atmungsraum.webrtcbench`, version code `34`,
version name `0.2.33-rtc-test`, and 65,617,468 bytes. SHA-256 is
`0df04b315eff4dc1974ef592f18d0a4ea3211ddb57e990a4783bdcc9dd4a7f19`.
Native commit `013f0a4980cd61fd23b99f3d93bd48c69a990382` binds tree
`6e8de26f24fdded1b433348c99eea4ec4eba5be7`. The retained bench certificate,
v3 signature, 16 KiB alignment and signed session closure passed.
The lab Quest's installed bytes match and the app UID and grant set were
retained. The normal launcher reached Prepare with a native submitted frame.
The bench was then stopped and Meta Developer code 27 was restored to Prepare
with a native submitted frame.

The new native event retains the precise completion and observed AudioTrack
head. The host exercises the supported Polar modes, the exact boundary and
overshoot, retirement, and preservation through writer finalization. A worn
900-second session and the authenticated Pixel recording path remain open.

## WebRTC bench with LAN listener recovery

Package `org.viscereality.atmungsraum.webrtcbench`, version code `33`,
version name `0.2.32-rtc-test`, and 65,609,276 bytes. SHA-256 is
`fd68e9680aef2286c478d8e3958f7cfb577ef602206619e698ca18a4eac902f5`.
Native commit `d95964ece73f8b3f821e90ea1493b187837fcbca` binds tree
`388e9d00eb9206a997db1f1b0e011d025476b478`. The signed session closure, retained
bench certificate, v3 signature and 16 KiB alignment passed. The installed
Quest digest, app UID and granted permission set matched the upgrade checks.

The physical Quest recovered port 8766 after its release in 0.93 seconds
with the same process and panel owner. The installed Pixel authenticated
code 33 on the recovered gateway, then matched the original native Recenter
receipt over the ordinary WebRTC route in a separate RustDesk run.
[Verification](../../for-ai/VERIFICATION.md#quest-gateway-listener-recovery--2026-11-18).

## WebRTC bench with target signaling startup retry

Package `org.viscereality.atmungsraum.webrtcbench`, version code `32`,
version name `0.2.31-rtc-test`, and 65,609,275 bytes. SHA-256 is
`15eb7c224edfc989d49e9c47f512c10010f53fe84228b289a53a142626289eb6`.
Native commit `31ca0b6898156ec0728b8c862f273e8e78684826` binds tree
`894fb869fa71c787372cdb514c68d380b0fa2488`. The bundled
`atmungsraum-webrtc/target.js` SHA-256 is
`e3417be0b2f3d997b869ffdb0380982822e03b14b83716817f99fe6a05300041`.
The retained bench signer, v3 signature, ARM64 alignment, exact WebRTC
assets, and signed session closure passed. The lab Quest installed digest
matched and the UID and six startup grants were retained.

On the focused Quest 2, one injected startup rejection led to one retry
and one announcement of the same offer in 3.1 seconds. Both test pages
and the headset power policy were restored. The installed Pixel's paired
companion still reported Bluetooth searching with both APKs active. The
[physical retest](../../for-ai/VERIFICATION.md#quest-target-signaling-startup-recovery--2026-11-18)
records the exact evidence and remaining checks.

## WebRTC bench with Bluetooth offer admission

Package `org.viscereality.atmungsraum.webrtcbench`, version code `31`,
version name `0.2.30-rtc-test`, and 65,609,275 bytes. SHA-256 is
`8e04be6bdf6cc9be1dff20fda0365390c7cfcf2be70ca95b6cfc1e7d67cbed09`. Native
commit `31ca0b6898156ec0728b8c862f273e8e78684826` binds tree
`894fb869fa71c787372cdb514c68d380b0fa2488`. The retained bench signer, v3
signature, ARM64 alignment, exact WebRTC assets and cold session closure pass.
The installed Quest bytes match the signed build, with its UID and six startup
grants retained.

The physical Pixel established authenticated native status in 19 seconds with
an initially empty temporary pairing slot and the real commissioned Android
companion. Bluetooth reached ready, phone and Quest proof succeeded, and
the Pixel selected relay-to-server-reflexive ICE without a chooser or code.
The normal app document and saved pairing were restored after the test.
Meta Developer code 27 remains the official baseline.

## WebRTC bench with shared-scheduler Polar recording clocks

Package `org.viscereality.atmungsraum.webrtcbench`, version code `30`,
version name `0.2.29-rtc-test`, and 65,609,276 bytes. SHA-256 is
`407b08027f67b95767bc7f7210ff4505dc66de720759571b9686edbef5294f01`. Native
commit `a22cd4f5ea193a540b5c9a8c9d68c4c379b6dd9d` binds tree
`9d28cec692f0bcdf03be2d342ab231006a5eaabe`. The bench signer, ARM64 identity,
ZIP alignment, nine WebRTC assets and cold session closure passed.
The lab Quest reports the exact installed bytes, retained UID and six
startup grants. The physical launch and recorder verification remain open.

## WebRTC bench with Controller State CSV v4

Package `org.viscereality.atmungsraum.webrtcbench`, version code `29`,
version name `0.2.28-rtc-test`, and 65,605,180 bytes. SHA-256 is
`163d7e694f03b4f7ac2ca477d71cbd2290888a0020d6443e311ac06e62e4aa0e`.
Native commit `ddf0b2440452678df397b0664d1198fbcf36b866` binds tree
`877d3a7c045a867c1ceef3d6d3ab5bc7db2e963b`. The v3 bench signing certificate
matches code 28. The ARM64 package, ZIP alignment, all nine WebRTC assets
and cold session closure passed. The lab Quest reports exact installed
bytes, the same app UID and three retained Bluetooth grants. Physical
foreground launch and recording checks remain open.
Its [pinned native patch](https://github.com/GeorgeFejer91/viscereality.org/blob/699687eea2dc9f30acc6edb36e7a1a141538f83d/atmungsraum/quest/webrtc-native.patch)
reconstructs the exact code 29 source tree.

## Managed commissioning WebRTC bench on Quest 2

Package `org.viscereality.atmungsraum.webrtcbench`, version code `28`,
version name `0.2.27-rtc-test`, and 65,605,180 bytes. SHA-256 is
`6b7692b6d4109348e9d4b6e4d08f4a0d915df89dc542b485f278956f31a4f5e2`.
Native source tree `c0b2c0fa6e198d6af9edb1d8532bcf7bda9c751f`.
The v3 signature, ARM64, alignment, selected WebRTC assets and cold
session closure pass. Installed Quest 2 bench bytes match the signed
digest. The [pinned WebRTC patch for this APK](https://github.com/GeorgeFejer91/viscereality.org/blob/56e4d66a54417aebaef2b9f522ba386c2c4f6a94/atmungsraum/quest/webrtc-native.patch)
reconstructs the bound tree above. See [bench code 29](#webrtc-bench-with-controller-state-csv-v4)
for the current install. [Build and verification instructions](../README.md#webrtc-candidate)

This is the test package for the managed phone's first WebRTC connection.
The separately identified Meta Developer and rehearsal routes continue
under their own entries. The headset's attended launch and network,
Polar H10 and collection verification remain open.

## WebRTC bench installed on lab Quest 2

Package `org.viscereality.atmungsraum.webrtcbench`, version code `27`,
version name `0.2.26-rtc-test`, and 65,601,084 bytes. SHA-256 is
`8bb5637f490515e6cd9deff620ba1af47edd326bd67ad0b5810fc5eaf4613a3b`.
Native source tree `8e7dbbce2a9132fe3e0b54617bed8d21f956d0c2`.
See [the WebRTC bench recipe](../README.md#side-by-side-quest-2-bench-install).

The candidate passed the v3 signer, ZIP alignment, ARM64, WebRTC asset and
cold session closure checks. Lab Quest 2 Package Manager reported the new
package and the pulled base APK matched the signed digest byte for byte.
The Quest still listed Developer fixed27-r2 and rehearsal code 19.
First launch and the physical network and H10 checks remain pending.

## WebRTC rehearsal candidate

A separate lab candidate uses package `org.viscereality.atmungsraum.rehearsal`,
version code `27`, version name `0.2.26-rtc-test`, and 65,601,084 bytes.
SHA-256 is `9f1246d9e8b0c6709b2be3c04cc472c011454f05c701261498622b4a842844f8`.
The native tree is `8e7dbbce2a9132fe3e0b54617bed8d21f956d0c2`.
See [the build recipe](../README.md#webrtc-candidate).

The signed APK passes v3 verification, ARM64 and ZIP alignment, the cold
session closure and all six byte-level runtime WebRTC asset checks. The lab
test APK was built with the rehearsal signer and is available for the
physical WebRTC acceptance matrix. The signed Meta Developer APK and held
successor have their own lifecycle below.

## 0.2.26-dev — fixed Meta27-r2 installed on the lab Quest 2

Signed27-r2 is65,731,718bytes, SHA256
`6f14707053fc9c07b611485deebfe8554a71b405892e8678f2c7f4bb2d8e398b`.
Source4edf4b89b754c57bd062d4695233ede34c8de256/tree358a0c910ba5d0a84c18ca064492f4978e35a4a4;
cumulative patch2,368,442bytes/SHA256
`5c6e49967f7150fbb1e30390b92ed02aa81906e646e52d5b25dcc986ff070723`.
The accepted update retains the exact SDK response/continuation during a busy
native owner read. Confirmed retirement still stops it. UNKNOWN cannot grant
install, send SDK effects or repeat helper ARM/install/queued exit. New internal
nativeObservedFence(IJJJ)I is verified alongside the legacy boolean JNI.

Independent qualification passes1138 checks and63 rejecting negatives. Actual
DEX matches the independently compiled frozen source;973 instruction/metadata/
exception bindings and21 groups pass, including298 owner methods/12 groups.
The35 unchanged original repair hashes and4 specifically reviewed replacements
retain protected cancellation and late-main-thread deadline guards. Original
73 audio assets/catalog, private payloads, SDK207/helper3, signer, controller-only
manifest and900000ms contract remain verified. Rust907/6 ignored, all14 updater
host suites, production110-source javac, arm64 typecheck and actual audio join pass.

Meta build1465199570012388 is current in the private Developer channel. Malware
and detailed security passed; Quest2/13+, private access and Require Latest
unchecked remain. Public minimum/latest is27. Helper3 needs no new installation.
On 2026-11-17, Quest 2 reported code 27 and Meta as both installer and
initiator. The installed base APK and the lab PC copy both matched the signed
fixed27-r2 digest above. The headset was asleep during readback. The exact
update trigger, immersive relaunch and 27-to-28 running-session test remain
open. Version-only28 is held until actual27 is RUNNING/rec:true and root
releases it. Revoked27-r1 is never an upload target.

Attended PWA continuation also reached exact27-r2. Meta advertised27 but first
installed the cached26 download after DUPLICATE_REQUEST. The wearer confirmed
the Meta store Update button; helper3 then detected installed27 and automatically
relaunched it. Exact installed SHA256, a new focused process and reconnected PWA
27/updated/active-control confirm the result. No host install/launch/stop/reboot.
This is not an unattended-update pass; retain the older queued-download issue
and keep28 held until actual27 RUNNING/rec:true and root release.

## 0.2.25-dev — published repaired Meta26-r3, attended guard issue open

Signed26-r3 is65,735,811bytes, SHA256
`7075f6e6cd16cbafd1c43e9ecd465d0b5808c75b0816d98946ae9eb6c8e64e47`.
Native source2f41df0acbc5b82e293c2da22310f0ef6e1204d4/tree70e032356b72a374b9cd01f3483dff6428608958;
the [code26 source snapshot](https://github.com/GeorgeFejer91/viscereality.org/blob/5f3b3756ce44332621db96b910bcc4005b283006/atmungsraum/quest/native-source.patch) is2,350,099bytes/SHA256
`bfeaaad65be614c1889ab3adb721fca4a3094ce371b6afbd265644c786936304`.
It preserves optional authored source while keeping default73 audio assets and
the900-second loop. The PWA can end preparation through a correlated actual
park; actual recording still requires original confirmed save/writer cleanup.

Independent signed qualification passes1135 checks and39 rejecting negatives:
832 compiled instruction/exception/metadata bindings with20 semantic groups,
the original39 repair paths/6 groups, signatures, unchanged SDK207/helper3,
controller-only permissions,102 ZIP entries and original audio/private payloads.
Meta build1465122190020126 was published in the private Developer channel; malware
and detailed security passed. Quest2/13+ and Require Latest unchecked remain.
At that release, minimum/latest was26. Helper3 has not changed.

Attended PWA25 found26 and downloaded262,144/8,246,427bytes, then reported
native-owner-retired before installation or helper handoff. Existing25 and26
can conflate temporarily unreadable native locks with actual owner retirement;
the exact failed predicate was not logged. This hardware failure is not a
successful PWA installation. Fixed27-r2 is now published; the user's agreed
next sequence is install fixed27, then test updates toward held28. Old26-r1,
26-r2 and version-only27-r1 stay revoked/unpublished. See the active PROJECT
checklist for current evidence and remaining hardware gates.

## 0.2.24-dev — published repaired Meta code25-r2 baseline, 2026-11-17

Repairs R1/R3/R5 from the [implementation review](../../for-ai/REVIEW-2026-11-17.md).
Native source `f5ea725cb04a4faabc6a424ee98d109f23d2303f`, tree
`df5d27ebdb8f91a1d717cf29ead5d6af32c8ac0d`. The [code25 source snapshot](https://github.com/GeorgeFejer91/viscereality.org/blob/0a7fb2439d249436d7b954c634d5924798549379/atmungsraum/quest/native-source.patch) is
2,208,323 bytes, SHA256
`0b8f3fafcf901b74531f0f58635a7e054f6340f84fc5a15ce3b82715e3656b7f`;
isolated-index reconstruction reproduces the exact tree.

Signed25-r2 is65,698,950bytes, SHA256
`226b90cedc56b7b44a8cdba885260ca280c59fce381341a9d7f5677a3e027951`.
Independent qualification passes1114 checks, including39 actual signed DEX
method paths and6 compiled flow guards. Immutable24 and seven damaged instruction
variants fail the new guard. Same signer, SDK207/helper3, controller-only
manifest, private visual/audio payloads and900-second configuration are verified.
No future main-study/probe audio authoring is activated in this build.

Technical clock/source or spontaneous player faults preserve selected Polar
visual state while retiring input readiness, model and confirmation evidence.
Explicit operator recovery retains its temporary Automatic behavior. Protected
intentional exit waits for durable helper cancellation plus writer ACK; the
queued-update exit keeps its watch. Expired main-loop handoffs cannot change
kiosk state. Native896 tests/6 intentional ignores, all14 updater suites,
Android34/36 compilation and scoped/integration reviews pass.

Meta build1464859736713038 was published in the private Developer channel. Malware
and detailed security passed; Quest2/13+ and Require Latest unchecked remain.
At that release, minimum/latest was25. Actual lab Quest25 has matching published
APK bytes. The idle23 ADB reopen bootstrapped that SDK/Meta installation and
does not prove a PWA-triggered update; actual phone-triggered checking while
parked25 is confirmed separately. Old25-r1 is revoked as an upload target.
No helper APK update is required for these main-app fixes.

## 0.2.25-dev — revoked unpublished code26-r1 version-only probe, 2026-11-17

Signed26 is65,698,947bytes, SHA256
`627ec300468873bc09369d5b1516cec648435c031ece40a703913ce6adb9db2e`.
It uses the same sourcef5ea725c and passes1229 checks, including unchanged DEX,
SDK/audio/private assets and all39 repair instruction paths/6 flow guards.
Main native machine code and all other bytes match25 apart from the closed
activation binding and nonloaded compiler-symbol numeric suffixes. It remains
private, **unpublished and revoked as an upload target**. It lacks the new
preparation-end/update repair and must not be published. The reviewed integrated
26-r3 replaces it; updater-only26-r2 is also a revoked unpublished intermediate.
A new version-only27 may be released only after repaired26 is actually recording
and the coordinating agent releases that attended running-session test.

## 0.2.23-dev — published Meta code24-r2 baseline, 2026-11-17

Source `0c82ff5744c037f4e01127d1188bbfc81bb8c873`, tree `2444f55f83d0cc02e7c45ac83c4007145889356f`.
The cumulative public source patch is2139506bytes, SHA256
`6b6e30b9ce2885157285a7c9017e849ffb09173f0b05e93e34c5a4d652755aa3`; isolated-index reconstruction matches that exact tree.

Signed24-r2 is65,694,854bytes, SHA256
`7b8709dd669aa4a33eb689f52456b9bf3525133e7bbf16491514703a1225105c`.
Independent qualification passes1106 checks including actual signed DEX duration,
health/power/private routing,54 Java codec controls and the selected native parser.

Both codecs now obtain Arm/Start duration from the validated packaged closure:
selected main900000ms, generic rehearsal30000ms. Exact integer validation remains
before JNI. Actual Java/D8 emitted requests and the unchanged selected native
parser pass; the previous23/24 DEX fails the new compiled-request guard.

Authenticated LAN status adds current-connection Polar signal/contact health and
actual battery readings for Quest, optional Android controllers and Polar. Skin
contact is not inferred from ECG/ACC. Unknown/unreported batteries remain null.
The optional Polar read uses the existing GATT serializer; missing callbacks
retire only the exact transport through existing recovery. No unknown read replay.
Guest, relay and compact BLE strip the new private telemetry. This adds no
recording/admission or classifier authority.

Independent reviews pass. Host checks: duration54/D8 plus actual native parser;
remote64/integrated134, authenticated power89, WiFi/BLE projection, Polar health47
and serialized battery22. Meta build1464488216750190 is current on the private
Developer channel, Quest2/13+, malware and detailed security passed, Require
Latest unchecked. Public minimum/latest24 and the matching PWA are live.
Actual installation/contact/battery acceptance is deferred at the user's request;
last headset readback remains Meta23. No host installation/restart for24.

## 0.2.24-dev — revoked code25-r1 version-only update probe, 2026-11-17

Signed25 is65,694,854bytes, SHA256
`a8a2de290680fcfa76820839ae848c8886406dfd6b5ae559599dd5a3e78b208b`.
The same source0c82ff and actual DEX/SDK/audio/visual payloads match qualified24;
1100 signed-package checks passed. It remains private and **unpublished**, but is
now **revoked as an upload target** because it lacks the review repairs. Use the
repaired25-r2 baseline above and a new held26 successor for the deferred test.

## 0.2.22-dev — repaired Meta code23-r2 baseline, 2026-11-17

The earlier23-r1 is revoked as an upload target after the attended Meta22
Haupt-Runde Arm exposed a separate participant-plan validation mismatch and
failure-reporting gap. No recording started from that failed request.

Code23-r2 is current in the private Developer channel as Meta build1464364696762542,
Quest2/13+, malware and detailed security passed, Require Latest unchecked.
Signed APK65,690,757bytes, SHA256
`c1f3c0a380062bbd15b789d860f1ac583f96bf58bc3ebf271d823ef6a8585bd7`.
The actual installed APK matches those exact bytes, with installer and initiator
com.oculus.ocms. New PID13371 submits advancing focused frames. Root explicitly
restarted only the stuck idle22 app;22's SDK dispatches install/relaunch, followed
by the helper's fallback request and the actual23 process. No host APK installation
or host23 launch. This does not establish a fresh reboot or a running-session update.

Repaired source is `f24bd09a36c34d93b619a0f12f3160f4f7f48d84`, tree
`0cc29137a38885e73b89652db6490d175f8926c3`, including plan-binding commitd8998233.
The cumulative patch is2050779bytes, SHA256
`5c76c91d68b3a78e4b57a964edd4b697f9e974f8b51adc1a14ba0b6eb7f18016`;
an isolated index reconstructs that exact tree from the pinned upstream base.
Selected main preparation now verifies the continuous900-second loop plan.
Original Arm failures are correlated and distinguish proven non-dispatch from
uncertain execution, with same-ID read-only reconciliation and no effects replay.

Generated-binding28, remote64, integrated codec/coordinator/Shell134, terminal27,
all four Java host suites and PWA297 checks pass. Independent review closes the
identified lineage, headless and local-presentation issues. Rust source retains
the previously passing888-case host suite (five intentional ignores).
Signed23-r2 inspection passes1073 checks, including new Arm/validation DEX closure,
same signer, SDK/helper/private payloads and900-second session closure. The then-current public
minimum/latest was23. Actual Arm/Start and manual-input physical acceptance remain
pending. Version-only24 (`0.2.23-dev`,65,690,758bytes, SHA256
`41040098f417209dceebc5347997af04dcd133b7ba7ca71389aae03aefb1a8d5`)
passes1071 checks with identical DEX/audio/visual/SDK payloads and the same native
source. Both signed23 and24-r1 subsequently fail the actual emitted-duration
contract: codecs send30000ms to a parser requiring900000ms. The actual23 Arm
is cleanly rejected, with no recording started. Code24-r1 is revoked as an upload
target; repaired24-r2 and a held25 probe will follow new compiled-request qualification.

## 0.2.22-dev — superseded code23-r1 candidate, 2026-11-17

Signed Developer code23 is built from native
`453af6f4efa9fef823670b4a441a37d6feaba9c6`, tree
`e1029a45215e831b2d847bbc7265d8d6f5e1fe86`.
Size65,690,757bytes; SHA256
`36584597afbae13db4cf0adfe6bbda61a6d498c319023c7e42d51795e0a3dca3`.
Certificate remains
`372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e`.
The public cumulative patch is1,981,101bytes, SHA256
`1c0e53135586e68a9314cfec1ca6212db71a9887b4c1d50e76cb4cb13295e138`;
isolated-index application to the existing pinned upstream reproduces that tree.

Changes: fixed Controller State starts phase classification without the unrelated
120-frame volume calibration. Selected manual Controller/Polar input loss retains
the last diagnosed inhale/exhale/hold and integrates it at the original bounded
render rates. New app/input retires old phase/confirmation history; data readiness
and native session/update admission remain authoritative. Configuration/activation
rejection retains its original reset. This is not a change to calibration fitting.

The retained build recipe keeps the22 private inputs, SDK207 pins, signer,
helper3 integration and controller-only policy. DEX, SDK/helper implementations,
visuals and audio payloads are byte-identical to22; only expected generated
identity/bindings/settings, compiled manifest/version, main Rust library and
signing records differ. Android release compilation, actual signed-APK900-second
session closure, independent signed-package inspection and16KiB ZIP alignment
pass. Final default native host suite passes888 with five intentional ignores;
independent source review passes. Private artifact/capsule/verification are retained
in the lab; no private visuals or APK are added to this public repository.

This23-r1 was never uploaded to Meta and is revoked; use the repaired23-r2
candidate above. Neither Meta delivery nor physical startup/tracking-loss behavior
was qualified forr1. Its PWA companion is20261117-auto-control (PR41/Pages44072213706).

## 0.2.21-dev — code22 automatic boot/update acceptance, 2026-11-17

Code22 is current in the private Developer channel, Meta build1463496130182732,
Quest2/13+, malware passed and detailed security All tests passed. Signed APK
65,686,662bytes, SHA256
`e0de22c7f8f54bcec85b49caddea2bab21f66fc55dd98689241aca7a0645c94a`.
Source1cd5ee3/treea9dc76d and signer remain the21 values below. All169 independent
package checks pass; its DEX and payload/audio match21, with version and joined
activation bindings accounting for expected differences.

The actual Quest2 boot12→13 automatically launched the Meta21 baseline. Native
logs captured its own DownloadSuccess, subsequently issued downloaded progress,
and SDK install dispatch. Meta installed exact22 bytes at02:26:01; UID10159 and
installer/initiator com.oculus.ocms were retained. Helper3's fallback request was
captured at02:26:02.893, followed by the new22 process and advancing FOCUSED
frames. Android's final activity launcher is Quest shell; the helper request is
directly logged, without claiming it was the sole winning launch request.
The user confirmed automatic stimulus and PWA22, with no manual update trigger.
Root issued only the authorized reboot, with no host main APK install or new
app launch after it. This qualifies the normal SDK boot/update/relaunch lane.
The duplicate/queued lane and disconnected-PWA notice retain software coverage;
their distinct physical acceptance is not inferred from this run.

The required/latest policy is22. The
[collaborator setup handoff](../../for-ai/COLLABORATOR-QUEST-SETUP.md) covers
provisioning another headset with Meta distribution and the signed helper.

## 0.2.20-dev — code21 monitor3 Developer release, 2026-11-17

| Property | Qualified value |
| --- | --- |
| Package / release | `org.viscereality.atmungsraum.developer`, code21 / `0.2.20-dev` |
| Size / SHA256 |65,686,662bytes / `20d785e40b067fae41bc5eaae9c02b87c14f9103fa76f0cb580c969c386c8d91` |
| Native commit / tree | `1cd5ee3b69550912b5d942e8ca893a25f1a7f361` / `a9dc76d2014f915d7ac7d9756fc581346dad5faa` |
| Cumulative source patch |1,939,646bytes / SHA256 `c8756d19bb41a1e97c1a69d156e3e20f81eb49ac2b5a86396aa46dbd329a9350` |
| Certificate SHA256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |

Local signed-package qualification passes169 checks. Main21 requires explicit
helper monitor3 capability before a queued-update exit. Its exact helper
package visibility query and complete11-source SDK closure are bound into
resolution and actual compiled artifacts. A first build stopped before
compilation because the strict closure gate caught a missing inventory entry;
the corrected source and fresh build retain that strict gate.

All15 retained private input files, all85 functional payloads and all79 audio
assets remain. The91-asset inventory retains88 exact bytes; generated identity,
lock and settings account for the other three. LSL/OpenXR bytes remain. Main
native executable code matches20; allocated sections differ only by the joined
activation bindings. Controller-only input, calibration and900-second main
remain. No new public study audio is activated.

Helper3 is separately signed with the same certificate and installed once on
the authorized Quest, with exact byte readback, retained UID and overlay grant.
It observes actual package/version and first-focused startup acknowledgments;
there is no download expiry or estimated Meta relaunch grace. Launch-started
alone does not complete the monitor. Explicit disable atomically clears the
watch, and cancellation persistence failure is reported.

Code21 is current in the private Meta Developer channel as build1463458816853130
for Quest2 and13+, with malware passed and detailed security All tests passed.
Its exact Meta21 baseline and subsequent22 boot/update acceptance are now
verified as described above. No main21 or22 APK has been installed by the host.
Prior19 and20 were actually Meta-installed;
20 replacement after the app closed did not prove the new monitor path.

## 0.2.18-dev — repeatable native update cycles, qualified code19, 2026-11-16

| Property | Qualified value |
| --- | --- |
| Package / release | `org.viscereality.atmungsraum.developer`, code19 / `0.2.18-dev` |
| Signed APK | Private artifact; not bundled in this repository |
| Size / SHA256 |65,682,565bytes / `bc74a2bedc7cfc67c3ac4bf2cdbc57293f440361f870b97de73d729bd1604cb2` |
| Certificate SHA256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `62ddb621a81302866a488bd554d65451aa67260b` / `7806ebcfb2de37503034c2d63fc74a0a5e7bf1da` |
| Cumulative patch |1,877,521bytes; SHA256 `8aac253fec39959d20377f0418f939130faea602034d2e7ca54ca9746f73965a` |
| Source composition fingerprint | `a90d2cbb8d743e3ebb4d6d0d40865536eb88c49b130ae57847cf04373b465730` |
| Packaging fingerprint | `6b69ffa4e06a48fecee98a85a6664b2452b59f38832b00e8517ce3f19b83b8b9` |
| Packaging | Non-debuggable; ARM64; min29/target34/compile36; automatic install location;91assets |

The qualified19-r2 artifact extends the existing updater with native cycle and
revision grants, one automatic check per preparation cycle, explicit checks at
safe parked boundaries and original receipt recovery. Native independently
fetches the composition-bound canonical required-version manifest. Known higher
required versions and ambiguous installations remain blocked; unavailable checks
without a known higher floor permit the installed version with a warning.
SDK initialization is process-owned; attempt retirement does not replace it.
Completed recording advances the cycle only after finalization and acknowledged
parked preparation; safe owner retirement before admitted preparation also
requires a fresh cycle. Existing calibration math, private visuals, controller input and main
900-second schedule remain.

Main19 selects helper protocol2 and only the fixed signature-protected
`org.viscereality.atmungsraum.boot.permission.UPDATE_HANDOFF` permission. The
separate same-signer helper provides the bounded install/relaunch fallback.
The main APK retains the original native launcher and own-app kiosk watchdog,
with no overlay, boot or hand-tracking authority. Actual JNI/SDK207/all-DEX
closure includes the ten update/lifecycle owners and their required cycle,
frame, request and receipt methods. V3 and independently restricted API24–27/v2
signature checks,16KiB ZIP/SDK ELF alignment, and actual signed session closure
pass. The production updater javac command now uses the real Android
bootclasspath contract.

All15 original private input files and all79 audio/guidance/session assets match
qualified18-r3. The APK retains its91-asset inventory:87assets match exactly;
four generated provenance/source-closure assets change. LSL/OpenXR bytes and
selected/denied feature identities match. Only the two source-bound activation
digests differ in environment/runtime settings. Native binary identity with18
is not claimed. New public audio-review material is not activated by this build.

The exact cumulative binary source patch applies to upstream
`99352620fd79ec5cdcee71b47c2ba4056241af16` and reconstructs the qualified tree in
an isolated index. Five actual assembly resolver tests pass without skips;
production Android javac and the native boundary scan pass. Actual signed
artifact qualification and independent review pass. **Code19 is published as
Meta build1463329980199347 in the private Developer channel, with the existing
Quest2 target and13+ age group. Malware passes; detailed security says all tests
passed. Installation and hardware acceptance are pending.**
Host/package checks do not prove Meta install/relaunch, repeated native cycles,
real helper fallback or physical focus/frame behavior. Follow the
[active qualification contract](../../for-ai/BOOT-KIOSK-UPDATE.md).

Successor20 (`0.2.19-dev`) is built and independently package-qualified from the
same62ddb621 source,65,682,564bytes, SHA256
`63f3d72f1fa5e7b0f55bbd4679a59348c0d27566d644799b2d0c909f7df084b5`.
Its DEX, original payload/audio and retained private inputs match19; declared
version and source-bound activation metadata account for the expected changes.
It remains unpublished until the actual Meta19 baseline is verified.

## 0.2.17-dev — code18 successor correction, 2026-11-16

Code18 successor correction: final18-r3 retains all79 code17 audio/guidance/session
assets and all15 private input files. Its native source is `f5946e19058e347f1dc69fde85b7265814c8ed9d`, tree
`7307b9c5a15e053fcb0aa211cc8a6afdfe2296ec`, cumulative patch SHA256 `d787082a4bf358af4cfc4bf17cede57aebb9bb43766c4571bd53d5f7c5736d71`.
The exact code17 patch remains in Git at public commit `0fa9046`; its source
b4a2d418 and package hash remain unchanged. APK18 was assembled with the frozen
public staging inputs at `5834bd4`, before the concurrent new audio-review work;
that review audio is not activated by this update test.

The compact BLE projector now excludes private Meta status and, only after the
existing grant-withdrawal fallbacks, omits an oversized optional Polar setup
summary. Core480-byte refusal, grants, native readiness and full authenticated
LAN status remain. Real Java SDK-absent overflow771B and Unicode1971B fixtures
reduce to241B; fitting legacy476B/CRC stays exact. Independent review passes;
actual signed package/SDK/signature/16KiB/source/private-input checks pass.
Only PolarStopBleCapability.class differs among756 JVM classes. Native .text
and all22 allocated sections match after exact activation-binding normalization;
DEX/source metadata differences are expected. Exact headset overflow payload was
not captured, so the original on-device cause remains bounded inference.
Meta18 build1463187006880311 is available in Developer with malware/security
passes and retained13+ age group. The17 headset was off before publication.
Genuine autoboot17/GetVersion/focus and wearer stimulus are observed; actual
SDK download/install/relaunch acceptance remains pending.


## 0.2.16-dev / 0.2.17-dev — SDK startup updater, 2026-11-16

| Property | Qualified value |
| --- | --- |
| Baseline17 |0.2.16-dev,65,662,083bytes, SHA256 `720da4cbc082a41fcd169b743987e70127dcc4ecfe55e38840a3bccbf3c2b693` |
| Successor18 |0.2.17-dev,65,662,083bytes, SHA256 `1463fa802a5439548bfda055b662ca483c86bf4cd59e03e4f75cc224c8aacb14` |
| Signer | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit/tree | `b4a2d418abaccb3c317a820b88b2477bef798b93` / `db0980b0cc6d6cbc399cde2102e9a77c110cb223` |
| Cumulative patch SHA256 | `db00bc88563f62f88cfe582b16f50eba88108d9203ec30d89ed1cf27f9ab3a72` |

Official SDK207 performs the trusted startup version/download/install path with
shared native session exclusion, bounded safe failures and durable uncertainty.
Kiosk recovery hands off before installation; external/queued and persisted
uncertainty cannot release through a warm activity restart. Fresh process startup
restores ordinary kiosk. Strict launcher trust is preserved; actual Meta SDK
relaunch compatibility still requires physical acceptance.

Both signed packages pass actual Java/ARM64/session closure, SDK/manifest/all-DEX,
v3+API24–27v2 signatures,16KiB ZIP/ELF alignment and independent private-input
qualification. No overlay/boot/hand-tracking authority enters the main APK.
All15 original private bundle files match;85 original16 payload assets match,
four generated provenance/binding assets change and two SDK notice assets are
added. Only two activation digests vary in environment/runtime settings. Pair
DEX/SDK/LSL/OpenXR/panel closure match; all22 allocated native sections match
after exact activation-binding normalization, including unchanged .text.
Nonallocated symbol metadata differs; native binary identity is not claimed.

17 is published to the existing private Quest2 Developer channel. Its malware
requirement and detailed security tests pass, retaining the existing age group
and access. Actual Meta17 installation is confirmed by exact digest, Meta attribution and
retained UID. Trusted cold launch reaches FOCUSED; vendor logs show SDK
initialization and GetVersion. No USB main-APK installation occurs. The wearer
now confirms the17 headset is completely off, with USB connected. The final18-r3
package above includes the reviewed bounded BLE projection correction: optional Polar retry data can overflow the existing480
byte channel when the strap is off. Exact installed payload is unobserved; an
SDK-absent production-shaped overflow is reproduced. Private LAN status and
native readiness authority remain unchanged. SDK-driven update/relaunch/focus/kiosk
and installed-phone trust acceptance remain open. Prior local17/18 candidates
were superseded before upload by the reviewed kiosk-handoff build.

Latest readback20:15 confirms actual Meta-installed16, exact published digest,
Meta installer/initiator and lastUpdateTime19:43:44. It arrived after the initial
negative power-on window and later idle observations. No host16 install or
manual Update action occurred. Post-update boot/kiosk remains pending; historical
checkpoint details below retain their observation scope.


## 0.2.14-dev / 0.2.15-dev — Meta baseline and update candidate, 2026-11-16

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Meta baseline | code15, `0.2.14-dev`;65,170,221 bytes; SHA-256 `7f61a5c212002091820cb2daa17d5e7c7f38b925c87ba9633d8d522e674e7de8` |
| Meta successor | code16, `0.2.15-dev`;65,170,221 bytes; SHA-256 `4efdb2de64c889a10f6e0231045e8525e75d925c436462c021c9775c282eb493` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `b1ba2c2b750dbff70488e351c4233b7cd62b73d5` / `9a482a67f80342cb612b50112996488fac422c3a` |
| Packaging | Non-debuggable; min29/target34/compile36; automatic install location; v2/v3 signatures and16KiB ZIP alignment pass;89assets |

Both actual APKs opt out of the unsupported internal boot feature: no overlay
or boot permission, boot receiver/action/metadata. The own-app kiosk watchdog,
controller-only policy, private visuals, pairing, breathing and experiment data
behavior remain. Full13→15 resolution and compiled-manifest comparison confirms
only the boot selection removal plus version/run-derived identity. Full15↔16
normalized functional closure matches;90/98ZIP entries, all scenario/payload
assets and classes.dex match exactly. Native embedded binding/provenance and
signature differences are recorded; native binary identity is not claimed.

Code15 and16 are published in the existing private Quest2 Developer channel;
Meta processing, malware and security checks pass. Actual15 installation matches
the exact APK digest with Meta installer/initiator and retained UID. Neither15
nor16 is installed through ADB for this test. The same-signer boot helper is
installed, overlay Allowed and enabled; exact signed SHA256 is
`ffb8eb5decc8d0dd6bb6dbd34569b3a45359a605d6476bdc1f300f97d889c587`.
27policy checks, compilation, package inspection and independent review pass.

Genuine reboot auto-launches15 with trusted native admission, first submitted
frame, focus and advancing frames. The wearer confirms physical menu recovery
and protected three-departure escape; terminal native logs corroborate retirement.
Normal main updates need no helper update. After16 is published with the Quest
off, the next genuine boot remains15 in69 samples over about208seconds despite
validated Wi-Fi/charging. Later closed/asleep readbacks remain15. Automatic
updating and post-update behavior remain unqualified. The user now approves an
official in-app startup updater; no SDK-enabled APK is built yet. Follow the
[active contract](../../for-ai/BOOT-KIOSK-UPDATE.md) extension tasks5–9.

## 0.2.11-dev / 0.2.12-dev — autoboot candidates, 2026-11-16

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Baseline | code12, `0.2.11-dev`;65,174,320 bytes; SHA-256 `fd89a3e4c33fcb09524fafef4b7320b261bd581b935d8bb368c9cd861b4dbf74` |
| Meta candidate | code13, `0.2.12-dev`;65,174,319 bytes; SHA-256 `b0d5260cc0cee6e5d79f5e3bd27e353bc4eac0144459e5d9e4b52180b0e62ed2` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `b1ba2c2b750dbff70488e351c4233b7cd62b73d5` / `9a482a67f80342cb612b50112996488fac422c3a` |
| Packaging | Non-debuggable; min29/target34/compile36; automatic install location; v2/v3 signatures and16KiB ZIP alignment pass;89assets |

Both candidates explicitly select the existing boot feature through
`-BootAutostart`, with actual APK metadata, non-exported BOOT_COMPLETED receiver,
permissions and boot Java-definition closure inspected. The native source,
private visual inputs, controller-only policy, pairing, audio, calibration and
recording behavior remain the code11 composition. Code13 is prepared for the
same-functionality N→N+1 delivery test; run-addressed provenance and version
identity differ.

The source recipe passes independent review, three real resolver tests without
skips, the boot admission/receiver controls and the soft-kiosk gate. Both signed
APKs pass the actual session closure probe. These are local package results.
At this checkpoint code11 remains installed; no candidate install, reboot or
new Meta upload has occurred. Actual boot, foreground recovery and update
delivery remain pending under the [qualification contract](../../for-ai/BOOT-KIOSK-UPDATE.md).

Later checkpoint: after explicit idle/USB confirmation, local12 installed with
exact remote digest/version and retained UID. The user requires both versions
in the actual update experiment through Meta, so local12 cannot count as that
baseline. Attempting13 as the Meta baseline failed dashboard validation:
`android.permission.SYSTEM_ALERT_WINDOW` is unsupported. No new build was
accepted; code14 was cancelled before signing. No permission grant, reboot,
automatic boot/menu acceptance or Meta delivery is claimed. The boot/distribution
architecture must be resolved before resuming this combined test.

## 0.2.10-dev — smooth actual display and selectable Polar presets, 2026-11-16

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Release | 0.2.10-dev, version code 11; local test build, no Meta upload |
| APK size / SHA-256 | 65,170,222 bytes; `71b4fc48ba2a4950e5d9b86204bd1426c1b1f2c80819e36430040daeb32a3b3d` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `b1ba2c2b750dbff70488e351c4233b7cd62b73d5` / `9a482a67f80342cb612b50112996488fac422c3a` |
| Source patch SHA-256 | `6b1180654ba1fadda6bb88a2bbf677c3c2d0c2b3dca1ca8ae4a5ee2289c150ef` |
| Readable build identifier | `770823055efe4f31d29af29b6f71d747e6bcfaa9f07b3ddf3c71b4b93f9107ec` |
| Packaging | Non-debuggable; min 29, target 34, compile 36; v2/v3 and 16KiB ZIP alignment pass; 89 assets |

The phone previews actual radius and its percentage from the same bounded
observed-sample interpolation. Preview-only 200ms status reads replace the
one-second stepping, without speeding up receipt, ECG, export or connection
work. Both interpolation endpoints expire within 500ms; stale gaps snap and
replay cannot renew freshness. Gold's inner border box is four CSS pixels
narrower before the shared scale, so its outer edge touches blue's inner edge
at equal physical progress across responsive sizes.

In addition to participant calibration, the phone can select the existing
pretrained fixed-axis tilt-state classifier or its adaptive-axis variant.
Native advertises the explicit capability and confirms the selected input;
older APKs cannot receive unsupported preset commands. Presets have no personal
calibration progress. They use existing ACC/clock/quality admission, confirmed
breath-state integration and original command receipts. Healthy PCM continuity,
Controller fallback, parked Automatic startup and the exact 900-second main
remain. Recording provenance distinguishes presets from a participant fit.

Classifier weights/adaptive math, private particle inputs and signer are unchanged.

Verification: 218 phone tests pass, zero skips; fresh Java pairing/state checks
pass369. Native serial library gate passes856, five intentional ignores;
isolated actual GPU publication and four independently rerun preset tests pass.
Six real Java/native owner scenarios,45 actual HTTP/auth/gateway/native assertions
and selected production Android36 Java compilation pass. Both new modes traverse
the full900-second main in host tests. Display20, geometry25 and actual Pretext26
states/seven stability regressions pass. Independent display, phone, native and
final reviews are clear. Exact source reconstruction, selected Android native
compilation, signed session closure, manifest/signer/assets/identity and alignment
checks pass.

Matching PWA is live through PR20/Pages43848286245,27 live-file matches and public
phone/desktop checks. After explicit idle confirmation, code11 is installed with
exact byte/version readback and retained UID. Trusted MAIN/LAUNCHER startup and
Android activity focus are observed; controller-only is true, hand/simultaneous
tracking false. Initial driver is0. The user confirms0.2.10-dev/code11 on the
refreshed connected phone. Physical cadence, tracking satisfaction and remaining
wearer/main acceptance are pending. Observer/owned child and leases are released.
The optional boot receiver remains absent. No Meta upload.

## 0.2.9-dev — operator controls and installed-build identity, 2026-11-16

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Release | 0.2.9-dev, version code 10; local test build, no Meta upload |
| APK size / SHA-256 | 65,260,335 bytes; `5bde14b95ed0afed49932fda84bc0a53271f2d65d0e735747de85dfa41580d93` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `695ef0d4a8c2a482b6ab3a6d37b21dee64f94770` / `ec3ad8be7eabe2b8878f58ce7cfc50e41ff78856` |
| Upstream | `99352620fd79ec5cdcee71b47c2ba4056241af16`, unchanged sibling pins |
| Source patch SHA-256 | `2699ef1f7b9e908e774099dfcabed58543b118bcec41b563d1bae8e2b8a004cb` |
| Readable build identifier | `7dfad0b71d545bf126f027de2e977c9688e28c9a1e18b3f2ab940247b0ae0114` |
| Packaging | Non-debuggable; min 29, target 34, compile 36; v2/v3 and 16KiB ZIP alignment pass; 89 assets |

Explicit H10 Connect now enters the existing bounded automatic retry owner,
including the native timeout. Known first-attempt failure rejects that original
receipt while recovery continues, including clean disconnect before connection.
Stop and ambiguous-sensor selection barriers remain. Private status exposes
automatic connection/backoff/stream readiness. Trusted cold startup already
requested automatic connection and kiosk activation: the prior bare-component
test command skipped its guarded admission. Use explicit MAIN/LAUNCHER as in
[the launch workflow](../../for-ai/WORKFLOW.md#launch-through-the-trusted-launcher-path).

The phone distinguishes confirmed input and pending changes, hides Polar-only
calibration in Controller mode, names recovery/reset actions, and overlays blue
desired expansion with gold renderer-applied progress. The latter is published
outside recording, using an independent real Android elapsed-time observation
for freshness; it does not advance the audio scheduler. Source/configuration/
generation and 500ms freshness fences remain. Kiosk settings distinguish actual
service connection from effective foreground protection and expose a narrow
original-ID watchdog retry. Guidance follows the real blocker; raw diagnostics
are collapsed.

Private authenticated APK identity reports the real installed package/version
and the generated packaging fingerprint shown above. It is a build identifier,
not the APK-byte or certificate hash. The PWA compares integer versions with
`quest-release.json`; unknown, mismatched or unavailable evidence cannot report
up to date. The check does not install updates or gate experiments.

Verification: 846 serial Rust tests pass, five intentional ignores, with the
isolated actual renderer/global-producer test separately passing. Real callback/
receipt and GPU-caller regressions were RED/GREEN. Fresh API36 production Java,
gateway/authentication and 52 signed APK-identity assertions pass. All 203 final
phone tests pass with zero skips. Targeted Pretext/320px/200% renders and
scroll/focus checks pass. Independent native, phone and cross-boundary reviews
are clear. Exact source reconstruction, selected Android native compilation,
fresh signed-APK session closure, signer, manifest and asset inspection pass.

The learner, retained breath-state integration, controller-only tracking,
Automatic parked/silent startup and exact 900-second main remain unchanged.
This APK does not register the optional system-boot receiver. Installation is
verified by exact device hash with the same UID. Trusted cold launch is accepted;
controller-only is true, hand/simultaneous tracking false, Automatic input zero.
Without phone Connect, H10 discovery/connection and both ACC/ECG stream-start
acknowledgements succeed. Kiosk service presence is observed; effective guard,
signal quality, sustained retry, renderer/phone and remaining wearer checks are
pending. The user ended today's testing and is shutting down the Quest. Matching
live PWA is published through PR 18 at `f79800de0836cc2d8b37c4f75d2592df697b92ec`;
exact Pages run 43838565290, 27 live-file matches and public phone/desktop renders
pass. Refreshed installed-phone readback and remaining hardware acceptance are
pending. No Meta upload.

## 0.2.8-dev — explicit audio-clock recovery and diagnostics, 2026-11-15

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Release | 0.2.8-dev, version code 9; local hardware testing only |
| APK size / SHA-256 | 65,289,005 bytes; `9e0da5e7362353857bc5a88c10d0c243b39bd3d1d4dee81062f0aeb7fbdf7d46` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `9afdcf0ef2cf05569e7ccc67c31f711f0e2fdd87` / `46593d96e655dd515cd2bfbb39d696eae6eed2b3` |
| Upstream | `99352620fd79ec5cdcee71b47c2ba4056241af16`, unchanged sibling pins |
| Source patch SHA-256 | `a61c4a1d15ea1be85e5caf26032ce4caea71bec75aa3776c650f2bcac48ede67` |
| Packaging | Non-debuggable; min 29, target 34, compile 36, automatic install; v2/v3 and 16KiB ZIP alignment checks pass |

An explicit setup retry can recover an unhealthy preparation audio transport.
Native validates the original ID/CAS before reserving one recovery; Java claims
it once, replaces the actual track/head with a fresh generation and rechecks
retirement/deadline before playing. Fresh advancing frames and post-claim input
are required before a new complete 32-second attempt at the next cycle boundary.
Healthy retries keep the same loop. Main/recording recovery is excluded. Failed
training, old callbacks and skipped unpublished generations cannot be reused.
The existing 250ms clock guards, PCM, volume, phase classifier and duration stay
unchanged. The first physical stall's trigger remains unproven.

Bounded diagnostics distinguish player intent, raw head/play state, poll/dispatch
health and optional platform timestamps. Per-track metadata is cleared and tagged
at replacement. The authenticated gateway preserves native pending/terminal
receipts; typed read-only original-ID lookup crosses a proven recovery generation
without replaying a command. The phone shows recovery/unavailable state, hides
unhealthy extrapolation and preserves uncertain IDs for reconciliation.

Verification: native842 passes with four intentional ignores (the stdio peer is
exercised separately); Java owner/backend and five real Java/native peer groups;
31 production HTTP/auth/gateway/owner/native assertions with modeled Android/socket
boundaries; broad gateway regression; actual API36 boot-classpath compilation;
phone182 with zero skips; rendered recovery/receipt and scroll/edit checks.
Independent native and phone spec/quality reviews are clear. A cached-status test
now waits for actual worker publication instead of assuming a 25ms sleep. Exact
patch/tree reconstruction, fresh Android assembly, signed-APK session closure,
89 assets, signer, manifest and ZIP alignment checks pass.

Code 9 is installed with matching byte hash and retained UID, grants and persistent
app identity. Actual cold start confirms controller-only true, live hand extension
false, simultaneous false, app panel closed, gateway ready and input zero. Phase
rates remain 0.25 per second. Location stays ON and Wi-Fi ADB is retained. Owned
startup observers/leases are released. The wearer removed the Polar after code 8;
fresh Ready is required. No code-9 calibration, physical recovery/tracking, full
trial or Meta acceptance is claimed. No Meta upload occurred.

## 0.2.7-dev — retain confirmed Polar breath state, 2026-11-15

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Release | 0.2.7-dev, version code 8; local hardware testing only |
| APK size / SHA-256 | 65,272,622 bytes; `93a3f9867f9d2666344b6d5703bc6b29ddb99a48cc8d9744d6c6c551f2f3d050` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `304be3ccf20e960a2a4bac7dad8ea9ca9bce17b1` / `2b702ebeda4b69faadc97c3716f9db956d759a1f` |
| Upstream | `99352620fd79ec5cdcee71b47c2ba4056241af16`, unchanged sibling pins |
| Source patch SHA-256 | `55fa7a2571ba14d9b11b1b551077a57922a81b3e0beabb558ac451ae9ca29a8f` |
| Packaging | Non-debuggable; min 29, target 34, compile 36, automatic install; v2/v3 and 16KiB ZIP alignment checks pass |

The code-7 wearer test exposed loss-value resets during ordinary Polar packet
gaps. Code 8 retains the latest sensor-confirmed breath state: inhale keeps
expanding, exhale contracting, and hold stays still until valid data establishes
a new state. The existing frame-time integrator and configured rates drive
radius; measured normalized tilt never assigns radius directly. Current sample
readiness remains honest, including when retained state continues rendering.

Confirmed state survives a later invalid packet tail before rendering. Separate
monotonic confirmation revisions fence old state after configuration/activation
retirement, while genuinely newer valid evidence can rearm it. Source, projection,
audio, model, input and activation barriers retain their reset behavior. Generic
composition loss semantics, learned mapping/classifier, parked startup, controller
fallback, recording admission and the exact 900-second main remain unchanged.
The existing private Showcase visuals and controller-only selection are retained.

Verification: causal packet-gap and review-edge RED/GREEN regressions; runtime29,
driver13, full native833 with three ignored, phone164, format/boundary/focused
static checks and independent source review pass. Existing broader non-test-host
cfg and static-token issues are recorded in the verification notes, rather than
claimed as passing. The exact cumulative patch reconstructs the source tree.
Fresh assembly and actual signed-APK session closure, 89 assets, signer, manifest
and ZIP alignment checks pass.

Code 8 is installed on Quest 2 with matching installed-byte hash, retained UID,
runtime grants and persistent app identity. Actual cold-start flags confirm
controllers only, no live hand extension, no simultaneous mode and the app panel
closed. The gateway is ready; observed input is zero. Configured inhale/exhale
rates remain 0.25 per second. Location remains ON as requested; Wi-Fi ADB is
retained. Owned startup observers and leases are released. No new calibration
has started: require fresh wearer Ready for tracking, retry/fallback and the full
trial. No Meta upload occurred. Physical smoothness is not yet qualified.

Subsequent attended attempt: H10 connected and both streams became ready, but
calibration failed `clock_stalled` at 270,950 frames (6.143991 seconds), before a
model could be fitted. Playing remained advertised with no frame progress;
explicit retries were rejected `clock-stale`. The already-started Java owner
cannot reprepare a stalled transport through that retry path. The initial
AudioTrack/head/publication trigger remains unproven. The app is stopped while
explicit pre-main recovery and bounded diagnostics are developed. The wearer
removed the Polar; another calibration requires fresh Ready. No tracking,
Controller fallback, full-trial or Meta acceptance is claimed.

## 0.2.6-dev — participant-led calibration and controllers only, 2026-11-15

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Release | 0.2.6-dev, version code 7; local hardware testing only |
| APK size / SHA-256 | 65,264,431 bytes; `613e536034e720ec0528dd933e22d4bb5bf736d267e451113db58f624c81402d` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `50eaa1ac55eb9161879c48916da82894cfaff9af` / `0d6e505055a77611b2f46a4b50d50d32ce8bc95d` |
| Upstream | `99352620fd79ec5cdcee71b47c2ba4056241af16`, unchanged sibling pins |
| Source patch SHA-256 | `7c27f93464c20dcc7500eb2fe4e784910f47aa616dff659ca4dce731be0fa725` |
| Packaging | Non-debuggable; min 29, target 34, compile 36, automatic install; v2/v3 and 16KiB ZIP alignment checks pass |

Calibration assumes cue adherence and learns the participant's tilt axis,
direction and measured range. Ideal correlation, RMSE, flat-hold and ramp-shape
checks are removed, without introducing recurrence/compliance rejection. Technical
quality, usable coverage and finite mapping remain required. The existing measured
span 0.02–0.50 remains an engineering gain/noise limit; it can reject smaller real
movement and is not a validated physiological cutoff. Participant testing of the
resulting Polar-driven sphere decides satisfaction and whether to repeat setup.

The app now selects the existing locked controller-only policy, strips hand
manifest support and rejects conflicting hand/simultaneous features. Runtime hand
settings and assertions are disabled, while controller breathing and the optional
base input substrate remain. A legacy original-renderer build guard now admits
exactly one locked input mode, preserving its renderer/background/panel checks.
No global headset hand-tracking setting is changed. Private visuals and the
shared 900-second experiment remain unchanged.

Verification: new waveform tests first failed then passed; core50, setup72 and
full native824 pass, three ignored. Actual default/selected resolver, compiled
input/extension selectors, 32 panel controls, real non-resolve builder preflight,
both product assembly checks and independent reviews pass. The first assembly
attempt exposed the legacy input guard before compilation; fresh assembly after
the reviewed fix succeeds. Exact patch/tree reconstruction, signed-APK session
closure, 89 assets, signer, manifest and ZIP checks pass.

Code 7 is installed with matching installed-byte hash, retained UID/grants and
persistent app identity. Actual startup reports `nativeControllerOnlyInput=true`,
`liveHandTrackingExtensionEnabled=false`, `simultaneousHandsControllersSelected=false`
and closed app-panel visibility. The gateway is ready. Location remains enabled
at the user's request. After dismissing a Quest prompt the wearer confirmed the
stimulus. The attended calibration completed both full cycles with 800/800
accepted points, then switched to Polar tilt in the same audio generation.
The wearer rejected visibly jumping sphere expansion. Repeated same-lineage
readiness lapses expose a driver reset path that needs a continuity repair;
successful collection does not establish satisfactory tracking. Retry, Controller
fallback and the full trial remain open. The app is stopped pending repair and
fresh wearer readiness. No Meta upload occurred.

## 0.2.5-dev — parked startup and full-window quality, 2026-11-15

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Release | 0.2.5-dev, version code 6; local hardware testing only |
| APK size / SHA-256 | 65,280,816 bytes; `25a1b9464bc63f2e9c349a8c899c34ccec84c881eaabc8e6565fc7d7b260c2a8` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `f31156d7832f71b7caeff9ad005c311ea77c0c8e` / `c095a8df92480b6da4c7810ed3332bf3998667c2` |
| Upstream | `99352620fd79ec5cdcee71b47c2ba4056241af16`, unchanged sibling pins |
| Source patch SHA-256 | `eb5f53d397089478f2732ee889c0637ae67ad0fa8b5f9db0524ed8828f02c661` |
| Packaging | Non-debuggable; min 29, target 34, compile 36, automatic install; v2/v3 and 16KiB ZIP alignment checks pass |

Automatic is parked at minimum with prepared silent audio. Accepted calibration
or Controller selection starts the shared loop once; ordinary lifecycle resume
cannot first-start it. Calibration assesses all 32 seconds, masks bounded noisy
segments and fits only with sufficient phase coverage. Fixed sensor/receipt-anchor
estimation avoids callback-derived host reordering, with explicit non-exact
timing provenance and unchanged raw timestamps. Source-clock warmup gates initial
calibration; Controller remains available. See the
[quality and timing contract](../../for-ai/SHARED-BREATHING-SETUP.md).

Connected Polar acquisition establishes and recovers ECG and motion automatically.
Explicit Stop, source ownership and uncertain START outcomes remain fenced. A
single bounded raw-frame diagnostic is restricted to authenticated private LAN;
relay and guest responses exclude it. The current phone release smooths the
percentage and displays native warmup and quality warnings. Private Showcase
visual/coupling inputs, zero tracers/indicator and synthetic heartbeat default
remain identical to code 5.

Checks: 69 focused setup tests; 821 full native passes, three ignored, no failures;
three selected profile and one reset regression; recovery47, source-scope24,
diagnostic15 and full gateway suites; actual Android API-36 compilation and
independent reviews. The cumulative patch reconstructs the exact native tree.
Signed-APK session closure, 89 assets, manifest, signer and ZIP alignment pass.

Code 6 is installed on Quest 2 with exact installed-byte hash readback, retained
UID, grants and persistent app identity. Native frames advance, effective app-panel
visibility is false, and the HTTP gateway is ready. The known Location handoff
can leave Meta system Settings over VR; this is separate from the closed app panel.
System Location remains OFF. Fresh wearer confirmation of silence/minimum startup,
actual ACC format, advancing calibration, fit/retry/fallback and the full trial
remain pending. No calibration was started and no Meta upload was performed.

## 0.2.4-dev — combined Showcase particle update, 2026-11-15

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Release | 0.2.4-dev, version code 5; local hardware testing only |
| APK size / SHA-256 | 65,276,717 bytes; `a54fce521452a6f0f6afdaaed3a081267a2b4285510232eb6f9d96cf84dc4f2a` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `6cd05d6a511f02db426bcdcf8808d662639bd034` / `f78d4cad8b9c0e4521f98ad9993d675b5f2866ab` |
| Upstream | `99352620fd79ec5cdcee71b47c2ba4056241af16`, unchanged sibling pins |
| Source patch SHA-256 | `ac5082fd2605b92ca7a9c116a0b3eee5b52243297b796a5f549d4323c568ad3d` |
| Packaging | Non-debuggable; min 29, target 34, compile 36, automatic install; v2/v3 and 16KiB ZIP alignment checks pass |

The generic opt-in particle adapter is layered on the existing calibration,
buffered-timing and permission source. It uses the full private Showcase visual
and coupling profile while retaining experiment input, audio, recording and
session authority. Experiment tracer drawing and the separate white pole/
retention indicator are zero. The packaged profile survives experiment resets.
Its preserved Showcase heartbeat default is synthetic at 60 BPM; a real Polar
heartbeat selection is not implied by this visual port. Private profile bodies
and shaders remain outside the public website repository.

The selected particle profile digest is
`2c5ce38b5403273d73f9a46444d012c460b0596177d95994985023c79aa17e35`;
the compiled coupling payload matches the retained Showcase baseline. The
private wrapper's late undeclared LSL path override was removed after an actual
build reproduced its rejection. The repaired wrapper verifies the documented
staged library before using the existing locked assembly; ambient-input checks
remain enforced.

The native suite passed 812 tests with three ignored, including actual-profile
and reset checks. Permission diagnostics passed 71 controls, three negative
controls, approval UI45, projection24 and actual API-36 compilation. Independent
reviews found no remaining P1/P2 source issue. Actual signed-APK session closure,
source-tree reconstruction, same signer and manifest/library checks pass.

Code 5 is installed on Quest 2 with exact byte readback and the retained app UID,
grants and memberships. Cold startup shows VR with the app panel closed and a
ready gateway. Live startup capture proves that permission coordination runs
while closed, finds all runtime grants, and dispatches Location recovery; Meta's
relay returns with Location still disabled. This is a known recovery limitation,
not a passed Location UI test. System Location remains at its original OFF
setting. The wearer fit/retry/fallback, full trial, visual parity/performance and
installed-phone refresh remain pending. No calibration has started collecting.
Code 5 has not been uploaded to Meta.

## 0.2.3-dev — local permission and timing repair, 2026-11-15

| Build property | Verified value |
| --- | --- |
| Package / ABI | `org.viscereality.atmungsraum.developer`, `arm64-v8a` |
| Release | 0.2.3-dev, version code 4; local hardware testing only |
| APK size / SHA-256 | 65,297,199 bytes; `7a5afc02e0895357e929ccbf4857a79232c4da64eb7e04d4c803ee05eb52a4bf` |
| Certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit / tree | `ff36ec42f4f0e0023ba68086cf6475a15c2ff91f` / `922b085585263bf68aebbd91d3011217aaf09d11` |
| Upstream | `99352620fd79ec5cdcee71b47c2ba4056241af16`, unchanged sibling pins |
| Source patch SHA-256 | `ea2426cc58bbbcfc840d77c0202899e544e1fc7cec90a4b1a922b9bb9c9a9ab0` |
| Packaging | Non-debuggable; min 29, target 34, compile 36, automatic install, v2/v3 signatures |

One selected startup coordinator handles the three existing permission
requesters. It requests the declared runtime union once, then uses an attended
Location settings surface when required. No app approval panel or programmatic
Location toggle is involved. The five-source closure and optional phone `y.l`
readiness field are bound into the build. Waiting phones receive the current
claim-control hint rather than a stale earlier action message.

The native setup owner no longer advances its control revision for unused
idle Automatic tilt diagnostics. Valid buffered samples map into bounded
actual audio history; future training labels wait for a real bracket, and
fitting requires final-window evidence. Sensor gap, driver freshness and drift
guards remain separate from delivery tolerance. Original acquisition timestamps
are unchanged. See the [timing contract](../../for-ai/SHARED-BREATHING-SETUP.md#buffered-polar-timing--2026-11-15).

Full native tests passed 809 with three ignored and zero failures; the focused
setup gate passed 63, Node passed 131 with zero skips, and rendered control/
Location checks passed 18. Permission lifecycle, approval UI, API-36 compilation,
five-source selection and independent reviews passed. The cumulative patch
reconstructed the exact source tree; assembly verified all 74 audio/catalog
files, the ARM64 loader and actual signed-APK session closure.

Installed bytes matched on Quest 2. Cold startup visibly rendered VR with the
panel closed and the gateway ready. Existing grants and phone memberships were
preserved. Wearer calibration, fresh permission dialogs, callback timing and
the full trial remain pending. This APK is withheld from Meta until relevant
local hardware testing passes, as requested by the user.

## 0.2.2-dev — button-only phone pairing, 2026-11-15

| Build property | Verified value |
| --- | --- |
| Package / platform | `org.viscereality.atmungsraum.developer`, Quest 2, `arm64-v8a` |
| Release | 0.2.2-dev, Android version code 3 |
| Signed APK | Private developer distribution; not bundled in this repository |
| Size | 65,293,101 bytes |
| SHA-256 | `86b8e0fa5de95fbde47cd934552f4200352f50fa9a8c32410e6498f499ea6fa9` |
| Signing certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit | `603a432db108220f1270695bd0bbda07a0d86371` |
| Native source tree | `8bbc4937ab0fd9ab97d0d6c751dc624260ec0dbe` |
| Upstream Rusty Quest | `99352620fd79ec5cdcee71b47c2ba4056241af16` |
| Source patch SHA-256 | `5059f3c5ac0ba9c20a7d7075ba007cc1a94a99b4a6a4777cd3a3475dc36df9c5` |
| Packaging | Non-debuggable; min 29, target 34, compile 36; automatic install; v2/v3 signatures verified |

The Developer app starts in VR with its panel closed. A verified incoming
phone request opens a matching-code Allow/Reject prompt; no headset typing is
required. Cancellation and expiry dismiss only the prompt-owned opening.
Triple-B still opens the regular app panel. Read-only Bluetooth discovery uses
explicit app-installation identity when hardware serial is unavailable. Up to
eight independent phones can be saved and individually revoked; one explicitly
claimed controller lease admits experiment mutations. Saved reconnection never
claims control. Selected mode rejects public legacy BLE mutations while
retaining its internal receipt carrier. The machine provisioning adapter and
broad debug operator remain unselected.

Pairing v2 uses ordered commitment/reveal, canonical nonce encoding and both
human confirmations before storing membership. Its production Java/browser
exchange and adversarial transcript checks passed. All 130 Node checks,
369 focused crypto checks, gateway/registry/discovery suites, 45 native UI
controls, actual API-36 compilation, source selection and shell policy passed.
Chromium passed 78 screens plus 12 focused final control screens. Independent
source review closed the initial unshipped protocol and BLE authority findings.
See the [exact contract](../../for-ai/PHONE-PAIRING.md).

The cumulative patch reconstructed the exact tree above. Assembly verified the
74 catalog/audio files, ARM64 loader and signed-APK cold-start closure. The
same-key update installed with exact byte readback over Wi-Fi ADB. Actual
Quest 2 startup rendered VR with the panel closed; its public gateway reported
v2 app-installation discovery without a hardware serial. The refreshed Pixel
found the Quest; the user observed matching codes and confirmed on both
devices. Saved reconnection, two-phone handover/revocation, worn calibration
and the full 900-second trial remain pending. Meta accepted code 3 as private
Developer build `1460570757141936`; malware/security scans passed and the owner
is joined. The Store remains unpublished. This device update used ADB and does
not prove remote replacement. Subsequent H10 setup found that Bluetooth Scan
was not requested at startup and had no visible native request option. The
user authorized a one-permission pre-grant on this test installation; readback
confirmed it. Fresh-install startup permissions still require a fix. Further
iterative APKs must be tested locally before Meta submission.

## 0.2.1-dev — cold-start repair, 2026-11-15

Private Developer package `org.viscereality.atmungsraum.developer`, version code
2, uses the same certificate as code 1. APK size is 65,264,429 bytes; SHA-256
`0ee0677944225910dfdd733a5397e746af83d7209870a169e8014e1e0a7347e5`.
Native source is `252f8120cb518763b070b79519175470f1529398`, tree
`fa0e7626958a67850056286effda6fea34a100cd`, against the unchanged upstream pin.
Its cumulative source-patch digest was
`1d2276e347b76aaa67b2bed1ad9ea6740400fd6ed8a7fb84e308ff2135119ead`.
SDKs, ABI, install location, signing identity and audio inventory are unchanged.

An actual code-1 cold start exposed a validator that still required the legacy
30-second runtime. The repair follows the strict selected boolean: exactly
900 seconds for shared breathing setup, 30 seconds for the legacy profile.
The new host probe reads the signed APK's actual assets using the production
Java validator. The probe, shell policy, signatures, manifest, loader and all
74 catalog/audio files passed. Installed bytes matched on Quest 2; foreground
OpenXR rendering at approximately 72 frames/s was observed.

This local ADB update was not uploaded to Meta. It exposed a separate fresh-app
onboarding gap: hardware serial was unavailable, so discovery would not
advertise. Wearer calibration and phone pairing remained pending. The new
phone-pairing update addresses that gap with explicit app-installation identity.

## 0.2.0-dev — separate developer build, 2026-11-14

| Build property | Verified value |
| --- | --- |
| Package / platform | `org.viscereality.atmungsraum.developer`, Quest 2, `arm64-v8a` |
| Release | 0.2.0-dev, Android version code 1 |
| Signed APK | Kept in private developer distribution; not bundled in this repository |
| Size | 65,264,431 bytes |
| SHA-256 | `1a5470f097a06578fc3b1d58e64787b5c586e0204cc0409ce26d5fe04ce3036b` |
| Signing certificate SHA-256 | `372324e933ce701b9e71ff1a24239aeba8589231fa54e298c424e1f1a2cf570e` |
| Native commit | `e8e7715be2ca253d50515878ce3c973ba7636c93` |
| Native source tree | `5962359ba086897f7bf1e9ef0c40568c95010cf5` |
| Upstream Rusty Quest | `99352620fd79ec5cdcee71b47c2ba4056241af16` |
| Atmungsraum source | [1dfa5f0](https://github.com/GeorgeFejer91/viscereality.org/commit/1dfa5f0e16249db2dffebbda8d508d45d4bf1144) |
| Source patch SHA-256 | `fa5905c0a1f923989d2544d34bef01bb7b5b44acd2e1277610567284b458317d` |
| Android packaging | Debugging disabled; min SDK 29, target SDK 34, compile SDK 36, install location auto; v2 and v3 signatures verified |

This build adds one actual audio-frame clock, Automatic startup, unlimited
4–4–4–4 preparation, two-cycle measured tilt calibration, retry and fixed
Controller State fallback. The chosen input continues into a separate,
exactly 900-second main at the next full cycle boundary. Required study H10
freshness and submitted-frame checks remain active in Controller mode. A
held incomplete run cannot claim completion by adopting a later audio head.
Retry cannot reuse an earlier model's classified phase or source timestamp.
Nonzero guidance bias is explicitly unsupported in this selected path.

The locked build verified all 74 catalog/audio files and the ARM64 OpenXR
loader. All five shared-loop JNI exports are present. The cumulative public
patch applies to the pinned upstream and reconstructs the native source tree
above exactly. Native host tests passed 798 with three ignored; all 116 Node
checks, 59 rendered browser states, context checks and scoped code reviews
passed. The Android compiler regression uses the real SDK boot class path.

This is software/build evidence. Worn-Polar calibration quality, actual
audio/visual alignment, a full 900-second Quest 2 trial, installed Pixel
refresh and remote version-to-version replacement remain pending at the
user's request to finish the build without hardware testing now. The
private Meta Developer upload was accepted and passed malware and security
scans. Owner enrollment awaits the account owner's invite consent; remote
installation and version-to-version replacement are not claimed. The developer package
and signing identity are separate from the rehearsal app and preserve its
installation and data. Keep the developer signing key for future updates.

## 0.1.30 — Quest 2 calibration menu

| Build property | Verified value |
| --- | --- |
| Package / platform | `org.viscereality.atmungsraum.rehearsal`, Quest 2, `arm64-v8a` |
| Release | 0.1.30, Android version code 30 |
| Signed APK | [Atmungsraum-Quest2-0.1.30.apk](Atmungsraum-Quest2-0.1.30.apk) |
| Size | 63,760,629 bytes |
| SHA-256 | `580edecca5a51bc2653d561f08dc58c3621df87bc2d06efd7cfe8262c34c1be7` |
| Signing certificate SHA-256 | `6c9b7c04bfbe88cae2509ad1533e6014ebb6abc97d855c666d687eee56a57f7d` (same as 0.1.29) |
| Native commit | `ac5be2669cace0e75146ae3bae90a3026ff3f8d5` |
| Native source tree | `170d6c3def526684d2b27ef8f54c3c3a0e3e8d7a` |
| Upstream Rusty Quest | `99352620fd79ec5cdcee71b47c2ba4056241af16` |
| Atmungsraum source | [b360e99](https://github.com/GeorgeFejer91/viscereality.org/commit/b360e99) |

**Direct → Developer settings → Breath → Calibration** now plays the approved
German inhale cue after an accepted Start and the exhale cue four seconds later
while that calibration is active. Cancel, Reset and leaving the menu release
playback. The two [Secret Tunnel clips and transcripts](../../assets/audio/calibration-menu/manifest.json)
are independent of the six scenario timelines and the phone breathing preview.

The reconstructed native tree, focused Java playback and existing audio tests,
91 Node tests, six scenario pairs, and project context passed. The Android SDK
verified the signature, manifest, package, version and ABI. All 68 files in
the audio catalog matched, including both stored MP3s. The original 66
scenario files and ARM64 OpenXR loader matched 0.1.29 byte for byte. The broader
native panel check still stops at a source assertion already false in 0.1.29.
An attended listening check on Quest 2 remains open.

## 0.1.29 — Quest 2 rehearsal, 2026-11-14

| Build property | Verified value |
| --- | --- |
| Package / platform | `org.viscereality.atmungsraum.rehearsal`, Quest 2, `arm64-v8a` |
| Release | 0.1.29, Android version code 29 |
| Signed APK | [`Atmungsraum-Quest2-0.1.29.apk`](Atmungsraum-Quest2-0.1.29.apk) |
| Size | 63,723,545 bytes |
| SHA-256 | `755ca38022dc7c35d37d3c9e3739d58fe3145872721e37a70d8b59a26a49e734` |
| Signing certificate SHA-256 | `6c9b7c04bfbe88cae2509ad1533e6014ebb6abc97d855c666d687eee56a57f7d` |
| Native commit | `bdfbf8d6a4b5da7776b8b6aebd8de4baedbc6963` |
| Native source tree | `cd2d5a5837d2c642a70ba6b1cf7256f14ebd7969` |
| Upstream Rusty Quest | `99352620fd79ec5cdcee71b47c2ba4056241af16` |
| Atmungsraum source | [`1843da3`](https://github.com/GeorgeFejer91/viscereality.org/commit/1843da3), with the native source patch and assembly recipe |
| Tested Pixel PWA | `20261114-recording-bytes` |

The signed build uses linked Experimenter condition audio, breathing
guidance, the session profile and the Viscereality particle payload. The
repository includes the [build assets](../build-assets/README.md),
[source patch](../native-source.patch) and [assembly recipe](../README.md).
The original signed APK and its capsule are under
`target/aq2/live-recording-029/p-e2740b20fd5b713f/` in the native build
checkout. The capsule records the exact feature lock and sibling dependency
pins. Applying the public patch to the upstream revision above reconstructs
the same native Git tree as the signed build.

### Changes since 0.1.28

The preceding APK was built from native commit
`84bcf7fdf8faaf8cb6214b9ad6f816710f9965ca`. The complete native diff for
0.1.29 spans 11 files and is recorded in the patch at `1843da3`.

- A separate Quest worker projects durable native checkpoints into an
  append-only CSV v4. Measurement rows retain ECG, acceleration, breathing
  phase, applied radius and per-stream signal markers. Explicit playback
  transition rows let consumers reconstruct the audio clock even when a
  pause or a sensor observation arrives late.
- Each committed prefix has a length, SHA-256 and checkpoint ordinal. Finish
  appends the final observations and one terminal row in the same file.
  Checkpoint recovery replays the v4 boundaries and retains older finalized
  CSV formats.
- The native gateway serves the active recording descriptor and bounded
  ranges only to the current enrolled LAN controller. It rejects guest and
  relay access, reads beyond the committed prefix, and reads for a retired
  run. Idle export continues through the finalized recording interface.
- Native recording and Android gateway tests cover prefix stability with
  late observations and backdated Pause, checkpoint recovery, committed
  range bounds and owner replacement. The build passed 78 native recording
  tests and 86 gateway checks.

### Hardware verification

Android SDK tools verified the APK signature, matching signer on 0.1.28,
package, version and ABI. The APK contains the ARM64 OpenXR loader. The
installed Quest base APK matched the signed SHA-256. The qualified
15-minute physical trial verified local Polar-driven scene response,
recording through upload disruptions and final delivery of one matching CSV
across Quest, the installed Pixel PWA and private Drive. See the
[collection procedure and trial results](../../for-ai/QUEST-PHONE-SYNC.md#fresh-polar-response-on-the-updated-pwa).

### External build verification

The public recipe compiled and signed a fresh APK from clean clones at the
pinned revisions. Its 67 scenario files, five provider assets and two ARM64
libraries matched the released APK byte-for-byte. Android SDK tools verified
the rebuilt package, ABI and independent development signature. The
headset trial above used the released lab-signed APK.

Record subsequent releases here using the
[APK commit workflow](../../for-ai/WORKFLOW.md#quest-apk-changes-and-releases).

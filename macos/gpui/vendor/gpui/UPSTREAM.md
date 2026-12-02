# GPUI source snapshot

This directory contains the library sources from the [GPUI 0.2.2 crate](https://crates.io/crates/gpui/0.2.2), under the accompanying Apache 2.0 license.

The registry archive has SHA-256 `979b45cfa6ec723b6f42330915a1b3769b930d02b2d505f9697f8ca602bee707`. Its release metadata identifies `crates/gpui` in Zed commit `69e2130295c2649963eb639fc70b4f2ee8ea1624` with a dirty source tree. Use the registry archive as the upstream baseline when refreshing this snapshot.

The snapshot omits upstream examples, integration tests, and the standalone lockfile. Its manifest removes those target entries and disables publishing. The parent desktop manifest patches the registry package to this directory and the desktop lockfile pins the dependencies.

Ragrep enables the local `present-on-change` feature. It removes GPUI's post-input repeats of unchanged scenes and queues one macOS frame request on invalidation. Completed AppKit key, click, and scroll events can draw a dirty scene immediately. Background draws keep at most one presentation outstanding so input can use the next slot. The display link retries deferred draws. AppKit resize and reactivation can still explicitly request a transaction-synchronized present.

If a presentation holds the queue for 250 ms, the renderer replaces its accounting generation. Callbacks for older drawables still release the slots in their original generation.

When both presentation slots are busy, a deferred input keeps its priority.
The first callback that releases a slot schedules a main-thread retry. The
display link can still service the request if it runs first.

The platform interface adds a callback for window invalidation. The Windows and X11 frame requests use the default value for the new flag. Each modified upstream file identifies the change at its start.

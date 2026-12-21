# Changelog

All notable changes to `olab-playground` are documented here. Format
loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- Browser feature results omit olab-camera 0.2.0's per-frame ArUco `frame_meta`,
  which would otherwise force a re-render on every status poll.
- olab-camera 0.2.0's `addCalibrate(progressFunction=...)` is Python-only in
  the form, like `postFunction`, instead of a free-text field.

## [0.1.0] - 2026-10-06

First PyPI release. Local-first HTTPS browser playground for exploring
`olab_code` package APIs, starting with `olab_camera`.

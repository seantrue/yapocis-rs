# Bugs

Bugs reported in passing (`bug: …`), kept until fixed. Numbers are never reused. Entries with an issue are also tracked on GitHub.

## Open

## Fixed

### B1. The `test-env` action keeps an empty package cache when a package download fails

- Reported: 2026-11-30
- Report: (the maintainer's decision on the Yapocis3 #113 CI failure) "Record it as a bug on the Rust library, where the step lives"
- Context: `.github/actions/test-env/action.yml` installs its apt packages with `awalsh128/cache-apt-pkgs-action@v1`. On Yapocis3 #113's `rustcpu` job (2026-11-30) the runner's mirror returned 404 for `libasound2-dev_1.2.15.3-1ubuntu1.1_amd64v3.deb`. The cache action then installed nothing, still saved a cache (empty, key `cache-apt-pkgs_d59b998720ade3277e34e8bb46a20782`, scoped to that pull request's ref), and went on. The job failed only at the next step, at `ls libopenblas.so`, which reads as a link problem and not as a failed download. Deleting the empty cache and rerunning gave the same 404 and the same empty cache. This repository's own CI passes because its ref holds a good cache from 2026-11-14 (278 MiB); a ref without one, or a `version:` bump here, would fail the same way while the mirror is in that state.
- Decision: (the maintainer, 2026-11-30, follow-up card 4A) "Fix the action now: a failed download fails that step, and nothing empty is cached"
- Issue: #35
- Cause: the runner image's package index was stale; the cache action did not run `apt-get update`, so it asked for a build the mirror no longer had.
- Fixed: 2026-11-30, PR #36. The action downloads the packages itself (`apt-get update`, then a download-only install, each tried three times), installs them from the downloaded files with `dpkg -i`, checks every package is installed, and only then saves the cache.

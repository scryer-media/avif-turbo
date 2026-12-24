# Test streams

Every file in `streams` is one AV1 still picture, as an AVIF image item holds
it. They were generated for this repository: the pictures are computed by
`tools/aom-oracle/tests/streams.rs`, which holds no image, and encoded by
libaom 3.15.3 at commit `ff56526e29ed6ce585eae92e0987090bcff33d36`.
No other work is in them, and they are under the licence of this repository.

The same file writes the streams and this page again:

```sh
LIBAOM_SOURCE=<libaom> cargo nextest run --locked -p aom-oracle \
    --features inspect --test streams --run-ignored only
```

The settings are those of `aomenc --allintra --end-usage=q --limit=1` with the
options named, or `--good` where there are two passes; everything else is
libaom's default. The last column is what libaom's decoder found in the
stream; shares are of the picture's area. A stream in which it does not find
what the stream is for is not written.

`sizes.obus` holds 256 more, each behind its length, which
`tools/aom-oracle/tests/sizes.rs` computes, encodes and checks in the same
way. Their sides end at every place in a superblock of 64 or 128 samples that
the filters treat differently, with CDEF, loop restoration, super-resolution
or all three of them on.

`hostile/found` holds AV1 stills on which this decoder and dav1d once differed.
`tests/hostile` generated them here, by changing bytes and header fields of
files in `streams`, and nothing else is in them.

| File | Picture | Layout | Bits | Settings | Found in the stream |
| --- | --- | --- | --- | --- | --- |
| `lossless-400-10.obu` | Scene, 75x53 | I400 | 10 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-420-8.obu` | Scene, 75x53 | I420 | 8 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-422-8.obu` | Scene, 75x53 | I422 | 8 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-444-10.obu` | Scene, 75x53 | I444 | 10 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-400-12.obu` | Scene, 75x53 | I400 | 12 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-420-12.obu` | Scene, 75x53 | I420 | 12 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-422-12.obu` | Scene, 75x53 | I422 | 12 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-444-12.obu` | Scene, 75x53 | I444 | 12 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-rgb-8.obu` | Ramps, 61x43 | I444 | 8 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-page-444-8.obu` | Page, 208x144 | I444 | 8 | `cpu-used=2 lossless=1 tune-content=screen enable-palette=1 enable-intrabc=1` | lossless: 1, palette luma blocks: 59%, block copy blocks: 42% |
| `lossless-400-8.obu` | Scene, 75x53 | I400 | 8 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-420-10.obu` | Scene, 75x53 | I420 | 10 | `cpu-used=2 lossless=1` | lossless: 1 |
| `lossless-422-10.obu` | Scene, 75x53 | I422 | 10 | `cpu-used=2 lossless=1` | lossless: 1 |
| `palette-400-8.obu` | Page, 208x144 | I400 | 8 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=1 enable-intrabc=0` | palette luma blocks: 100% |
| `palette-420-10.obu` | Page, 208x144 | I420 | 10 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=1 enable-intrabc=0` | palette luma blocks: 100%, palette chroma blocks: 96% |
| `palette-444-8.obu` | Page, 208x144 | I444 | 8 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=1 enable-intrabc=0` | palette luma blocks: 100%, palette chroma blocks: 100% |
| `palette-400-12.obu` | Page, 208x144 | I400 | 12 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=1 enable-intrabc=0` | palette luma blocks: 100% |
| `palette-420-12.obu` | Page, 208x144 | I420 | 12 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=1 enable-intrabc=0` | palette luma blocks: 100%, palette chroma blocks: 100% |
| `palette-444-12.obu` | Page, 208x144 | I444 | 12 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=1 enable-intrabc=0` | palette luma blocks: 100%, palette chroma blocks: 100% |
| `block-copy-400-10.obu` | Page, 208x144 | I400 | 10 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-420-8.obu` | Page, 208x144 | I420 | 8 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-422-10.obu` | Page, 208x144 | I422 | 10 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-444-8.obu` | Page, 208x144 | I444 | 8 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-400-12.obu` | Page, 208x144 | I400 | 12 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-420-12.obu` | Page, 208x144 | I420 | 12 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-422-12.obu` | Page, 208x144 | I422 | 12 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-444-12.obu` | Page, 208x144 | I444 | 12 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-400-8.obu` | Page, 208x144 | I400 | 8 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-444-10.obu` | Page, 208x144 | I444 | 10 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copy blocks: 42% |
| `block-copy-odd-420-8.obu` | Print, 208x144 | I420 | 8 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copies between chroma columns: 50, block copies between chroma rows: 116, block copies between both: 18 |
| `block-copy-odd-420-10.obu` | Print, 208x144 | I420 | 10 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copies between chroma columns: 47, block copies between chroma rows: 118, block copies between both: 24 |
| `block-copy-odd-420-12.obu` | Print, 208x144 | I420 | 12 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copies between chroma columns: 47, block copies between chroma rows: 126, block copies between both: 16 |
| `block-copy-odd-422-8.obu` | Print, 208x144 | I422 | 8 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copies between chroma columns: 16 |
| `block-copy-odd-422-10.obu` | Print, 208x144 | I422 | 10 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copies between chroma columns: 16 |
| `block-copy-odd-422-12.obu` | Print, 208x144 | I422 | 12 | `cpu-used=2 cq-level=24 tune-content=screen enable-palette=0 enable-intrabc=1` | block copies between chroma columns: 16 |
| `filter-intra-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-filter-intra=1 enable-cfl-intra=0` | filter intra blocks: 8% |
| `filter-intra-444-10.obu` | Scene, 203x141 | I444 | 10 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-filter-intra=1 enable-cfl-intra=0` | filter intra blocks: 7% |
| `chroma-from-luma-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-filter-intra=0 enable-cfl-intra=1` | chroma from luma blocks: 46% |
| `chroma-from-luma-422-8.obu` | Scene, 203x141 | I422 | 8 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-filter-intra=0 enable-cfl-intra=1` | chroma from luma blocks: 63% |
| `chroma-from-luma-444-10.obu` | Scene, 203x141 | I444 | 10 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-filter-intra=0 enable-cfl-intra=1` | chroma from luma blocks: 83% |
| `chroma-from-luma-420-12.obu` | Scene, 203x141 | I420 | 12 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-filter-intra=0 enable-cfl-intra=1` | chroma from luma blocks: 36% |
| `chroma-from-luma-422-12.obu` | Scene, 203x141 | I422 | 12 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-filter-intra=0 enable-cfl-intra=1` | chroma from luma blocks: 57% |
| `chroma-from-luma-444-12.obu` | Scene, 203x141 | I444 | 12 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-filter-intra=0 enable-cfl-intra=1` | chroma from luma blocks: 84% |
| `superres-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 superres-mode=1 superres-denominator=16 superres-kf-denominator=16` | superres denominator: 16, Wiener units: 3 |
| `superres-444-10.obu` | Scene, 203x141 | I444 | 10 | `cpu-used=2 cq-level=30 enable-restoration=1 superres-mode=1 superres-denominator=11 superres-kf-denominator=11` | superres denominator: 11, Wiener units: 1 |
| `superres-400-8.obu` | Scene, 203x141 | I400 | 8 | `cpu-used=2 cq-level=30 superres-mode=1 superres-denominator=9 superres-kf-denominator=9` | superres denominator: 9 |
| `superres-422-8.obu` | Scene, 203x141 | I422 | 8 | `cpu-used=2 cq-level=30 enable-restoration=1 superres-mode=1 superres-denominator=13 superres-kf-denominator=13` | superres denominator: 13 |
| `superres-444-8.obu` | Scene, 203x141 | I444 | 8 | `cpu-used=2 cq-level=30 enable-restoration=1 superres-mode=1 superres-denominator=15 superres-kf-denominator=15` | superres denominator: 15 |
| `superres-422-10.obu` | Scene, 203x141 | I422 | 10 | `cpu-used=2 cq-level=30 enable-restoration=1 superres-mode=1 superres-denominator=12 superres-kf-denominator=12` | superres denominator: 12 |
| `superres-400-12.obu` | Scene, 203x141 | I400 | 12 | `cpu-used=2 cq-level=30 enable-restoration=1 superres-mode=1 superres-denominator=10 superres-kf-denominator=10` | superres denominator: 10 |
| `superres-420-12.obu` | Scene, 203x141 | I420 | 12 | `cpu-used=2 cq-level=30 enable-restoration=1 superres-mode=1 superres-denominator=14 superres-kf-denominator=14` | superres denominator: 14 |
| `superres-422-12.obu` | Scene, 203x141 | I422 | 12 | `cpu-used=2 cq-level=30 enable-restoration=1 superres-mode=1 superres-denominator=9 superres-kf-denominator=9` | superres denominator: 9 |
| `superres-444-12.obu` | Scene, 203x141 | I444 | 12 | `cpu-used=2 cq-level=30 enable-restoration=1 superres-mode=1 superres-denominator=16 superres-kf-denominator=16` | superres denominator: 16 |
| `restoration-420-8.obu` | Scene, 331x269 | I420 | 8 | `cpu-used=2 cq-level=20 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | self-guided units: 4 |
| `restoration-420-10.obu` | Scene, 331x269 | I420 | 10 | `cpu-used=2 cq-level=20 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | Wiener units: 2, self-guided units: 2 |
| `restoration-444-8.obu` | Scene, 331x269 | I444 | 8 | `cpu-used=2 cq-level=20 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | Wiener units: 5, self-guided units: 2 |
| `restoration-400-12.obu` | Scene, 331x269 | I400 | 12 | `cpu-used=2 cq-level=20 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | Wiener units: 2 |
| `restoration-420-12.obu` | Scene, 331x269 | I420 | 12 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | self-guided units: 1 |
| `restoration-422-12.obu` | Scene, 331x269 | I422 | 12 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | self-guided units: 1 |
| `restoration-444-12.obu` | Scene, 331x269 | I444 | 12 | `cpu-used=2 cq-level=20 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | Wiener units: 6 |
| `restoration-400-10.obu` | Scene, 331x269 | I400 | 10 | `cpu-used=0 cq-level=28 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | Wiener units: 2, self-guided units with the 3x3 box: 1, self-guided units with the 5x5 box: 1, self-guided units with both boxes: 1 |
| `restoration-64-400-8.obu` | Scene, 267x203 | I400 | 8 | `cpu-used=0 cq-level=24 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | restoration unit size: 64, Wiener units: 2, self-guided units with the 3x3 box: 1, self-guided units with both boxes: 5 |
| `restoration-64-422-8.obu` | Scene, 267x203 | I422 | 8 | `cpu-used=0 cq-level=34 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | restoration unit size: 64, Wiener units: 3, self-guided units with the 3x3 box: 1, self-guided units with both boxes: 9 |
| `restoration-64-444-8.obu` | Scene, 267x203 | I444 | 8 | `cpu-used=0 cq-level=28 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | restoration unit size: 64, Wiener units: 2, self-guided units with the 3x3 box: 1, self-guided units with both boxes: 13 |
| `restoration-64-422-10.obu` | Scene, 331x269 | I422 | 10 | `cpu-used=0 cq-level=10 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | restoration unit size: 64, Wiener units: 14, self-guided units with the 3x3 box: 3, self-guided units with both boxes: 3 |
| `restoration-64-444-10.obu` | Scene, 267x203 | I444 | 10 | `cpu-used=0 cq-level=20 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | restoration unit size: 64, Wiener units: 2, self-guided units with the 3x3 box: 2, self-guided units with both boxes: 9 |
| `restoration-64-400-12.obu` | Scene, 267x203 | I400 | 12 | `cpu-used=0 cq-level=16 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | restoration unit size: 64, Wiener units: 2, self-guided units with the 5x5 box: 1, self-guided units with both boxes: 4 |
| `restoration-64-420-12.obu` | Scene, 331x269 | I420 | 12 | `cpu-used=0 cq-level=10 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | restoration unit size: 64, Wiener units: 10, self-guided units with the 3x3 box: 1, self-guided units with both boxes: 1 |
| `restoration-64-422-12.obu` | Scene, 267x203 | I422 | 12 | `cpu-used=0 cq-level=28 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | restoration unit size: 64, Wiener units: 1, self-guided units with the 5x5 box: 4, self-guided units with both boxes: 6 |
| `restoration-5x5-400-8.obu` | Scene, 331x269 | I400 | 8 | `cpu-used=0 cq-level=44 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | self-guided units with the 5x5 box: 1 |
| `restoration-5x5-422-8.obu` | Scene, 331x269 | I422 | 8 | `cpu-used=0 cq-level=44 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | self-guided units with the 5x5 box: 1 |
| `restoration-5x5-444-8.obu` | Scene, 331x269 | I444 | 8 | `cpu-used=0 cq-level=44 enable-intrabc=0 enable-cdef=0 enable-restoration=1` | self-guided units with the 5x5 box: 2 |
| `restoration-3x3-422-12.obu` | Scene, 267x203 | I422 | 12 | `cpu-used=0 cq-level=37 enable-intrabc=0 enable-cdef=0 enable-restoration=1 sb-size=64` | self-guided units with the 3x3 box: 1, self-guided units with the 5x5 box: 4 |
| `cdef-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-cdef=1 enable-restoration=0` | CDEF strengths above 0: 2 |
| `cdef-422-10.obu` | Scene, 203x141 | I422 | 10 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-cdef=1 enable-restoration=0` | CDEF strengths above 0: 2 |
| `cdef-422-8.obu` | Scene, 203x141 | I422 | 8 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-cdef=1 enable-restoration=0` | CDEF strengths above 0: 6 |
| `cdef-400-10.obu` | Scene, 203x141 | I400 | 10 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-cdef=1 enable-restoration=0` | CDEF strengths above 0: 1 |
| `cdef-400-12.obu` | Scene, 203x141 | I400 | 12 | `cpu-used=2 cq-level=30 enable-intrabc=0 enable-cdef=1 enable-restoration=0` | CDEF strengths above 0: 1 |
| `grain-400-10.obu` | Scene, 203x141 | I400 | 10 | `cpu-used=2 cq-level=30 film-grain-test=2` | film grain: 1, luma grain points: 2 |
| `grain-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 film-grain-test=1` | film grain: 1, chroma grain points: 17 |
| `grain-420-10.obu` | Scene, 203x141 | I420 | 10 | `cpu-used=2 cq-level=30 film-grain-test=4` | film grain: 1, luma grain points: 9, chroma grain points: 18 |
| `grain-422-8.obu` | Scene, 203x141 | I422 | 8 | `cpu-used=2 cq-level=30 film-grain-test=16` | film grain: 1, chroma grain points: 16 |
| `grain-444-8.obu` | Scene, 203x141 | I444 | 8 | `cpu-used=2 cq-level=30 film-grain-test=11` | film grain: 1, chroma grain points: 18 |
| `grain-400-12.obu` | Scene, 203x141 | I400 | 12 | `cpu-used=2 cq-level=30 film-grain-test=5` | film grain: 1, luma grain points: 2 |
| `grain-420-12.obu` | Scene, 203x141 | I420 | 12 | `cpu-used=2 cq-level=30 film-grain-test=11` | film grain: 1, luma grain points: 2, chroma grain points: 18 |
| `grain-422-12.obu` | Scene, 203x141 | I422 | 12 | `cpu-used=2 cq-level=30 film-grain-test=4` | film grain: 1, luma grain points: 9, chroma grain points: 18 |
| `grain-444-12.obu` | Scene, 203x141 | I444 | 12 | `cpu-used=2 cq-level=30 film-grain-test=12` | film grain: 1, luma grain points: 9, chroma grain points: 18 |
| `grain-422-10.obu` | Scene, 203x141 | I422 | 10 | `cpu-used=2 cq-level=30 film-grain-test=11` | film grain: 1, luma grain points: 2, chroma grain points: 18 |
| `grain-444-10.obu` | Scene, 203x141 | I444 | 10 | `cpu-used=2 cq-level=30 film-grain-test=11` | film grain: 1, luma grain points: 2, chroma grain points: 18 |
| `grain-from-luma-422-8.obu` | Scene, 203x141 | I422 | 8 | `cpu-used=2 cq-level=30 film-grain-test=15` | chroma grain scaled by luma: 1 |
| `grain-from-luma-444-8.obu` | Scene, 203x141 | I444 | 8 | `cpu-used=2 cq-level=30 film-grain-test=15` | chroma grain scaled by luma: 1 |
| `grain-from-luma-422-10.obu` | Scene, 203x141 | I422 | 10 | `cpu-used=2 cq-level=30 film-grain-test=15` | chroma grain scaled by luma: 1 |
| `grain-from-luma-444-10.obu` | Scene, 203x141 | I444 | 10 | `cpu-used=2 cq-level=30 film-grain-test=15` | chroma grain scaled by luma: 1 |
| `grain-from-luma-420-12.obu` | Scene, 203x141 | I420 | 12 | `cpu-used=2 cq-level=30 film-grain-test=15` | chroma grain scaled by luma: 1 |
| `grain-from-luma-422-12.obu` | Scene, 203x141 | I422 | 12 | `cpu-used=2 cq-level=30 film-grain-test=15` | chroma grain scaled by luma: 1 |
| `grain-from-luma-444-12.obu` | Scene, 203x141 | I444 | 12 | `cpu-used=2 cq-level=30 film-grain-test=15` | chroma grain scaled by luma: 1 |
| `delta-q-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 sb-size=64 deltaq-mode=6` | quantizers in use: 6 |
| `delta-q-444-10.obu` | Scene, 203x141 | I444 | 10 | `cpu-used=2 cq-level=30 sb-size=64 deltaq-mode=6 delta-lf-mode=1` | quantizers in use: 6, deblocking deltas in use: 5 |
| `segments-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 enable-intrabc=0 passes=2 aq-mode=1` | segments in use: 8 |
| `segments-444-10.obu` | Scene, 203x141 | I444 | 10 | `cpu-used=2 cq-level=30 enable-intrabc=0 passes=2 aq-mode=1` | segments in use: 7 |
| `matrices-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 enable-qm=1` | quantizer matrices: 1 |
| `matrices-444-10.obu` | Scene, 203x141 | I444 | 10 | `cpu-used=2 cq-level=30 enable-chroma-deltaq=1 enable-qm=1` | quantizer matrices: 1, chroma quantizers: 1 |
| `matrices-422-8.obu` | Scene, 203x141 | I422 | 8 | `cpu-used=2 cq-level=30 enable-qm=1` | quantizer matrices: 1 |
| `matrices-444-8.obu` | Scene, 203x141 | I444 | 8 | `cpu-used=2 cq-level=30 enable-qm=1` | quantizer matrices: 1 |
| `matrices-422-10.obu` | Scene, 203x141 | I422 | 10 | `cpu-used=2 cq-level=30 enable-qm=1` | quantizer matrices: 1 |
| `matrices-420-12.obu` | Scene, 203x141 | I420 | 12 | `cpu-used=2 cq-level=30 enable-qm=1` | quantizer matrices: 1 |
| `matrices-422-12.obu` | Scene, 203x141 | I422 | 12 | `cpu-used=2 cq-level=30 enable-qm=1` | quantizer matrices: 1 |
| `superblock-128-420-10.obu` | Scene, 203x141 | I420 | 10 | `cpu-used=2 cq-level=30 sb-size=128` | superblock size: 128 |
| `superblock-128-444-8.obu` | Scene, 331x269 | I444 | 8 | `cpu-used=2 cq-level=20 enable-restoration=1 sb-size=128` | superblock size: 128, Wiener units: 6 |
| `tiles-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 sb-size=64 tile-width=1,2,1 tile-height=2,1` | tiles of uneven size: 6 |
| `tiles-444-10.obu` | Scene, 203x141 | I444 | 10 | `cpu-used=2 cq-level=30 sb-size=64 num-tile-groups=3 tile-width=1,2,1 tile-height=2,1` | tiles of uneven size: 6, tile groups: 2 |
| `fixed-probabilities-420-8.obu` | Scene, 203x141 | I420 | 8 | `cpu-used=2 cq-level=30 cdf-update-mode=0` | fixed probabilities: 1 |
| `full-header-420-10.obu` | Scene, 203x141 | I420 | 10 | `cpu-used=2 cq-level=30 full-still-picture-hdr=1` | full sequence header: 1 |

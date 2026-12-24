# Benchmarks

What encoding and decoding cost beside the C libraries, measured on
2026-12-24.

## What was measured

- `avif-turbo` at commit `f804bc33e` (tree `7d710456`).
- libaom 3.15.3 at `ff56526e`, with its assembly, in its all-intra mode.
- dav1d, the C library, with its assembly.
- Machine: an Apple M-series Mac, AArch64, with other programs running.
- Pictures: 8 a set, from a collection of posters and backdrops of TMDB (The
  Movie Database). The pictures are not in this repository.

| Set | Size |
| --- | --- |
| posters | 250 pixels wide |
| thumbnails | 70 pixels wide |
| backgrounds | 1280 pixels wide |
| large posters | 2000x3000 |
| large backdrops | 3840x2160 |

## How

The program is [`tools/avif-bench`](../tools/avif-bench). Each run of each
picture is a process of its own, which gets the source through a pipe and does
the operation once. The figure of a picture is the median of its runs. CPU time
and file size are summed over the set. Peak memory is the most a process held
at any time, its input included, and the largest of the set is given.

```sh
avif-bench compare encode --match-quality --tune iq --runs 3 --threads 1 \
  --speed S --quality Q --cpu-used C <files>
avif-bench compare decode --runs 5 <files>
```

`avif-bench` is built with `--features dav1d-asm` for the second, so that dav1d
has its assembly. Without `--tune iq` the first compares with libaom's default
tuning.

**Encoding.** Both encoders start from the same RGBA8 pixels in memory and
encode the same YCbCr samples, on one thread. libaom gets as many tiles as
`avif-turbo` chose for the picture. The speeds of the two are not on one scale; the
tables name the pair that was compared.

**Matched quality.** `avif-turbo` encodes at the quality in the table. For each
picture, libaom then runs at the `cq-level` whose
[SSIMULACRA 2](https://github.com/cloudinary/ssimulacra2) score is closest to
that of the `avif-turbo` file. The search and the scoring are in none of the
figures.

**Decoding.** Each decoder takes an AVIF file that `avif-turbo` wrote and ends with
RGBA8 pixels in memory, on one thread. The conversion of dav1d's planes to RGBA
is that of `avif-bench`.

## Encoding, libaom with `tune=iq`

`tune=iq` is libaom's own setting for still pictures.

| Set | avif-turbo | libaom | CPU s, avif-turbo | CPU s, libaom | Peak MB, avif-turbo | Peak MB, libaom | kB, avif-turbo | kB, libaom |
| --- | --- | --- | --: | --: | --: | --: | --: | --: |
| posters | speed 4, quality 85 | cpu-used 4 | 0.161 | 1.103 | 5.5 | 15.0 | 113.4 | 106.2 |
| thumbnails | speed 4, quality 85 | cpu-used 4 | 0.022 | 0.135 | 4.9 | 9.3 | 15.65 | 15.15 |
| backgrounds | speed 7, quality 80 | cpu-used 6 | 0.391 | 1.189 | 8.6 | 46.7 | 539.8 | 510.4 |
| large backdrops | speed 7, quality 80 | cpu-used 6 | 2.536 | 6.247 | 40.5 | 242.4 | 3765 | 3650 |
| large posters | speed 4, quality 85 | cpu-used 4 | 4.513 | 34.79 | 30.0 | 314.2 | 3296 | 3178 |
| large posters | speed 6, quality 85 | cpu-used 6 | 2.327 | 4.608 | 30.6 | 179.8 | 3316 | 3324 |
| large backdrops | speed 10, quality 80 | cpu-used 9 | 1.135 | 1.250 | 41.3 | 241.6 | 4110 | 4212 |

At speeds 4 and 7 libaom's files are 3% to 6% smaller. At speeds 6 and 10 those
of `avif-turbo` are the smaller ones.

## Encoding, libaom with its default tuning

The same sets and speeds, against libaom's all-intra mode with no `tune` given.

| Set | avif-turbo | libaom | CPU s, avif-turbo | CPU s, libaom | kB, avif-turbo | kB, libaom |
| --- | --- | --- | --: | --: | --: | --: |
| posters | speed 4, quality 85 | cpu-used 4 | 0.178 | 1.270 | 113.4 | 123.5 |
| thumbnails | speed 4, quality 85 | cpu-used 4 | 0.020 | 0.133 | 15.65 | 16.18 |
| backgrounds | speed 7, quality 80 | cpu-used 6 | 0.403 | 1.331 | 539.8 | 614.6 |
| large backdrops | speed 7, quality 80 | cpu-used 6 | 2.879 | 6.974 | 3765 | 4081 |
| large posters | speed 4, quality 85 | cpu-used 4 | 4.108 | 32.44 | 3296 | 3447 |
| large posters | speed 6, quality 85 | cpu-used 6 | 2.186 | 4.056 | 3316 | 3651 |
| large backdrops | speed 10, quality 80 | cpu-used 9 | 0.900 | 0.971 | 4110 | 4646 |

The files of `avif-turbo` are the smaller ones in every row.

## Decoding

| Set | CPU s, avif-turbo | CPU s, dav1d | Peak MB, avif-turbo | Peak MB, dav1d |
| --- | --: | --: | --: | --: |
| large posters | 0.338 | 0.355 | 29.7 | 52.2 |
| large backdrops | 0.506 | 0.537 | 39.8 | 69.1 |

## Reading the figures

- The machine was doing other work, and the times of the same `avif-turbo` encode
  differ between the two encoding tables. The ratio in a row is more reliable
  than its seconds.
- Eight pictures are a small sample, and all of them are posters and backdrops.
- Matching picks the closest of libaom's whole levels, so the two scores are
  near each other and not equal.
- All of it ran on AArch64. The figures say nothing about x86-64.

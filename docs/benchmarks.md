# Benchmarks

What encoding and decoding cost beside the C libraries.

## What was measured

- `avif-turbo` at commit `71a1e53f3` for encoding, and at `00df59d1e` (tree
  `545367ab`) for decoding.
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
avif-bench compare encode --match-quality --tune iq --runs 5 --threads 1 \
  --speed S --quality Q --cpu-used C <files>
avif-bench compare decode --runs 9 <files>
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
| posters | speed 4, quality 85 | cpu-used 4 | 0.175 | 1.191 | 5.6 | 15.2 | 110.5 | 101.3 |
| thumbnails | speed 4, quality 85 | cpu-used 4 | 0.020 | 0.136 | 4.9 | 9.3 | 15.01 | 14.31 |
| backgrounds | speed 7, quality 80 | cpu-used 6 | 0.387 | 1.191 | 8.5 | 46.5 | 529.1 | 494.1 |
| large backdrops | speed 7, quality 80 | cpu-used 6 | 2.923 | 7.306 | 41.8 | 243.5 | 3660 | 3634 |
| large posters | speed 4, quality 85 | cpu-used 4 | 4.227 | 32.61 | 29.8 | 314.1 | 3181 | 3081 |
| large posters | speed 6, quality 85 | cpu-used 6 | 1.931 | 3.802 | 29.5 | 179.5 | 3297 | 3339 |
| large backdrops | speed 10, quality 80 | cpu-used 9 | 0.759 | 0.893 | 40.5 | 240.1 | 3916 | 3985 |

At speeds 4 and 7 libaom's files are 1% to 8% smaller. At speeds 6 and 10
those of `avif-turbo` are 1% to 2% smaller.

## Encoding, libaom with its default tuning

The same sets and speeds, against libaom's all-intra mode with no `tune` given.

| Set | avif-turbo | libaom | CPU s, avif-turbo | CPU s, libaom | kB, avif-turbo | kB, libaom |
| --- | --- | --- | --: | --: | --: | --: |
| posters | speed 4, quality 85 | cpu-used 4 | 0.151 | 1.101 | 110.5 | 118.2 |
| thumbnails | speed 4, quality 85 | cpu-used 4 | 0.018 | 0.124 | 15.01 | 15.58 |
| backgrounds | speed 7, quality 80 | cpu-used 6 | 0.352 | 1.165 | 529.1 | 599.9 |
| large backdrops | speed 7, quality 80 | cpu-used 6 | 2.516 | 6.228 | 3660 | 4058 |
| large posters | speed 4, quality 85 | cpu-used 4 | 4.238 | 33.72 | 3181 | 3419 |
| large posters | speed 6, quality 85 | cpu-used 6 | 2.330 | 4.503 | 3297 | 3673 |
| large backdrops | speed 10, quality 80 | cpu-used 9 | 0.977 | 1.109 | 3916 | 4551 |

The files of `avif-turbo` are the smaller ones in every row, by 4% to 14%.

## Decoding

| Set | CPU s, avif-turbo | CPU s, dav1d | Peak MB, avif-turbo | Peak MB, dav1d |
| --- | --: | --: | --: | --: |
| large posters | 0.287 | 0.317 | 29.9 | 51.7 |
| large backdrops | 0.441 | 0.476 | 39.9 | 68.6 |

## Reading the figures

- The machine was doing other work, and the times of the same `avif-turbo` encode
  differ between the two encoding tables. The ratio in a row is more reliable
  than its seconds.
- Eight pictures are a small sample, and all of them are posters and backdrops.
- Matching picks the closest of libaom's whole levels, so the two scores are
  near each other and not equal.
- All of it ran on AArch64. The figures say nothing about x86-64.

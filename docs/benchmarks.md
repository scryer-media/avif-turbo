# Benchmarks

What encoding and decoding cost beside the C libraries.

## What was measured

- `avif-turbo` at commit `00df59d1e` (tree `545367ab`).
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
| posters | speed 4, quality 85 | cpu-used 4 | 0.204 | 1.455 | 5.5 | 15.3 | 113.3 | 107.1 |
| thumbnails | speed 4, quality 85 | cpu-used 4 | 0.025 | 0.172 | 4.8 | 9.4 | 15.67 | 15.38 |
| backgrounds | speed 7, quality 80 | cpu-used 6 | 0.456 | 1.454 | 8.6 | 46.8 | 539.5 | 510.4 |
| large backdrops | speed 7, quality 80 | cpu-used 6 | 3.186 | 8.314 | 41.5 | 242.3 | 3702 | 3634 |
| large posters | speed 4, quality 85 | cpu-used 4 | 4.855 | 38.82 | 30.5 | 313.5 | 3250 | 3099 |
| large posters | speed 6, quality 85 | cpu-used 6 | 2.453 | 5.014 | 29.7 | 180.3 | 3304 | 3305 |
| large backdrops | speed 10, quality 80 | cpu-used 9 | 0.959 | 1.219 | 41.8 | 241.0 | 3964 | 4085 |

At speeds 4 and 7 libaom's files are 2% to 5% smaller. At speed 6 the two are
the same size, and at speed 10 those of `avif-turbo` are 3% smaller.

## Encoding, libaom with its default tuning

The same sets and speeds, against libaom's all-intra mode with no `tune` given.

| Set | avif-turbo | libaom | CPU s, avif-turbo | CPU s, libaom | kB, avif-turbo | kB, libaom |
| --- | --- | --- | --: | --: | --: | --: |
| posters | speed 4, quality 85 | cpu-used 4 | 0.199 | 1.473 | 113.3 | 125.1 |
| thumbnails | speed 4, quality 85 | cpu-used 4 | 0.026 | 0.169 | 15.67 | 16.14 |
| backgrounds | speed 7, quality 80 | cpu-used 6 | 0.386 | 1.359 | 539.5 | 614.6 |
| large backdrops | speed 7, quality 80 | cpu-used 6 | 2.435 | 6.275 | 3702 | 4072 |
| large posters | speed 4, quality 85 | cpu-used 4 | 4.362 | 35.37 | 3250 | 3402 |
| large posters | speed 6, quality 85 | cpu-used 6 | 2.452 | 4.738 | 3304 | 3669 |
| large backdrops | speed 10, quality 80 | cpu-used 9 | 0.853 | 1.034 | 3964 | 4551 |

The files of `avif-turbo` are the smaller ones in every row.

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

## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new release.

## Test environments

`R CMD check --as-cran` through the reusable workflows of
https://github.com/pedrobtz/r-actions, in their full profile on the
release commit:

* Ubuntu (ubuntu-latest), R release and R oldrel-1.
* The r-devel containers ubuntu-gcc16, ubuntu-clang and clang23
  (`-std=gnu23`), as CRAN's r-devel Debian flavours compile.
* macOS on arm64 (macos-latest) and on x86-64 (macos-15-intel), R
  release.
* Windows (windows-latest), R release and R devel, with Rtools.
* Without the suggested packages installed (nosuggests), and on R
  built `--disable-long-double` (nold), as CRAN's NOLD flavour.
* AddressSanitizer and UndefinedBehaviorSanitizer with GCC and clang,
  valgrind, `gctorture`, rchk, LTO, GCC's `-fanalyzer`, and the
  rcnst, rlibro and vnu checks of CRAN's special flavours.

## Compiled code

The package bundles the CPU subset of the 'ggml' tensor library (MIT;
authors and licences in `inst/COPYRIGHTS`). It is built once per
instruction-set level (baseline, SSE4.2 and AVX2 on x86-64, NEON on
arm64), with the targets chosen by pragmas in a force-included header,
not by compiler flags; the package loads the build the CPU supports.
No `-f`, `-m` or `-O` flag appears in `Makevars`. ggml's assertions are
routed to R errors, and no `abort`, `exit` or stdio symbol is linked.

## Method references

zulm is an interface to the 'ggml' tensor library; the methods it
exposes are 'ggml''s. The AdamW optimiser is referenced in the
Description (Loshchilov and Hutter (2019)
<doi:10.48550/arXiv.1711.05101>); the rest (automatic differentiation,
stochastic gradient descent, the transformer operations) are standard
and have no single reference.

## Reverse dependencies

There are no reverse dependencies on CRAN. The development version of
zutsfm, a package that runs time-series foundation models, uses zulm as
its tensor runtime and checks its parity fixtures against zulm's
development version on every CI leg.

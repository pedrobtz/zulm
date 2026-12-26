# Dropout

`zl_dropout()` sets each element of `x` to zero with probability `rate`
and multiplies the others by `1 / (1 - rate)`, so that the expected
value stays the same. The choice is drawn as
[`zl_noise_uniform()`](https://pedrobtz.github.io/zulm/reference/zl_noise_normal.md)
draws: anew at each training step, and the same at any thread count.

## Usage

``` r
zl_dropout(x, rate, stream)
```

## Arguments

- x:

  A tensor.

- rate:

  The probability of a zero, in `[0, 1)`.

- stream:

  A name for the draws. Two calls with the same name and dimensions in
  one graph drop the same elements.

## Value

A tensor of `x`'s dimensions.

## Details

Dropout belongs in the graph that trains. For forecasts, build a second
graph on the same parameter store without it; `rate = 0` returns `x`
unchanged, so one function can build both.

## Examples

``` r
p <- zl_params()
g <- zl_graph(function(x) zl_dropout(x$a, 0.5, "drop"), p,
              inputs = list(a = c(4, 3)))
zl_forward(g, list(a = matrix(1, 4, 3)))$output
#>      [,1] [,2] [,3]
#> [1,]    0    2    2
#> [2,]    2    2    2
#> [3,]    0    0    0
#> [4,]    0    2    2
```

# Forecasting electricity use

This article trains a small transformer that forecasts how much
electricity Switzerland uses on each of the next 21 days. It is the
network behind one of the models on
[Strom](https://pedrobtz.github.io/Strom/), a site that publishes such
forecasts daily and keeps score. Strom trains it in Python with PyTorch;
here the same design is written with zulm, from the raw data to a test
on an unseen year. Training takes a few minutes on a laptop’s CPU.

``` r

library(zulm)
zl_seed(1)
set.seed(1)
```

## Data

Strom’s repository holds the hourly load and the average temperature of
eight Swiss cities. We add the hours up to days, on Swiss clocks. A day
with missing hours becomes `NA`, and is then filled from its neighbours
so that the network sees no holes.

``` r

base <- paste0("https://raw.githubusercontent.com/pedrobtz/Strom/", data_version, "/data/")
read_years <- function(name) {
  files <- paste0(base, name, "-", 2015:2026, ".csv")
  d <- do.call(rbind, lapply(files, read.csv))
  time <- as.POSIXct(d$time, format = "%Y-%m-%dT%H:%MZ", tz = "UTC")
  data.frame(day = as.Date(format(time, tz = "Europe/Zurich", "%Y-%m-%d")), value = d[[2]])
}
load <- read_years("load")
temp <- read_years("temperature")

days <- seq(as.Date("2015-01-02"), as.Date("2026-12-20"), by = "day")
full <- function(d, f) {
  v <- tapply(d$value, d$day, f)
  v[tapply(d$value, d$day, length) < 23] <- NA
  v <- as.numeric(v[as.character(days)])
  approx(seq_along(v), v, seq_along(v), rule = 2)$y
}
gwh <- full(load, sum) / 1000
celsius <- full(temp, mean)
summary(gwh)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>   93.45  167.23  178.79  181.81  196.52  248.10
```

The calendar matters as much as the weather: people use less electricity
at weekends and on public holidays.

``` r

easter <- function(y) {
  a <- y %% 19; b <- y %/% 100; c <- y %% 100
  h <- (19 * a + b - b %/% 4 - (b - (b + 8) %/% 25 + 1) %/% 3 + 15) %% 30
  k <- (32 + 2 * (b %% 4) + 2 * (c %/% 4) - h - c %% 4) %% 7
  m <- (a + 11 * h + 22 * k) %/% 451
  s <- h + k - 7 * m + 114
  as.Date(sprintf("%d-%02d-%02d", y, s %/% 31, s %% 31 + 1))
}
holidays <- do.call(c, lapply(2015:2027, function(y) {
  c(as.Date(paste0(y, c("-01-01", "-01-02", "-08-01", "-12-25", "-12-26"))),
    easter(y) + c(-2, 1, 39, 50))
}))
weekday <- as.integer(format(days, "%u"))
season <- 2 * pi * as.integer(format(days, "%j")) / 365.25
month_day <- format(days, "%m-%d")
calendar <- rbind(
  sin(2 * pi * weekday / 7), cos(2 * pi * weekday / 7), weekday == 6, weekday == 7,
  sin(season), cos(season), sin(2 * season), cos(2 * season),
  days %in% holidays, month_day >= "12-24" | month_day <= "01-02"
)
```

## What the network sees

A forecast is made after some day. The *encoder* reads the 56 days up to
it: load, temperature, calendar. The *decoder* has one column for each
of the 21 days ahead: the load on the same weekday in the last two
weeks, the calendar, and the temperature. Weather forecasts are useful
for about a week, so later days get the normal temperature of the season
instead.

All loads are logarithms relative to the last week’s mean. The network
learns the shape of what follows, not the level.

``` r

context <- 56L
ahead <- 21L
logs <- log(gwh)
test_from <- which(days == as.Date("2025-12-20"))    # train only on days up to here
known <- seq_len(test_from)
waves <- cbind(1, sin(season), cos(season), sin(2 * season), cos(2 * season))
normal <- drop(waves %*% qr.solve(waves[known, ], celsius[known]))

batch <- function(ends) {                            # the last known day of each forecast
  one <- lapply(ends, function(n) {
    past <- (n - context + 1L):n
    future <- n + seq_len(ahead)
    level <- mean(logs[(n - 6L):n])
    week <- future - 7L * ((seq_len(ahead) - 1L) %/% 7L + 1L)     # that weekday, last week
    weather <- ifelse(seq_len(ahead) <= 7L, celsius[future], normal[future])
    list(
      past = rbind(5 * (logs[past] - level), celsius[past] / 10 - 1, calendar[, past]),
      future = rbind(5 * (logs[week] - level), 5 * (logs[week - 7L] - level), weather / 10 - 1,
                     seq_len(ahead) / ahead, calendar[, future], calendar[9:10, week]),
      last_week = logs[week] - level, target = logs[future] - level
    )
  })
  stack <- function(name, dim) array(unlist(lapply(one, `[[`, name)), c(dim, length(ends)))
  list(
    past = stack("past", c(12L, context)), future = stack("future", c(16L, ahead)),
    last_week = stack("last_week", c(1L, ahead)), target = stack("target", c(1L, ahead))
  )
}
str(batch(c(1000L, 2000L)))
#> List of 4
#>  $ past     : num [1:12, 1:56, 1:2] -0.212 1.542 -0.434 -0.901 0 ...
#>  $ future   : num [1:16, 1:21, 1:2] 0.3636 0.3026 0.654 0.0476 -0.4339 ...
#>  $ last_week: num [1, 1:21, 1:2] 0.0727 0.0408 -0.0953 -0.1211 0.0177 ...
#>  $ target   : num [1, 1:21, 1:2] 0.0556 0.0556 -0.0383 -0.0441 0.0537 ...
```

## The network

The parts are zulm’s modules: linear layers, layer normalisation and
attention.
[`zl_attention()`](https://pedrobtz.github.io/zulm/reference/zl-modules.md)
gives a function of a sequence; with a second sequence, `memory`, the
first one asks and the second one answers. That is how the days ahead
look at the past.

``` r

width <- 64L
p <- zl_params()

layer <- function(name, cross) {
  norm <- lapply(1:3, function(i) if (i < 3 || cross) zl_norm(p, paste0(name, ".norm", i), width))
  self <- zl_attention(p, paste0(name, ".self"), width, heads = 4, causal = FALSE)
  look <- if (cross) zl_attention(p, paste0(name, ".cross"), width, heads = 4, causal = FALSE)
  mlp <- zl_mlp(p, paste0(name, ".mlp"), width, hidden = 2 * width, act = "gelu")
  function(x, memory, rate) {
    drop <- function(z, part) zl_dropout(z, rate, paste0(name, ".", part))
    x <- x + drop(self(norm[[1]](x), dropout = rate), "drop1")
    if (cross) x <- x + drop(look(norm[[3]](x), memory, dropout = rate), "drop3")
    x + drop(mlp(norm[[2]](x)), "drop2")
  }
}

embed_past <- zl_linear(p, "past", 12, width)
embed_future <- zl_linear(p, "future", 16, width)
zl_param(p, "past_place", c(width, context), init = zl_init_normal(0.02))
zl_param(p, "future_place", c(width, ahead), init = zl_init_normal(0.02))
encoder <- list(layer("encoder1", FALSE), layer("encoder2", FALSE))
decoder <- list(layer("decoder1", TRUE), layer("decoder2", TRUE))
last_norm <- zl_norm(p, "last_norm", width)
heads <- lapply(c(low = "low", mid = "mid", high = "high"), function(n) zl_linear(p, n, width, 1))
sum(sapply(zl_param_names(p), function(n) length(zl_param_get(p, n))))
#> [1] 174595
```

The output is a range: a middle value, and a low and a high value that
should each be missed one time in ten. The middle is a change from the
same weekday of last week, so an untrained network starts from a
sensible forecast. The *quantile loss* makes the three values mean what
they should: for the high value, a day above it costs nine times as much
as a day below it.

``` r

forecast <- function(x, rate) {
  memory <- embed_past(x$past) + zl_param_tensor(p, "past_place")
  for (f in encoder) memory <- f(memory, NULL, rate)
  z <- embed_future(x$future) + zl_param_tensor(p, "future_place")
  for (f in decoder) z <- f(z, memory, rate)
  z <- last_norm(z)
  mid <- x$last_week + heads$mid(z) / 5
  list(low = mid - zl_softplus(heads$low(z)) / 50, mid = mid,
       high = mid + zl_softplus(heads$high(z)) / 50)
}
quantile_loss <- function(target, value, q) {
  gap <- target - value
  zl_sum(q * gap + zl_relu(-gap))                     # max(q * gap, (q - 1) * gap)
}
model <- function(n, rate) {
  zl_graph(function(x) {
    f <- forecast(x, rate)
    total <- quantile_loss(x$target, f$low, 0.1) + quantile_loss(x$target, f$mid, 0.5) +
      quantile_loss(x$target, f$high, 0.9)
    c(f, list(loss = total / (3 * ahead * n)))
  }, p, inputs = list(
    past = c(12, context, n), future = c(16, ahead, n), last_week = c(1, ahead, n), target = c(1, ahead, n)
  ), loss = "loss")
}
```

## Training

Dropout switches off a random fifth of the network at each step, which
keeps a network this size from learning its few thousand days by heart.
It belongs only in the graph that trains. The learning rate rises for
100 steps, then falls to zero along a cosine;
[`zl_step()`](https://pedrobtz.github.io/zulm/reference/zl_trainer.md)
takes it as an argument, so a schedule is ordinary R code.

``` r

steps <- 1000
trainer <- zl_trainer(model(64, rate = 0.2), zl_adamw(weight_decay = 0.01), clip_norm = 1)
starts <- (context + 21L):(test_from - ahead)         # every target is a training day
losses <- numeric(steps)
seconds <- system.time(for (i in seq_len(steps)) {
  rate <- 1e-3 * min(1, i / 100) * (1 + cos(pi * i / (steps + 1))) / 2
  losses[i] <- zl_step(trainer, batch(sample(starts, 64)), lr = rate)
})[["elapsed"]]
round(seconds)
#> [1] 231
```

``` r

plot(stats::filter(losses, rep(1 / 20, 20)), type = "l", xlab = "Step", ylab = "Loss, mean of 20 steps", log = "y")
```

![The training loss falls quickly in the first 200 steps and slowly
after.](electricity_files/figure-html/unnamed-chunk-9-1.png)

## A year it has not seen

Now we forecast after every day of the last year, with a second graph on
the same parameters and no dropout. The yardstick is simple: the same
weekday of last week.

``` r

ends <- test_from:(length(days) - ahead)
x <- batch(ends)
f <- zl_forward(model(length(ends), rate = 0), x)
level <- sapply(ends, function(n) mean(logs[(n - 6L):n]))
to_gwh <- function(v) exp(sweep(matrix(v, ahead), 2, level, `+`))
actual <- to_gwh(x$target)
off <- function(v) 100 * abs(to_gwh(v) / actual - 1)
group <- cut(seq_len(ahead), c(0, 7, 14, 21), c("days 1-7", "days 8-14", "days 15-21"))
error <- function(v) tapply(rowMeans(off(v)), group, mean)
round(rbind(network = error(f$mid), "last week" = error(x$last_week)), 2)
#>           days 1-7 days 8-14 days 15-21
#> network       3.66      4.47       4.63
#> last week     4.62      6.31       7.06
inside <- mean(actual >= to_gwh(f$low) & actual <= to_gwh(f$high))
round(100 * inside)
#> [1] 72
```

The table shows the average error in percent, and the last number is the
share of days inside the range, in percent. It should be near 80; a
lower number means that the network is too sure of itself, which is
common when a small network meets a new year. The first seven days are
flattered: they use the temperature that was measured, and a real
forecast only has a weather forecast.

``` r

i <- which(days[ends] == as.Date("2026-11-08"))
when <- days[ends[i] + seq_len(ahead)]
range <- cbind(to_gwh(f$low)[, i], to_gwh(f$high)[, i])
plot(when, actual[, i], type = "n", ylim = range(range, actual[, i]), xlab = "", ylab = "GWh per day")
polygon(c(when, rev(when)), c(range[, 1], rev(range[, 2])), col = "#fde3d6", border = NA)
lines(when, to_gwh(f$mid)[, i], col = "#f47230", lwd = 2)
lines(when, actual[, i], col = "#257de0", lwd = 2)
legend("bottomleft", c("actual", "forecast, with its 80% range"), col = c("#257de0", "#f47230"), lwd = 2, bty = "n")
```

![Actual load, the forecast and its range for 21
days.](electricity_files/figure-html/unnamed-chunk-11-1.png)

## Keeping it

[`zl_save()`](https://pedrobtz.github.io/zulm/reference/zl_save.md)
writes the parameters to one file.
[`zl_trainer_save()`](https://pedrobtz.github.io/zulm/reference/zl_trainer_save.md)
also keeps the optimiser’s state, to train on when new days arrive.

``` r

path <- tempfile(fileext = ".gguf")
zl_save(p, path)
round(file.size(path) / 1e6, 1)                       # megabytes
#> [1] 0.7
```

Strom averages three networks with different random starts, which is a
little better than one, and trains them further each month. How it
compares with simpler models is on [Strom’s benchmark
page](https://pedrobtz.github.io/Strom/benchmark/). The data come from
[energy-charts.info](https://www.energy-charts.info/) (load) and
[Open-Meteo](https://open-meteo.com/) (temperature), both under CC BY
4.0.

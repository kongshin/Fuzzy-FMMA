# Crisp baseline (CMMA) with bootstrap confidence intervals.
#
# PROCESS v4.2 for R is written by Andrew F. Hayes and may not be redistributed.
# Download process.R from https://www.processmacro.org/ and put it next to this
# file, then run the script from the repository root.

library(processR)  # conceptual and statistical diagrams

source("r/process.R")

# Models 2 and 3: climate change survey --------------------------------------

climate_file <- "data/glbwarm.csv"  # see data/README.md
if (file.exists(climate_file)) {
  climate <- read.csv(climate_file)

  climate_labels <- list(X = "Negative_Emt", Y = "Government_Act")
  additive <- list(name = c("Sex", "Age"), site = list("c", "c"),
                   arr.pos = list(0.4, 0.6))
  drawConcept(labels = climate_labels, moderator = additive,
              node.pos = list(W1 = c(0.4, 0.7), W2 = c(0.6, 0.7)))
  drawModel(labels = climate_labels, moderator = additive)
  process(data = climate, model = 2, y = "govact", x = "negemot", w = "sex", z = "age",
          moments = 1, intprobe = 0.05, plot = 1, jn = 1)

  moderated <- list(name = list(c("Sex", "Age")), site = list("c"), pos = 6)
  drawConcept(labels = climate_labels, vars = moderated,
              node.pos = list(Z = c(0.3, 0.75)))
  process(data = climate, model = 3, y = "govact", x = "negemot", w = "sex", z = "age",
          moments = 1, intprobe = 0.05, plot = 1, jn = 1)
}

# Model 16: bike sharing ------------------------------------------------------

bike <- read.csv("data/bike.csv")
bike_labels <- list(X = "hour", M = "temp", Y = "rental_cnt")
bike_moderators <- list(name = c("weathersit", "hum"), site = list("b", "b"),
                        arr.pos = list(0.35, 0.65))
drawConcept(labels = bike_labels, moderator = bike_moderators, nodemode = 1,
            node.pos = list(W1 = c(0.8, 0.9), W2 = c(1, 0.9)), label.pos = 2)
drawModel(labels = bike_labels, moderator = bike_moderators, nodemode = 1)
process(data = bike, model = 16, y = "cnt", x = "hr", m = "temp",
        w = "weathersit", z = "hum", boot = 5000, bc = 1, plot = 1, seed = 23)

# Model 11: solar power -------------------------------------------------------

solar_file <- "data/solar.csv"  # see data/README.md
if (file.exists(solar_file)) {
  solar <- read.csv(solar_file)
  solar_labels <- list(X = "temp", M = "humidity", Y = "day_power")
  solar_moderators <- list(name = list(c("sky_cover", "wind")), site = list("a"))
  drawConcept(labels = solar_labels, vars = solar_moderators, nodemode = 1,
              node.pos = list(W = c(0, 0.85), Z = c(0, 0.7)))
  drawModel(labels = solar_labels, vars = solar_moderators, nodemode = 1)
  process(data = solar, model = 11, y = "day_power", x = "temp", m = "humidity",
          w = "sky_cover", z = "wind", boot = 5000, bc = 1, plot = 1, seed = 1)
}

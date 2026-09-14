# Critical-difference plotting helpers, shared by analyse.Rmd and analyse_real.Rmd.
#
# Copied verbatim out of analyse.Rmd, which still carries its own definitions --
# switch that file to `source("R/cd.R")` the next time it is edited, so the two
# cannot drift. Nothing here is real-data specific; it is the same Nemenyi
# machinery the synthetic benchmark uses, which is the point: the real-data
# method comparison has to be readable against the synthetic one.
#
# `make_bmr_for_cd` fakes an mlr BenchmarkResult out of a (problem x method)
# score matrix, because generateCritDifferencesData only accepts that class.
# Scores must already be oriented so that HIGHER IS BETTER.

cd_theme <- theme_tufte(base_size = 16) +
  theme(
    # overall look
    plot.title   = element_text(hjust = 0.5),
    plot.margin  = margin(5.5, 5.5, 5.5, 5.5),

    # axes
    axis.title.y = element_blank(),
    axis.text.x  = element_text(colour = "black", size = rel(0.95), angle = 0),
    axis.text.y  = element_blank(),
    axis.ticks.y = element_blank(),
    axis.line.y = element_blank(),
    axis.line.x = element_line(colour = "black"),

    legend.position = "none"
  )


make_bmr_for_cd <- function(score_mat,
                            measure       = acc,
                            learner_ids   = NULL,
                            learner_short = NULL,   # kept for compatibility, but ignored
                            dataset_ids   = NULL) {

  score_mat  <- as.matrix(score_mat)
  n_learners <- ncol(score_mat)
  n_dsets    <- nrow(score_mat)

  if (is.null(learner_ids)) {
    learner_ids <- colnames(score_mat)
    if (is.null(learner_ids))
      learner_ids <- paste0("m", seq_len(n_learners))
  }
  if (is.null(dataset_ids)) {
    dataset_ids <- rownames(score_mat)
    if (is.null(dataset_ids))
      dataset_ids <- paste0("d", seq_len(n_dsets))
  }

  bmr <- list()

  # learners
  bmr$learners <- list()
  for (i in seq_len(n_learners)) {
    lrn <- mlr::makeLearner("classif.rpart")
    lrn$id         <- learner_ids[i]
    lrn$short.name <- learner_ids[i]   # <<< key change
    bmr$learners[[learner_ids[i]]] <- lrn
  }

  # measure
  bmr$measures <- list(measure)
  names(bmr$measures) <- measure$id

  # aggregated results
  bmr$results <- list()
  for (d in seq_len(n_dsets)) {
    dname <- dataset_ids[d]
    bmr$results[[dname]] <- list()
    for (i in seq_len(n_learners)) {
      lid <- learner_ids[i]
      bmr$results[[dname]][[lid]] <- list(
        aggr = setNames(
          list(score_mat[d, i]),
          paste0(measure$id, ".test.mean")
        )
      )
    }
  }

  class(bmr) <- "BenchmarkResult"
  
  return(bmr)
}

plotCD <- function (obj, baseline = NULL, pretty.names = TRUE) {

  p <- ggplot(obj$data)

  # --- vertical and horizontal connectors ---
  p <- p +
    geom_point(aes(mean.rank, 0, colour = learner.id), size = 3) +
    geom_segment(aes(mean.rank, 0, xend = mean.rank, 
                     yend = yend, color = learner.id), size = 1) +
    geom_segment(aes(mean.rank, yend, xend = xend, 
                     yend = yend, color = learner.id), size = 1)

  # --- text labels, placed just above and slightly right ---
  label_hjust <- -0.05
  label_vjust <- -0.35

  if (pretty.names) {
    p <- p +
      geom_text(aes(xend, yend, label = short.name, color = learner.id),
                hjust = label_hjust, vjust = label_vjust)
  } else {
    p <- p +
      geom_text(aes(xend, yend, label = learner.id, color = learner.id),
                hjust = label_hjust, vjust = label_vjust)
  }

  # --- axis + clipping off so labels never get cropped ---
  p <- p +
    xlab("Average Rank") +
    scale_x_continuous(
      breaks = 1:max(obj$data$xend),
      expand = expansion(mult = c(0.125, 0.125))   # **reduced horizontal space**
    ) +
    coord_cartesian(clip = "off")

  # --- critical difference bars ---
  cd.x <- obj$cd.info$x
  cd.y <- obj$cd.info$y
  cd   <- obj$cd.info$cd

  if (obj$cd.info$test == "bd") {

    if (!is.null(baseline)) {
      assertChoice(baseline, as.character(obj$data$learner.id))
      cd.x <- obj$data$mean.rank[obj$data$learner.id == baseline]
    }

    p <- p +
      annotate("segment", x = cd.x + cd, xend = cd.x - cd,
               y = cd.y, yend = cd.y,
               alpha = 0.5, color = "darkgrey", size = 2) +
      annotate("segment", x = cd.x + cd, xend = cd.x + cd,
               y = cd.y - 0.05, yend = cd.y + 0.05,
               color = "darkgrey", size = 1) +
      annotate("segment", x = cd.x - cd, xend = cd.x - cd,
               y = cd.y - 0.05, yend = cd.y + 0.05,
               color = "darkgrey", size = 1) +
      annotate("point", x = cd.x, y = cd.y, alpha = 0.5)

  } else {

    nemenyi.data <- obj$cd.info$nemenyi.data
    if (nrow(nemenyi.data) > 0) {
      p <- p +
        geom_segment(
          aes(xstart, y, xend = xend, yend = y),
          data  = nemenyi.data,
          size  = 2,
          color = "dimgrey",
          alpha = 0.9
        )
    }
  }

  p
}

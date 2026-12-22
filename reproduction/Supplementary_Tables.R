# Tables S1-S18. Full run requires R, Python with NumPy, and Node.js.
# Open CNN_Tables.Rproj in RStudio and click Source, or run Rscript Supplementary_Tables.R.
# To redisplay a completed run, set options(cnn.recompute = FALSE) first.
supplementary_output <- local({
  # Resolve paths relative to this script, including source() from another folder.
  files <- unlist(lapply(sys.frames(), function(f) f$ofile), use.names = FALSE)
  args <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  candidates <- c(files, args, character())
  script <- candidates[basename(candidates) == "Supplementary_Tables.R"]
  root <- if (length(script)) dirname(normalizePath(tail(script, 1L), winslash = "/")) else getwd()
  if (!file.exists(file.path(root, "R", "common.R"))) stop("Open CNN_Tables.Rproj first.")
  source(file.path(root, "R", "common.R"), local = TRUE)
  run_project(root, "supplementary", recompute = getOption("cnn.recompute", TRUE))
})

supplementary_tables <- supplementary_output$tables
supplementary_captions <- supplementary_output$captions
invisible(list2env(supplementary_tables, envir = environment()))
rm(supplementary_output)
if (interactive()) View(Table_S1, title = "Table S1")

# Open any table in the RStudio console. The table index includes all English titles.
# View(supplementary_captions)
# View(Table_S3)
# View(Table_S3_continued)
# View(Table_S7_continued)
# View(Table_S11)
# View(Table_S18)

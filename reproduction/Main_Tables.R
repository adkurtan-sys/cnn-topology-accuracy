# Tables 1-5 of the manuscript. Base R only.
# Open CNN_Tables.Rproj in RStudio and click Source, or run Rscript Main_Tables.R.
main_output <- local({
  # Resolve paths relative to this script, including source() from another folder.
  files <- unlist(lapply(sys.frames(), function(f) f$ofile), use.names = FALSE)
  args <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  candidates <- c(files, args, character())
  script <- candidates[basename(candidates) == "Main_Tables.R"]
  root <- if (length(script)) dirname(normalizePath(tail(script, 1L), winslash = "/")) else getwd()
  if (!file.exists(file.path(root, "R", "common.R"))) stop("Open CNN_Tables.Rproj first.")
  source(file.path(root, "R", "common.R"), local = TRUE)
  run_project(root, "main")
})

main_tables <- main_output$tables
main_captions <- main_output$captions
invisible(list2env(main_tables, envir = environment()))
rm(main_output)
if (interactive()) View(Table_2, title = "Table 2")

# Open any table in the RStudio console. The table index includes all English titles.
# View(main_captions)
# View(Table_1)
# View(Table_2)
# View(Table_3)
# View(Table_4)
# View(Table_5)

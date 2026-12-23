# Recreate Figure 2 and compare the four ablation stages at every training size.
# From the reproduction directory run source("Figure_2_and_ablation.R").
# All output is written to generated/figure2.
make_figure_2 <- function(root = ".") {
  path <- file.path(root, "regression","data")
  input <- read.csv(file.path(path,"architecture_inputs.csv"))
  selections <- read.csv(file.path(path,"training_selections.csv"))
  out <- file.path(root,"generated","figure2")
  dir.create(out,recursive=TRUE,showWarnings=FALSE)
  namesets <- c(cifar10="CIFAR-10",cifar100="CIFAR-100",svhn="SVHN")
  pts <- summary_rows <- ablations <- list()
  for(ds in names(namesets)) {
    d <- input[input$dataset==ds,]
    d <- d[order(d$architecture_id),]
    dev <- which(d$split=="development")
    test <- which(d$split=="holdout")
    stopifnot(length(dev)==162L,length(test)==54L)
    y <- d$accuracy_pct
    z <- log10(d$avg_degree)
    for(n in c(30L,50L,80L,162L)){
      sub <- selections[selections$n_train==n,]
      draws <- if(n==162L) list(dev) else split(match(sub$architecture_id,d$architecture_id),sub$repetition)
      stopifnot(length(draws)==if(n==162L) 1L else 100L)
      runs <- lapply(draws, function(tr) {
        stopifnot(length(unique(tr))==n,all(tr %in% dev))
        x <- z-mean(z[tr])
        X <- cbind(1,x,x^2,d$normalized_degree_entropy,d$assortativity_coefficient)
        variants <- list(x=1:2,x2=1:3,x2_entropy=1:4,full=1:5)
        sapply(variants,function(cols){
          fit <- lm.fit(X[tr,cols],y[tr],tol=1e-10)
          stopifnot(fit$rank==length(cols))
          as.vector(X[test,cols]%*%fit$coefficients)
        })
      })
      rmse <- sapply(runs,function(p) sqrt(colMeans((p-y[test])^2)))
      ablations[[paste0(ds,n)]] <- data.frame(dataset=ds,n_train=n,as.list(rowMeans(rmse)))
    }
    pred <- runs[[1]][,"full"]
    obs <- y[test]
    pts[[ds]] <- data.frame(dataset=ds,id=d$architecture_id[test],measured=obs,predicted=pred)
    summary_rows[[ds]] <- data.frame(dataset=ds,rmse=sqrt(mean((pred-obs)^2)),
      r2=1-sum((pred-obs)^2)/sum((obs-mean(obs))^2),
      lowest_measured_id=d$architecture_id[test[which.min(obs)]],
      error_at_lowest=pred[which.min(obs)]-min(obs))
  }
  summary <- do.call(rbind,summary_rows)
  write.csv(do.call(rbind,pts),file.path(out,"predictions.csv"),row.names=FALSE)
  write.csv(summary,file.path(out,"summary.csv"),row.names=FALSE)
  write.csv(do.call(rbind,ablations),file.path(out,"ablation_by_training_size.csv"),row.names=FALSE)
  png(file.path(out,"Figure_2.png"),width=12.5,height=12.5*2182010/4514126,units="in",
      res=600,type="cairo",bg="white",pointsize=12)
  on.exit(dev.off())
  par(mfrow=c(1,3),mar=c(2.05,2.1,2.85,0.45),oma=c(4.6,1.45,0.15,0.1),
      family="sans",mgp=c(1.42,.5,0),las=1,cex=1)
  for(ds in names(namesets)) {
    p <- pts[[ds]]
    s <- summary[ds,]
    limits <- range(c(p$measured,p$predicted))
    limits <- mean(limits)+c(-.60,.60)*diff(limits)
    rng <- min(limits)
    ticks <- seq(2*ceiling(rng/2),2*floor(max(limits)/2),by=2)
    plot(0,0,type="n",xlim=limits,ylim=limits,xaxs="i",yaxs="i",
         ann=FALSE,axes=FALSE,asp=1)
    abline(v=ticks,h=ticks,col="#E1E6E7",lwd=1)
    abline(a=0,b=1,col="#55636B",lwd=1.5,lty=2)
    points(p$measured,p$predicted,pch=21,col="#07667B",bg="#279AADBA",lwd=0.9,cex=1.15)
    axis(1,at=ticks,tcl=-.28,cex.axis=1)
    axis(2,at=ticks,tcl=-.28,cex.axis=1)
    box(col="#AAB7BA")
    mtext(namesets[ds],3,line=1.42,font=2,cex=1.22)
    mtext(sprintf("RMSE = %.3f pp    |    R\u00b2 = %.3f",s$rmse,s$r2),3,line=.3,cex=1.04)
  }
  mtext("Predicted accuracy (%)",side=2,outer=TRUE,line=0.12,las=0,cex=1.24)
  mtext("Measured accuracy (%)",side=1,outer=TRUE,line=2.95,cex=1.24)
  par(fig=c(0,1,0,1),oma=rep(0,4),mar=rep(0,4),new=TRUE)
  plot.new()
  legend(.5,.078,xjust=.5,yjust=.5,horiz=TRUE,bty="n",cex=1.03,
         legend=c("Topology only     ","Perfect prediction"),
         pch=c(19,NA),lty=c(NA,2),lwd=c(NA,1.6),col=c("#167F91","#55636B"))
  invisible(summary)
}
if (interactive() || sys.nframe() > 0L) {
  make_figure_2()
} else {
  script <- sub("^--file=", "", grep("^--file=",commandArgs(FALSE),value=TRUE)[1])
  make_figure_2(dirname(normalizePath(script)))
}

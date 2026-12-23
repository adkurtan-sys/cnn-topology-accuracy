# Open CNN_Tables.Rproj and run source("Figure_S1.R"), or Rscript Figure_S1.R.
make_figure_s1 <- function(root = ".") {
  out <- file.path(root,"generated","figureS1")
  dir.create(out, recursive=TRUE, showWarnings=FALSE)
  outfile <- file.path(out,"Figure_S1.png")
  d <- read.csv(file.path(root,"regression/data/architecture_inputs.csv"))
  datasets <- c(cifar10="CIFAR-10",cifar100="CIFAR-100",svhn="SVHN")
  panels <- lapply(names(datasets), function(ds){
    rows <- d[d$dataset==ds,]
    rows <- rows[order(rows$architecture_id),]
    train <- rows$split=="development"
    stopifnot(sum(train)==162,sum(!train)==54)
    z <- log10(rows$avg_degree)
    x <- z-mean(z[train])
    h <- rows$normalized_degree_entropy
    r <- rows$assortativity_coefficient
    a <- data.frame(x=x,h=h,r=r,y=rows$accuracy_pct)
    model <- lm(y ~ x+I(x^2)+h+r, data=a[train,])
    pred <- unname(predict(model, newdata=a[!train,]))
    obs <- a$y[!train]
    err <- obs-pred
    gx <- seq(min(x[train]),max(x[train]),length.out=251)
    curve <- unname(predict(model,newdata=data.frame(x=gx,h=mean(h[train]),r=mean(r[train]))))
    cat(ds, 'RMSE',sqrt(mean(err^2)),'residual range',range(err),'predicted range',range(pred),'grid',range(gx),'curve',range(curve),'\n')
    list(pred=pred, err=err, gx=gx, curve=curve)
  })
  stopifnot(all(round(sapply(panels,function(a)sqrt(mean(a$err^2))),3)==c(.726,.606,.853)))
  png(outfile,width=10,height=5.64,units="in",res=480,bg="white",pointsize=12,type="cairo")
  par(family="sans",mar=rep(0,4),oma=rep(0,4),las=1,cex=1,xaxs="i",yaxs="i")
  gridcolor <- "#DDE3E4"
  ticks <- function(lim,inc=2){seq(ceiling(min(lim)/inc)*inc,floor(max(lim)/inc)*inc,by=inc)}
  axes <- function(xx, yy, xlabs=xx){
    abline(v=xx,h=yy,lwd=.85,col=gridcolor)
    axis(1,at=xx,labels=xlabs,tcl=-.24,cex.axis=1,mgp=c(1.1,.42,0))
    axis(2,at=yy,tcl=-.24,cex.axis=1,mgp=c(1.1,.44,0))
    box(col="#AAB7BA")
  }
  full <- function(){
    par(fig=c(0,1,0,1),new=TRUE)
    plot.new()
    plot.window(c(0,1),c(0,1))
  }
  for(i in 1:3){
    x0 <- .107+(i-1)*.315
    u <- panels[[i]]
    par(fig=c(x0,x0+.248,.615,.922),new=i>1)
    px <- range(u$pred)+c(-.48,.48)
    plot.new()
    plot.window(px,c(-3.35,3.35))
    axes(ticks(px),-3:3)
    abline(h=0,col="#566971",lty=2,lwd=1.45)
    points(u$pred,u$err,pch=21,cex=1.04,col="#08677C",bg="#2999AFCF",lwd=.85)
    lines(lowess(u$pred,u$err),col="#C34720",lwd=1.65)
    par(fig=c(x0,x0+.248,.117,.418),new=TRUE)
    py <- range(u$curve)+c(-.45,.45)
    plot.new()
    plot.window(c(-.60,.50),py)
    axes(seq(-.4,.4,.2),ticks(py),c("-0.4","-0.2","0","0.2","0.4"))
    lines(u$gx,u$curve,lwd=2.7,col="#147D91")
  }
  full()
  text(.107+.124+(0:2)*.315,.969,unname(datasets),font=2,cex=1.21)
  text(.020,.770,"Residual (pp)",cex=1.10,srt=90)
  text(.020,.269,"Fitted accuracy (%)",cex=1.10,srt=90)
  text(.546,.516,"Predicted accuracy (%)",cex=1.1)
  text(.546,.020,expression("Centered log"[10]*" of average degree ("*italic(x)*")"),cex=1.1)
  legend(.546,.460,xjust=.5,yjust=.5,horiz=TRUE,bty="n",cex=.96,seg.len=1.62,
         legend=c("Held-out architecture     ","Zero residual","LOWESS fit","Fitted curve"),
         pch=c(19,NA,NA,NA),lty=c(NA,2,1,1),lwd=c(NA,1.45,1.65,2.7),
         col=c("#19839A","#566971","#C34720","#147D91"))
  invisible(dev.off())
  message("Wrote ", outfile)
}
if (interactive() || sys.nframe() > 0L) {
  make_figure_s1()
} else {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value=TRUE)[1])
  make_figure_s1(dirname(normalizePath(script)))
}

args <- commandArgs(TRUE)
nt <- as.integer(args[2])
n <- as.integer(args[3])
runs <- as.integer(args[5])
width <- as.integer(args[6])
f <- file(args[1], "rb")
z <- matrix(readBin(f, "double", nt*n), nt, n)
rho <- matrix(readBin(f, "double", n*n), n, n, byrow=TRUE)
close(f)
ix <- which(upper.tri(rho) & col(rho)-row(rho) <= width, arr.ind=TRUE)
ix <- ix[order(ix[,1], ix[,2]), ]
x <- t(z[,ix[,1]])
y <- t(z[,ix[,2]])
target <- rho[ix]
kernel <- compiler::cmpfun(function(x, y, target) {
    a <- .025
    b <- .96
    c0 <- 1-a-b
    intercept <- c0*target
    xx <- yy <- rep(1, length(target))
    xy <- target
    score <- numeric(length(target))
    for (i in seq_len(ncol(x))) {
        u <- x[,i]
        v <- y[,i]
        r <- xy/sqrt(xx*yy)
        d <- 1-r*r
        uu <- u*u
        vv <- v*v
        score <- score + (log(d) + (uu+vv-2*r*u*v)/d)
        xx <- c0+a*uu+b*xx
        yy <- c0+a*vv+b*yy
        xy <- intercept+a*(u*v)+b*xy
    }
    score <- .5*score
    list(mean(score),score)
})
invisible(kernel(x,y,target))
for (i in seq_len(runs)) {
    start <- proc.time()[["elapsed"]]
    s <- kernel(x,y,target)
    elapsed <- proc.time()[["elapsed"]] - start
    cat(sprintf("%.0f %.17e\n",elapsed*1e9,s[[1]]))
}
cat(sprintf("%.17e\n",s[[2]]),sep="")

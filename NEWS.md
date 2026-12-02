# mssm 0.1.7

* Fix invalid kernel sums when a group of source particles has zero total weight.
* Speed up the dual k-d tree approximation by giving each worker its own range of query particles.
* Fix a crash that could occur when the particle filter builds k-d trees with multiple threads.
* Fix C++ build failures, trace format warnings, and an Apple Silicon test failure. The package now requires R 4.1.0 or later.

# mssm 0.1.6
* the package to works with the new version of nloptr.

# mssm 0.1.4 and 0.1.5
* fix LTO issue due to testthat.

# mssm 0.1.4
* fix LTO issue due to testthat.

# mssm 0.1.3
* fix Fortran LTO issue.

# mssm 0.1.2
* two types of antithetic variables is now supported.

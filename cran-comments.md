## New version submission

CRAN archived mssm on 2024-01-12 after C++ format warnings and a native test failure on Apple Silicon. Version 0.1.7 matches trace formats to their argument types and allows for rounding in the symmetric band matrix test.

## Test environments

The checks reported 0 errors and 0 warnings. The sanitizer checks reported 0 diagnostics. On an earlier candidate, Valgrind reported 0 memory errors and 0 bytes definitely or possibly lost.

- **Archival NOTE.** The incoming check identified mssm as a new submission of a previously archived package.

**Test environment**

- Debian GNU/Linux 13 (x86_64), R 4.5.3, GCC and GNU Fortran 15.3.0. Built with `R CMD build` and checked with `R CMD check --as-cran`. The check used the local clock for file timestamps. **Archival NOTE.**
- Standard hosted checks used `--no-manual --as-cran` with incoming checks disabled. Each reported 0 NOTEs.
  - Ubuntu 26.04.1 LTS (x86_64), R 4.5.3, R 4.6.2, and R-devel (2026-11-26 r90998), GCC and GNU Fortran 15.2.0.
  - macOS 26.7.2 (arm64), R 4.6.2, Apple Clang 21.0.0 and GNU Fortran 14.2.0.
  - Windows (x86_64, build 26100), R 4.6.2, GCC and GNU Fortran 14.3.0.
- Sanitizer checks used R-devel (2026-11-25 r90991) on x86_64 Linux. Each reported 0 NOTEs.
  - Fedora Linux 44, GCC and GNU Fortran 16.2.1. ASan, UBSan, and strict bounds checking with leak detection disabled. R used `--no-manual --no-build-vignettes --as-cran`.
  - Ubuntu 26.04.1 LTS, Clang and Flang 23.1.6 with libc++. Both checks used `--no-manual --no-stop-on-test-error`.
    - Clang ASan used address and undefined behavior checks. Leak, allocation mismatch, alignment, and floating-point division-by-zero checks were disabled.
    - Clang UBSan used undefined behavior checks with function checks disabled.
- Fedora Linux 44 (x86_64), R-devel (2026-11-25 r90991), GCC and GNU Fortran 16.2.1. Valgrind 3.27.1 used origin tracking and full leak checking. R used `--no-manual --use-valgrind --no-stop-on-test-error`. The check reported 0 NOTEs.
- macOS 15.2 (arm64), R 4.6.2, Apple Clang 17.0.0 and GNU Fortran 14.2.0. 0 notes.
- devtools::check_win_devel(), devtools::check_win_release(), and devtools::check_win_oldrelease(). Archive note. 

## Resubmission

The Debian R-devel pretest reported arguments without usage on three help pages.
The pages now show how to call the particle filter, Laplace approximation, and smoother returned by `mssm()`.
Only the documentation changed.

CRAN archived mssm on 2024-01-12 after C++ format warnings and a test failure on Apple Silicon. Version 0.1.7 fixes the trace formats, the symmetric band matrix test, and a crash during parallel k-d tree construction.

## Test environments

The package checks reported 0 errors and 0 warnings. The sanitizer checks reported 0 diagnostics. Valgrind reported 0 memory errors and 0 bytes definitely or possibly lost.

- **Archival NOTE.** The incoming check identified mssm as a new submission of a previously archived package.

**Test environment**

- Debian GNU/Linux 13 (x86_64), R 4.5.0, GCC and GNU Fortran 14.2.0. Used `R CMD build` and `R CMD check --as-cran`. Archival NOTE.
- Standard hosted checks used `--no-manual --as-cran` and disabled incoming checks. Each reported 0 NOTEs.
  - Ubuntu 26.04.1 LTS (x86_64), R 4.5.3, R 4.6.2, and R-devel (2026-11-28 r91005), GCC and GNU Fortran 15.2.0.
  - macOS 26.7.2 (arm64), R 4.6.2, Apple Clang 21.0.0 and GNU Fortran 14.2.0.
  - Windows Server 2022 (x86_64, build 26100), R 4.6.2, GCC and GNU Fortran 14.3.0.
- The sanitizer checks used R-devel (2026-11-28 r91005) on x86_64 Linux.
  - Fedora Linux 44, GCC and GNU Fortran 16.2.1. The check used ASan, UBSan, and strict bounds checking. The runner disabled leak detection. R used `--no-manual --no-build-vignettes --as-cran`.
  - Ubuntu 26.04.1 LTS, Clang and Flang 23.1.7 with libc++. Both checks used `--no-manual --no-stop-on-test-error`.
    - Clang ASan used address and undefined behavior checks. The runner disabled leak, allocation mismatch, alignment, and floating-point division-by-zero checks.
    - Clang UBSan used undefined behavior checks. The runner disabled function checks.
- Valgrind 3.27.1 ran on Fedora Linux 44 (x86_64) with R-devel (2026-11-30 r91008), GCC, and GNU Fortran 16.2.1. The runner enabled origin tracking and full leak checking. R used `--no-manual --use-valgrind --no-stop-on-test-error`.
- macOS 15.2 (arm64), R 4.6.2, Apple Clang 17.0.0 and GNU Fortran 14.2.0. 0 notes.
- devtools::check_win_devel(), devtools::check_win_release(), and devtools::check_win_oldrelease(). Archive note. 

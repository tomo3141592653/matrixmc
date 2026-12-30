! Fortran interface to matrixmc.c. Compile matrixmc.c with a C compiler and link it with this module.
!
! X(N, N, D, sites) and U(N, N, sites) are complex(c_double_complex). The C code stores matrices row by row, so
! X(j, i, a, t) here is element (i, j) of the matrix. Read as ordinary Fortran matrices, X and U are the transposed ones: U then
! transports in the opposite direction (it takes the place of its adjoint) and the cubic term has the opposite sign. Thermal
! averages do not change, but transpose configurations before you compare the action of a single one with another program.
module matrixmc
  use, intrinsic :: iso_c_binding
  implicit none

  type, bind(c) :: mmc_model
    integer(c_int32_t) :: n, d, sites
    integer(c_int32_t) :: gauged = 1, traceless = 1
    real(c_double) :: a = 1, g0 = 2, g1 = -1, g2 = 0, myers = 0
    real(c_double) :: scale_x = 1, scale_u = 1
    type(c_ptr) :: mass2
  end type

  ! Fermions, see matrixmc.h. C reads gamma(spinor, spinor, d) and mass(spinor, spinor) as the transposed matrices too, and with
  ! transposed colour matrices the commutators change sign. For ordinary Fortran matrices X, f and gamma pass
  ! -transpose(gamma(:, :, a)) and transpose(mass); on a time lattice also the adjoint of U in place of U.
  integer(c_int32_t), parameter :: mmc_point = 0, mmc_time = 1, mmc_wilson = 2, mmc_max_shifts = 32
  type, bind(c) :: mmc_fermion
    integer(c_int32_t) :: kind, n, d, spinor, sites
    real(c_double) :: a = 1, c(3) = [-1, 1, 0]
    type(c_ptr) :: gamma, mass = c_null_ptr, half = c_null_ptr, sign = c_null_ptr  ! "half" is A in matrixmc.h
  end type

  interface
    function mmc_action_force(m, x, u, fx, fu) bind(c) result(s)
      import
      type(mmc_model), intent(in) :: m
      complex(c_double_complex), intent(in) :: x(*), u(*)
      complex(c_double_complex), intent(out) :: fx(*), fu(*)
      real(c_double) :: s
    end function
    function mmc_integrate(m, x, u, px, pu, eps, steps) bind(c) result(s)
      import
      type(mmc_model), intent(in) :: m
      complex(c_double_complex), intent(inout) :: x(*), u(*), px(*), pu(*)
      real(c_double), value :: eps
      integer(c_int32_t), value :: steps
      real(c_double) :: s
    end function
    subroutine mmc_seed(state, seed) bind(c)
      import
      integer(c_int64_t), intent(out) :: state(4)
      integer(c_int64_t), value :: seed
    end subroutine
    function mmc_hmc(m, x, u, eps, steps, n, state, obs) bind(c) result(accepted)
      import
      type(mmc_model), intent(in) :: m
      complex(c_double_complex), intent(inout) :: x(*), u(*)
      real(c_double), value :: eps
      integer(c_int32_t), value :: steps, n
      integer(c_int64_t), intent(inout) :: state(4)
      real(c_double), intent(out) :: obs(4, *)
      integer(c_int32_t) :: accepted
    end function
    function mmc_fermion_solve(op, chains, x, u, rhs, m, shift, tol, max_iter, single, sol, status) bind(c) result(error)
      import
      type(mmc_fermion), intent(in) :: op
      integer(c_int32_t), value :: chains, m, max_iter, single
      complex(c_double_complex), intent(in) :: x(*), u(*), rhs(*)
      real(c_double), intent(in) :: shift(m)
      real(c_double), value :: tol
      complex(c_double_complex), intent(out) :: sol(*)
      integer(c_int32_t), intent(out) :: status(chains)
      integer(c_int32_t) :: error
    end function
    function mmc_fermion_force(op, chains, x, u, m, c, sol, single, fx, fu) bind(c) result(error)
      import
      type(mmc_fermion), intent(in) :: op
      integer(c_int32_t), value :: chains, m, single
      complex(c_double_complex), intent(in) :: x(*), u(*), sol(*)
      real(c_double), intent(in) :: c(m)
      complex(c_double_complex), intent(out) :: fx(*), fu(*)
      integer(c_int32_t) :: error
    end function
  end interface

contains

  ! Bosonic BFSS or BMN-type model at temperature T with the step sizes used by the Python package.
  function gauged_qm(n, d, sites, t, mass2, myers) result(m)
    integer, intent(in) :: n, d, sites
    real(c_double), intent(in) :: t, myers
    real(c_double), intent(in), target :: mass2(d)  ! must stay allocated while the model is used
    type(mmc_model) :: m
    m%n = n; m%d = d; m%sites = sites
    m%a = 1 / (t * sites); m%myers = myers
    m%scale_x = 1 / sqrt(n * m%a); m%scale_u = sqrt(m%a / n)
    m%mass2 = c_loc(mass2)
  end function
end module

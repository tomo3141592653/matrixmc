! (M^+ M + 1/2) x = v for M f = sum_a gamma_a [X_a, f] with a mass term, checked with matmul
program fermion
  use matrixmc
  implicit none
  integer, parameter :: n = 3, d = 3, ns = 2
  complex(c_double_complex), parameter :: i = (0, 1), one = 1, zero = 0
  complex(c_double_complex), target :: g(ns, ns, d), gt(ns, ns, d), mass(ns, ns), mt(ns, ns)
  complex(c_double_complex) :: x(n, n, d), u(1), v(n, n, ns), sol(n, n, ns), r(n, n, ns)
  real(c_double) :: re(n, n), im(n, n), shift(1) = [0.5d0]
  integer(c_int32_t) :: status(1), error
  type(mmc_fermion) :: op
  integer :: a

  g(:, :, 1) = reshape([zero, i, -i, zero], [2, 2])
  g(:, :, 2) = reshape([zero, one, one, zero], [2, 2])
  g(:, :, 3) = reshape([i, zero, zero, i], [2, 2])
  mass = reshape([one, 0.3d0 * i, -0.3d0 * i, -one], [2, 2])
  do a = 1, d
    call random_number(re); call random_number(im)
    x(:, :, a) = re + i * im
    x(:, :, a) = x(:, :, a) + conjg(transpose(x(:, :, a)))
    gt(:, :, a) = -transpose(g(:, :, a))
  end do
  mt = transpose(mass)
  do a = 1, ns
    call random_number(re); call random_number(im)
    v(:, :, a) = re + i * im
  end do
  op%kind = mmc_point; op%n = n; op%d = d; op%spinor = ns; op%sites = 1
  op%gamma = c_loc(gt); op%mass = c_loc(mt)
  error = mmc_fermion_solve(op, 1, x, u, v, 1, shift, 1d-12, 1000, 0, sol, status)
  r = m(m(sol, .false.), .true.) + shift(1) * sol - v
  print *, error, status, sqrt(sum(abs(r)**2) / sum(abs(v)**2))
contains
  function m(f, dagger) result(h)
    complex(c_double_complex), intent(in) :: f(n, n, ns)
    logical, intent(in) :: dagger
    complex(c_double_complex) :: h(n, n, ns), c
    integer :: a, p, q
    h = 0
    do p = 1, ns
      do q = 1, ns
        h(:, :, p) = h(:, :, p) + mass(p, q) * f(:, :, q)
        do a = 1, d
          c = merge(conjg(g(q, p, a)), g(p, q, a), dagger)
          h(:, :, p) = h(:, :, p) + c * (matmul(x(:, :, a), f(:, :, q)) - matmul(f(:, :, q), x(:, :, a)))
        end do
      end do
    end do
  end function
end program

! Bosonic BFSS model, N = 4, D = 9, T = 1, 8 sites. Compare: mm.sample(mm.BFSS(4, T=1.0, sites=8))
program bfss
  use matrixmc
  implicit none
  integer, parameter :: n = 4, d = 9, l = 8, warm = 500, meas = 4000, blocks = 20
  real(c_double), target :: mass2(d) = 0
  complex(c_double_complex) :: x(n, n, d, l) = 0, u(n, n, l) = 0
  real(c_double) :: obs(4, meas), b(blocks)
  integer(c_int64_t) :: state(4)
  integer(c_int32_t) :: ok
  type(mmc_model) :: m
  character(8) :: name(4) = [character(8) :: 'energy', 'trX2', 'trF2', 'polyakov']
  integer :: i, k
  do i = 1, n
    u(i, i, :) = 1
  end do
  m = gauged_qm(n, d, l, 1.0_c_double, mass2, 0.0_c_double)
  call mmc_seed(state, 1_c_int64_t)
  ok = mmc_hmc(m, x, u, 0.1_c_double, 10, warm, state, obs)
  ok = mmc_hmc(m, x, u, 0.1_c_double, 10, meas, state, obs)
  print '(a, f5.2)', 'acceptance ', real(ok) / meas
  do i = 1, 4
    do k = 1, blocks
      b(k) = sum(obs(i, (k - 1) * (meas / blocks) + 1:k * (meas / blocks))) / (meas / blocks)
    end do
    print '(a, f12.5, a, f8.5)', name(i), sum(b) / blocks, ' +- ', sqrt(sum((b - sum(b) / blocks)**2) / (blocks * (blocks - 1)))
  end do
end program

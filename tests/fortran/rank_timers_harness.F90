! Test harness for config/diag/mpas-rank-timers.patch: the routines the patch adds, compiled
! against minimal stand-ins for the parts of MPAS they use. The test (tests/test_rank_timers.py)
! generates gather.inc and decls.inc from the patched MPAS files, so the code compiled here
! is the code the patch ships. Rank 5 plays a slow rank.
module harness_mod
  use mpi
  implicit none
  integer, parameter :: R8KIND = selected_real_kind(12)
  integer, parameter :: RKIND = selected_real_kind(12)
  integer, parameter :: StrKIND = 512
  integer, parameter :: IO_NODE = 0
  integer, parameter :: MPAS_LOG_WARN = 2

  type dm_info
     integer :: comm
     integer :: nprocs, my_proc_id
  end type dm_info

#include "mpas_timer_types.inc"

  type (mpas_timer_root), pointer :: timer_root => null()
#include "decls.inc"

contains

  integer function mpas_threading_get_thread_num()
    mpas_threading_get_thread_num = 0
  end function mpas_threading_get_thread_num

  subroutine mpas_log_write(msg, level)
    character (len=*), intent(in) :: msg
    integer, intent(in), optional :: level
    print *, 'LOG: ', trim(msg)
  end subroutine mpas_log_write

  subroutine mpas_dmpar_bcast_int(dminfo, i)
    type (dm_info), intent(in) :: dminfo
    integer, intent(inout) :: i
    integer :: ierr
    call MPI_Bcast(i, 1, MPI_INTEGER, IO_NODE, dminfo % comm, ierr)
  end subroutine mpas_dmpar_bcast_int

#include "gather.inc"
#include "mpas_timer_rank_times.inc"

end module harness_mod


program harness
  use mpi
  use harness_mod
  implicit none

  type (dm_info), target :: dm
  type (mpas_timer_node), pointer :: root, init, integ, wsm6
  integer :: ierr, rank

  call MPI_Init(ierr)
  dm % comm = MPI_COMM_WORLD
  call MPI_Comm_rank(dm % comm, dm % my_proc_id, ierr)
  call MPI_Comm_size(dm % comm, dm % nprocs, ierr)
  rank = dm % my_proc_id

  allocate(timer_root)
  timer_root % dminfo => dm
  root => make('total time', 1, 100.0_R8KIND, null())
  init => make('initialize', 1, 10.0_R8KIND, root)
  integ => make('time integration', 1, 80.0_R8KIND, root)
  wsm6 => make('mp_wsm6', 3456, 20.0_R8KIND, integ)

  call mpas_timer_rank_times_open()
  call mpas_timer_rank_times_add(root)
  call mpas_timer_rank_times_add(init)
  call mpas_timer_rank_times_add(integ)
  call mpas_timer_rank_times_add(wsm6)
  call mpas_timer_rank_times_close()

  call MPI_Finalize(ierr)

contains

  function make(name, calls, total, parent) result(node)
    character (len=*), intent(in) :: name
    integer, intent(in) :: calls
    real (kind=R8KIND), intent(in) :: total
    type (mpas_timer_node), pointer :: parent
    type (mpas_timer_node), pointer :: node
    allocate(node)
    node % timer_name = name
    node % calls = calls
    allocate(node % total_time(1), node % max_time(1))
    ! total is the rank's own: base + 0.001*rank, and rank 5 is 2.5x slower in mp_wsm6
    node % total_time(1) = total + 0.001_R8KIND * rank
    if (name == 'mp_wsm6' .and. rank == 5) node % total_time(1) = 2.5_R8KIND * node % total_time(1)
    node % max_time(1) = node % total_time(1) / calls
    node % parent => parent
  end function make

end program harness

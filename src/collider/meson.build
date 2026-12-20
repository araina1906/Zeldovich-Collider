# Collider_MPI: our collider kernel pass, in Kernel_MPI's place (see collider_main.c).
# Built like Kernel_MPI: links libzeldovich_ic, and compiles Charlie's kernel_grid.c and
# kernel_io.c (layout, slice I/O, self-conjugate fix-ups) unchanged. Precision follows
# -Ddouble_precision (default single), as for Zeldovich_MPI and Kernel_MPI.
if not get_option('abacus_embed')
  executable(
    'Collider_MPI',
    files(
      'collider_main.c',
      'collider_params.cpp',
      'collider_table.c',
      'collider_basis.c',
      'collider_pass.c',
      '../kernel/kernel_grid.c',
      '../kernel/kernel_io.c',
    ),
    include_directories: include_directories('.', '../kernel'),
    link_with: zeldovich_ic_lib,
    dependencies: [zd_mpi_common_dep, parseheader_dep],
    link_language: 'cpp',
    install: true,
  )
endif

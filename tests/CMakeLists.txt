# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
# SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
# SPDX-FileContributor: 2026 Bradley M. Bell
# -----------------------------------------------------------------------------
#
# plugin_TESTS
set(plugin_TESTS "")
if( include_plugin )
    add_subdirectory(plugin)
    set(plugin_TESTS
        ${CMAKE_CURRENT_BINARY_DIR}/plugin/build_lib.cpp
        adfn/src_gen.cpp
    )
endif()
#
# BEGIN_SORT_THIS_LINE_PLUS_2
add_executable(tests
    ${plugin_TESTS}
    adfn/forward_der.cpp
    adfn/optimize.cpp
    adfn/reverse_der.cpp
    adten/bucketize.cpp
    adten/cat.cpp
    adten/conv1d.cpp
    adten/conv_transpose1d.cpp
    adten/expand.cpp
    adten/flip.cpp
    adten/index.cpp
    adten/index_put.cpp
    adten/matmul.cpp
    adten/maximum.cpp
    adten/minimum.cpp
    adten/minus.cpp
    adten/pad.cpp
    adten/slice.cpp
    adten/solve.cpp
    adten/split.cpp
    adten/sum.cpp
    adten/transpose.cpp
    adten/unary/cos.cpp
    adten/unary/exp.cpp
    adten/unary/inverse.cpp
    adten/unary/logdet.cpp
    adten/unary/sin.cpp
    adten/view.cpp
    adten/where.cpp
    dev/base_op.cpp
    dev/op_enum.cpp
    dev/rng_depend.cpp
    dev/tape.cpp
    dev/vec_sets.cpp
    fileio.cpp
)
# END_SORT_THIS_LINE_MINUS_2
#
target_link_libraries(tests
    ad_tensor
    GTest::gtest_main
    ${TORCH_LIBRARIES}
    ${plugin_LIBRARIES}
)

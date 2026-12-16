# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
# SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
# SPDX-FileContributor: 2026 Bradley M. Bell
# -----------------------------------------------------------------------------
#
# plugin_EXAMPLES
set(plugin_EXAMPLES "")
if( include_plugin )
    set(plugin_EXAMPLES
        adfn/src_gen.cpp
    )
endif()
#
# examples
# ./get_started.cpp is a stand alone main program and not a google test.
# BEGIN_SORT_THIS_LINE_PLUS_2
add_executable(examples
    ${plugin_EXAMPLES}
    adfn/forward_dep.cpp
    adfn/forward_der.cpp
    adfn/forward_par.cpp
    adfn/forward_var.cpp
    adfn/get_range.cpp
    adfn/get_started.cpp
    adfn/optimize.cpp
    adfn/reverse_der.cpp
    adten/binary.cpp
    adten/bucketize.cpp
    adten/cat.cpp
    adten/clamp.cpp
    adten/compound.cpp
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
    adten/recording.cpp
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
    app/conj_grad.cpp
    app/line_search.cpp
    atom/ad_forward_der.cpp
    atom/ad_reverse_der.cpp
    atom/get_started.cpp
    chkpnt/ad_forward_der.cpp
    chkpnt/ad_reverse_der.cpp
    chkpnt/get_started.cpp
)
# END_SORT_THIS_LINE_MINUS_2
#
target_link_libraries(examples
    ad_tensor
    GTest::gtest_main
    ${TORCH_LIBRARIES}
    ${plugin_LIBRARIES}
)

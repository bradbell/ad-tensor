# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
# SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
# SPDX-FileContributor: 2026 Bradley M. Bell
# -----------------------------------------------------------------------------
#
# plugin_SRCS
set(plugin_SRCS "")
if( include_plugin )
    # build_lib.cpp
    configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/plugin/build_lib.cpp.in
        ${CMAKE_CURRENT_BINARY_DIR}/plugin/build_lib.cpp
        @ONLY
    )
    set(plugin_SRCS
        "${CMAKE_CURRENT_BINARY_DIR}/plugin/build_lib.cpp"
        plugin/src_gen_fun.cpp
    )
endif()
#
add_library(ad_tensor SHARED
    # BEGIN_SORT_THIS_LINE_PLUS_1
    ${plugin_SRCS}
    adfn/adfn.cpp
    adfn/forward_dep.cpp
    adfn/forward_der.cpp
    adfn/forward_par.cpp
    adfn/forward_var.cpp
    adfn/get_range.cpp
    adfn/optimize.cpp
    adfn/reverse_der.cpp
    adfn/src_gen.cpp
    adten/binary.cpp
    adten/bucketize.cpp
    adten/call_atom.cpp
    adten/cat.cpp
    adten/clamp.cpp
    adten/conv1d.cpp
    adten/conv_transpose1d.cpp
    adten/ctor.cpp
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
    adten/unary.cpp
    adten/view.cpp
    adten/where.cpp
    atom.cpp
    base_atom.cpp
    chkpnt.cpp
    dev/atom.cpp
    dev/broadcast.cpp
    dev/chkpnt.cpp
    dev/derive_op/add_op.cpp
    dev/derive_op/bucketize_op.cpp
    dev/derive_op/call_op.cpp
    dev/derive_op/cat_op.cpp
    dev/derive_op/conv1d_op.cpp
    dev/derive_op/conv_transpose1d_op.cpp
    dev/derive_op/div_op.cpp
    dev/derive_op/dom_op.cpp
    dev/derive_op/eq_op.cpp
    dev/derive_op/exp_op.cpp
    dev/derive_op/expand_op.cpp
    dev/derive_op/flip_op.cpp
    dev/derive_op/ge_op.cpp
    dev/derive_op/gt_op.cpp
    dev/derive_op/index_op.cpp
    dev/derive_op/index_put_op.cpp
    dev/derive_op/inverse_op.cpp
    dev/derive_op/le_op.cpp
    dev/derive_op/logdet_op.cpp
    dev/derive_op/lt_op.cpp
    dev/derive_op/matmul_op.cpp
    dev/derive_op/maximum_op.cpp
    dev/derive_op/minimum_op.cpp
    dev/derive_op/minus_op.cpp
    dev/derive_op/mul_op.cpp
    dev/derive_op/ne_op.cpp
    dev/derive_op/pad_op.cpp
    dev/derive_op/result_op.cpp
    dev/derive_op/sin_op.cpp
    dev/derive_op/slice_op.cpp
    dev/derive_op/solve_op.cpp
    dev/derive_op/split_op.cpp
    dev/derive_op/src_gen_binary.cpp
    dev/derive_op/src_gen_index.cpp
    dev/derive_op/src_gen_unary.cpp
    dev/derive_op/sub_op.cpp
    dev/derive_op/sum_op.cpp
    dev/derive_op/transpose_op.cpp
    dev/derive_op/unpack_call.cpp
    dev/derive_op/view_op.cpp
    dev/derive_op/where_op.cpp
    dev/enum2derive.cpp
    dev/optimize/new_agraph.cpp
    dev/optimize/new_call.cpp
    dev/optimize/new_operator.cpp
    dev/optimize/new_split.cpp
    dev/optimize/optimize_con.cpp
    dev/optimize/optimize_int64.cpp
    dev/optimize/rng_depend.cpp
    dev/rev_sum_view.cpp
    dev/shape_at_index.cpp
    dev/tape.cpp
    dev/tensor_at_index.cpp
    dev/to_string.cpp
    dev/vec_sets.cpp
    sparsity.cpp
    to_string.cpp
    # END_SORT_THIS_LINE_MINUS_1
)
target_link_libraries( ad_tensor
    PRIVATE
    ${TORCH_LIBRARIES}
    ${plugin_LIBRARIES}
)

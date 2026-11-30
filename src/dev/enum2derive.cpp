// SPDX-License-Identifier:         EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText:         Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor:         2026 Bradley M. Bell
// ----------------------------------------------------------------------------
#include <ad_tensor/adten.hpp>
#include <ad_tensor/dev/derive_op.hpp>
//
namespace ad_tensor { namespace dev { // Begin ad_tensor::dev
//
template <class TensorType>
const base_op_t<TensorType>& enum2derive(op_enum_t op_enum) {
    // BEGIN_SORT_THIS_LINE_PLUS_1
    static const add_op_t<TensorType>                 add_op;
    static const bucketize_op_t<TensorType>           bucketize_op;
    static const call_op_t<TensorType>                call_op;
    static const cat_op_t<TensorType>                 cat_op;
    static const conv1d_op_t<TensorType>              conv1d_op;
    static const conv_transpose1d_op_t<TensorType>    conv_transpose1d;
    static const cos_op_t<TensorType>                 cos_op;
    static const div_op_t<TensorType>                 div_op;
    static const dom_op_t<TensorType>                 dom_op;
    static const eq_op_t<TensorType>                  eq_op;
    static const exp_op_t<TensorType>                 exp_op;
    static const expand_op_t<TensorType>              expand_op;
    static const flip_op_t<TensorType>                flip_op;
    static const ge_op_t<TensorType>                  ge_op;
    static const gt_op_t<TensorType>                  gt_op;
    static const index_op_t<TensorType>               index_op;
    static const index_put_op_t<TensorType>           index_put_op;
    static const inverse_op_t<TensorType>             inverse_op;
    static const le_op_t<TensorType>                  le_op;
    static const logdet_op_t<TensorType>              logdet_op;
    static const lt_op_t<TensorType>                  lt_op;
    static const matmul_op_t<TensorType>              matmul_op;
    static const maximum_op_t<TensorType>             maximum_op;
    static const minimum_op_t<TensorType>             minimum_op;
    static const minus_op_t<TensorType>               minus_op;
    static const mul_op_t<TensorType>                 mul_op;
    static const ne_op_t<TensorType>                  ne_op;
    static const pad_op_t<TensorType>                 pad_op;
    static const result_op_t<TensorType>              result_op;
    static const sin_op_t<TensorType>                 sin_op;
    static const slice_op_t<TensorType>               slice_op;
    static const solve_op_t<TensorType>               solve_op;
    static const split_op_t<TensorType>               split_op;
    static const sub_op_t<TensorType>                 sub_op;
    static const sum_op_t<TensorType>                 sum_op;
    static const transpose_op_t<TensorType>           transpose_op;
    static const view_op_t<TensorType>                view_op;
    static const where_op_t<TensorType>               where_op;
    // END_SORT_THIS_LINE_MINUS_1
    //
    switch(op_enum) {
        // BEGIN_SORT_THIS_LINE_PLUS_1
        case op_enum_t::add:                 return add_op;
        case op_enum_t::bucketize:           return bucketize_op;
        case op_enum_t::call:                return call_op;
        case op_enum_t::call_result:         return result_op;
        case op_enum_t::cat:                 return cat_op;
        case op_enum_t::conv1d:              return conv1d_op;
        case op_enum_t::conv_transpose1d:    return conv_transpose1d;
        case op_enum_t::cos:                 return cos_op;
        case op_enum_t::div:                 return div_op;
        case op_enum_t::dom:                 return dom_op;
        case op_enum_t::eq:                  return eq_op;
        case op_enum_t::exp:                 return exp_op;
        case op_enum_t::expand:              return expand_op;
        case op_enum_t::flip:                return flip_op;
        case op_enum_t::ge:                  return ge_op;
        case op_enum_t::gt:                  return gt_op;
        case op_enum_t::index:               return index_op;
        case op_enum_t::index_put:           return index_put_op;
        case op_enum_t::inverse:             return inverse_op;
        case op_enum_t::le:                  return le_op;
        case op_enum_t::logdet:              return logdet_op;
        case op_enum_t::lt:                  return lt_op;
        case op_enum_t::matmul:              return matmul_op;
        case op_enum_t::maximum:             return maximum_op;
        case op_enum_t::minimum:             return minimum_op;
        case op_enum_t::minus:               return minus_op;
        case op_enum_t::mul:                 return mul_op;
        case op_enum_t::ne:                  return ne_op;
        case op_enum_t::pad:                 return pad_op;
        case op_enum_t::sin:                 return sin_op;
        case op_enum_t::slice:               return slice_op;
        case op_enum_t::solve:               return solve_op;
        case op_enum_t::split:               return split_op;
        case op_enum_t::split_result:        return result_op;
        case op_enum_t::sub:                 return sub_op;
        case op_enum_t::sum:                 return sum_op;
        case op_enum_t::transpose:           return transpose_op;
        case op_enum_t::view:                return view_op;
        case op_enum_t::where:               return where_op;
        // END_SORT_THIS_LINE_MINUS_1
        //
        default:
        assert( false && "enum2derive:         invalid op_enum value" );
    }
    // should not get here
    return dom_op;
}
template const base_op_t<adten_t>& enum2derive<adten_t>(
    op_enum_t op_enum
);
template const base_op_t<at::Tensor>& enum2derive<at::Tensor>(
    op_enum_t op_enum
);
} } // End ad_tensor::dev

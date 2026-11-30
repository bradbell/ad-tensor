#pragma once
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin derive_op dev}
{xrst_spell
    enum
    namespace
    dev
}

The Derived Operators Classes
#############################

AD_TENSOR_DERIVE_OP(op_name)
****************************
This macro call creates the class op_name_t,
and corresponding object op_name .
This is done inside the ``ad_tensor::dev`` namespace .
{xrst_literal ,
    BEGIN_SORT_THIS_LINE, END_SORT_THIS_LINE
}

enum2derive
***********
This maps op_enum_t values to the corresponding base_op_t<TensorType> value:
{xrst_literal ,
    BEGIN_OP_ENUM2BASE_OP, END_OP_ENUM2BASE_OP
}


{xrst_end derive_op}
*/
#include <ad_tensor/dev/base_op.hpp>
//
// This is included so that derived operators that do not implement a virtual
// routine can report the routine and operator this to the user.
#include <ad_tensor/dev/user_assert.hpp>
//
#define AD_TENSOR_DERIVE_OP(op_name) \
    template<class TensorType> \
    struct op_name ## _t : public base_op_t<TensorType> { \
        \
        void forward_par( \
            size_t                       op_index    , \
            const agraph_t&              agraph      , \
            const vector<at::Tensor>&    con_vec     , \
            const vector<int64_t>&       int64_vec   , \
            vector<TensorType>&          par_all \
        ) const override; \
        \
        void forward_var( \
            size_t                       op_index    , \
            const agraph_t&              agraph      , \
            const vector<at::Tensor>&    con_vec     , \
            const vector<int64_t>&       int64_vec   , \
            const vector<TensorType>&    par_all     , \
            vector<TensorType>&          var_all \
        ) const override; \
        \
        void forward_der( \
            size_t                       op_index    , \
            const agraph_t&              agraph      , \
            const vector<at::Tensor>&    con_vec     , \
            const vector<int64_t>&       int64_vec   , \
            const vector<TensorType>&    par_all     , \
            const vector<TensorType>&    var_all     , \
            vector<TensorType>&          for_der \
        ) const override; \
        \
        void reverse_der( \
            size_t                       op_index    , \
            const agraph_t&              agraph      , \
            const vector<at::Tensor>&    con_vec     , \
            const vector<int64_t>&       int64_vec   , \
            const vector<TensorType>&    par_all     , \
            const vector<TensorType>&    var_all     , \
            vector<TensorType>&          rev_der \
        ) const override; \
        \
        virtual std::string src_gen(  \
            size_t                       op_index        , \
            vitype_t                     op_vitype       , \
            const agraph_t&              agraph          , \
            const vector<int64_t>&       int64_vec       , \
            const std::function< std::string(size_t, vitype_t) >& tensor_src \
        ) const override;  \
        \
    };
//
namespace ad_tensor { namespace dev {
    // BEGIN_OP_ENUM2BASE_OP
    // base_op = ad_tensor::dev::enum2derive(op_enum)
    template <class TensorType>
    const base_op_t<TensorType>& enum2derive(op_enum_t op_enum);
    // END_OP_ENUM2BASE_OP
    //
    // BEGIN_SORT_THIS_LINE_PLUS_1
    AD_TENSOR_DERIVE_OP(add_op)
    AD_TENSOR_DERIVE_OP(bucketize_op)
    AD_TENSOR_DERIVE_OP(call_op)
    AD_TENSOR_DERIVE_OP(cat_op)
    AD_TENSOR_DERIVE_OP(conv1d_op)
    AD_TENSOR_DERIVE_OP(conv_transpose1d_op)
    AD_TENSOR_DERIVE_OP(cos_op)
    AD_TENSOR_DERIVE_OP(div_op)
    AD_TENSOR_DERIVE_OP(dom_op)
    AD_TENSOR_DERIVE_OP(eq_op)
    AD_TENSOR_DERIVE_OP(exp_op)
    AD_TENSOR_DERIVE_OP(expand_op)
    AD_TENSOR_DERIVE_OP(flip_op)
    AD_TENSOR_DERIVE_OP(ge_op)
    AD_TENSOR_DERIVE_OP(gt_op)
    AD_TENSOR_DERIVE_OP(index_op)
    AD_TENSOR_DERIVE_OP(index_put_op)
    AD_TENSOR_DERIVE_OP(inverse_op)
    AD_TENSOR_DERIVE_OP(le_op)
    AD_TENSOR_DERIVE_OP(logdet_op)
    AD_TENSOR_DERIVE_OP(lt_op)
    AD_TENSOR_DERIVE_OP(matmul_op)
    AD_TENSOR_DERIVE_OP(maximum_op)
    AD_TENSOR_DERIVE_OP(minimum_op)
    AD_TENSOR_DERIVE_OP(minus_op)
    AD_TENSOR_DERIVE_OP(mul_op)
    AD_TENSOR_DERIVE_OP(ne_op)
    AD_TENSOR_DERIVE_OP(pad_op)
    AD_TENSOR_DERIVE_OP(result_op)
    AD_TENSOR_DERIVE_OP(sin_op)
    AD_TENSOR_DERIVE_OP(slice_op)
    AD_TENSOR_DERIVE_OP(solve_op)
    AD_TENSOR_DERIVE_OP(split_op)
    AD_TENSOR_DERIVE_OP(sub_op)
    AD_TENSOR_DERIVE_OP(sum_op)
    AD_TENSOR_DERIVE_OP(transpose_op)
    AD_TENSOR_DERIVE_OP(view_op)
    AD_TENSOR_DERIVE_OP(where_op)
    // END_SORT_THIS_LINE_MINUS_1
} }

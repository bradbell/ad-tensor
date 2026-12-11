// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
#include <ad_tensor/dev/tensor_at_index.hpp>
#include <ad_tensor/dev/shape_at_index.hpp>
#include <ad_tensor/dev/derive_op.hpp>
#include <ad_tensor/adten.hpp>
#include <ad_tensor/dev/broadcast.hpp>
#include <ad_tensor/dev/plus_minus_equal.hpp>
//
namespace ad_tensor { namespace dev { // Begin ad_tensor::dev
// ------------------------------------------------------------------------
// forward_par
template<class TensorType>
void index_put_op_t<TensorType>::forward_par(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    vector<TensorType>&          par_all
) const {
    //
    // index_vec
    thread_local vector<TensorType> index_vec;
    //
    // arg_start, n_dim
    size_t arg_start = agraph.m_arg_start[op_index];
    bool accumulate  = bool( agraph.m_arg_value[arg_start + 2] );
    size_t n_dim     = agraph.m_arg_value[arg_start + 3];
    //
#ifndef NDEBUG
    size_t arg_end   = agraph.m_arg_start[op_index + 1];
    size_t n_arg     = arg_end - arg_start;
    assert( n_arg  == 4 + n_dim );
#endif
    //
    // index_vec
    index_vec.resize(0);
    for(size_t i = 0; i < n_dim; ++i) {
        TensorType index = tensor_at_arg_index(
            arg_start + 4 + i, agraph, con_vec, par_all
        );
        index_vec.push_back( index );
    }
    //
    // before, change
    TensorType before  = tensor_at_arg_index(
        arg_start, agraph, con_vec, par_all
    );
    TensorType change   = tensor_at_arg_index(
        arg_start + 1, agraph, con_vec, par_all
    );
    //
    // par_all
    par_all[op_index] = index_put(before, index_vec, change, accumulate);
}
template void index_put_op_t<at::Tensor>::forward_par(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    vector<at::Tensor>&          par_all
) const;
template void index_put_op_t<adten_t>::forward_par(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    vector<adten_t>&             par_all
) const;
// ------------------------------------------------------------------------
// forward_var
template<class TensorType>
void index_put_op_t<TensorType>::forward_var(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    const vector<TensorType>&    par_all     ,
    vector<TensorType>&          var_all
) const {
    //
    // index_vec
    thread_local vector<TensorType> index_vec;
    //
    // arg_start, n_dim
    size_t arg_start = agraph.m_arg_start[op_index];
    bool accumulate  = bool( agraph.m_arg_value[arg_start + 2] );
    size_t n_dim     = agraph.m_arg_value[arg_start + 3];
    //
#ifndef NDEBUG
    size_t arg_end   = agraph.m_arg_start[op_index + 1];
    size_t n_arg     = arg_end - arg_start;
    assert( n_arg  == 4 + n_dim );
#endif
    //
    // index_vec
    index_vec.resize(0);
    for(size_t i = 0; i < n_dim; ++i) {
        TensorType index = tensor_at_arg_index(
            arg_start + 4 + i, agraph, con_vec, par_all, var_all
        );
        index_vec.push_back( index );
    }
    //
    // before, change
    TensorType before  = tensor_at_arg_index(
        arg_start, agraph, con_vec, par_all, var_all
    );
    TensorType change   = tensor_at_arg_index(
        arg_start + 1, agraph, con_vec, par_all, var_all
    );
    //
    // par_all
    var_all[op_index] = index_put(before, index_vec, change, accumulate);
}
template void index_put_op_t<at::Tensor>::forward_var(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    const vector<at::Tensor>&    par_all     ,
    vector<at::Tensor>&          var_all
) const;
template void index_put_op_t<adten_t>::forward_var(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    const vector<adten_t>&       par_all     ,
    vector<adten_t>&             var_all
) const;
// ------------------------------------------------------------------------
// forward_der
template<class TensorType>
void index_put_op_t<TensorType>::forward_der(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    const vector<TensorType>&    par_all     ,
    const vector<TensorType>&    var_all     ,
    vector<TensorType>&          for_der
) const {
    //
    // index_vec
    thread_local vector<TensorType> index_vec;
    //
    // arg_start, n_dim
    size_t arg_start = agraph.m_arg_start[op_index];
    bool accumulate  = bool( agraph.m_arg_value[arg_start + 2] );
    size_t n_dim     = agraph.m_arg_value[arg_start + 3];
    //
#ifndef NDEBUG
    size_t arg_end   = agraph.m_arg_start[op_index + 1];
    size_t n_arg     = arg_end - arg_start;
    assert( n_arg  == 4 + n_dim );
#endif
    //
    // before_type, change_type
    vitype_t before_type  = agraph.m_arg_type[arg_start];
    vitype_t change_type  = agraph.m_arg_type[arg_start + 1];
    //
    // before_index, change_index
    size_t before_index  = agraph.m_arg_value[arg_start];
    size_t change_index  = agraph.m_arg_value[arg_start + 1];
    //
    // before_zero_der, change_zero_der
    bool before_zero_der = true;
    if( before_type == vitype_t::variable ) {
        before_zero_der = not_defined( for_der[before_index] );
    }
    bool change_zero_der = true;
    if( change_type == vitype_t::variable ) {
        change_zero_der = not_defined( for_der[change_index] );
    }
    if( before_zero_der && change_zero_der ) {
        return;
    }
    //
    // index_vec
    index_vec.resize(0);
    for(size_t i = 0; i < n_dim; ++i) {
        TensorType index = tensor_at_arg_index(
            arg_start + 4 + i, agraph, con_vec, par_all, var_all
        );
        index_vec.push_back( index );
    }
    //
    // before_shape, change_shape
    c10::IntArrayRef before_shape  = shape_at_arg_index(
        arg_start, agraph, con_vec, par_all, var_all
    );
    c10::IntArrayRef change_shape   = shape_at_arg_index(
        arg_start+1, agraph, con_vec, par_all, var_all
    );
    //
    // for_der[op_index]
    if( before_zero_der ) {
        assert( change_type == vitype_t::variable );
        //
        TensorType zeros  = TensorType( torch::zeros(before_shape) );
        for_der[op_index] = index_put(
            zeros, index_vec, for_der[change_index], accumulate
        );
    } else if( change_zero_der ) {
        assert( before_type == vitype_t::variable );
        //
        TensorType zeros  = TensorType( torch::zeros(change_shape) );
        for_der[op_index] = index_put(
            for_der[before_index], index_vec, zeros, accumulate
        );
    } else {
        for_der[op_index] = index_put(
            for_der[before_index], index_vec, for_der[change_index], accumulate
        );
    }
}
template void index_put_op_t<at::Tensor>::forward_der(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    const vector<at::Tensor>&    par_all     ,
    const vector<at::Tensor>&    var_all     ,
    vector<at::Tensor>&          for_der
) const;
template void index_put_op_t<adten_t>::forward_der(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    const vector<adten_t>&       par_all     ,
    const vector<adten_t>&       var_all     ,
    vector<adten_t>&             for_der
) const;
// ------------------------------------------------------------------------
// reverse_der
template<class TensorType>
void index_put_op_t<TensorType>::reverse_der(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    const vector<TensorType>&    par_all     ,
    const vector<TensorType>&    var_all     ,
    vector<TensorType>&          rev_der
) const {
    //
    // index_vec
    thread_local vector<TensorType> index_vec;
    //
    // arg_start, n_dim
    size_t arg_start = agraph.m_arg_start[op_index];
    bool accumulate  = bool( agraph.m_arg_value[arg_start + 2] );
    size_t n_dim     = agraph.m_arg_value[arg_start + 3];
    //
#ifndef NDEBUG
    size_t arg_end   = agraph.m_arg_start[op_index + 1];
    size_t n_arg     = arg_end - arg_start;
    assert( n_arg  == 4 + n_dim );
#endif
    //
    // index_vec
    index_vec.resize(0);
    for(size_t i = 0; i < n_dim; ++i) {
        TensorType index = tensor_at_arg_index(
            arg_start + 4 + i, agraph, con_vec, par_all, var_all
        );
        index_vec.push_back( index );
    }
    //
    // before_shape
    c10::IntArrayRef before_shape  = shape_at_arg_index(
        arg_start, agraph, con_vec, par_all, var_all
    );
    //
    // before_index, change_index
    size_t before_index  = agraph.m_arg_value[arg_start];
    size_t change_index  = agraph.m_arg_value[arg_start + 1];
    //
    // before_type, change_type
    vitype_t before_type  = agraph.m_arg_type[arg_start];
    vitype_t change_type  = agraph.m_arg_type[arg_start + 1];
    //
    // change_der
    TensorType change_der  = ad_tensor::index(rev_der[op_index], index_vec);
    //
    // rev_der[change_index]
    if( change_type == vitype_t::variable ) {
        //
        // rev_der[change_index] += change_der
        c10::IntArrayRef shape = var_all[change_index].sizes();
        plus_equal(
            rev_der[change_index], shape, change_der
        );
    }
    //
    // rev_der[before_index]
    if( before_type == vitype_t::variable ) {
        //
        // rev_der[before_index] += rev_der[op_index]
        c10::IntArrayRef shape = var_all[before_index].sizes();
        plus_equal(
            rev_der[before_index], shape, rev_der[op_index]
        );
        if( ! accumulate ) {
            //
            // rev_der[before_index] -= change_der
            TensorType zeros  = TensorType( torch::zeros( before_shape ) );
            change_der  = index_put(zeros, index_vec, change_der, accumulate);
            minus_equal(
                rev_der[before_index], before_shape, change_der
            );
        }
    }
}
template void index_put_op_t<at::Tensor>::reverse_der(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    const vector<at::Tensor>&    par_all     ,
    const vector<at::Tensor>&    var_all     ,
    vector<at::Tensor>&          rev_der
) const;
template void index_put_op_t<adten_t>::reverse_der(
    size_t                       op_index    ,
    const agraph_t&              agraph      ,
    const vector<at::Tensor>&    con_vec     ,
    const vector<int64_t>&       int64_vec   ,
    const vector<adten_t>&       par_all     ,
    const vector<adten_t>&       var_all     ,
    vector<adten_t>&             rev_der
) const;
// ---------------------------------------------------------------------------
// src_gen
template <> std::string index_put_op_t<at::Tensor>::src_gen(
    size_t                                                op_index        ,
    vitype_t                                              op_vitype       ,
    const agraph_t&                                       agraph          ,
    const vector<int64_t>&                                int64_vec       ,
    const std::function< std::string(size_t, vitype_t) >& tensor_src
) const {
    //
    // string
    using std::string;
    //
    // arg_start, n_dim
    size_t arg_start = agraph.m_arg_start[op_index];
    bool accumulate  = bool( agraph.m_arg_value[arg_start + 2] );
    size_t n_dim     = agraph.m_arg_value[arg_start + 3];
    //
#ifndef NDEBUG
    size_t arg_end   = agraph.m_arg_start[op_index + 1];
    size_t n_arg     = arg_end - arg_start;
    assert( n_arg  == 4 + n_dim );
#endif
    //
    // src
    string src = "{    c10::List< std::optional<at::Tensor> > index_list;\n";
    for(size_t i = 0; i < n_dim; ++i) {
        size_t   index   = agraph.m_arg_value[arg_start + 4 + i];
        vitype_t vitype  = agraph.m_arg_type[arg_start + 4 + i];
        string index_src = tensor_src(index, vitype);
        index_src = "std::optional<at::Tensor> (" + index_src + ")";
        src += "    index_list.push_back( " + index_src + ");\n";
    }
    // accumulate_src
    string accumulate_src = accumulate ? "true" : "false";
    //
    // before_src
    size_t   before_index  = agraph.m_arg_value[arg_start];
    vitype_t before_vitype = agraph.m_arg_type[arg_start];
    string before_src      = tensor_src(before_index, before_vitype);
    //
    // change_src
    size_t   change_index   = agraph.m_arg_value[arg_start + 1];
    vitype_t change_vitype = agraph.m_arg_type[arg_start + 1];
    string change_src      = tensor_src(change_index, change_vitype);
    //
    // target_src
    string target_src = tensor_src(op_index, op_vitype);
    //
    // src
    constexpr const char* fmt =
        "    {} = {}.index_put( index_list, {}, {} );\n";
    src += std::format(fmt, target_src, before_src, change_src, accumulate_src);
    src += "}";
    //
    return src;
}
template <> std::string index_put_op_t<adten_t>::src_gen(
    size_t                                                op_index        ,
    vitype_t                                              op_vitype       ,
    const agraph_t&                                       agraph          ,
    const vector<int64_t>&                                int64_vec       ,
    const std::function< std::string(size_t, vitype_t) >& tensor_src
) const {
    assert(false && "adten_t version of src_gen called for index_put operator");
    return "";
}
} } // End ad_tensor::dev

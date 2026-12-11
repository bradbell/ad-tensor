// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin adten_index_put usr}
{xrst_spell
    elem
}

Replace or Add to Some Elements of a Tensor
###########################################

TODO
****
The accumulate = true case is not yet tested and may not work properly.

Syntax
******
{xrst_code cpp}
    after = before.index_put(index_vec, change, accumulate)
{xrst_code}

Prototype
*********
{xrst_literal ,
    include/ad_tensor/adten.hpp
    BEGIN_INDEX_PUT, END_INDEX_PUT
}

before
******
is the initial tensor before changing some of its element values.
We use n_dim for the number of dimensions in before; i.e.

    n_dim = before.dim()


index_vec
*********
Is a vector with size n_dim that specifies where in before
the changes are applied.
Each tensor in index_vec must be one dimensional and
have the same number of elements which we denote by n_elem; i.e.,
for i = 0, n_dim - 1

    n_elem = index_vec[i].size(0)

change
******
is a one dimensional tensor that specifies the change of the values.
It has with n_elem elements; i.e.,
{xrst_code cpp}
    n_elem = change.size(0)
{xrst_code}

accumulate
**********
If accumulate is true (false), OP below is += (=).

after
*****
This tensor has he same shape as the before tensor.

The value of after is described by the following pseudo code:
{xrst_code cpp}
    after = before;
    for(j = 0; j < n_elem; ++j) {
        after[ index[0][j], ... , index[n_dim-1][j] ] += change[j]
    }
{xrst_code}

Example
*******
{xrst_literal ,
    examples/adten/index_put.cpp
    BEGIN_CPP, END_CPP
}
{xrst_end adten_index_put}
-------------------------------------------------------------------------------
{xrst_begin adten_index_put_dev dev}
{xrst_spell
}

Compute and Record an Element Replace Operation
###############################################

Prototype
*********
{xrst_literal ,
    BEGIN_DEV_INDEX_PUT, END_DEV_INDEX_PUT
}
{xrst_literal ,
    include/ad_tensor/adten.hpp
    START_DEV_INDEX_PUT, STOP_DEV_INDEX_PUT
}

Recording
*********
If this thread's tape is recording, and the result is (is not) a constant,
the constant is added to the tape (the operation is added to the tape).

Operation
*********
If this thread's tape is recording and the result is a parameter (variable)
the following is added to the parameter (variable) acyclic graph:

.. csv-table::
    :header-rows: 1

    arg_index, arg_value, arg_type
    start + 0, before tensor index,               before AD type
    start + 1, change tensor index,               change AD type
    start + 2, accumulate,                        none
    start + 3, size of index_vec (n_dim)          none
    start + 4, index_vec[0] index,                index_vec[0] AD type
    ..., ..., ...
    start + 3 + n_dim, index_vec[n_dim-1] index,  index_vec[n_dim-1] AD type

where start is the length of arg_value and arg_type before this call to
``adten_t::binary``,

{xrst_end adten_index_put_dev}
*/
#include <ad_tensor/adten.hpp>
#include <ad_tensor/dev/tape.hpp>
#include <ad_tensor/dev/op_enum.hpp>
#include <ad_tensor/dev/agraph.hpp>
#include <ad_tensor/dev/user_assert.hpp>
//
namespace ad_tensor { // Begin ad_tensor::dev
//
// BEGIN_INDEX_PUT  BEGIN_DEV_INDEX_PUT
adten_t adten_t::index_put(
    const vector<adten_t>& index_vec  ,
    const adten_t&         change     ,
    bool                   accumulate
) const
{   // END_INDEX_PUT END_DEV_INDEX_PUT
    //
    // before
    const adten_t& before = *this;
    //
    // res_tensor
    c10::List< std::optional<at::Tensor> > index_list;
    for( const adten_t& index : index_vec ) {
        index_list.push_back( index.m_at_ten );
    }
    at::Tensor res_tensor =
        before.m_at_ten.index_put(index_list, change.m_at_ten, accumulate);
    //
    // n_dim
    size_t n_dim = size_t( before.dim() );
    //
    // tape
    dev::tape_t& tape = dev::this_threads_tape();
    if( ! tape.m_recording )
        return adten_t( res_tensor );
    //
#ifndef NDEBUG
    dev::user_assert( 0 < n_dim ,
        "index: before.dim() is zero"
    );
    dev::user_assert( before.m_tape_id == tape.m_tape_id ,
        "index_put: Tape for before is not tape that is recording"
    );
    dev::user_assert( change.m_tape_id == tape.m_tape_id ,
        "index_put: Tape for change is not tape that is recording"
    );
    dev::user_assert( index_vec.size() == n_dim ,
        "index_put: size of index_vec not equal number of dimensions in before"
    );
    dev::user_assert( change.dim() == 1,
        "index_put: change is not one dimensional"
    );
    for(size_t i = 0; i < n_dim; ++i) {
        dev::user_assert( index_vec[i].dim() == 1,
            "index: a tensor in index_vec is not one dimensional"
        );
        dev::user_assert( index_vec[i].numel() == change.numel() ,
            "index: one of the tensors in index_vec has a different "
            "number of elements than change"
        );
    }
#endif
    //
    // res_vitype
    vitype_t res_vitype = std::max( before.m_vitype, change.m_vitype );
    for( const adten_t& index : index_vec ) {
        res_vitype = std::max( res_vitype, index.m_vitype );
    }
    //
    // res_tape_id
    size_t res_tape_id = tape.m_tape_id;
    //
    // res_index
    size_t res_index;
    //
    if( res_vitype == vitype_t::constant ) {
        // res_index, tape.m_con_vec
        res_index = tape.m_con_vec.size();
        tape.m_con_vec.push_back( res_tensor.clone() );
    } else {
        //
        // agraph
        dev::agraph_t* agraph = nullptr;
        if( res_vitype == vitype_t::parameter )
            agraph = &tape.m_par;
        else {
            assert( res_vitype == vitype_t::variable );
            agraph = &tape.m_var;
        }
        //
        // res_index, agraph
        res_index       = agraph->m_op_seq.size();
        agraph->m_op_seq.push_back( dev::op_enum_t::index_put );
        agraph->m_arg_start.push_back( agraph->m_arg_value.size() );
        //
        // start + 0
        agraph->m_arg_value.push_back( before.m_index );
        agraph->m_arg_type.push_back( before.m_vitype );
        //
        // start + 1
        agraph->m_arg_value.push_back( change.m_index );
        agraph->m_arg_type.push_back( change.m_vitype );
        //
        // start + 2
        agraph->m_arg_value.push_back( size_t(accumulate) );
        agraph->m_arg_type.push_back( vitype_t::none );
        //
        // start + 3
        agraph->m_arg_value.push_back( n_dim );
        agraph->m_arg_type.push_back( vitype_t::none );
        //
        // start + 4 + i
        for (const adten_t& index : index_vec ) {
            agraph->m_arg_value.push_back( index.m_index );
            agraph->m_arg_type.push_back( index.m_vitype );
        }
    }
    return adten_t(res_tape_id, res_index, res_tensor, res_vitype);
}
//
adten_t index_put(
    const adten_t&          before     ,
    const vector<adten_t>&  index_vec  ,
    const adten_t&          change     ,
    bool                    accumulate ) {
    return before.index_put( index_vec, change, accumulate );
}
//
// Should we remove the need below to copy the index_vec buy having separate
// implementations of index for at::Tensor and adten_t in index_op.cpp ?
// This would eliminate the ad_tenor::index functions.
at::Tensor index_put(
    const at::Tensor&         before     ,
    const vector<at::Tensor>& index_vec  ,
    const at::Tensor&         change     ,
    bool                      accumulate ) {
    c10::List< std::optional<at::Tensor> > index_list;
    for( const at::Tensor& index : index_vec ) {
        index_list.push_back( index );
    }
    return before.index_put( index_list, change, accumulate);
};
// ---------------------------------------------------------------------------
} // End ad_tensor

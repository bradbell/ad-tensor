#pragma once
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
/*
------------------------------------------------------------------------------
{xrst_begin_parent adten usr}
{xrst_spell
    numel
}

The AD Tensor Class
###################
{xrst_literal ,
    BEGIN_AD_CLASS, END_AD_CLASS
}

Constructor
***********
{xrst_literal ,
    BEGIN_PUBLIC_CTOR, END_PUBLIC_CTOR
}
The default constructor uses an empty tensor.
If the tensor used in the construction is non-empty,
and a tape is currently being recorded,
the AD tensor is linked to a new constant in the current tape.

at_ten
******
This returns the at:Tensor corresponding to this object.
{xrst_literal ,
    BEGIN_AT_TEN, END_AT_TEN
}

size, sizes, numel, defined
***************************
For *fun* equals
``dim``, ``size``, ``sizes``, ``numel``, ``defined``, ``options`` ,
return the result for the underlying at::Tensor.
{xrst_literal ,
    BEGIN_DIM, END_DIM
    BEGIN_SIZE, END_SIZE
    BEGIN_SHAPE, END_SHAPE
    BEGIN_NUMEL, END_NUMEL
    BEGIN_DEFINED, END_DEFINED
    BEGIN_OPTIONS, END_OPTIONS
}

clone
*****
Create a new adten_t where the underlying at::Tensor
has also been cloned.
{xrst_literal ,
    BEGIN_CLONE, END_CLONE
}

Other Member Functions
**********************
{xrst_comment BEGIN_SORT_THIS_LINE_PLUS_2}
{xrst_toc_table after
    src/adten/binary.cpp
    src/adten/bucketize.cpp
    src/adten/cat.cpp
    src/adten/clamp.cpp
    src/adten/conv1d.cpp
    src/adten/conv_transpose1d.cpp
    src/adten/expand.cpp
    src/adten/flip.cpp
    src/adten/index.cpp
    src/adten/index_put.cpp
    src/adten/matmul.cpp
    src/adten/maximum.cpp
    src/adten/minimum.cpp
    src/adten/minus.cpp
    src/adten/pad.cpp
    src/adten/recording.cpp
    src/adten/slice.cpp
    src/adten/solve.cpp
    src/adten/split.cpp
    src/adten/sum.cpp
    src/adten/transpose.cpp
    src/adten/unary.cpp
    src/adten/view.cpp
    src/adten/where.cpp
}
{xrst_comment END_SORT_THIS_LINE_MINUS_2}

{xrst_end adten}
------------------------------------------------------------------------------
{xrst_begin adten_compound usr}
{xrst_spell
    lhs
    rhs
    op
}


AD Tensor Compound Assignment Operators
#######################################

Syntax
******
{xrst_code cpp}
    lhs op rhs
{xrst_code}
where lhs is an ``adten_t&`` , rhs is a ``const adten_t&`` , and
op is one of the following: ``+=``, ``-=``, ``*=``, ``/=`` .


Example
*******
{xrst_literal ,
    examples/adten/compound.cpp
    BEGIN_CPP, END_CPP
}

{xrst_end adten_compound}
------------------------------------------------------------------------------
{xrst_begin_parent adten_dev dev}

The adten_t Class Developer Documentation
#########################################
{xrst_comment BEGIN_SORT_THIS_LINE_PLUS_2}
{xrst_toc_table after
    src/adten/binary.cpp
    src/adten/bucketize.cpp
    src/adten/cat.cpp
    src/adten/conv1d.cpp
    src/adten/conv_transpose1d.cpp
    src/adten/expand.cpp
    src/adten/flip.cpp
    src/adten/index.cpp
    src/adten/index_put.cpp
    src/adten/matmul.cpp
    src/adten/maximum.cpp
    src/adten/minimum.cpp
    src/adten/minus.cpp
    src/adten/pad.cpp
    src/adten/slice.cpp
    src/adten/solve.cpp
    src/adten/split.cpp
    src/adten/sum.cpp
    src/adten/transpose.cpp
    src/adten/unary.cpp
    src/adten/view.cpp
    src/adten/where.cpp
}
{xrst_comment END_SORT_THIS_LINE_MINUS_2}

{xrst_end adten_dev}
------------------------------------------------------------------------------
{xrst_begin adten_member dev}

The adten_t Member Data
#######################
{xrst_literal ,
    BEGIN_MEMBER_DATA, END_MEMBER_DATA
}

m_tape_id
*********
We say that this AD tensor matches the current recording if
this thread is currently recording and its m_tape_id is the
same as for this object.

m_index
*******
If this thread matches the current recording,
m_index is the index in this threads tape for this AD tensor.

m_vitype
********
If this thread matches the current recording,
m_vitype is the :ref:`vitype-name` in this threads tape for this AD tensor.

m_at_ten
********
is the at::Tensor corresponding to this AD tensor.

{xrst_end adten_member}
------------------------------------------------------------------------------
{xrst_begin adten_ctor_dev dev}

The adten_t Private Constructor
###############################
{xrst_literal ,
    BEGIN_PRIVATE_CTOR, END_PRIVATE_CTOR
}

{xrst_end adten_ctor_dev}
------------------------------------------------------------------------------
*/
#include <tuple>
#include <torch/torch.h>
//
#include <ad_tensor/adfn.hpp>
#include <ad_tensor/dev/vitype.hpp>
#include <ad_tensor/dev/op_enum.hpp>
//
// AD_TENSOR_UNARY_OP
# define AD_TENSOR_UNARY_OP(unary_function) \
    adten_t unary_function(void) const \
    {   return unary( dev::op_enum_t:: unary_function, *this); }
//
// AD_TENSOR_BINARY_OP
# define AD_TENSOR_BINARY_OP(op, op_enum) \
    adten_t operator op (const adten_t& rhs) const \
    { return binary( dev::op_enum_t:: op_enum, *this, rhs ); }
//
// AD_TENSOR_COMPOUND_ASSIGNMENT
# define AD_TENSOR_COMPOUND_ASSIGNMENT(op) \
    adten_t& operator op ## = (const adten_t& rhs) { \
        *this = *this op rhs; \
        return *this; \
    }
//
// BEGIN_AD_CLASS
namespace ad_tensor { class adten_t
// END_AD_CLASS
{
private:
    // ad_tensor::call_atom
    // is a link to the private function call_atom defined in this class
    friend vector<adten_t> call_atom(
        size_t                 atom_id   ,
        const vector<adten_t>& adomain
    );
    // BEGIN_MEMBER_DATA
    size_t        m_tape_id;
    size_t        m_index;
    at::Tensor    m_at_ten;
    vitype_t      m_vitype;
    // END_MEMBER_DATA
    //
    // BEGIN_PRIVATE_CTOR
    adten_t(
        size_t tape_id,
        size_t index,
        const at::Tensor& tensor,
        vitype_t vitype )
    : m_tape_id(tape_id), m_index(index), m_at_ten(tensor), m_vitype(vitype)
    { }
    // END_PRIVATE_CTOR
    //
    // unary
    static adten_t unary(
        dev::op_enum_t op_enum, const adten_t& operand
    );
    //
    // binary
    static adten_t binary(
        dev::op_enum_t op_enum, const adten_t& lhs, const adten_t& rhs
    );
    //
    // call_atom
    static vector<adten_t> call_atom(
        size_t                 atom_id   ,
        const vector<adten_t>& adomain
    );
public:
    // BEGIN_PUBLIC_CTOR
    adten_t(void);
    explicit adten_t( const at::Tensor& tensor );
    // END_PUBLIC_CTOR
    //
    // BEGIN_DIM
    int64_t dim(void) const
    // END_DIM
    {   return m_at_ten.dim(); }
    //
    // BEGIN_SIZE
    int64_t size(int64_t dim) const
    // END_SIZE
    {   return m_at_ten.size(dim); }
    //
    // BEGIN_SHAPE
    c10::IntArrayRef sizes(void) const
    // END_SHAPE
    {   return m_at_ten.sizes(); }
    //
    // BEGIN_NUMEL
    int64_t numel(void) const
    // END_NUMEL
    {   return m_at_ten.numel(); }
    //
    // BEGIN_DEFINED
    bool defined(void) const
    // END_DEFINED
    {   return m_at_ten.defined(); }
    //
    // BEGIN_OPTIONS
    at::TensorOptions options(void) const
    // END_OPTIONS
    {   return m_at_ten.options(); }
    //
    // BEGIN_CLONE
    adten_t clone(void) const
    // END_CLONE
    {   return adten_t(m_tape_id, m_index,  m_at_ten.clone(), m_vitype ); }
    //
    // BEGIN_AT_TEN
    const at::Tensor& at_ten(void) const
    // END_AT_TEN
    {   return m_at_ten; }
    //
    // BEGIN_START_RECORDING
    // adten_t::start_recording
    static vector<adten_t> start_recording(
        const vector<at::Tensor>& dom_var
    );
    static std::tuple< vector<adten_t>, vector<adten_t> > start_recording(
        const vector<at::Tensor>& dom_var ,
        const vector<at::Tensor>& dom_par
    );
    // END_START_RECORDING
    //
    // BEGIN_STOP_RECORDING
    // adten_t::stop_recording
    static adfn_t stop_recording(
        const vector<adten_t>& arange ,
        const std::string&     name
    );
    // END_STOP_RECORDING
    //
    // Compound Assignment operators
    AD_TENSOR_COMPOUND_ASSIGNMENT(+)
    AD_TENSOR_COMPOUND_ASSIGNMENT(-)
    AD_TENSOR_COMPOUND_ASSIGNMENT(*)
    AD_TENSOR_COMPOUND_ASSIGNMENT(/)
    //
    // Numeric binary operators
    AD_TENSOR_BINARY_OP(+, add)
    AD_TENSOR_BINARY_OP(-, sub)
    AD_TENSOR_BINARY_OP(*, mul)
    AD_TENSOR_BINARY_OP(/, div)
    //
    // Compare binary operators
    AD_TENSOR_BINARY_OP(<,  lt)
    AD_TENSOR_BINARY_OP(<=, le)
    AD_TENSOR_BINARY_OP(==, eq)
    AD_TENSOR_BINARY_OP(!=, ne)
    AD_TENSOR_BINARY_OP(>=, ge)
    AD_TENSOR_BINARY_OP(>,  gt)
    //
    // Numeric unary operators
    // BEGIN_SORT_THIS_LINE_PLUS_1
    AD_TENSOR_UNARY_OP(cos);
    AD_TENSOR_UNARY_OP(exp);
    AD_TENSOR_UNARY_OP(inverse);
    AD_TENSOR_UNARY_OP(logdet);
    AD_TENSOR_UNARY_OP(sin);
    // END_SORT_THIS_LINE_MINUS_1
    //
    // -----------------------------------------------------------------------
    // The adten_t member functions below are in alphabetical order
    // -----------------------------------------------------------------------
    //
    // BEGIN_STATIC_BUCKETIZE
    // adten_t::bucketize
    static adten_t bucketize(
        const adten_t& input,
        const adten_t& boundaries,
        bool           out_int32,
        bool           right
    );
    // END_STATIC_BUCKETIZE
    //
    // BEGIN_STATIC_CAT
    // adten_t::cat
    static adten_t cat(
        const c10::ArrayRef<adten_t>&  tensor_list ,
        int64_t                        dim
    );
    // END_STATIC_CAT
    //
    // clamp
    adten_t clamp(const adten_t& lower, const adten_t& upper) const;
    //
    // conv1d
    adten_t conv1d(
        const adten_t&                                  weight  ,
        const adten_t&                                  bias    ,
        const torch::nn::functional::Conv1dFuncOptions& options
    ) const;
    //
    // conv_transpose1d
    adten_t conv_transpose1d(
        const adten_t&                                           weight  ,
        const adten_t&                                           bias    ,
        const torch::nn::functional::ConvTranspose1dFuncOptions& options
    ) const;
    //
    // expand
    adten_t expand(const c10::IntArrayRef& shape) const;
    //
    // flip
    adten_t flip(const c10::IntArrayRef& dim ) const;
    //
    // index
    adten_t index(
        const vector<adten_t>& index_vec
    ) const;
    //
    // BEGIN_INDEX_PUT
    adten_t index_put(
        const vector<adten_t>& index_vec  ,
        const adten_t&         replace    ,
        bool                   accumulate = false
    ) const;
    // END_INDEX_PUT
    //
    // matmul
    adten_t matmul(const adten_t& rhs) const;
    //
    // maximum
    adten_t maximum(const adten_t& second) const;
    //
    // minimum
    adten_t minimum(const adten_t& second) const;
    //
    // minus
    adten_t operator -(void) const;
    //
    // pad
    adten_t pad(const torch::nn::functional::PadFuncOptions& options) const;
    //
    // BEGIN_SPLIT
    // adten_t::split
    vector<adten_t> split(
        const c10::IntArrayRef& split_size,
        int64_t                 dim = 0
    ) const;
    // END_SPLIT
    //
    // transpose
    adten_t transpose(int64_t dim1, int64_t dim2) const;
    //
    // BEGIN_SLICE
    // adten_t::slice
    adten_t slice(
        int64_t                   dim   = 0,
        std::optional< int64_t >  start = ::std::nullopt,
        std::optional< int64_t >  end   = ::std::nullopt,
        int64_t                   step  = 1
    ) const;
    // END_SLICE
    //
    // solve
    adten_t solve(const adten_t& rhs, bool left) const;
    //
    // BEGIN_SUM
    // adten_t::sum
    adten_t sum(
        const c10::IntArrayRef& dim     = c10::IntArrayRef() ,
        bool                    keepdim = false
    ) const;
    // END_SUM
    //
    // view
    adten_t view(const c10::IntArrayRef& shape) const;
    //
    // BEGIN_STATIC_WHERE
    // adten_t::where
    static adten_t where(
        const adten_t& cond      ,
        const adten_t& true_case ,
        const adten_t& false_case
    );
    // END_STATIC_WHERE
}; }

// ----------------------------------------------------------------------------
// The ad_tensor functions below are in alphabetical order
// ----------------------------------------------------------------------------
namespace ad_tensor {
    //
    // BEGIN_BUCKETIZE
    // ad_tensor::bucketize
    adten_t bucketize(
        const adten_t& input             ,
        const adten_t& boundaries        ,
        bool           out_int32 = false ,
        bool           right     = false
    );
    // END_BUCKETIZE
    //
    // BEGIN_CAT
    // ad_tensor::cat
    adten_t cat(
        const c10::ArrayRef<adten_t>&  tensor_list ,
        int64_t                        dim
    );
    // END_CAT
    // BEGIN_DEV_CAT
    at::Tensor cat(
        const c10::ArrayRef<at::Tensor>&  tensor_list ,
        int64_t                           dim
    );
    // END_DEV_CAT
    //
    // BEGIN_CONV1D
    // ad_tensor::conv1d
    adten_t conv1d(
        const adten_t&                                  input   ,
        const adten_t&                                  weight  ,
        const adten_t&                                  bias    ,
        const torch::nn::functional::Conv1dFuncOptions& options
    );
    // END_CONV1D
    // BEGIN_DEV_CONV1D
    at::Tensor conv1d(
        const at::Tensor&                               input   ,
        const at::Tensor&                               weight  ,
        const at::Tensor&                               bias    ,
        const torch::nn::functional::Conv1dFuncOptions& options
    );
    // END_DEV_CONV1D
    //
    // BEGIN_CONV_TRANSPOSE1D
    // ad_tensor::conv_transpose1d
    adten_t conv_transpose1d(
        const adten_t&                                           input   ,
        const adten_t&                                           weight  ,
        const adten_t&                                           bias    ,
        const torch::nn::functional::ConvTranspose1dFuncOptions& options
    );
    // END_CONV_TRANSPOSE1D
    // BEGIN_DEV_CONV_TRANSPOSE1D
    at::Tensor conv_transpose1d(
        const at::Tensor&                                        input   ,
        const at::Tensor&                                        weight  ,
        const at::Tensor&                                        bias    ,
        const torch::nn::functional::ConvTranspose1dFuncOptions& options
    );
    // END_DEV_CONV_TRANSPOSE1D
    //
    // BEGIN_DEV_INDEX
    // ad_tensor::index
    adten_t index(
        const adten_t&            input,
        const vector<adten_t>&    index_vec
    );
    at::Tensor index(
        const at::Tensor&         input ,
        const vector<at::Tensor>& index_vec
    );
    // END_DEV_INDEX
    //
    // START_DEV_INDEX_PUT
    // ad_tensor::index_put
    adten_t index_put(
        const adten_t&            input      ,
        const vector<adten_t>&    index_vec  ,
        const adten_t&            replace    ,
        bool                      accumulate
    );
    at::Tensor index_put(
        const at::Tensor&         input      ,
        const vector<at::Tensor>& index_vec  ,
        const at::Tensor&         replace    ,
        bool                      accumulate
    );
    // STOP_DEV_INDEX_PUT
    //
    // BEGIN_LINALG_SOLVE
    // ad_tensor::linalg_solve
    adten_t linalg_solve(
        const adten_t& linear, const adten_t& rhs, bool left = true
    );
    // END_LINALG_SOLVE
    //
    // BEGIN_PAD
    // ad_tensor::pad
    adten_t pad(
        const adten_t&                               input  ,
        const torch::nn::functional::PadFuncOptions& options
    );
    // END_PAD
    //
    // BEGIN_WHERE
    // ad_tensor::where
    adten_t where(
        const adten_t& cond      ,
        const adten_t& true_case ,
        const adten_t& false_case
    );
    // END_WHERE
}
